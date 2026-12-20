"""Run only the trained key-segment selector for one prompt.

This mirrors the selector portion of ``benchmarks/benchmark_ucloud.py``:

prompt -> Jieba segmentation -> optional stopword filtering -> frozen BGE
segment embeddings -> greedy pointer-network decoding -> selected keywords.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import torch

from model import FrozenSegmentEncoder, SegmentPointerPolicy
from segment_prompts import KEY_SEGMENT_STOPWORDS, segment_prompt
from key_segment_utils import question_segment_flags


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Select keywords from one prompt with a trained key selector."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt", help="Prompt text to segment and select.")
    source.add_argument(
        "--prompt-file",
        type=Path,
        help="UTF-8 text file containing one complete prompt.",
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--embedding-model", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--min-k", type=int, default=1)
    parser.add_argument(
        "--max-k",
        type=int,
        default=0,
        help=(
            "Normal maximum selected words; question enforcement may add one "
            "supplemental word. 0 uses the checkpoint value when available."
        ),
    )
    parser.add_argument(
        "--remove-stopwords",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use chinese_stopwords.py filtering (enabled by default).",
    )
    parser.add_argument(
        "--require-question-keyword",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Require one current-question segment when one is available.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optionally save the result as UTF-8 JSON.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _checkpoint_args(checkpoint: dict[str, Any]) -> dict[str, Any]:
    args = checkpoint.get("args", {})
    if isinstance(args, argparse.Namespace):
        return vars(args)
    if isinstance(args, dict):
        return args
    hyper = checkpoint.get("hyper_parameters", {})
    return hyper if isinstance(hyper, dict) else {}


def _load_policy(
    checkpoint_path: Path,
    *,
    embedding_dim: int,
    device: torch.device,
    requested_max_k: int,
) -> tuple[SegmentPointerPolicy, int, dict[str, Any]]:
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False
    )
    if not isinstance(checkpoint, dict):
        raise TypeError("Checkpoint root must be a dictionary")
    saved_args = _checkpoint_args(checkpoint)

    if "policy_state_dict" in checkpoint:
        selector_state = checkpoint["policy_state_dict"]
    elif "state_dict" in checkpoint:
        selector_state = {
            key.removeprefix("policy.selector."): value
            for key, value in checkpoint["state_dict"].items()
            if key.startswith("policy.selector.")
        }
    else:
        raise KeyError(
            "Unsupported checkpoint: expected policy_state_dict or state_dict"
        )
    if not selector_state:
        raise KeyError("No key-selector weights were found in the checkpoint")

    project_weight = selector_state.get("project.weight")
    hidden_dim = (
        int(project_weight.shape[0])
        if project_weight is not None
        else int(saved_args.get("hidden_dim", 256))
    )
    layer_ids = []
    for key in selector_state:
        match = re.match(r"contextualizer\.layers\.(\d+)\.", key)
        if match:
            layer_ids.append(int(match.group(1)))
    encoder_layers = (
        max(layer_ids) + 1
        if layer_ids
        else int(saved_args.get("encoder_layers", 2))
    )
    attention_heads = int(saved_args.get("attention_heads", 4))
    selector_config = checkpoint.get("selector_config", {})
    architecture = str(selector_config.get("architecture", "native_transformer"))
    backbone_model = selector_config.get("backbone_model")
    train_backbone = bool(selector_config.get("train_backbone", False))
    lora_rank = int(selector_config.get("lora_rank", 0))
    lora_alpha = float(selector_config.get("lora_alpha", 16.0))
    lora_dropout = float(selector_config.get("lora_dropout", 0.05))
    lora_targets = tuple(selector_config.get(
        "lora_targets", ["q_proj", "k_proj", "v_proj", "o_proj"]
    ))

    policy = SegmentPointerPolicy(
        embedding_dim=embedding_dim,
        hidden_dim=hidden_dim,
        layers=encoder_layers,
        heads=attention_heads,
        architecture=architecture,
        backbone_model=backbone_model,
        train_backbone=train_backbone,
        backbone_lora_rank=lora_rank,
        backbone_lora_alpha=lora_alpha,
        backbone_lora_dropout=lora_dropout,
        backbone_lora_targets=lora_targets,
    )
    policy.load_state_dict(
        selector_state,
        strict=not (architecture == "hf_transformer" and not train_backbone),
    )
    policy.to(device).eval()

    checkpoint_max_k = int(saved_args.get("max_k", 0) or 0)
    effective_max_k = (
        int(requested_max_k) if requested_max_k > 0 else checkpoint_max_k
    )
    return policy, effective_max_k, {
        "hidden_dim": hidden_dim,
        "encoder_layers": encoder_layers,
        "attention_heads": attention_heads,
        "checkpoint_max_k": checkpoint_max_k,
    }


def main() -> None:
    args = parse_args()
    if args.min_k < 1:
        raise ValueError("--min-k must be at least 1")
    if args.max_k > 0 and args.min_k > args.max_k:
        raise ValueError("--min-k cannot exceed --max-k")

    prompt = (
        args.prompt
        if args.prompt is not None
        else args.prompt_file.expanduser().read_text(encoding="utf-8-sig")
    )
    prompt = str(prompt).strip()
    if not prompt:
        raise ValueError("Prompt is empty")

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)

    encoder = FrozenSegmentEncoder(args.embedding_model)
    encoder.to(device).eval()
    checkpoint_path = args.checkpoint.expanduser().resolve()
    policy, effective_max_k, architecture = _load_policy(
        checkpoint_path,
        embedding_dim=encoder.embedding_dim,
        device=device,
        requested_max_k=args.max_k,
    )

    # These arguments are intentionally identical to selector vCache inference.
    segments = segment_prompt(
        prompt,
        granularity="word",
        word_tokenizer="jieba",
        keep_section=False,
        remove_stopwords=args.remove_stopwords,
    )
    if args.remove_stopwords:
        segments = [
            segment
            for segment in segments
            if str(segment).strip() not in KEY_SEGMENT_STOPWORDS
        ]
    segments = list(
        dict.fromkeys(str(segment).strip() for segment in segments if str(segment).strip())
    )

    selected_indices: list[int] = []
    decoding_order_indices: list[int] = []
    entropy = 0.0
    log_likelihood = 0.0
    if segments:
        with torch.inference_mode():
            embeddings, valid_mask = encoder.encode_nested([segments], device)
            question_flags = question_segment_flags(segments, prompt)
            question_mask = torch.tensor(
                [question_flags], dtype=torch.bool, device=device
            )
            selection = policy.select(
                embeddings,
                valid_mask,
                max_k=effective_max_k,
                greedy=True,
                min_k=args.min_k,
                required_mask=question_mask,
                require_one_from_mask=args.require_question_keyword,
            )
        decoding_order_indices = [
            int(index)
            for index, keep in zip(
                selection.indices[0].detach().cpu().tolist(),
                selection.selected_mask[0].detach().cpu().tolist(),
            )
            if keep
        ]
        # vCache deduplicates and restores source-text order before concatenation.
        selected_indices = sorted(set(decoding_order_indices))
        entropy = float(selection.entropy[0].detach().cpu().item())
        log_likelihood = float(selection.log_likelihood[0].detach().cpu().item())

    selected_keywords = [segments[index] for index in selected_indices]
    result = {
        "prompt": prompt,
        "segments": segments,
        "segment_count": len(segments),
        "selected_indices": selected_indices,
        "decoding_order_indices": decoding_order_indices,
        "selected_keywords": selected_keywords,
        "selected_text": "\n".join(selected_keywords),
        "selected_count": len(selected_keywords),
        "min_k": int(args.min_k),
        "max_k": int(effective_max_k),
        "greedy": True,
        "remove_stopwords": bool(args.remove_stopwords),
        "require_question_keyword": bool(args.require_question_keyword),
        "question_segment_mask": question_segment_flags(segments, prompt),
        "log_likelihood": log_likelihood,
        "entropy": entropy,
        "checkpoint": str(checkpoint_path),
        "embedding_model": str(args.embedding_model),
        "device": str(device),
        "architecture": architecture,
    }
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output is not None:
        output_path = args.output.expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(rendered + "\n", encoding="utf-8")
        print(f"output = {output_path}")


if __name__ == "__main__":
    main()
