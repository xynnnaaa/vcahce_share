"""Compare three summary conditions with the same trained selector and pairs."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from statistics import mean
import sys
from unittest.mock import patch

import torch

from data import load_jsonl
from generation_augmented_selector import SummaryPolicy, combine_key
from key_segment_utils import clean_rows
from model import FrozenSegmentEncoder, SegmentPointerPolicy
from train_generation_augmented_selector_rl import (
    GenerationAugmentedPolicy, JointREINFORCE, repeated_trigram_fraction,
)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--validation-jsonl", type=Path, required=True)
    parser.add_argument("--embedding-model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    os.environ["KEY_SELECTOR_LONG_CANDIDATES"] = "1"
    device = torch.device(args.device)
    with patch.dict(vars(sys.modules["__main__"]), {
        "GenerationAugmentedPolicy": GenerationAugmentedPolicy,
        "JointREINFORCE": JointREINFORCE,
    }):
        checkpoint = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=False)
    config = checkpoint["selector_config"]
    if config["mode"] != "keywords" or config["architecture"] != "native_transformer":
        parser.error("This comparison expects a native keyword selector")
    summary_config = checkpoint["summary_config"]
    separator = checkpoint.get("selected_text_separator", " ")
    encoder = FrozenSegmentEncoder(args.embedding_model).to(device)
    selector = SegmentPointerPolicy(
        embedding_dim=encoder.embedding_dim, hidden_dim=config["hidden_dim"],
        layers=config["encoder_layers"], heads=config["attention_heads"],
        architecture=config["architecture"],
    ).to(device).eval()
    state = checkpoint["state_dict"]
    selector.load_state_dict({
        name.removeprefix("policy.selector."): value
        for name, value in state.items() if name.startswith("policy.selector.")
    })
    model_name, max_tokens = summary_config["model"], summary_config["max_new_tokens"]
    generator = SummaryPolicy(model_name, max_tokens, pretrained=False)
    generator.load_state_dict({
        name.removeprefix("policy.summary_policy."): value
        for name, value in state.items() if name.startswith("policy.summary_policy.")
    })
    threshold = float(state["calibrator.threshold"])
    epoch = checkpoint["epoch"] + 1
    del checkpoint, state
    generator.to(device).eval()

    rows = clean_rows(load_jsonl(args.validation_jsonl))
    prompts = {}
    for row in rows:
        for side in ("a", "b"):
            prompt = (row.metadata or {})[f"prompt_{side}"]
            segments = tuple(getattr(row, f"segments_{side}"))
            key = (prompt, segments)
            prompts.setdefault(key, len(prompts))
    if not prompts or len({int(row.correct) for row in rows}) != 2:
        parser.error("Validation must contain both positive and negative pairs")
    entries = list(prompts)

    texts = []
    tuned = []
    for start in range(0, len(entries), args.batch_size):
        batch = entries[start:start + args.batch_size]
        embeddings, mask = encoder.encode_nested([segments for _, segments in batch], device)
        selection = selector.select(
            embeddings, mask, max_k=config["max_k"], min_k=config["min_k"], greedy=True
        )
        for (_, segments), indices, valid in zip(batch, selection.indices.tolist(), selection.selected_mask.tolist()):
            selected = sorted({i for i, keep in zip(indices, valid) if keep})
            texts.append(separator.join(segments[i] for i in selected))
        summaries, _ = generator([prompt for prompt, _ in batch], sample=False)
        tuned.extend(summaries)
    del generator
    reference = SummaryPolicy(model_name, max_tokens).to(device).eval()
    frozen = []
    for start in range(0, len(entries), args.batch_size):
        summaries, _ = reference([prompt for prompt, _ in entries[start:start + args.batch_size]], sample=False)
        frozen.extend(summaries)
    del reference

    indices = [
        (prompts[(row.metadata["prompt_a"], tuple(row.segments_a))],
         prompts[(row.metadata["prompt_b"], tuple(row.segments_b))])
        for row in rows
    ]
    labels = [int(row.correct) for row in rows]
    comparisons = {}
    for name, summaries in (
        ("selector_only", [""] * len(entries)), ("frozen_summary", frozen), ("tuned_summary", tuned)
    ):
        keys = [combine_key(text, summary) for text, summary in zip(texts, summaries)]
        vectors = torch.cat([
            encoder.encode_flat(keys[start:start + args.batch_size], device)
            for start in range(0, len(keys), args.batch_size)
        ])
        sides = torch.tensor(indices, device=device)
        similarities = (vectors[sides[:, 0]] * vectors[sides[:, 1]]).sum(-1).tolist()
        positive = [s for s, y in zip(similarities, labels) if y]
        negative = [s for s, y in zip(similarities, labels) if not y]
        comparisons[name] = {
            "positive_mean": mean(positive), "negative_mean": mean(negative),
            "mean_gap": mean(positive) - mean(negative),
            "auroc": sum((a > b) + 0.5 * (a == b) for a in positive for b in negative)
            / (len(positive) * len(negative)),
            "accuracy_at_joint_threshold": mean(int((s >= threshold) == bool(y)) for s, y in zip(similarities, labels)),
            "mean_repeated_trigram_fraction": mean(map(repeated_trigram_fraction, summaries)),
            "pair_similarities": similarities,
        }
    report = {
        "epoch": epoch, "checkpoint": str(args.checkpoint), "pairs": len(rows),
        "joint_threshold": threshold, "labels": labels, "comparisons": comparisons,
        "samples": [
            {"prompt": prompt, "selection": text, "frozen_summary": base, "tuned_summary": summary}
            for (prompt, _), text, base, summary in zip(entries, texts, frozen, tuned)
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
