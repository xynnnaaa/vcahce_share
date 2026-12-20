from __future__ import annotations

import argparse
import os
import json
import math
from pathlib import Path
from typing import Any

import torch
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint, RichProgressBar
from lightning.pytorch.loggers import TensorBoardLogger
from torch.utils.data import DataLoader

from rl4co.utils.trainer import RL4COTrainer

from key_segment_utils import ALL_KEY_SEGMENT_STOPWORDS
from data import apply_prompt_catalog_id_overrides, load_jsonl, load_prompt_catalog
from key_segment_utils import clean_rows, set_seed
from KeySegmentEnv import KeySegmentEnv
from KeySegmentGenerator import KeySegmentGenerator
from KeySegmentPolicy import KeySegmentRL4COPolicy
from KeySegmentREINFORCE import KeySegmentREINFORCE
from model import FrozenSegmentEncoder
import hard_negative_sampling


def build_env(
    rows,
    encoder: FrozenSegmentEncoder,
    *,
    device: torch.device,
    seed: int,
    max_k: int,
    min_k: int,
    similarity_mode: str,
    require_question_keyword: bool,
    append_api_question_keywords: bool,
    selected_text_separator: str,
    selector_mode: str,
    shuffle: bool,
    dynamic_prompt_sampling: bool = False,
    prompt_catalog=None,
    distinct_words: bool = False,
) -> KeySegmentEnv:
    generator = KeySegmentGenerator(
        rows, encoder, device=device, seed=seed, shuffle=shuffle,
        append_api_question_keywords=append_api_question_keywords,
        dynamic_prompt_sampling=dynamic_prompt_sampling,
        prompt_catalog=prompt_catalog,
    )
    env = KeySegmentEnv(
        generator,
        encoder=encoder,
        max_k=max_k,
        min_k=min_k,
        similarity_mode=similarity_mode,
        require_question_keyword=require_question_keyword,
        append_api_question_keywords=append_api_question_keywords,
        selected_text_separator=selected_text_separator,
        selector_mode=selector_mode,
        device=device,
    )
    env.distinct_words = distinct_words
    return env.to(device)


def dump_selected_examples(path: Path, env: KeySegmentEnv, model: KeySegmentREINFORCE, limit: int = 64) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        device = next(model.policy.parameters()).device
    except StopIteration:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env.to(device)
    if hasattr(env, "compute_device"):
        env.compute_device = torch.device(device)
    if hasattr(env, "generator"):
        env.generator.device = torch.device(device)
    if hasattr(env, "encoder"):
        env.encoder.to(device)
    dataset = env.dataset(min(limit, len(env.generator)), phase="test")
    loader = DataLoader(dataset, batch_size=min(16, len(dataset)), collate_fn=dataset.collate_fn)
    rows_out: list[dict[str, Any]] = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            td = env.reset(batch.to(device) if hasattr(batch, "to") else batch).to(device)
            out = model.policy(td, env, phase="test", select_best=True)
            actions = out["actions"]
            for bi, row_idx in enumerate(td["row_indices"].detach().cpu().tolist()):
                row = env.generator.rows[int(row_idx)]
                rows_out.append(
                    {
                        "row_index": int(row_idx),
                        "correct": float(row.correct),
                        "selected_a": env.selected_text(row, actions[bi], "a"),
                        "selected_b": env.selected_text(row, actions[bi], "b"),
                        "segments_a": row.segments_a,
                        "segments_b": row.segments_b,
                        "similarity": float(out["reward"][bi].detach().cpu().item()),
                    }
                )
                if len(rows_out) >= limit:
                    break
            if len(rows_out) >= limit:
                break
    with path.open("w", encoding="utf-8") as f:
        for item in rows_out:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train key segment selector with RL4CO REINFORCE.")
    parser.add_argument(
        "--distinct-words", action="store_true",
        help="Mask candidates with the same normalized text after selection.",
    )
    parser.add_argument(
        "--train-jsonl",
        help=(
            "Optional fixed training-pair JSONL. It may be omitted when "
            "dynamic prompt-pair sampling uses a prompt catalog."
        ),
    )
    parser.add_argument(
        "--prompt-catalog-id-overrides",
        help=(
            "Optional reviewed independent-prompts JSONL. Before training, "
            "apply its id_set values to id_a/id_b by pair_index."
        ),
    )
    parser.add_argument("--validation-jsonl", required=True)
    parser.add_argument("--test-jsonl")
    parser.add_argument("--embedding-model", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--selector-mode",
        choices=("keywords", "start_end"),
        default="keywords",
        help=(
            "keywords selects independent lexical items. start_end uses "
            "separate start/end pointer heads to select contiguous English spans."
        ),
    )
    parser.add_argument(
        "--min-span-length", type=int, default=1,
        help="Minimum number of lexical segments in each start_end interval.",
    )
    parser.add_argument(
        "--allow-overlapping-spans",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Allow start_end intervals to overlap; starts must still increase.",
    )
    parser.add_argument(
        "--max-k", type=int, default=0,
        help=(
            "Maximum selected words, or intervals in start_end mode; 0 means variable. With "
            "--require-question-keyword, one supplemental question word may "
            "be selected after max-k when none was selected normally."
        ),
    )
    parser.add_argument(
        "--min-k", type=int, default=1,
        help="Minimum words, or intervals in start_end mode, before STOP is allowed.",
    )
    parser.add_argument(
        "--similarity-mode",
        choices=("concatenated_cosine", "maxsim"),
        default="concatenated_cosine",
        help=(
            "Reward similarity: cosine of re-encoded concatenated selections "
            "or symmetric MaxSim over selected segment embeddings."
        ),
    )
    parser.add_argument(
        "--require-question-keyword",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Hard constraint requiring at least one selected segment from "
            "[current question] on each side when such a candidate exists."
        ),
    )
    parser.add_argument(
        "--append-api-question-keywords",
        action="store_true",
        help=(
            "Use llm_question_keyword_indices as fixed question keywords in "
            "similarity. For annotated prompts with dialogue history, the RL "
            "policy selects only from history candidates; prompts without "
            "annotations retain the ordinary behavior."
        ),
    )
    parser.add_argument(
        "--direct-concat-selected-keywords",
        action="store_true",
        help=(
            "After keyword selection, concatenate selected words directly with "
            "no separator before re-encoding. Default uses newline separators."
        ),
    )
    parser.add_argument(
        "--space-concat-selected-keywords",
        action="store_true",
        help=(
            "Join selected keywords with one ASCII space before re-encoding. "
            "Recommended for English keyword selection. Mutually exclusive "
            "with --direct-concat-selected-keywords."
        ),
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--max-segments-per-prompt",
        type=int,
        default=0,
        help=(
            "Exclude catalog prompts longer than this many segments and "
            "exclude fixed train/validation/test pairs when either side "
            "exceeds it. 0 disables the limit."
        ),
    )
    hard_negative_sampling.add_arguments(parser)
    parser.add_argument(
        "--dynamic-prompt-pair-sampling",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Build per-prompt positive/negative pools for training. Each anchor "
            "samples one positive and one negative partner on every draw. "
            "Enabled by default; validation and test pairs remain fixed."
        ),
    )
    parser.add_argument(
        "--dynamic-anchor-draws-per-epoch",
        type=int,
        default=0,
        help=(
            "Anchor draws per training epoch in dynamic mode. Each draw emits "
            "one positive and one negative pair. 0 keeps approximately the "
            "original number of pair examples per epoch."
        ),
    )
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument(
        "--precision",
        choices=("32-true", "bf16-mixed", "16-mixed"),
        default=None,
        help="Lightning training precision. bf16-mixed is preferred over fp16 for Qwen fine-tuning.",
    )
    parser.add_argument(
        "--gradient-clip-val",
        type=float,
        default=0.0,
        help="Global gradient norm clipping value; 0 disables clipping.",
    )
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--encoder-layers", type=int, default=2)
    parser.add_argument("--attention-heads", type=int, default=4)
    parser.add_argument(
        "--selector-init-checkpoint",
        default=None,
        help="Teacher-forcing checkpoint used to initialize policy.selector.",
    )
    parser.add_argument(
        "--resume-checkpoint",
        type=Path,
        help=(
            "Resume from a trusted Lightning RL checkpoint, restoring model, "
            "optimizer, and training progress. --epochs is the total epoch "
            "limit. Takes precedence over --selector-init-checkpoint."
        ),
    )
    parser.add_argument(
        "--selector-architecture",
        choices=("native_transformer", "hf_transformer"),
        default="native_transformer",
        help=(
            "Candidate contextualizer architecture. native_transformer keeps "
            "the existing small Transformer; hf_transformer accepts a local "
            "Hugging Face model such as Qwen3-0.6B."
        ),
    )
    parser.add_argument(
        "--selector-backbone-model",
        help="Local Hugging Face model path required by hf_transformer.",
    )
    parser.add_argument(
        "--train-selector-backbone",
        action="store_true",
        help="Fine-tune the Hugging Face selector backbone; frozen by default.",
    )
    parser.add_argument(
        "--selector-backbone-gradient-checkpointing",
        action="store_true",
        help="Use gradient checkpointing when fine-tuning or applying LoRA to the selector backbone.",
    )
    parser.add_argument(
        "--selector-backbone-lora-rank",
        type=int,
        default=0,
        help="LoRA rank for the Hugging Face selector backbone; 0 disables LoRA.",
    )
    parser.add_argument("--selector-backbone-lora-alpha", type=float, default=16.0)
    parser.add_argument("--selector-backbone-lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--selector-backbone-lora-targets",
        default="q_proj,k_proj,v_proj,o_proj",
        help="Comma-separated Linear module names that receive LoRA adapters.",
    )
    parser.add_argument("--max-segment-length", type=int, default=128)
    parser.add_argument(
        "--reward-mode",
        choices=[
            "cal_only", "contrastive_only", "signed_similarity",
            "signed_similarity_plus_cal",
        ],
        default="cal_only",
    )
    parser.add_argument("--alpha-cal-reward", type=float, default=0.1)
    parser.add_argument("--beta-cal-loss", type=float, default=1.0)
    parser.add_argument("--selection-length-penalty", type=float, default=0.0)
    parser.add_argument("--generic-word-penalty", type=float, default=0.0)
    parser.add_argument(
        "--selection-count-target", type=int, default=0,
        help="Soft target selected words per prompt; 0 disables the target.",
    )
    parser.add_argument(
        "--selection-count-target-ratio", type=float, default=0.0,
        help=(
            "Soft target as a fraction of available candidate words, e.g. 0.3. "
            "The per-sample target is ceil(candidate_count * ratio); 0 disables it."
        ),
    )
    parser.add_argument(
        "--early-stop-penalty", type=float, default=0.0,
        help="Reward penalty coefficient for selecting fewer words than --selection-count-target.",
    )
    parser.add_argument(
        "--contrastive-reward-weight", type=float, default=0.0,
        help=(
            "Weight of pairwise contrastive loss used as a negative REINFORCE reward; "
            "0 disables it."
        ),
    )
    parser.add_argument(
        "--contrastive-negative-margin", type=float, default=0.5,
        help="Negative pairs are penalized only above this cosine margin (default: 0.5).",
    )
    parser.add_argument(
        "--entropy-weight", type=float, default=0.0,
        help="Entropy regularization coefficient; positive values discourage early policy collapse.",
    )
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--tensorboard-dir")
    parser.add_argument(
        "--filter-stopwords-on-load",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Apply the current chinese_stopwords.py list while loading JSONL. "
            "This also protects against stale JSONL files generated with an older stopword list. "
            "Enabled by default; use --no-filter-stopwords-on-load to disable."
        ),
    )
    parser.add_argument("--save-selected-limit", type=int, default=64)
    parser.add_argument(
        "--selection-example-limit", type=int, default=0,
        help="Print and save this many key-selection examples per train/val epoch; 0 disables it.",
    )
    parser.add_argument(
        "--selection-example-every-n-epochs", type=int, default=1,
        help="Print selection examples every N epochs (default: 1).",
    )
    parser.add_argument(
        "--selection-example-log",
        help="JSONL output path; default: OUTPUT_DIR/training_selection_examples.jsonl.",
    )
    parser.add_argument(
        "--epoch-metrics-log",
        help="Epoch train/validation metrics JSONL; a CSV is written beside it.",
    )
    parser.add_argument(
        "--train-error-audit-log",
        help="JSONL containing every misclassified sampled training pair per epoch.",
    )
    parser.add_argument(
        "--save-every-epoch-checkpoint",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Save periodic checkpoints under OUTPUT_DIR/epoch_checkpoints "
            "(disabled by default)."
        ),
    )
    parser.add_argument(
        "--checkpoint-every-n-epochs",
        type=int,
        default=1,
        help=(
            "Periodic checkpoint interval used with --save-every-epoch-checkpoint "
            "(default: 1). For example, 5 saves epochs 5, 10, 15, ..."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.distinct_words and (args.selector_mode != "keywords" or args.require_question_keyword):
        raise ValueError("--distinct-words requires keyword mode without a question keyword constraint")
    if args.min_k < 1:
        raise ValueError("--min-k must be >= 1")
    if args.min_span_length < 1:
        raise ValueError("--min-span-length must be >= 1")
    if args.max_k > 0 and args.min_k > args.max_k:
        raise ValueError("--min-k cannot be greater than --max-k")
    if args.selector_mode == "start_end" and args.max_k <= 0:
        raise ValueError(
            "--selector-mode start_end requires a finite --max-k interval count"
        )
    if args.entropy_weight < 0:
        raise ValueError("--entropy-weight must be >= 0")
    if args.selection_count_target < 0:
        raise ValueError("--selection-count-target must be >= 0")
    if args.max_k > 0 and args.selection_count_target > args.max_k:
        raise ValueError("--selection-count-target cannot exceed --max-k")
    if not 0.0 <= args.selection_count_target_ratio <= 1.0:
        raise ValueError("--selection-count-target-ratio must be in [0, 1]")
    if args.selection_count_target > 0 and args.selection_count_target_ratio > 0.0:
        raise ValueError(
            "Use either --selection-count-target or --selection-count-target-ratio, not both"
        )
    if args.early_stop_penalty < 0:
        raise ValueError("--early-stop-penalty must be >= 0")
    if args.direct_concat_selected_keywords and args.space_concat_selected_keywords:
        raise ValueError(
            "--direct-concat-selected-keywords and "
            "--space-concat-selected-keywords are mutually exclusive"
        )
    if args.contrastive_reward_weight < 0:
        raise ValueError("--contrastive-reward-weight must be >= 0")
    if args.append_api_question_keywords and args.require_question_keyword:
        raise ValueError(
            "--append-api-question-keywords already supplies fixed question "
            "keywords and cannot be combined with --require-question-keyword"
        )
    if args.selector_mode == "start_end" and args.require_question_keyword:
        raise ValueError(
            "--require-question-keyword is not supported with --selector-mode start_end"
        )
    hard_negative_sampling.validate_arguments(args)
    if args.dynamic_prompt_pair_sampling and args.num_workers != 0:
        raise ValueError(
            "--dynamic-prompt-pair-sampling requires --num-workers 0 so the "
            "sampled rows remain synchronized with the RL environment"
        )
    if not args.train_jsonl and not (
        args.dynamic_prompt_pair_sampling and args.prompt_catalog_id_overrides
    ):
        raise ValueError(
            "--train-jsonl is required unless dynamic prompt-pair sampling "
            "uses --prompt-catalog-id-overrides as its training source"
        )
    if args.dynamic_anchor_draws_per_epoch < 0:
        raise ValueError("--dynamic-anchor-draws-per-epoch must be >= 0")
    if args.checkpoint_every_n_epochs < 1:
        raise ValueError("--checkpoint-every-n-epochs must be >= 1")
    if not -1.0 <= args.contrastive_negative_margin <= 1.0:
        raise ValueError("--contrastive-negative-margin must be in [-1, 1]")
    if args.selector_architecture == "hf_transformer" and not args.selector_backbone_model:
        raise ValueError(
            "--selector-backbone-model is required with --selector-architecture hf_transformer"
        )
    if args.train_selector_backbone and args.selector_architecture != "hf_transformer":
        raise ValueError(
            "--train-selector-backbone is only valid with --selector-architecture hf_transformer"
        )
    if args.selector_backbone_lora_rank < 0:
        raise ValueError("--selector-backbone-lora-rank must be >= 0")
    if args.gradient_clip_val < 0.0:
        raise ValueError("--gradient-clip-val must be >= 0")
    if args.max_segments_per_prompt < 0:
        raise ValueError("--max-segments-per-prompt must be >= 0")
    if not 0.0 <= args.selector_backbone_lora_dropout < 1.0:
        raise ValueError("--selector-backbone-lora-dropout must be in [0, 1)")
    if args.selector_backbone_lora_rank > 0 and args.selector_architecture != "hf_transformer":
        raise ValueError(
            "--selector-backbone-lora-rank is only valid with --selector-architecture hf_transformer"
        )
    if args.selector_backbone_lora_rank > 0 and args.train_selector_backbone:
        raise ValueError(
            "Use either --train-selector-backbone for full fine-tuning or "
            "--selector-backbone-lora-rank for LoRA, not both"
        )
    lora_targets = tuple(
        target.strip()
        for target in args.selector_backbone_lora_targets.split(",")
        if target.strip()
    )
    if args.selector_backbone_lora_rank > 0 and not lora_targets:
        raise ValueError("--selector-backbone-lora-targets cannot be empty")
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    selection_example_log = (
        Path(args.selection_example_log)
        if args.selection_example_log
        else output_dir / "training_selection_examples.jsonl"
    )
    epoch_metrics_log = (
        Path(args.epoch_metrics_log)
        if args.epoch_metrics_log
        else output_dir / "epoch_metrics.jsonl"
    )
    train_error_audit_log = (
        Path(args.train_error_audit_log)
        if args.train_error_audit_log
        else output_dir / "train_error_audit.jsonl"
    )

    def load_and_clean(path: str, split: str):
        raw_rows = load_jsonl(path)
        raw_segments = sum(
            len(row.segments_a) + len(row.segments_b) for row in raw_rows
        )
        cleaned_rows = clean_rows(
            raw_rows, remove_stopwords=args.filter_stopwords_on_load
        )
        before_length_filter = len(cleaned_rows)
        if args.max_segments_per_prompt > 0:
            cleaned_rows = [
                row for row in cleaned_rows
                if len(row.segments_a) <= args.max_segments_per_prompt
                and len(row.segments_b) <= args.max_segments_per_prompt
            ]
        overlong_pairs_removed = before_length_filter - len(cleaned_rows)
        if not cleaned_rows:
            raise ValueError(
                f"[{split}] no pairs remain after max-segment filtering"
            )
        cleaned_segments = sum(
            len(row.segments_a) + len(row.segments_b) for row in cleaned_rows
        )
        print(
            f"[{split}] stopword_filter={args.filter_stopwords_on_load} "
            f"rows={len(raw_rows)}->{len(cleaned_rows)} "
            f"segments={raw_segments}->{cleaned_segments} "
            f"removed_segments={raw_segments - cleaned_segments} "
            f"max_segments_per_prompt={args.max_segments_per_prompt} "
            f"overlong_pairs_removed={overlong_pairs_removed}"
        )
        return cleaned_rows

    train_rows = (
        load_and_clean(args.train_jsonl, "train") if args.train_jsonl else []
    )
    reviewed_prompt_catalog = None
    if args.prompt_catalog_id_overrides:
        if train_rows:
            override_stats = apply_prompt_catalog_id_overrides(
                train_rows, args.prompt_catalog_id_overrides
            )
            print(
                "[train] prompt_catalog_id_overrides="
                f"{args.prompt_catalog_id_overrides} "
                f"catalog_rows={override_stats['catalog_rows']} "
                f"matched_pair_indices={override_stats['matched_pair_indices']} "
                f"changed_id_fields={override_stats['changed_id_fields']} "
                f"supplemental_pair_indices={override_stats['supplemental_pair_indices']}"
            )
        reviewed_prompt_catalog = load_prompt_catalog(
            args.prompt_catalog_id_overrides,
            stopwords=(
                ALL_KEY_SEGMENT_STOPWORDS if args.filter_stopwords_on_load else None
            ),
            max_segments_per_prompt=args.max_segments_per_prompt,
        )
        if not train_rows:
            print(
                "[train] fixed train JSONL omitted; dynamic pairs are sampled "
                f"directly from {len(reviewed_prompt_catalog)} catalog prompts"
            )
    val_rows = load_and_clean(args.validation_jsonl, "validation")
    test_rows = load_and_clean(args.test_jsonl, "test") if args.test_jsonl else []

    encoder = FrozenSegmentEncoder(args.embedding_model, max_length=args.max_segment_length).to(device)
    env_kwargs = {
        "device": device,
        "max_k": args.max_k,
        "min_k": args.min_k,
        "similarity_mode": args.similarity_mode,
        "require_question_keyword": args.require_question_keyword,
        "append_api_question_keywords": args.append_api_question_keywords,
        "selected_text_separator": (
            "" if args.direct_concat_selected_keywords
            else (
                " "
                if args.space_concat_selected_keywords or args.selector_mode == "start_end"
                else "\n"
            )
        ),
        "selector_mode": args.selector_mode,
        "distinct_words": args.distinct_words,
    }
    train_env = build_env(
        train_rows,
        encoder,
        seed=args.seed,
        shuffle=True,
        dynamic_prompt_sampling=args.dynamic_prompt_pair_sampling,
        prompt_catalog=reviewed_prompt_catalog,
        **env_kwargs,
    )
    val_env = build_env(val_rows, encoder, seed=args.seed + 1, shuffle=False, **env_kwargs)
    test_env = build_env(test_rows, encoder, seed=args.seed + 2, shuffle=False, **env_kwargs) if test_rows else None

    policy = KeySegmentRL4COPolicy(
        embedding_dim=encoder.embedding_dim,
        hidden_dim=args.hidden_dim,
        encoder_layers=args.encoder_layers,
        attention_heads=args.attention_heads,
        selector_mode=args.selector_mode,
        min_span_length=args.min_span_length,
        allow_overlapping_spans=args.allow_overlapping_spans,
        selector_architecture=args.selector_architecture,
        selector_backbone_model=args.selector_backbone_model,
        train_selector_backbone=args.train_selector_backbone,
        selector_backbone_gradient_checkpointing=args.selector_backbone_gradient_checkpointing,
        selector_backbone_lora_rank=args.selector_backbone_lora_rank,
        selector_backbone_lora_alpha=args.selector_backbone_lora_alpha,
        selector_backbone_lora_dropout=args.selector_backbone_lora_dropout,
        selector_backbone_lora_targets=lora_targets,
    )
    if args.resume_checkpoint is not None:
        if not args.resume_checkpoint.is_file():
            raise FileNotFoundError(f"RL resume checkpoint not found: {args.resume_checkpoint}")
        print(f"Resuming RL training from: {args.resume_checkpoint}")
    elif args.selector_init_checkpoint:
        initial = torch.load(
            args.selector_init_checkpoint, map_location="cpu", weights_only=False
        )
        selector_state = initial.get(
            "selector_state_dict", initial.get("policy_state_dict")
        )
        if selector_state is None:
            raise KeyError(
                "selector initialization checkpoint must contain "
                "selector_state_dict or policy_state_dict"
            )
        policy.selector.load_state_dict(selector_state, strict=True)
        print(f"Loaded selector initialization: {args.selector_init_checkpoint}")
    dynamic_anchor_draws = (
        args.dynamic_anchor_draws_per_epoch
        if args.dynamic_anchor_draws_per_epoch > 0
        else math.ceil(len(train_rows) / 2)
    )
    model = KeySegmentREINFORCE(
        env=train_env,
        val_env=val_env,
        test_env=test_env,
        policy=policy,
        # A rollout baseline is tied to fixed dataset rows. Dynamic sampling
        # changes each anchor's positive/negative partners on every draw, so a
        # precomputed rollout value would be stale and have the wrong pair
        # cardinality. The exponential baseline supports the resulting flat,
        # freshly sampled pair batch without attaching values to fixed rows.
        baseline=("exponential" if args.dynamic_prompt_pair_sampling else "rollout"),
        train_data_size=(
            dynamic_anchor_draws
            if train_env.generator.dynamic_prompt_sampler is not None
            else len(train_rows)
        ),
        val_data_size=len(val_rows),
        batch_size=args.batch_size,
        dataloader_num_workers=args.num_workers,
        optimizer_kwargs={"lr": args.lr, "weight_decay": args.weight_decay},
        reward_mode=args.reward_mode,
        alpha_cal_reward=args.alpha_cal_reward,
        beta_cal_loss=args.beta_cal_loss,
        selection_length_penalty=args.selection_length_penalty,
        generic_word_penalty=args.generic_word_penalty,
        selection_count_target=args.selection_count_target,
        selection_count_target_ratio=args.selection_count_target_ratio,
        early_stop_penalty=args.early_stop_penalty,
        contrastive_reward_weight=args.contrastive_reward_weight,
        contrastive_negative_margin=args.contrastive_negative_margin,
        entropy_weight=args.entropy_weight,
        selection_example_limit=args.selection_example_limit,
        selection_example_every_n_epochs=args.selection_example_every_n_epochs,
        selection_example_log_path=selection_example_log,
        epoch_metrics_log_path=epoch_metrics_log,
        train_error_audit_log_path=train_error_audit_log,
        selector_config={
            "similarity_mode": args.similarity_mode,
            "max_segment_length": args.max_segment_length,
            "mode": args.selector_mode,
            "distinct_words": args.distinct_words,
            "min_span_length": args.min_span_length,
            "allow_overlapping_spans": args.allow_overlapping_spans,
            "max_k": args.max_k,
            "min_k": args.min_k,
            "architecture": args.selector_architecture,
            "backbone_model": args.selector_backbone_model,
            "train_backbone": args.train_selector_backbone,
            "lora_rank": args.selector_backbone_lora_rank,
            "lora_alpha": args.selector_backbone_lora_alpha,
            "lora_dropout": args.selector_backbone_lora_dropout,
            "lora_targets": list(lora_targets),
            "hidden_dim": args.hidden_dim,
            "encoder_layers": args.encoder_layers,
            "attention_heads": args.attention_heads,
        },
    )
    model.strict_loading = False
    trainable_parameters = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    print(
        f"parameters_trainable={trainable_parameters} "
        f"parameters_total={total_parameters} "
        f"trainable_ratio={trainable_parameters / max(1, total_parameters):.6f}"
    )

    val_dataset = val_env.dataset(len(val_rows), phase="val")
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        collate_fn=val_dataset.collate_fn,
    )

    tb_dir = Path(args.tensorboard_dir) if args.tensorboard_dir else output_dir / "tensorboard"
    logger = TensorBoardLogger(str(tb_dir), name="key_segment_rl4co")
    checkpoint = ModelCheckpoint(
        dirpath=str(output_dir),
        filename="best",
        monitor="val/reward",
        mode="max",
        save_top_k=1,
        save_last=True,
        enable_version_counter=False,
    )
    epoch_checkpoint = ModelCheckpoint(
        dirpath=str(output_dir / "epoch_checkpoints"),
        filename="epoch={epoch:03d}-step={step}",
        save_top_k=-1,
        every_n_epochs=args.checkpoint_every_n_epochs,
        save_on_train_epoch_end=False,
        auto_insert_metric_name=False,
    )
    early_stop = EarlyStopping(monitor="val/reward", mode="max", patience=args.patience)
    trainer_kwargs = {}
    if args.precision is not None:
        trainer_kwargs["precision"] = args.precision
    if args.gradient_clip_val > 0.0:
        trainer_kwargs.update(
            gradient_clip_val=args.gradient_clip_val,
            gradient_clip_algorithm="norm",
        )
    trainer = RL4COTrainer(
        max_epochs=args.epochs,
        accelerator="gpu" if device.type == "cuda" else "cpu",
        devices=1,
        logger=logger,
        callbacks=[
            *([hard_negative_sampling.HardNegativeMining(args)] if args.hard_negative_sampling else []),
            checkpoint,
            *([epoch_checkpoint] if args.save_every_epoch_checkpoint else []),
            early_stop,
            RichProgressBar(),
        ],
        num_sanity_val_steps=1,
        **trainer_kwargs,
    )

    print(f"train={len(train_rows)} validation={len(val_rows)} test={len(test_rows)}")
    if train_env.generator.dynamic_prompt_sampler is not None:
        print(
            "dynamic_prompt_pair_sampling=True "
            f"eligible_anchors={len(train_env.generator.dynamic_prompt_sampler)} "
            f"anchor_draws_per_epoch={dynamic_anchor_draws} "
            f"effective_pairs_per_epoch={2 * dynamic_anchor_draws} "
            "pairs_per_anchor_draw=2"
        )
        print("reinforce_baseline=exponential")
    else:
        print("dynamic_prompt_pair_sampling=False")
        print("reinforce_baseline=rollout")
    print(
        f"selector_mode={args.selector_mode} "
        f"similarity_mode={args.similarity_mode} "
        f"require_question_keyword={args.require_question_keyword} "
        f"direct_concat_selected_keywords={args.direct_concat_selected_keywords}"
    )
    print(f"output_dir={output_dir}")
    print(f"tensorboard={tb_dir}")
    print(f"epoch_metrics_jsonl={epoch_metrics_log}")
    print(f"epoch_metrics_csv={epoch_metrics_log.with_suffix('.csv')}")
    print(f"train_error_audit={train_error_audit_log}")
    if args.save_every_epoch_checkpoint:
        print(
            f"epoch_checkpoints={output_dir / 'epoch_checkpoints'} "
            f"every_n_epochs={args.checkpoint_every_n_epochs}"
        )
    if args.selection_example_limit > 0:
        print(
            f"selection_examples={selection_example_log} "
            f"limit_per_phase_epoch={args.selection_example_limit} "
            f"every_n_epochs={args.selection_example_every_n_epochs}"
        )
    if args.resume_checkpoint is None:
        trainer.fit(model, val_dataloaders=val_loader)
    else:
        # RL4CO forwards ckpt_path but does not expose Lightning's weights_only flag.
        os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
        trainer.fit(
            model,
            val_dataloaders=val_loader,
            ckpt_path=str(args.resume_checkpoint),
        )

    if test_env is not None:
        test_dataset = test_env.dataset(len(test_rows), phase="test")
        test_loader = DataLoader(
            test_dataset,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            collate_fn=test_dataset.collate_fn,
        )
        trainer.test(model, dataloaders=test_loader)
        dump_selected_examples(output_dir / "selected_segments_rl4co.jsonl", test_env, model, args.save_selected_limit)


if __name__ == "__main__":
    main()
