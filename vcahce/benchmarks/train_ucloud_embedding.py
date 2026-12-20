"""Fine-tune an embedding model for UCloud cache-reuse retrieval.

Rows are split by ID_Set, so an ID_Set is never shared by train and test.
Training pairs contain two questions with the same ID_Set. Other pairs in the
batch provide in-batch negatives through MultipleNegativesRankingLoss.
The saved model can be passed directly to benchmark_ucloud.py.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import warnings
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("WANDB_MODE", "disabled")

import numpy as np
import torch
from sentence_transformers import InputExample, SentenceTransformer, losses
from sentence_transformers.evaluation import SequentialEvaluator
from torch.utils.data import DataLoader


warnings.filterwarnings(
    "ignore", message=r".*encoder_attention_mask.*deprecated.*4\.55\.0.*",
    category=FutureWarning,
)


def normalize(text: str) -> str:
    return " ".join(str(text or "").split())


def split_prompt(prompt: str) -> tuple[str, str]:
    text = str(prompt or "").strip()
    marker = "[当前问题]"
    if marker not in text:
        return normalize(text), ""
    prefix, question = text.rsplit(marker, 1)
    history = prefix.strip()
    if history.startswith("[对话历史]"):
        history = history[len("[对话历史]"):].strip()
    return normalize(question) or normalize(text), normalize(history)


def training_text(prompt: str, mode: str) -> str:
    question, history = split_prompt(prompt)
    if mode == "question":
        return question
    if mode == "history":
        return history or question
    return normalize(prompt)


def read_rows(path: Path, text_mode: str) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"prompt", "response", "ID_Set"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing columns: {sorted(missing)}")
        for index, row in enumerate(reader):
            text = training_text(row.get("prompt", ""), text_mode)
            gid = normalize(row.get("ID_Set", ""))
            if text and gid:
                item = dict(row)
                item["_index"] = index
                item["_gid"] = gid
                item["_text"] = text
                rows.append(item)
    return rows


def split_by_id_set(rows: list[dict], train_ratio: float, seed: int):
    by_gid = defaultdict(list)
    for row in rows:
        by_gid[row["_gid"]].append(row)
    gids = list(by_gid)
    random.Random(seed).shuffle(gids)
    cutoff = round(len(gids) * train_ratio)
    train_gids = set(gids[:cutoff])
    train = [row for row in rows if row["_gid"] in train_gids]
    test = [row for row in rows if row["_gid"] not in train_gids]
    return train, test, by_gid


def split_train_validation(rows: list[dict], validation_ratio: float, seed: int):
    """Split the development rows again by ID_Set, without label leakage."""
    by_gid = defaultdict(list)
    for row in rows:
        by_gid[row["_gid"]].append(row)
    gids = list(by_gid)
    random.Random(seed + 1).shuffle(gids)
    validation_count = max(1, round(len(gids) * validation_ratio))
    validation_gids = set(gids[:validation_count])
    fit_rows = [row for row in rows if row["_gid"] not in validation_gids]
    validation_rows = [row for row in rows if row["_gid"] in validation_gids]
    return fit_rows, validation_rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [key for key in rows[0] if not key.startswith("_")] if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row.get(key, "") for key in fields} for row in rows)


def configure_mean_pooling(model: SentenceTransformer) -> None:
    configured = False
    for module in model.modules():
        if module.__class__.__name__ == "Pooling":
            module.pooling_mode_cls_token = False
            module.pooling_mode_max_tokens = False
            module.pooling_mode_mean_tokens = True
            module.pooling_mode_mean_sqrt_len_tokens = False
            module.pooling_mode_weightedmean_tokens = False
            module.pooling_mode_lasttoken = False
            configured = True
    if not configured:
        raise RuntimeError("SentenceTransformer has no Pooling module")


class RunningAverageLoss(torch.nn.Module):
    """Wrap a SentenceTransformers loss and report averages between evals."""

    def __init__(self, inner_loss: torch.nn.Module):
        super().__init__()
        self.inner_loss = inner_loss
        self._sum = 0.0
        self._count = 0

    def forward(self, *args, **kwargs):
        loss = self.inner_loss(*args, **kwargs)
        self._sum += float(loss.detach().item())
        self._count += 1
        return loss

    def pop_average(self):
        if self._count == 0:
            return None, 0
        average = self._sum / self._count
        count = self._count
        self._sum = 0.0
        self._count = 0
        return average, count


class SameIdSetRecallAt1Evaluator:
    """Evaluate online retrieval using only cache entries from earlier rows."""

    def __init__(self, rows: list[dict], batch_size: int = 64, loss_tracker=None):
        self.rows = sorted(rows, key=lambda row: int(row["_index"]))
        self.batch_size = batch_size
        self.loss_tracker = loss_tracker
        self.primary_metric = "same_id_recall_at_1"
        self.greater_is_better = True
        self.best_score = float("-inf")
        self.best_epoch = None
        self.best_step = None

    def __call__(self, model, output_path=None, epoch=-1, steps=-1, **kwargs):
        del output_path, kwargs
        interval_loss, loss_steps = (
            self.loss_tracker.pop_average() if self.loss_tracker is not None
            else (None, 0)
        )
        if len(self.rows) < 2:
            print("Validation online Recall@1 unavailable: fewer than two rows")
            metrics = {self.primary_metric: 0.0}
            if interval_loss is not None:
                metrics["interval_train_loss"] = interval_loss
            return metrics
        embeddings = model.encode(
            [row["_text"] for row in self.rows], batch_size=self.batch_size,
            convert_to_numpy=True, normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32, copy=False)
        gids = np.asarray([row["_gid"] for row in self.rows], dtype=object)
        seen_gids = set()
        correct = 0
        reusable = 0
        for index, gid in enumerate(gids):
            if gid in seen_gids:
                reusable += 1
                similarities = embeddings[:index] @ embeddings[index]
                nearest = int(np.argmax(similarities))
                correct += int(gids[nearest] == gid)
            seen_gids.add(gid)
        score = correct / reusable if reusable else 0.0
        if score > self.best_score:
            self.best_score = score
            self.best_epoch = epoch
            self.best_step = steps
        loss_text = (
            f"{interval_loss:.6f} over {loss_steps} steps"
            if interval_loss is not None
            else "N/A (step 0 or no new training steps)"
        )
        print(
            f"Validation online same-ID Recall@1={score * 100:.2f}% "
            f"(epoch={epoch}, step={steps}, reusable={reusable}, correct={correct})\n"
            f"Interval MNRL train loss={loss_text}"
        )
        metrics = {self.primary_metric: score}
        if interval_loss is not None:
            metrics["interval_train_loss"] = interval_loss
        return metrics


def build_positive_pairs(
    rows: list[dict], seed: int, positives_per_group: int, max_pairs: int,
) -> tuple[list[InputExample], Counter]:
    rng = random.Random(seed)
    by_gid = defaultdict(list)
    for row in rows:
        by_gid[row["_gid"]].append(row)
    pairs_by_group = []
    counts = Counter()
    groups = list(by_gid.items())
    rng.shuffle(groups)
    for gid, items in groups:
        unique = list({item["_text"]: item for item in items}.values())
        if len(unique) < 2:
            continue
        positive_candidates = []
        for i in range(len(unique)):
            for j in range(i + 1, len(unique)):
                positive_candidates.append((unique[i], unique[j]))
        rng.shuffle(positive_candidates)
        selected = positive_candidates[:positives_per_group]
        if selected:
            pairs_by_group.append(selected)

    # Interleave groups so one batch is unlikely to contain two pairs from the
    # same ID_Set (which MNRL would incorrectly treat as negatives).
    examples = []
    max_rounds = max((len(pairs) for pairs in pairs_by_group), default=0)
    for pair_index in range(max_rounds):
        rng.shuffle(pairs_by_group)
        for pairs in pairs_by_group:
            if pair_index >= len(pairs):
                continue
            left, right = pairs[pair_index]
            examples.append(InputExample(texts=[left["_text"], right["_text"]]))
            counts["positive_pair"] += 1
            if max_pairs and len(examples) >= max_pairs:
                return examples, counts
    return examples, counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune embeddings using UCloud ID_Set labels.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--output-model", type=Path, required=True)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--train-ratio", type=float, default=0.2,
        help="Fraction of ID_Set groups used for training (default: 0.2).",
    )
    parser.add_argument(
        "--validation-ratio", type=float, default=0.1,
        help="Fraction of the development ID_Set groups reserved for validation.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--text-mode", choices=["question", "history", "prompt"], default="question")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--max-seq-length", type=int, default=512)
    parser.add_argument("--positives-per-group", type=int, default=4)
    parser.add_argument(
        "--evaluation-batch-size", type=int, default=64,
        help="Batch size used for validation embedding inference.",
    )
    parser.add_argument("--evaluation-steps", type=int, default=50)
    parser.add_argument("--max-train-pairs", type=int, default=0)
    args = parser.parse_args()

    if not 0.0 < args.train_ratio < 1.0:
        raise ValueError("--train-ratio must be between 0 and 1")
    if not 0.0 < args.validation_ratio < 1.0:
        raise ValueError("--validation-ratio must be between 0 and 1")
    rows = read_rows(args.dataset, args.text_mode)
    development_rows, test_rows, all_groups = split_by_id_set(rows, args.train_ratio, args.seed)
    train_rows, validation_rows = split_train_validation(
        development_rows, args.validation_ratio, args.seed
    )
    train_path = args.split_dir / "ucloud_labeled_train.csv"
    validation_path = args.split_dir / "ucloud_labeled_validation.csv"
    test_path = args.split_dir / "ucloud_labeled_test.csv"
    write_csv(train_path, train_rows)
    write_csv(validation_path, validation_rows)
    write_csv(test_path, test_rows)

    model = SentenceTransformer(args.base_model, device=args.device, trust_remote_code=True)
    model.max_seq_length = args.max_seq_length
    configure_mean_pooling(model)
    print("Pooling: masked mean (aligned with vCache EmbeddingModel)")

    examples, pair_counts = build_positive_pairs(
        train_rows, args.seed, args.positives_per_group, args.max_train_pairs,
    )
    if not examples:
        raise RuntimeError(
            "No positive pairs created; verify repeated ID_Set groups in the train split"
        )

    train_ids = {row["_gid"] for row in train_rows}
    validation_ids = {row["_gid"] for row in validation_rows}
    test_ids = {row["_gid"] for row in test_rows}
    stats = {
        "rows": len(rows), "id_sets": len(all_groups),
        "train_rows": len(train_rows), "validation_rows": len(validation_rows),
        "test_rows": len(test_rows),
        "train_id_sets": len(train_ids), "validation_id_sets": len(validation_ids),
        "test_id_sets": len(test_ids),
        "train_validation_id_set_overlap": len(train_ids & validation_ids),
        "train_test_id_set_overlap": len(train_ids & test_ids),
        "validation_test_id_set_overlap": len(validation_ids & test_ids),
        "train_repeated_id_sets": sum(1 for gid in train_ids if len(all_groups[gid]) > 1),
        "positive_pairs": len(examples), "pair_counts": dict(pair_counts),
        "text_mode": args.text_mode, "seed": args.seed,
    }
    args.split_dir.mkdir(parents=True, exist_ok=True)
    (args.split_dir / "split_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))

    loader = DataLoader(examples, shuffle=False, batch_size=args.batch_size)
    loss = RunningAverageLoss(losses.MultipleNegativesRankingLoss(model=model))
    recall_evaluator = SameIdSetRecallAt1Evaluator(
        validation_rows, batch_size=args.evaluation_batch_size,
        loss_tracker=loss,
    )
    evaluator = SequentialEvaluator([recall_evaluator])
    warmup_steps = max(1, int(len(loader) * args.epochs * args.warmup_ratio))
    args.output_model.parent.mkdir(parents=True, exist_ok=True)

    # Evaluate and preserve the untouched base model. SentenceTransformers'
    # save_best_model only compares trained checkpoints with each other, so we
    # explicitly include step 0 in model selection.
    baseline_metrics = recall_evaluator(model, epoch=0, steps=0)
    baseline_score = float(baseline_metrics[recall_evaluator.primary_metric])
    baseline_path = Path(str(args.output_model) + "-baseline-step0")
    model.save(str(baseline_path))
    print(
        f"Baseline (unfine-tuned) same-ID Recall@1={baseline_score * 100:.2f}%\n"
        f"Saved baseline model: {baseline_path}"
    )

    model.fit(
        train_objectives=[(loader, loss)], epochs=args.epochs,
        warmup_steps=warmup_steps, optimizer_params={"lr": args.lr},
        evaluator=evaluator, evaluation_steps=args.evaluation_steps,
        save_best_model=True, show_progress_bar=True,
        output_path=str(args.output_model),
    )
    trained_best_score = recall_evaluator.best_score
    trained_best_step = recall_evaluator.best_step
    # best_score includes the manual step-0 call. A trained checkpoint only
    # wins if its recorded best step is not zero and exceeds the baseline.
    trained_improved = (
        trained_best_step not in (None, 0) and trained_best_score > baseline_score
    )
    if not trained_improved:
        if args.output_model.exists():
            shutil.rmtree(args.output_model)
        shutil.copytree(baseline_path, args.output_model)
        print(
            "No fine-tuned checkpoint beat step 0; restored the unfine-tuned "
            f"baseline as final model: {args.output_model}"
        )
    else:
        print(
            f"Selected fine-tuned checkpoint: step={trained_best_step}, "
            f"validation Recall@1={trained_best_score * 100:.2f}%"
        )
    selection = {
        "baseline_step0_recall_at_1": baseline_score,
        "best_observed_recall_at_1": trained_best_score,
        "best_observed_step": trained_best_step,
        "selected": "fine_tuned" if trained_improved else "baseline_step0",
        "final_model": str(args.output_model),
        "baseline_model": str(baseline_path),
    }
    (args.split_dir / "model_selection.json").write_text(
        json.dumps(selection, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(selection, ensure_ascii=False, indent=2))
    print(f"Saved model: {args.output_model}")
    print(f"Train CSV: {train_path}")
    print(f"Validation CSV: {validation_path}")
    print(f"Test CSV: {test_path}")


if __name__ == "__main__":
    main()
