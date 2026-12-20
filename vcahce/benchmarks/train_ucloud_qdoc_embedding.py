"""Fine-tune UCloud embeddings with the exact benchmark q/history score.

Training and validation both use:
    w*cos(question_a, question_b) + (1-w)*cos(history_a, history_b)
The same encoder is shared by questions and histories and uses masked mean
pooling, matching vCache's EmbeddingModel.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
import random
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer

from benchmarks.train_ucloud_embedding import (
    read_rows,
    split_by_id_set,
    split_prompt,
    split_train_validation,
    write_csv,
)

os.environ.setdefault("WANDB_MODE", "disabled")


def qh(row: dict) -> tuple[str, str]:
    question, history = split_prompt(row.get("prompt", ""))
    return question, history or question


def build_positive_pairs(rows: list[dict], limit: int, seed: int) -> list[tuple[dict, dict]]:
    groups = {}
    for row in rows:
        groups.setdefault(row["_gid"], []).append(row)
    rng = random.Random(seed)
    grouped_pairs = []
    for items in groups.values():
        unique = list({qh(item): item for item in items}.values())
        candidates = [(unique[i], unique[j]) for i in range(len(unique)) for j in range(i + 1, len(unique))]
        rng.shuffle(candidates)
        if candidates:
            grouped_pairs.append(candidates[:limit])
    pairs = []
    for index in range(max((len(x) for x in grouped_pairs), default=0)):
        rng.shuffle(grouped_pairs)
        pairs.extend(group[index] for group in grouped_pairs if index < len(group))
    return pairs


def split_by_row(
    rows: list[dict], train_ratio: float, validation_ratio: float, seed: int
) -> tuple[list[dict], list[dict], list[dict]]:
    """Random row split that intentionally allows an ID_Set to cross splits."""
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    development_size = round(len(shuffled) * train_ratio)
    development = shuffled[:development_size]
    test = shuffled[development_size:]

    validation_size = max(1, round(len(development) * validation_ratio))
    validation = development[:validation_size]
    train = development[validation_size:]
    return train, validation, test


@torch.no_grad()
def mine_hard_negatives(
    model, tokenizer, rows, pairs, weight, device, max_length, batch_size,
    negatives_per_anchor, mining_batch_size, min_similarity, max_similarity,
    max_response_similarity,
):
    """Mine safe semi-hard negatives using prompt and response similarity."""
    if negatives_per_anchor <= 0:
        return {}
    print(
        f"Mining hard negatives from {len(rows)} training rows "
        f"(top-{negatives_per_anchor} per anchor, prompt={min_similarity:.2f}.."
        f"{max_similarity:.2f}, response<={max_response_similarity:.2f})..."
    )
    q_vec, h_vec = encode_qh(model, tokenizer, rows, device, max_length, batch_size)
    responses = [str(row.get("response", "")).strip() for row in rows]
    response_vec = encode_texts(
        model, tokenizer, responses, device, max_length, batch_size,
    )
    nonempty_responses = np.asarray([bool(text) for text in responses], dtype=bool)
    gids = np.asarray([row["_gid"] for row in rows], dtype=object)
    row_positions = {str(row["_index"]): index for index, row in enumerate(rows)}
    unique_anchors = {}
    for anchor, _ in pairs:
        unique_anchors[str(anchor["_index"])] = anchor
    anchor_keys = list(unique_anchors)
    result = {}
    k = min(negatives_per_anchor, max(len(rows) - 1, 1))
    for start in range(0, len(anchor_keys), mining_batch_size):
        keys = anchor_keys[start:start + mining_batch_size]
        positions = np.asarray([row_positions[key] for key in keys], dtype=np.int64)
        scores = (
            weight * (q_vec[positions] @ q_vec.T)
            + (1.0 - weight) * (h_vec[positions] @ h_vec.T)
        )
        response_scores = response_vec[positions] @ response_vec.T
        for local_index, (key, position) in enumerate(zip(keys, positions)):
            valid = (
                (gids != gids[position])
                & (scores[local_index] >= min_similarity)
                & (scores[local_index] <= max_similarity)
                & (response_scores[local_index] <= max_response_similarity)
                & nonempty_responses
                & nonempty_responses[position]
            )
            invalid = ~valid
            scores[local_index, invalid] = -np.inf
            valid_count = int(valid.sum())
            take = min(k, valid_count)
            if take == 0:
                result[key] = []
                continue
            candidate_indices = np.argpartition(scores[local_index], -take)[-take:]
            candidate_indices = candidate_indices[
                np.argsort(scores[local_index, candidate_indices])[::-1]
            ]
            result[key] = [rows[int(index)] for index in candidate_indices]
    mined = sum(bool(items) for items in result.values())
    print(f"Hard-negative mining complete: {mined}/{len(result)} anchors have negatives")
    return result


def masked_mean(model, tokenizer, texts: list[str], device, max_length: int):
    tokens = tokenizer(
        texts, padding=True, truncation=True, max_length=max_length,
        return_tensors="pt",
    )
    tokens = {key: value.to(device) for key, value in tokens.items()}
    hidden = model(**tokens).last_hidden_state
    mask = tokens["attention_mask"].to(hidden.dtype).unsqueeze(-1)
    pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1.0)
    return F.normalize(pooled, p=2, dim=1)


@torch.no_grad()
def encode_texts(model, tokenizer, texts, device, max_length, batch_size):
    model.eval()
    vectors = []
    for start in range(0, len(texts), batch_size):
        vectors.append(
            masked_mean(
                model, tokenizer, list(texts[start:start + batch_size]),
                device, max_length,
            ).cpu()
        )
    if not vectors:
        return np.empty((0, 0), dtype=np.float32)
    return torch.cat(vectors).numpy()


@torch.no_grad()
def encode_qh(model, tokenizer, rows, device, max_length, batch_size):
    model.eval()
    questions, histories = zip(*(qh(row) for row in rows)) if rows else ([], [])
    q_vectors, h_vectors = [], []
    for start in range(0, len(rows), batch_size):
        end = start + batch_size
        q_vectors.append(masked_mean(model, tokenizer, list(questions[start:end]), device, max_length).cpu())
        h_vectors.append(masked_mean(model, tokenizer, list(histories[start:end]), device, max_length).cpu())
    return torch.cat(q_vectors).numpy(), torch.cat(h_vectors).numpy()


@torch.no_grad()
def online_recall(model, tokenizer, rows, weight, device, max_length, batch_size):
    ordered = sorted(rows, key=lambda row: int(row["_index"]))
    q_vec, h_vec = encode_qh(model, tokenizer, ordered, device, max_length, batch_size)
    gids = np.asarray([row["_gid"] for row in ordered], dtype=object)
    seen, reusable, correct = set(), 0, 0
    for index, gid in enumerate(gids):
        if gid in seen:
            reusable += 1
            scores = weight * (q_vec[:index] @ q_vec[index]) + (1.0 - weight) * (h_vec[:index] @ h_vec[index])
            correct += int(gids[int(np.argmax(scores))] == gid)
        seen.add(gid)
    return (correct / reusable if reusable else 0.0), reusable, correct


def save_model(model, tokenizer, path: Path):
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)


def main():
    parser = argparse.ArgumentParser(description="Train with benchmark-aligned q/history weighted MNRL.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--output-model", type=Path, required=True)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    parser.add_argument(
        "--split-mode",
        choices=("idset", "row"),
        default="idset",
        help=(
            "idset keeps every ID_Set in exactly one split (default); row "
            "randomly splits samples and allows the same ID_Set across splits."
        ),
    )
    parser.add_argument("--question-weight", type=float, default=0.7)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument(
        "--negative-loss-weight", type=float, default=0.05,
        help="Weight of explicit in-batch negative repulsion (default: 0.05).",
    )
    parser.add_argument(
        "--negative-similarity-margin", type=float, default=0.75,
        help="Penalize different-ID pairs whose weighted cosine exceeds this value.",
    )
    parser.add_argument(
        "--hard-negatives-per-anchor", type=int, default=4,
        help="Mine this many highest-scoring different-ID_Set negatives per anchor; 0 disables mining.",
    )
    parser.add_argument(
        "--hard-negative-mining-batch-size", type=int, default=128,
        help="Number of anchors scored at once during hard-negative mining.",
    )
    parser.add_argument(
        "--hard-negative-min-similarity", type=float, default=0.55,
        help="Minimum weighted prompt similarity for a semi-hard negative.",
    )
    parser.add_argument(
        "--hard-negative-max-similarity", type=float, default=0.85,
        help="Maximum weighted prompt similarity; higher candidates are excluded as possible false negatives.",
    )
    parser.add_argument(
        "--hard-negative-max-response-similarity", type=float, default=0.70,
        help="Maximum response cosine for a safe negative (same base embedding model).",
    )
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--positives-per-group", type=int, default=4)
    parser.add_argument("--evaluation-steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--exclude-singleton-idsets",
        "--repeated-idsets-only",
        dest="exclude_singleton_idsets",
        action="store_true",
        help=(
            "Before train/validation/test splitting, discard rows whose ID_Set "
            "occurs only once in the source CSV. The source CSV is unchanged."
        ),
    )
    args = parser.parse_args()
    if not 0 <= args.question_weight <= 1:
        raise ValueError("--question-weight must be between 0 and 1")
    if not 0 < args.train_ratio < 1:
        raise ValueError("--train-ratio must be between zero and one")
    if not 0 < args.validation_ratio < 1:
        raise ValueError("--validation-ratio must be between zero and one")
    if args.negative_loss_weight < 0:
        raise ValueError("--negative-loss-weight must be non-negative")
    if not -1 <= args.negative_similarity_margin <= 1:
        raise ValueError("--negative-similarity-margin must be between -1 and 1")
    if args.hard_negatives_per_anchor < 0:
        raise ValueError("--hard-negatives-per-anchor must be non-negative")
    if args.hard_negative_mining_batch_size <= 0:
        raise ValueError("--hard-negative-mining-batch-size must be positive")
    if not -1 <= args.hard_negative_min_similarity <= args.hard_negative_max_similarity <= 1:
        raise ValueError("hard-negative prompt similarity bounds must satisfy -1 <= min <= max <= 1")
    if not -1 <= args.hard_negative_max_response_similarity <= 1:
        raise ValueError("--hard-negative-max-response-similarity must be between -1 and 1")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rows = read_rows(args.dataset, "prompt")
    source_valid_rows = len(rows)
    source_idsets = len({row["_gid"] for row in rows})
    singleton_rows_removed = 0
    singleton_idsets_removed = 0
    if args.exclude_singleton_idsets:
        idset_counts = Counter(row["_gid"] for row in rows)
        singleton_idsets = {gid for gid, count in idset_counts.items() if count == 1}
        rows = [row for row in rows if row["_gid"] not in singleton_idsets]
        singleton_idsets_removed = len(singleton_idsets)
        singleton_rows_removed = source_valid_rows - len(rows)
        print(
            "Repeated-ID_Set-only training scope: "
            f"kept {len(rows)}/{source_valid_rows} rows and "
            f"{source_idsets - singleton_idsets_removed}/{source_idsets} ID_Set values; "
            f"removed {singleton_rows_removed} singleton rows."
        )
    if not rows:
        raise RuntimeError("No rows remain after singleton ID_Set filtering")

    if args.split_mode == "row":
        train_rows, validation_rows, test_rows = split_by_row(
            rows, args.train_ratio, args.validation_ratio, args.seed
        )
    else:
        development, test_rows, _ = split_by_id_set(rows, args.train_ratio, args.seed)
        train_rows, validation_rows = split_train_validation(
            development, args.validation_ratio, args.seed
        )

    train_ids = {row["_gid"] for row in train_rows}
    validation_ids = {row["_gid"] for row in validation_rows}
    test_ids = {row["_gid"] for row in test_rows}
    print(
        f"Split mode: {args.split_mode}; rows after filtering: "
        f"train={len(train_rows)}, validation={len(validation_rows)}, "
        f"test={len(test_rows)}\n"
        f"ID_Set overlap: train∩validation={len(train_ids & validation_ids)}, "
        f"train∩test={len(train_ids & test_ids)}, "
        f"validation∩test={len(validation_ids & test_ids)}"
    )
    args.split_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.split_dir / "ucloud_labeled_train.csv", train_rows)
    write_csv(args.split_dir / "ucloud_labeled_validation.csv", validation_rows)
    write_csv(args.split_dir / "ucloud_labeled_test.csv", test_rows)
    pairs = build_positive_pairs(train_rows, args.positives_per_group, args.seed)
    if not pairs:
        raise RuntimeError("No same-ID_Set positive pairs were created")

    device = torch.device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    model = AutoModel.from_pretrained(args.base_model, trust_remote_code=True).to(device)
    hard_negatives = mine_hard_negatives(
        model, tokenizer, train_rows, pairs, args.question_weight, device,
        args.max_length, args.eval_batch_size, args.hard_negatives_per_anchor,
        args.hard_negative_mining_batch_size,
        args.hard_negative_min_similarity, args.hard_negative_max_similarity,
        args.hard_negative_max_response_similarity,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loader = DataLoader(pairs, batch_size=args.batch_size, shuffle=False, collate_fn=lambda batch: batch)

    baseline_path = Path(str(args.output_model) + "-baseline-step0")
    baseline, reusable, correct = online_recall(
        model, tokenizer, validation_rows, args.question_weight, device,
        args.max_length, args.eval_batch_size,
    )
    save_model(model, tokenizer, baseline_path)
    print(f"Baseline online weighted Recall@1={baseline*100:.2f}% (reusable={reusable}, correct={correct})")

    best_score, best_step = baseline, 0
    best_train_loss = math.inf
    best_train_loss_step = 0
    best_train_loss_path = Path(str(args.output_model) + "-best-train-loss")
    global_step = 0
    for epoch in range(args.epochs):
        model.train()
        for batch in loader:
            aq, ah, pq, ph, nq, nh = [], [], [], [], [], []
            anchor_gids, positive_gids = [], []
            hard_negative_available = []
            for batch_index, (anchor, positive) in enumerate(batch):
                q1, h1 = qh(anchor); q2, h2 = qh(positive)
                aq.append(q1); ah.append(h1); pq.append(q2); ph.append(h2)
                anchor_gids.append(anchor["_gid"])
                positive_gids.append(positive["_gid"])
                candidates = hard_negatives.get(str(anchor["_index"]), [])
                if candidates:
                    negative = candidates[(global_step + batch_index) % len(candidates)]
                    q3, h3 = qh(negative)
                    nq.append(q3); nh.append(h3)
                    hard_negative_available.append(batch_index)
            qa = masked_mean(model, tokenizer, aq, device, args.max_length)
            ha = masked_mean(model, tokenizer, ah, device, args.max_length)
            qp = masked_mean(model, tokenizer, pq, device, args.max_length)
            hp = masked_mean(model, tokenizer, ph, device, args.max_length)
            weighted_similarity = (
                args.question_weight * (qa @ qp.T)
                + (1.0 - args.question_weight) * (ha @ hp.T)
            )
            logits = weighted_similarity / args.temperature
            labels = torch.arange(logits.size(0), device=device)
            mnrl_loss = 0.5 * (
                F.cross_entropy(logits, labels)
                + F.cross_entropy(logits.T, labels)
            )
            negative_mask = torch.tensor(
                [
                    [anchor_gid != positive_gid for positive_gid in positive_gids]
                    for anchor_gid in anchor_gids
                ],
                dtype=torch.bool,
                device=device,
            )
            if negative_mask.any():
                in_batch_negative_loss = F.relu(
                    weighted_similarity[negative_mask]
                    - args.negative_similarity_margin
                ).pow(2).mean()
            else:
                in_batch_negative_loss = weighted_similarity.new_zeros(())
            if nq:
                qn = masked_mean(model, tokenizer, nq, device, args.max_length)
                hn = masked_mean(model, tokenizer, nh, device, args.max_length)
                selected = torch.as_tensor(hard_negative_available, device=device)
                hard_negative_similarity = (
                    args.question_weight * (qa[selected] * qn).sum(dim=1)
                    + (1.0 - args.question_weight) * (ha[selected] * hn).sum(dim=1)
                )
                hard_negative_loss = F.relu(
                    hard_negative_similarity - args.negative_similarity_margin
                ).pow(2).mean()
            else:
                hard_negative_loss = weighted_similarity.new_zeros(())
            negative_loss = in_batch_negative_loss + hard_negative_loss
            loss = mnrl_loss + args.negative_loss_weight * negative_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            global_step += 1

            should_eval = global_step % args.evaluation_steps == 0 or global_step == len(loader) * args.epochs
            if should_eval:
                score, reusable, correct = online_recall(
                    model, tokenizer, validation_rows, args.question_weight,
                    device, args.max_length, args.eval_batch_size,
                )
                step_loss = float(loss.detach().item())
                step_mnrl = float(mnrl_loss.detach().item())
                step_negative = float(negative_loss.detach().item())
                step_hard_negative = float(hard_negative_loss.detach().item())
                print(
                    f"step={global_step}, epoch={epoch + 1}, "
                    f"step_total_loss={step_loss:.6f}, "
                    f"step_mnrl_loss={step_mnrl:.6f}, "
                    f"step_negative_loss={step_negative:.6f}, "
                    f"step_hard_negative_loss={step_hard_negative:.6f}, "
                    f"online_weighted_recall@1={score*100:.2f}% "
                    f"(reusable={reusable}, correct={correct})"
                )
                if step_loss < best_train_loss:
                    best_train_loss = step_loss
                    best_train_loss_step = global_step
                    save_model(model, tokenizer, best_train_loss_path)
                    print(
                        f"Saved lowest-train-loss checkpoint: step={global_step}, "
                        f"step_loss={step_loss:.6f}, path={best_train_loss_path}"
                    )
                if score > best_score:
                    best_score, best_step = score, global_step
                    save_model(model, tokenizer, args.output_model)
                model.train()

    if best_step == 0:
        if args.output_model.exists():
            shutil.rmtree(args.output_model)
        shutil.copytree(baseline_path, args.output_model)
    selection = {
        "formula": f"{args.question_weight}*cos(question)+(1-{args.question_weight})*cos(history)",
        "split_mode": args.split_mode,
        "train_validation_idset_overlap": len(train_ids & validation_ids),
        "train_test_idset_overlap": len(train_ids & test_ids),
        "validation_test_idset_overlap": len(validation_ids & test_ids),
        "exclude_singleton_idsets": args.exclude_singleton_idsets,
        "source_valid_rows": source_valid_rows,
        "source_idsets": source_idsets,
        "singleton_rows_removed": singleton_rows_removed,
        "singleton_idsets_removed": singleton_idsets_removed,
        "filtered_rows": len(rows),
        "train_rows": len(train_rows),
        "validation_rows": len(validation_rows),
        "test_rows": len(test_rows),
        "loss": "weighted_mnrl_plus_in_batch_and_mined_hard_negative_margin",
        "negative_loss_weight": args.negative_loss_weight,
        "negative_similarity_margin": args.negative_similarity_margin,
        "hard_negatives_per_anchor": args.hard_negatives_per_anchor,
        "hard_negative_min_similarity": args.hard_negative_min_similarity,
        "hard_negative_max_similarity": args.hard_negative_max_similarity,
        "hard_negative_max_response_similarity": args.hard_negative_max_response_similarity,
        "baseline_recall_at_1": baseline, "best_recall_at_1": best_score,
        "best_step": best_step, "selected": "baseline" if best_step == 0 else "fine_tuned",
        "best_train_loss": best_train_loss,
        "best_train_loss_step": best_train_loss_step,
        "best_train_loss_model": str(best_train_loss_path),
    }
    (args.split_dir / "qdoc_model_selection.json").write_text(
        json.dumps(selection, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(selection, ensure_ascii=False, indent=2))
    print(f"Final model: {args.output_model}")
    print(f"Lowest-train-loss model: {best_train_loss_path}")


if __name__ == "__main__":
    main()
