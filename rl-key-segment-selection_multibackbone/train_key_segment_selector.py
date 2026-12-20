from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm

from data import SegmentPairDataset, collate_segment_pairs, load_jsonl
from model import FrozenSegmentEncoder, SegmentPointerPolicy, SigmoidCalibrator


SECTION_PREFIX_RE = re.compile(r"^\[[^\]]+\]\s*")


def strip_segment_prefix(segment: str) -> str:
    """Remove section/speaker prefixes from segmented words for training."""
    return SECTION_PREFIX_RE.sub("", str(segment or "")).strip()


def clean_nested_segments(nested):
    return [[strip_segment_prefix(segment) for segment in row] for row in nested]


def parse_args():
    p = argparse.ArgumentParser(description="Train a key-segment selector with REINFORCE.")
    p.add_argument("--similarity-mode", choices=("concatenated_cosine", "maxsim"), default="concatenated_cosine")
    p.add_argument("--train-jsonl", required=True)
    p.add_argument("--validation-jsonl", required=True)
    p.add_argument("--test-jsonl")
    p.add_argument("--embedding-model", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument(
        "--selector-init-checkpoint",
        default=None,
        help="Optional teacher-forcing checkpoint used to initialize the selector.",
    )
    p.add_argument("--device", default="cuda")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--max-k", type=int, default=0, help="Maximum selected words; 0 means candidate_count-1. STOP chooses the actual count.")
    p.add_argument("--hidden-dim", type=int, default=256)
    p.add_argument("--encoder-layers", type=int, default=2)
    p.add_argument("--attention-heads", type=int, default=4)
    p.add_argument("--max-segment-length", type=int, default=128)
    p.add_argument("--entropy-weight", type=float, default=0.01)
    p.add_argument("--bce-weight", type=float, default=1.0)
    p.add_argument("--selection-length-penalty", type=float, default=0.0,
                   help="Penalty for selecting a larger fraction of segments; 0 disables.")
    p.add_argument("--generic-word-penalty", type=float, default=0.0,
                   help="Penalty for selected function/polite words; 0 disables.")
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--tensorboard-dir", default=None, help="TensorBoard log directory; defaults to output-dir/tensorboard")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--direct-concat-selected-keywords",
        action="store_true",
        help=(
            "After keyword selection, concatenate selected words directly with "
            "no separator before re-encoding. Default uses newline separators."
        ),
    )
    return p.parse_args()


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def encode_batch(batch, encoder, device):
    segments_a = clean_nested_segments(batch["segments_a"])
    segments_b = clean_nested_segments(batch["segments_b"])
    a, mask_a = encoder.encode_nested(segments_a, device)
    b, mask_b = encoder.encode_nested(segments_b, device)
    return a, mask_a, b, mask_b, batch["correct"].to(device), segments_a, segments_b


def reward_from_logits(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    return -F.binary_cross_entropy_with_logits(logits, labels, reduction="none")


GENERIC_WORDS = {"的", "地", "得", "了", "吗", "呢", "啊", "呀", "哦", "嗯",
                 "您好", "你好", "谢谢", "辛苦", "稍等"}


def selection_penalty(selection, nested_segments, length_weight, generic_weight, device):
    """Return one penalty per example; business entities are deliberately not included."""
    values = []
    for row, indices, mask in zip(nested_segments, selection.indices.detach().cpu(),
                                  selection.selected_mask.detach().cpu()):
        chosen = [strip_segment_prefix(row[int(i)]) for i, keep in zip(indices.tolist(), mask.tolist())
                  if keep and int(i) < len(row)]
        n = max(1, len(row)); k = len(chosen)
        value = length_weight * (k / n)
        if generic_weight > 0 and chosen:
            bad = sum(1 for text in chosen if text.strip() in GENERIC_WORDS)
            value += generic_weight * (bad / max(1, k))
        values.append(value)
    return torch.tensor(values, dtype=torch.float32, device=device)


def join_selected_segments(
    nested_segments: list[list[str]],
    indices: torch.Tensor,
    selected_mask: torch.Tensor,
    separator: str = "\n",
) -> list[str]:
    """Join the selected segments in their original prompt order.

    Pointer selection order is an internal decision trajectory. Text order is restored before
    encoding so that selecting {segment 1, segment 3} always produces the same text regardless
    of which one the policy sampled first.
    """
    joined: list[str] = []
    indices_cpu = indices.detach().cpu()
    masks_cpu = selected_mask.detach().cpu()
    for row, row_indices, row_mask in zip(nested_segments, indices_cpu, masks_cpu):
        row = [strip_segment_prefix(segment) for segment in row]
        selected_indices = sorted(
            {int(index) for index, keep in zip(row_indices.tolist(), row_mask.tolist()) if keep and int(index) < len(row)}
        )
        joined.append(separator.join(row[index] for index in selected_indices))
    return joined


def selection_similarity(
    segments_a: list[list[str]],
    segments_b: list[list[str]],
    selection_a,
    selection_b,
    encoder: FrozenSegmentEncoder,
    device: torch.device,
    separator: str = "\n",
    similarity_mode: str = "concatenated_cosine",
) -> tuple[torch.Tensor, list[str], list[str]]:
    """Return the reward score and readable selections for auditing."""
    texts_a = join_selected_segments(
        segments_a, selection_a.indices, selection_a.selected_mask, separator=separator
    )
    texts_b = join_selected_segments(
        segments_b, selection_b.indices, selection_b.selected_mask, separator=separator
    )
    if similarity_mode == "maxsim":
        from keyword_maxsim import torch_maxsim
        score = torch_maxsim(selection_a.selected, selection_b.selected,
                             selection_a.selected_mask, selection_b.selected_mask)
        return score, texts_a, texts_b
    embeddings_a = encoder.encode_flat(texts_a, device)
    embeddings_b = encoder.encode_flat(texts_b, device)
    return (embeddings_a * embeddings_b).sum(-1), texts_a, texts_b


# Keep the old import for callers using the default cosine path.
concatenated_cosine = selection_similarity


@torch.no_grad()
def evaluate(loader, encoder, policy, calibrator, device, max_k, selected_text_separator="\n",
             similarity_mode="concatenated_cosine"):
    policy.eval()
    calibrator.eval()
    total, reward_sum, correct_sum, bce_sum = 0, 0.0, 0.0, 0.0
    records = []
    for batch in loader:
        a, ma, b, mb, labels, segments_a, segments_b = encode_batch(batch, encoder, device)
        sa = policy.select(a, ma, max_k, greedy=True)
        sb = policy.select(b, mb, max_k, greedy=True)
        similarity, selected_text_a, selected_text_b = selection_similarity(
            segments_a, segments_b, sa, sb, encoder, device,
            separator=selected_text_separator, similarity_mode=similarity_mode,
        )
        logits = calibrator(similarity)
        loss = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
        pred = (logits >= 0).float()
        size = labels.numel()
        total += size
        bce_sum += loss.sum().item()
        reward_sum += (-loss).sum().item()
        correct_sum += (pred == labels).sum().item()
        for i in range(size):
            records.append({
                **batch["metadata"][i], "label": int(labels[i].item()),
                "prediction": int(pred[i].item()), "similarity": float(similarity[i].item()),
                "selected_a": [segments_a[i][j] for j in sa.indices[i].tolist() if j < len(segments_a[i])],
                "selected_b": [segments_b[i][j] for j in sb.indices[i].tolist() if j < len(segments_b[i])],
                "selected_text_a": selected_text_a[i], "selected_text_b": selected_text_b[i],
            })
    return {"reward": reward_sum / total, "bce": bce_sum / total, "accuracy": correct_sum / total}, records


def save_checkpoint(path, policy, calibrator, args, epoch, metrics):
    torch.save({
        "policy_state_dict": policy.state_dict(), "calibrator_state_dict": calibrator.state_dict(),
        "args": vars(args), "epoch": epoch, "metrics": metrics,
    }, path)


def main():
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    selected_text_separator = "" if args.direct_concat_selected_keywords else "\n"
    try:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(log_dir=args.tensorboard_dir or str(output / "tensorboard"))
    except ImportError:
        writer = None
        print("[WARN] TensorBoard unavailable. Install with: pip install tensorboard")
    train_rows = load_jsonl(args.train_jsonl)
    val_rows = load_jsonl(args.validation_jsonl)
    test_rows = load_jsonl(args.test_jsonl) if args.test_jsonl else None
    make_loader = lambda rows, shuffle: DataLoader(
        SegmentPairDataset(rows), batch_size=args.batch_size, shuffle=shuffle,
        num_workers=args.num_workers, collate_fn=collate_segment_pairs,
    )
    train_loader, val_loader = make_loader(train_rows, True), make_loader(val_rows, False)
    test_loader = make_loader(test_rows, False) if test_rows else None

    encoder = FrozenSegmentEncoder(args.embedding_model, args.max_segment_length).to(device)
    policy = SegmentPointerPolicy(
        encoder.embedding_dim, args.hidden_dim, args.encoder_layers, args.attention_heads
    ).to(device)
    if args.selector_init_checkpoint:
        initial = torch.load(
            args.selector_init_checkpoint, map_location=device, weights_only=False
        )
        state = initial.get("selector_state_dict", initial.get("policy_state_dict"))
        if state is None:
            raise KeyError(
                "selector initialization checkpoint must contain "
                "selector_state_dict or policy_state_dict"
            )
        policy.load_state_dict(state, strict=True)
        print(f"Loaded selector initialization: {args.selector_init_checkpoint}")
    calibrator = SigmoidCalibrator().to(device)
    optimizer = AdamW(
        list(policy.parameters()) + list(calibrator.parameters()), lr=args.lr, weight_decay=args.weight_decay
    )
    best_reward, best_loss, stale = -float("inf"), float("inf"), 0

    for epoch in range(1, args.epochs + 1):
        policy.train()
        calibrator.train()
        running, count = 0.0, 0
        progress = tqdm(train_loader, desc=f"epoch={epoch}")
        for batch in progress:
            a, ma, b, mb, labels, segments_a, segments_b = encode_batch(batch, encoder, device)
            sampled_a = policy.select(a, ma, args.max_k, greedy=False)
            sampled_b = policy.select(b, mb, args.max_k, greedy=False)
            similarity, _, _ = selection_similarity(
                segments_a, segments_b, sampled_a, sampled_b, encoder, device,
                separator=selected_text_separator, similarity_mode=args.similarity_mode,
            )
            logits = calibrator(similarity)
            bce = F.binary_cross_entropy_with_logits(logits, labels)
            sampled_reward = reward_from_logits(logits.detach(), labels)
            if args.selection_length_penalty > 0 or args.generic_word_penalty > 0:
                sampled_reward = sampled_reward - selection_penalty(
                    sampled_a, segments_a, args.selection_length_penalty,
                    args.generic_word_penalty, device
                ) - selection_penalty(
                    sampled_b, segments_b, args.selection_length_penalty,
                    args.generic_word_penalty, device
                )
            with torch.no_grad():
                greedy_a = policy.select(a, ma, args.max_k, greedy=True)
                greedy_b = policy.select(b, mb, args.max_k, greedy=True)
                greedy_similarity, _, _ = selection_similarity(
                    segments_a, segments_b, greedy_a, greedy_b, encoder, device,
                    separator=selected_text_separator, similarity_mode=args.similarity_mode,
                )
                greedy_reward = reward_from_logits(calibrator(greedy_similarity), labels)
                if args.selection_length_penalty > 0 or args.generic_word_penalty > 0:
                    greedy_reward = greedy_reward - selection_penalty(
                        greedy_a, segments_a, args.selection_length_penalty,
                        args.generic_word_penalty, device
                    ) - selection_penalty(
                        greedy_b, segments_b, args.selection_length_penalty,
                        args.generic_word_penalty, device
                    )
            advantage = sampled_reward - greedy_reward
            log_likelihood = sampled_a.log_likelihood + sampled_b.log_likelihood
            entropy = sampled_a.entropy + sampled_b.entropy
            reinforce = -(advantage.detach() * log_likelihood).mean()
            loss = reinforce + args.bce_weight * bce - args.entropy_weight * entropy.mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(policy.parameters()) + list(calibrator.parameters()), args.grad_clip)
            optimizer.step()
            running += loss.item() * labels.numel()
            count += labels.numel()
            progress.set_postfix(loss=f"{running / count:.4f}", bce=f"{bce.item():.4f}")

        train_loss = running / count
        val_metrics, _ = evaluate(
            val_loader, encoder, policy, calibrator, device, args.max_k,
            selected_text_separator=selected_text_separator, similarity_mode=args.similarity_mode,
        )
        summary = {"epoch": epoch, "train_loss": train_loss, **{f"val_{k}": v for k, v in val_metrics.items()}}
        print(json.dumps(summary, ensure_ascii=False))
        if writer is not None:
            writer.add_scalar("train/loss", train_loss, epoch)
            writer.add_scalar("validation/reward", val_metrics["reward"], epoch)
            writer.add_scalar("validation/bce", val_metrics["bce"], epoch)
            writer.add_scalar("validation/accuracy", val_metrics["accuracy"], epoch)
            writer.add_scalar("calibrator/threshold", calibrator.threshold.detach().item(), epoch)
            writer.add_scalar("calibrator/gamma", calibrator.log_gamma.exp().detach().item(), epoch)
            writer.flush()
        with (output / "metrics.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(summary, ensure_ascii=False) + "\n")
        if train_loss < best_loss:
            best_loss = train_loss
            save_checkpoint(output / "lowest_train_loss.ckpt", policy, calibrator, args, epoch, summary)
        if val_metrics["reward"] > best_reward:
            best_reward, stale = val_metrics["reward"], 0
            save_checkpoint(output / "best_validation_reward.ckpt", policy, calibrator, args, epoch, summary)
        else:
            stale += 1
        save_checkpoint(output / "last.ckpt", policy, calibrator, args, epoch, summary)
        if stale >= args.patience:
            print(f"Early stopping: validation reward did not improve for {stale} epochs")
            break

    checkpoint = torch.load(output / "best_validation_reward.ckpt", map_location=device, weights_only=False)
    policy.load_state_dict(checkpoint["policy_state_dict"])
    calibrator.load_state_dict(checkpoint["calibrator_state_dict"])
    final_loader = test_loader or val_loader
    final_metrics, records = evaluate(
        final_loader, encoder, policy, calibrator, device, args.max_k,
        selected_text_separator=selected_text_separator, similarity_mode=args.similarity_mode,
    )
    with (output / "selected_segments.jsonl").open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print("Final:", json.dumps(final_metrics, ensure_ascii=False, indent=2))
    if writer is not None:
        writer.close()


if __name__ == "__main__":
    main()
