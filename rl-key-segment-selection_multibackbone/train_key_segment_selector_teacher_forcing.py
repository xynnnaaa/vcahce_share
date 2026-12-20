from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from data import SegmentPair, _load_json_objects, load_jsonl
from key_segment_utils import question_segment_flags
from model import FrozenSegmentEncoder, SegmentPointerPolicy, SigmoidCalibrator


@dataclass(frozen=True)
class KeywordExample:
    key: str
    prompt: str
    segments: tuple[str, ...]
    gold_indices: tuple[int, ...]


def side_value(metadata: dict[str, Any], field: str, side: str) -> Any:
    value = metadata.get(field)
    if isinstance(value, dict):
        return value.get(side)
    return metadata.get(f"{field}_{side}")


def prompt_key(row: SegmentPair, side: str) -> str:
    metadata = row.metadata or {}
    pair_index = str(side_value(metadata, "pair_index", side) or "").strip()
    if pair_index:
        return f"pair_index:{pair_index}"
    prompt = str(side_value(metadata, "prompt", side) or "").strip()
    if prompt:
        return f"prompt:{prompt}"
    segments = row.segments_a if side == "a" else row.segments_b
    return "segments:" + "\u241f".join(segments)


def gold_indices(
    metadata: dict[str, Any], side: str, label_field: str, segment_count: int
) -> tuple[int, ...]:
    raw = side_value(metadata, label_field, side)
    if not isinstance(raw, list):
        return ()
    result = sorted({int(index) for index in raw})
    if any(index < 0 or index >= segment_count for index in result):
        raise ValueError(
            f"{label_field} contains an index outside [0, {segment_count}): {result}"
        )
    return tuple(result)


def parse_segments(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            value = [value]
    if not isinstance(value, list):
        raise ValueError("segments must be a list of strings")
    segments = tuple(str(segment).strip() for segment in value if str(segment).strip())
    if not segments:
        raise ValueError("segments must contain at least one non-empty string")
    return segments


def build_single_prompt_examples(
    path: Path, objects: list[Any], label_field: str
) -> list[KeywordExample]:
    unique: dict[str, KeywordExample] = {}
    skipped = 0
    for row_number, obj in enumerate(objects, 1):
        if not isinstance(obj, dict):
            raise ValueError(f"{path}: row {row_number} must be a JSON object")
        if "segments" not in obj:
            raise ValueError(f"{path}: row {row_number} is missing segments")
        segments = parse_segments(obj["segments"])
        raw_indices = obj.get(label_field)
        if not isinstance(raw_indices, list) or not raw_indices:
            skipped += 1
            continue
        indices = tuple(sorted({int(index) for index in raw_indices}))
        keyword_field = (
            label_field[:-len("_indices")] + "s"
            if label_field.endswith("_indices")
            else "gold_keywords"
        )
        raw_keywords = obj.get(keyword_field)
        keywords = (
            [str(keyword).strip() for keyword in raw_keywords if str(keyword).strip()]
            if isinstance(raw_keywords, list)
            else []
        )
        invalid_indices = any(
            index < 0 or index >= len(segments) for index in indices
        )
        index_texts = (
            [segments[index] for index in indices] if not invalid_indices else []
        )
        if keywords and (invalid_indices or set(index_texts) != set(keywords)):
            remapped = []
            for keyword in keywords:
                matches = [
                    index for index, segment in enumerate(segments)
                    if segment == keyword
                ]
                if not matches:
                    raise ValueError(
                        f"{path}: row {row_number}: keyword {keyword!r} from "
                        f"{keyword_field} is absent from segments"
                    )
                remapped.append(matches[0])
            indices = tuple(sorted(set(remapped)))
        elif invalid_indices:
            raise ValueError(
                f"{path}: row {row_number}: {label_field} contains an index "
                f"outside [0, {len(segments)}): {indices}, and no usable "
                f"{keyword_field} was provided for remapping"
            )
        pair_index = str(obj.get("pair_index", "") or "").strip()
        explicit_key = str(obj.get("prompt_key", "") or "").strip()
        prompt = str(obj.get("prompt", "") or "")
        key = explicit_key or (
            f"pair_index:{pair_index}" if pair_index else f"prompt:{prompt}"
        )
        if key == "prompt:":
            key = "segments:" + "\u241f".join(segments)
        example = KeywordExample(
            key=key,
            prompt=prompt,
            segments=segments,
            gold_indices=indices,
        )
        previous = unique.get(key)
        if previous is not None and previous != example:
            raise ValueError(f"Conflicting supervised labels for {key}")
        unique[key] = example
    print(
        f"[{path.name}] format=single_prompt supervised_prompts={len(unique)} "
        f"unlabeled_prompts_skipped={skipped}"
    )
    if not unique:
        raise ValueError(
            f"No non-empty {label_field!r} labels were found in {path}"
        )
    return list(unique.values())


def build_pair_examples(path: Path, label_field: str) -> list[KeywordExample]:
    unique: dict[str, KeywordExample] = {}
    skipped = 0
    for row in load_jsonl(path):
        for side, segments in (("a", row.segments_a), ("b", row.segments_b)):
            metadata = row.metadata or {}
            indices = gold_indices(metadata, side, label_field, len(segments))
            if not indices:
                skipped += 1
                continue
            key = prompt_key(row, side)
            example = KeywordExample(
                key=key,
                prompt=str(side_value(metadata, "prompt", side) or ""),
                segments=tuple(segments),
                gold_indices=indices,
            )
            previous = unique.get(key)
            if previous is not None and (
                previous.segments != example.segments
                or previous.gold_indices != example.gold_indices
            ):
                raise ValueError(f"Conflicting supervised labels for {key}")
            unique[key] = example
    print(
        f"[{path.name}] format=pair supervised_prompts={len(unique)} "
        f"unlabeled_pair_sides_skipped={skipped}"
    )
    if not unique:
        raise ValueError(
            f"No non-empty {label_field!r} labels were found in {path}"
        )
    return list(unique.values())


def build_examples(path: Path, label_field: str) -> list[KeywordExample]:
    objects = _load_json_objects(path)
    if not objects:
        raise ValueError(f"No samples found in {path}")
    first = objects[0]
    if isinstance(first, dict) and "segments" in first:
        return build_single_prompt_examples(path, objects, label_field)
    return build_pair_examples(path, label_field)


class KeywordDataset(Dataset):
    def __init__(self, examples: list[KeywordExample]):
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> KeywordExample:
        return self.examples[index]


class SegmentEmbeddingCache:
    def __init__(
        self,
        encoder: FrozenSegmentEncoder,
        examples: list[KeywordExample],
        device: torch.device,
        batch_size: int,
    ) -> None:
        unique_segments = sorted(
            {segment for example in examples for segment in example.segments}
        )
        self.vectors: dict[str, torch.Tensor] = {}
        for start in range(0, len(unique_segments), batch_size):
            texts = unique_segments[start : start + batch_size]
            vectors = encoder.encode_flat(texts, device).detach().cpu()
            self.vectors.update(zip(texts, vectors))
        print(f"cached_unique_segment_embeddings={len(self.vectors)}")

    def collate(self, examples: list[KeywordExample]) -> dict[str, Any]:
        batch_size = len(examples)
        max_segments = max(len(example.segments) for example in examples)
        embedding_dim = next(iter(self.vectors.values())).shape[-1]
        embeddings = torch.zeros(batch_size, max_segments, embedding_dim)
        valid_mask = torch.zeros(batch_size, max_segments, dtype=torch.bool)
        for batch_index, example in enumerate(examples):
            count = len(example.segments)
            embeddings[batch_index, :count] = torch.stack(
                [self.vectors[segment] for segment in example.segments]
            )
            valid_mask[batch_index, :count] = True
        return {
            "examples": examples,
            "embeddings": embeddings,
            "valid_mask": valid_mask,
        }


def teacher_forcing_loss(
    policy: SegmentPointerPolicy,
    embeddings: torch.Tensor,
    valid_mask: torch.Tensor,
    examples: list[KeywordExample],
) -> torch.Tensor:
    encoded = policy._contextualize(embeddings, valid_mask)
    state = encoded.masked_fill(~valid_mask.unsqueeze(-1), 0).sum(1)
    state = state / valid_mask.sum(1, keepdim=True).clamp_min(1)
    decoder_input = policy.start.expand(embeddings.shape[0], -1)
    available = valid_mask.clone()
    stop_index = embeddings.shape[1]
    max_steps = max(len(example.gold_indices) for example in examples) + 1
    total_loss = embeddings.new_zeros(())
    total_actions = 0

    for step in range(max_steps):
        state = policy.query(decoder_input, state)
        segment_logits = (
            policy.key(encoded) * policy.pointer_query(state).unsqueeze(1)
        ).sum(-1) * policy.scale
        segment_logits = segment_logits.masked_fill(
            ~available, torch.finfo(segment_logits.dtype).min
        )
        stop_logit = policy.stop(state).squeeze(-1)
        logits = torch.cat([segment_logits, stop_logit[:, None]], dim=1)

        active = torch.tensor(
            [step <= len(example.gold_indices) for example in examples],
            dtype=torch.bool,
            device=embeddings.device,
        )
        targets = torch.tensor(
            [
                example.gold_indices[step]
                if step < len(example.gold_indices)
                else stop_index
                for example in examples
            ],
            dtype=torch.long,
            device=embeddings.device,
        )
        per_sample = F.cross_entropy(logits, targets, reduction="none")
        total_loss = total_loss + per_sample[active].sum()
        total_actions += int(active.sum().item())

        choose_segment = active & (targets != stop_index)
        selected_index = targets.clamp_max(stop_index - 1)
        selected_embedding = embeddings.gather(
            1,
            selected_index[:, None, None].expand(-1, 1, embeddings.shape[-1]),
        ).squeeze(1)
        decoder_input = torch.where(
            choose_segment[:, None], selected_embedding, decoder_input
        )
        selected_available = available.gather(
            1, selected_index[:, None]
        ).squeeze(1)
        available.scatter_(
            1,
            selected_index[:, None],
            torch.where(
                choose_segment,
                torch.zeros_like(selected_available),
                selected_available,
            )[:, None],
        )

    return total_loss / max(1, total_actions)


@torch.no_grad()
def evaluate(
    policy: SegmentPointerPolicy,
    loader: DataLoader,
    device: torch.device,
    max_k: int,
    require_question_keyword: bool = False,
) -> dict[str, float]:
    policy.eval()
    loss_sum = 0.0
    batches = 0
    true_positive = 0
    predicted_total = 0
    gold_total = 0
    exact = 0
    count = 0
    stop_error = 0
    for batch in loader:
        embeddings = batch["embeddings"].to(device)
        valid_mask = batch["valid_mask"].to(device)
        examples = batch["examples"]
        loss = teacher_forcing_loss(policy, embeddings, valid_mask, examples)
        required_mask = None
        if require_question_keyword:
            required_mask = torch.zeros_like(valid_mask)
            for i, example in enumerate(examples):
                flags = question_segment_flags(example.segments, example.prompt)
                if not any(flags):
                    raise ValueError(f"No current-question candidate for {example.key}")
                required_mask[i, :len(flags)] = torch.tensor(flags, device=device)
        selection = policy.select(
            embeddings,
            valid_mask,
            max_k=max_k,
            greedy=True,
            min_k=1,
            required_mask=required_mask,
            require_one_from_mask=require_question_keyword,
        )
        for batch_index, example in enumerate(examples):
            predicted = {
                int(index)
                for index, selected in zip(
                    selection.indices[batch_index].tolist(),
                    selection.selected_mask[batch_index].tolist(),
                )
                if selected
            }
            gold = set(example.gold_indices)
            true_positive += len(predicted & gold)
            predicted_total += len(predicted)
            gold_total += len(gold)
            exact += int(predicted == gold)
            stop_error += abs(len(predicted) - len(gold))
            count += 1
        loss_sum += float(loss.item())
        batches += 1
    precision = true_positive / max(1, predicted_total)
    recall = true_positive / max(1, gold_total)
    f1 = 2.0 * precision * recall / max(1e-12, precision + recall)
    return {
        "loss": loss_sum / max(1, batches),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "exact_match": exact / max(1, count),
        "mean_count_error": stop_error / max(1, count),
    }


@torch.no_grad()
def evaluate_pair_reward(
    policy: SegmentPointerPolicy,
    encoder: FrozenSegmentEncoder,
    loader: DataLoader,
    pairs: list[SegmentPair],
    device: torch.device,
    args: argparse.Namespace,
    max_k: int,
) -> float:
    policy.eval()
    selected_texts = {}
    selected_vectors = {}
    separator = {"space": " ", "direct": "", "newline": "\n"}[args.reward_concat]
    for batch in loader:
        selection = policy.select(
            batch["embeddings"].to(device),
            batch["valid_mask"].to(device),
            max_k=max_k,
            min_k=args.reward_min_k,
            greedy=True,
        )
        if args.similarity_mode == "maxsim":
            for example, embeddings, indices, mask in zip(
                batch["examples"], batch["embeddings"], selection.indices.tolist(), selection.selected_mask.tolist()
            ):
                keep = [i for i, valid in zip(indices, mask) if valid]
                selected_vectors[example.segments] = embeddings[keep or [0]]
            continue
        for example, indices, mask in zip(
            batch["examples"], selection.indices.tolist(), selection.selected_mask.tolist()
        ):
            positions = sorted({index for index, chosen in zip(indices, mask) if chosen})
            selected_texts[example.segments] = separator.join(
                example.segments[index] for index in positions or [0]
            )

    if args.similarity_mode == "maxsim":
        from keyword_maxsim import torch_maxsim
        def padded(sequences):
            vectors = [selected_vectors[tuple(row)] for row in sequences]
            data = torch.nn.utils.rnn.pad_sequence(vectors, batch_first=True).to(device)
            sizes = torch.tensor([len(v) for v in vectors], device=device)
            return data, torch.arange(data.size(1), device=device)[None, :] < sizes[:, None]

        scores = []
        for start in range(0, len(pairs), args.embedding_batch_size):
            chunk = pairs[start:start + args.embedding_batch_size]
            a, ma = padded(pair.segments_a for pair in chunk)
            b, mb = padded(pair.segments_b for pair in chunk)
            scores.append(torch_maxsim(a, b, ma, mb))
        similarity = torch.cat(scores)
    else:
        texts = list(dict.fromkeys(selected_texts.values()))
        vectors = {}
        for start in range(0, len(texts), args.embedding_batch_size):
            chunk = texts[start : start + args.embedding_batch_size]
            vectors.update(zip(chunk, encoder.encode_flat(chunk, device)))
        embeddings = {segments: vectors[text] for segments, text in selected_texts.items()}
        similarity = torch.stack([
            (embeddings[tuple(pair.segments_a)] * embeddings[tuple(pair.segments_b)]).sum()
            for pair in pairs
        ])
    labels = similarity.new_tensor([pair.correct for pair in pairs])
    calibrator = SigmoidCalibrator().to(device)
    return -F.binary_cross_entropy_with_logits(calibrator(similarity), labels).item()


def save_checkpoint(
    path: Path,
    policy: SegmentPointerPolicy,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: dict[str, float],
    args: argparse.Namespace,
) -> None:
    torch.save(
        {
            "selector_state_dict": policy.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
            "metrics": metrics,
            "args": vars(args),
        },
        path,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Teacher-forcing pretraining for the key-segment pointer policy."
    )
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument(
        "--validation-jsonl",
        type=Path,
        help="Optional separate single-prompt validation JSONL.",
    )
    parser.add_argument(
        "--validation-ratio",
        type=float,
        default=0.1,
        help="Validation fraction used when --validation-jsonl is omitted.",
    )
    parser.add_argument("--embedding-model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--label-field",
        default="gold_keyword_indices",
        help=(
            "For single-prompt JSONL, a list-valued field such as "
            "gold_keyword_indices. Pair JSONL with {'a': [...], 'b': [...]} "
            "is also supported for compatibility."
        ),
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--embedding-batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--encoder-layers", type=int, default=2)
    parser.add_argument("--attention-heads", type=int, default=4)
    parser.add_argument(
        "--max-k",
        type=int,
        default=0,
        help="Greedy validation selection limit; 0 uses the largest gold label count.",
    )
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument(
        "--require-question-keyword", action="store_true",
        help="Require a current-question candidate during greedy F1 validation.",
    )
    parser.add_argument(
        "--validation-reward-pairs", type=Path,
        help="Validation pair JSONL for checkpoint selection by fixed-calibrator RL reward.",
    )
    parser.add_argument("--reward-min-k", type=int, default=1)
    parser.add_argument("--similarity-mode", choices=("concatenated_cosine", "maxsim"),
                        default="concatenated_cosine", help="Validation reward similarity for SFT checkpoint selection.")
    parser.add_argument("--reward-concat", choices=("space", "direct", "newline"), default="space")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.embedding_batch_size < 1:
        raise ValueError("epochs and batch sizes must be positive")
    if args.patience < 1:
        raise ValueError("patience must be positive")
    if not 0.0 < args.validation_ratio < 1.0:
        raise ValueError("validation-ratio must be between 0 and 1")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_examples = build_examples(args.train_jsonl, args.label_field)
    if args.validation_jsonl is not None:
        validation_examples = build_examples(
            args.validation_jsonl, args.label_field
        )
        overlap = {example.key for example in train_examples} & {
            example.key for example in validation_examples
        }
        if overlap:
            raise ValueError(
                f"Train/validation prompt leakage detected for {len(overlap)} keys"
            )
    else:
        if len(train_examples) < 2:
            raise ValueError("At least two labeled prompts are required for an automatic split")
        split_rng = random.Random(args.seed)
        split_rng.shuffle(train_examples)
        validation_size = max(1, round(len(train_examples) * args.validation_ratio))
        validation_examples = train_examples[:validation_size]
        train_examples = train_examples[validation_size:]
        print(
            f"automatic_split train={len(train_examples)} "
            f"validation={len(validation_examples)}"
        )

    reward_pairs = load_jsonl(args.validation_reward_pairs) if args.validation_reward_pairs else []
    reward_segments = dict.fromkeys(
        tuple(segments)
        for pair in reward_pairs
        for segments in (pair.segments_a, pair.segments_b)
    )
    if () in reward_segments:
        raise ValueError("Validation reward pairs must have candidates on both sides")
    reward_examples = [
        KeywordExample(key=str(index), prompt="", segments=segments, gold_indices=())
        for index, segments in enumerate(reward_segments)
    ]
    encoder = FrozenSegmentEncoder(args.embedding_model).to(device)
    cache = SegmentEmbeddingCache(
        encoder,
        train_examples + validation_examples + reward_examples,
        device,
        args.embedding_batch_size,
    )
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        KeywordDataset(train_examples),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=cache.collate,
        generator=generator,
    )
    validation_loader = DataLoader(
        KeywordDataset(validation_examples),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=cache.collate,
    )
    reward_loader = DataLoader(
        KeywordDataset(reward_examples), batch_size=args.batch_size, collate_fn=cache.collate
    )
    policy = SegmentPointerPolicy(
        embedding_dim=encoder.embedding_dim,
        hidden_dim=args.hidden_dim,
        layers=args.encoder_layers,
        heads=args.attention_heads,
        architecture="native_transformer",
    ).to(device)
    optimizer = torch.optim.AdamW(
        policy.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    max_gold = max(
        len(example.gold_indices)
        for example in train_examples + validation_examples
    )
    validation_max_k = args.max_k if args.max_k > 0 else max_gold
    if reward_pairs and not 1 <= args.reward_min_k <= validation_max_k:
        raise ValueError("--reward-min-k must be between 1 and the validation max-k")
    history_path = args.output_dir / "teacher_forcing_metrics.jsonl"
    best_f1 = -1.0
    best_reward = float("-inf")
    best_reward_epoch = None
    best_validation_loss = float("inf")
    best_validation_loss_epoch = 0
    stale_epochs = 0

    for epoch in range(1, args.epochs + 1):
        policy.train()
        train_loss = 0.0
        batches = 0
        for batch in train_loader:
            embeddings = batch["embeddings"].to(device)
            valid_mask = batch["valid_mask"].to(device)
            loss = teacher_forcing_loss(
                policy, embeddings, valid_mask, batch["examples"]
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), args.gradient_clip)
            optimizer.step()
            train_loss += float(loss.item())
            batches += 1

        metrics = evaluate(
            policy, validation_loader, device, validation_max_k, args.require_question_keyword
        )
        if reward_pairs:
            metrics["reward"] = evaluate_pair_reward(
                policy, encoder, reward_loader, reward_pairs, device, args, validation_max_k
            )
        record = {
            "epoch": epoch,
            "train_loss": train_loss / max(1, batches),
            **{f"validation_{key}": value for key, value in metrics.items()},
        }
        with history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(json.dumps(record, ensure_ascii=False))
        save_checkpoint(
            args.output_dir / "last.ckpt",
            policy,
            optimizer,
            epoch,
            metrics,
            args,
        )
        if metrics["loss"] < best_validation_loss:
            best_validation_loss = metrics["loss"]
            best_validation_loss_epoch = epoch
            save_checkpoint(
                args.output_dir / "best_validation_loss.ckpt",
                policy,
                optimizer,
                epoch,
                metrics,
                args,
            )
        improved_f1 = metrics["f1"] > best_f1
        if improved_f1:
            best_f1 = metrics["f1"]
            save_checkpoint(
                args.output_dir / "best_validation_f1.ckpt",
                policy,
                optimizer,
                epoch,
                metrics,
                args,
            )
        improved_reward = bool(reward_pairs) and metrics["reward"] > best_reward
        if improved_reward:
            best_reward = metrics["reward"]
            best_reward_epoch = epoch
            save_checkpoint(
                args.output_dir / "best_validation_reward.ckpt",
                policy, optimizer, epoch, metrics, args,
            )
        improved_selection_metric = improved_reward if reward_pairs else improved_f1
        if improved_selection_metric:
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                metric, value = ("reward", best_reward) if reward_pairs else ("f1", best_f1)
                print(f"early_stopping epoch={epoch} best_validation_{metric}={value:.6f}")
                break

    summary = {
        "train_examples": len(train_examples),
        "validation_examples": len(validation_examples),
        "best_validation_f1": best_f1,
        "best_validation_loss": best_validation_loss,
        "best_validation_loss_epoch": best_validation_loss_epoch,
        "label_field": args.label_field,
    }
    if reward_pairs:
        summary.update(best_validation_reward=best_reward, best_validation_reward_epoch=best_reward_epoch)
    (args.output_dir / "teacher_forcing_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
