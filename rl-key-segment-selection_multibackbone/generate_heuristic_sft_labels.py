"""Generate keyword-selection SFT labels with contrastive heuristic search.

The optimized objective is

    F = A - lambda * R - mu * P,

where A is the sum of cosine similarities over same-label pairs, R is the
sum over different-label pairs, and P is the total number of selected
segments. Similarity uses concatenation by default or symmetric keyword MaxSim.

The default settings reproduce the formal algorithm: empty-set initialization,
the real embedding of the empty concatenation, global best-improvement, and no
minimum selection size. Faster coordinate scheduling and randomized singleton
initialization are available as explicit approximations/ablations.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np


EPS = 1e-12


@dataclass(frozen=True)
class Sample:
    row_index: int
    label: str
    segments: tuple[str, ...]
    budget: int
    required_indices: frozenset[int] = frozenset()


@dataclass(frozen=True)
class Move:
    sample_index: int
    new_selection: tuple[int, ...]
    kind: str
    description: str


@dataclass
class ObjectiveParts:
    attraction: float
    repulsion: float
    sparsity: int
    contrastive_sparse: float
    within_class_only: float

    def to_dict(self) -> dict[str, float | int]:
        return {
            "attraction": self.attraction,
            "repulsion": self.repulsion,
            "sparsity": self.sparsity,
            "contrastive_sparse": self.contrastive_sparse,
            "within_class_only": self.within_class_only,
        }


class SearchHistoryWriter:
    """Stream accepted search moves to JSONL so partial history survives a crash."""

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self.handle = None
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.handle = path.open("w", encoding="utf-8", buffering=1)

    def write(self, event: dict[str, Any]) -> None:
        if self.handle is None:
            return
        self.handle.write(json.dumps(event, ensure_ascii=False) + "\n")
        self.handle.flush()

    def close(self) -> None:
        if self.handle is not None:
            self.handle.close()
            self.handle = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate SFT keyword labels with greedy/local heuristic search."
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--similarity-mode", choices=("concatenated_cosine", "maxsim"),
                        default="concatenated_cosine")
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument(
        "--history-output",
        type=Path,
        help=(
            "Optional streaming JSONL record of every accepted move, including "
            "its marginal gain and the cumulative objective."
        ),
    )
    parser.add_argument("--embedding-model", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--embedding-batch-size", type=int, default=256)
    parser.add_argument("--label-field", default="ID_Set")
    parser.add_argument("--segments-field", default="segments")
    parser.add_argument("--indices-field", default="llm_prompt_keyword_indices")
    parser.add_argument("--keywords-field", default="llm_prompt_keywords")
    parser.add_argument("--budget-field", default="")
    parser.add_argument("--max-keywords", type=int, default=4)
    parser.add_argument("--min-keywords", type=int, default=0)
    parser.add_argument(
        "--required-indices-field",
        help="Input field listing candidate indices from which at least one must be selected.",
    )
    parser.add_argument(
        "--lambda-repulsion",
        type=float,
        default=0.0025,
        help="Different-class pair weight; tune for the same/different pair-count ratio.",
    )
    parser.add_argument("--mu-sparsity", type=float, default=0.01)
    parser.add_argument("--restarts", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--initialization",
        choices=("empty", "random-singleton", "existing"),
        default="empty",
    )
    parser.add_argument(
        "--search-scope",
        choices=("global", "coordinate"),
        default="global",
        help=(
            "global follows the literal global argmax but is expensive; coordinate "
            "uses randomized cyclic best-improvement with the same exact objective."
        ),
    )
    parser.add_argument(
        "--local-search",
        choices=("none", "add-drop-swap"),
        default="add-drop-swap",
    )
    parser.add_argument("--max-forward-steps", type=int, default=0)
    parser.add_argument("--max-local-steps", type=int, default=0)
    parser.add_argument("--max-coordinate-sweeps", type=int, default=20)
    parser.add_argument("--gain-epsilon", type=float, default=1e-7)
    parser.add_argument(
        "--separator",
        default="auto",
        help="Keyword concatenation separator; auto uses a space for English-like text.",
    )
    parser.add_argument(
        "--within-class-output",
        type=Path,
        help="Optionally run a second Heuristic-MR search with lambda=mu=0.",
    )
    parser.add_argument("--limit", type=int, default=0, help="Debug: use first N rows.")
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}: line {line_number} is not a JSON object")
            rows.append(value)
    if not rows:
        raise ValueError(f"No JSON objects found in {path}")
    return rows


def write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def resolve_label(row: dict[str, Any], requested: str, row_number: int) -> str:
    candidates = [requested, "ID_Set", "id_set", "label_id"]
    for field in dict.fromkeys(candidates):
        if field and row.get(field) is not None and str(row[field]).strip():
            return str(row[field]).strip()
    raise ValueError(f"row {row_number}: missing class label field {requested!r}")


def resolve_budget(
    row: dict[str, Any], segment_count: int, args: argparse.Namespace, row_number: int
) -> int:
    raw = row.get(args.budget_field) if args.budget_field else args.max_keywords
    try:
        budget = int(raw)
    except (TypeError, ValueError) as error:
        raise ValueError(f"row {row_number}: invalid keyword budget {raw!r}") from error
    budget = min(budget, args.max_keywords, segment_count)
    if budget < args.min_keywords:
        raise ValueError(
            f"row {row_number}: budget {budget} is below min-keywords "
            f"{args.min_keywords}"
        )
    return budget


def build_samples(
    rows: Sequence[dict[str, Any]], args: argparse.Namespace
) -> list[Sample]:
    samples: list[Sample] = []
    for index, row in enumerate(rows):
        raw_segments = row.get(args.segments_field)
        if not isinstance(raw_segments, list):
            raise ValueError(f"row {index + 1}: {args.segments_field!r} must be a list")
        segments = tuple(str(value).strip() for value in raw_segments)
        if not segments or any(not value for value in segments):
            raise ValueError(f"row {index + 1}: segments must be non-empty strings")
        required_indices = frozenset()
        if args.required_indices_field:
            raw_indices = row.get(args.required_indices_field)
            if not isinstance(raw_indices, list) or not raw_indices or any(
                type(i) is not int or not 0 <= i < len(segments) for i in raw_indices
            ):
                raise ValueError(f"row {index + 1}: invalid {args.required_indices_field}")
            required_indices = frozenset(raw_indices)
        samples.append(
            Sample(
                row_index=index,
                label=resolve_label(row, args.label_field, index + 1),
                segments=segments,
                budget=resolve_budget(row, len(segments), args, index + 1),
                required_indices=required_indices,
            )
        )
    return samples


def infer_separator(samples: Sequence[Sample], requested: str) -> str:
    if requested != "auto":
        aliases = {"space": " ", r"\t": "\t", r"\n": "\n", "none": ""}
        return aliases.get(requested, requested)
    probe = "".join(segment for sample in samples[:100] for segment in sample.segments[:20])
    ascii_letters = sum(character.isascii() and character.isalpha() for character in probe)
    letters = sum(character.isalpha() for character in probe)
    return " " if letters and ascii_letters / letters >= 0.7 else ""


class TextEncoder:
    def __init__(self, model_name: str, device: str, batch_size: int) -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device=device)
        self.batch_size = batch_size
        dimension = self.model.get_sentence_embedding_dimension()
        if not dimension:
            probe = self.encode(["dimension probe"])
            dimension = int(probe.shape[1])
        self.dimension = int(dimension)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        values = self.model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=len(texts) >= self.batch_size,
        )
        return np.asarray(values, dtype=np.float32)


class SelectionEmbeddingCache:
    def __init__(
        self, samples: Sequence[Sample], encoder: TextEncoder, separator: str
    ) -> None:
        self.samples = samples
        self.encoder = encoder
        self.separator = separator
        self.state_vectors: dict[tuple[int, tuple[int, ...]], np.ndarray] = {}
        self.text_vectors: dict[str, np.ndarray] = {}

    def text(self, sample_index: int, selection: tuple[int, ...]) -> str:
        sample = self.samples[sample_index]
        return self.separator.join(sample.segments[index] for index in selection)

    def ensure(self, states: Iterable[tuple[int, tuple[int, ...]]]) -> None:
        pending_by_text: dict[str, list[tuple[int, tuple[int, ...]]]] = defaultdict(list)
        for sample_index, selection in states:
            selection = tuple(sorted(selection))
            key = (sample_index, selection)
            if key in self.state_vectors:
                continue
            text = self.text(sample_index, selection)
            if text in self.text_vectors:
                self.state_vectors[key] = self.text_vectors[text]
            else:
                pending_by_text[text].append(key)
        if not pending_by_text:
            return
        texts = list(pending_by_text)
        vectors = self.encoder.encode(texts)
        for text, vector in zip(texts, vectors):
            self.text_vectors[text] = vector
            for key in pending_by_text[text]:
                self.state_vectors[key] = vector

    def get(self, sample_index: int, selection: tuple[int, ...]) -> np.ndarray:
        key = (sample_index, tuple(sorted(selection)))
        self.ensure([key])
        return self.state_vectors[key]


class SearchState:
    def __init__(
        self,
        samples: Sequence[Sample],
        selections: Sequence[tuple[int, ...]],
        cache: SelectionEmbeddingCache,
        lambda_repulsion: float,
        mu_sparsity: float,
    ) -> None:
        self.samples = samples
        self.selections = [tuple(sorted(value)) for value in selections]
        self.cache = cache
        self.lambda_repulsion = float(lambda_repulsion)
        self.mu_sparsity = float(mu_sparsity)
        cache.ensure((index, selection) for index, selection in enumerate(self.selections))
        self.vectors = np.stack(
            [cache.get(index, selection) for index, selection in enumerate(self.selections)]
        )
        self.label_sums: dict[str, np.ndarray] = defaultdict(
            lambda: np.zeros(cache.encoder.dimension, dtype=np.float32)
        )
        self.global_sum = np.zeros(cache.encoder.dimension, dtype=np.float32)
        for sample, vector in zip(samples, self.vectors):
            self.label_sums[sample.label] += vector
            self.global_sum += vector

    def gain(self, move: Move) -> float:
        index = move.sample_index
        old_vector = self.vectors[index]
        new_vector = self.cache.get(index, move.new_selection)
        difference = new_vector - old_vector
        label = self.samples[index].label
        same_sum = self.label_sums[label] - old_vector
        different_sum = self.global_sum - self.label_sums[label]
        count_change = len(move.new_selection) - len(self.selections[index])
        return float(
            difference @ same_sum
            - self.lambda_repulsion * (difference @ different_sum)
            - self.mu_sparsity * count_change
        )

    def apply(self, move: Move) -> None:
        index = move.sample_index
        old_vector = self.vectors[index]
        new_vector = self.cache.get(index, move.new_selection)
        difference = new_vector - old_vector
        label = self.samples[index].label
        self.label_sums[label] += difference
        self.global_sum += difference
        self.vectors[index] = new_vector
        self.selections[index] = move.new_selection

    def objective(self) -> ObjectiveParts:
        norm_squares = np.einsum("ij,ij->i", self.vectors, self.vectors)
        attraction = 0.0
        for label_sum in self.label_sums.values():
            attraction += float(label_sum @ label_sum)
        attraction = 0.5 * (attraction - float(norm_squares.sum()))
        all_pairs = 0.5 * (
            float(self.global_sum @ self.global_sum) - float(norm_squares.sum())
        )
        repulsion = all_pairs - attraction
        sparsity = sum(len(value) for value in self.selections)
        return ObjectiveParts(
            attraction=attraction,
            repulsion=repulsion,
            sparsity=sparsity,
            contrastive_sparse=(
                attraction
                - self.lambda_repulsion * repulsion
                - self.mu_sparsity * sparsity
            ),
            within_class_only=attraction,
        )


class MaxSimState(SearchState):
    """MR with exact pair scores. MaxSim cannot use the sum-of-vectors shortcut."""

    def __init__(self, samples, selections, cache, lambda_repulsion, mu_sparsity):
        self.samples, self.selections = samples, list(selections)
        self.cache = cache
        self.lambda_repulsion, self.mu_sparsity = lambda_repulsion, mu_sparsity
        self.labels = np.asarray([s.label for s in samples])
        self.vectors = np.vstack([cache.pack(i, [s]) for i, s in enumerate(selections)])

    def gains(self, moves):
        groups = defaultdict(list)
        for k, move in enumerate(moves):
            groups[move.sample_index].append(k)
        result = np.zeros(len(moves))
        for i, positions in groups.items():
            choices = [self.selections[i]] + [moves[k].new_selection for k in positions]
            proposals = self.cache.pack(i, choices)
            weights = np.where(self.labels == self.labels[i], 1., -self.lambda_repulsion)
            weights[i] = 0.
            # Bound the temporary proposal x neighbor x K x K allocation.
            block = max(1, 1000000 // (len(choices) * self.cache.cap ** 2))
            scores = np.zeros(len(choices))
            for start in range(0, len(weights), block):
                sl = slice(start, start + block)
                scores += self.cache.cross(proposals, self.vectors[sl]) @ weights[sl]
            scores -= self.mu_sparsity * np.array(list(map(len, choices)))
            result[positions] = scores[1:] - scores[0]
        return result

    def gain(self, move):
        return float(self.gains([move])[0])

    def apply(self, move):
        i = move.sample_index
        self.selections[i] = move.new_selection
        self.vectors[i] = self.cache.pack(i, [move.new_selection])[0]

    def objective(self):
        attraction = repulsion = 0.
        for i in range(0, len(self.samples), 128):
            for j in range(i, len(self.samples), 128):
                a, b = slice(i, i+128), slice(j, j+128)
                scores = self.cache.cross(self.vectors[a], self.vectors[b])
                if i == j:
                    scores = np.triu(scores, 1)
                same = self.labels[a, None] == self.labels[None, b]
                attraction += float(scores[same].sum())
                repulsion += float(scores[~same].sum())
        size = sum(map(len, self.selections))
        return ObjectiveParts(attraction, repulsion, size,
                              attraction - self.lambda_repulsion * repulsion - self.mu_sparsity * size,
                              attraction)


def add_moves(state: SearchState, index: int) -> list[Move]:
    selected = set(state.selections[index])
    if len(selected) >= state.samples[index].budget:
        return []
    return [
        Move(index, tuple(sorted((*selected, candidate))), "add", f"+{candidate}")
        for candidate in range(len(state.samples[index].segments))
        if candidate not in selected
    ]


def local_moves(state: SearchState, index: int, min_keywords: int) -> list[Move]:
    selected = set(state.selections[index])
    unselected = [
        candidate
        for candidate in range(len(state.samples[index].segments))
        if candidate not in selected
    ]
    moves = add_moves(state, index)
    if len(selected) > min_keywords:
        moves.extend(
            Move(index, tuple(sorted(selected - {old})), "drop", f"-{old}")
            for old in selected
        )
    moves.extend(
        Move(
            index,
            tuple(sorted((selected - {old}) | {new})),
            "swap",
            f"{old}->{new}",
        )
        for old in selected
        for new in unselected
    )
    required = state.samples[index].required_indices
    return [move for move in moves if not required.isdisjoint(move.new_selection)] if required else moves


def best_move(
    state: SearchState,
    moves: list[Move],
    rng: random.Random,
) -> tuple[Move | None, float]:
    if not moves:
        return None, -math.inf
    rng.shuffle(moves)
    if isinstance(state, MaxSimState):
        gains = state.gains(moves)
    else:
        state.cache.ensure((move.sample_index, move.new_selection) for move in moves)
        gains = [state.gain(move) for move in moves]
    position = int(np.argmax(gains))
    return moves[position], gains[position]


def coordinate_phase(
    state: SearchState,
    move_factory,
    rng: random.Random,
    epsilon: float,
    max_sweeps: int,
    max_steps: int,
    history: SearchHistoryWriter | None = None,
    restart: int = 0,
    phase: str = "coordinate",
) -> int:
    steps = 0
    objective_total = state.objective().contrastive_sparse
    order = list(range(len(state.samples)))
    for _ in range(max_sweeps):
        improved = False
        rng.shuffle(order)
        for index in order:
            move, gain = best_move(state, move_factory(state, index), rng)
            if move is not None and gain > epsilon:
                old_selection = state.selections[index]
                state.apply(move)
                steps += 1
                objective_total += gain
                if history is not None:
                    history.write(
                        {
                            "event": "accepted_move",
                            "restart": restart,
                            "phase": phase,
                            "step": steps,
                            "sample_index": index,
                            "label": state.samples[index].label,
                            "move": move.kind,
                            "description": move.description,
                            "old_selection": list(old_selection),
                            "new_selection": list(move.new_selection),
                            "gain": gain,
                            "objective_total": objective_total,
                            "timestamp": time.time(),
                        }
                    )
                improved = True
                if max_steps and steps >= max_steps:
                    return steps
        if not improved:
            break
    return steps


def global_phase(
    state: SearchState,
    move_factory,
    rng: random.Random,
    epsilon: float,
    max_steps: int,
    history: SearchHistoryWriter | None = None,
    restart: int = 0,
    phase: str = "global",
) -> int:
    steps = 0
    objective_total = state.objective().contrastive_sparse
    while True:
        moves = [
            move
            for index in range(len(state.samples))
            for move in move_factory(state, index)
        ]
        move, gain = best_move(state, moves, rng)
        if move is None or gain <= epsilon:
            return steps
        index = move.sample_index
        old_selection = state.selections[index]
        state.apply(move)
        steps += 1
        objective_total += gain
        if history is not None:
            history.write(
                {
                    "event": "accepted_move",
                    "restart": restart,
                    "phase": phase,
                    "step": steps,
                    "sample_index": index,
                    "label": state.samples[index].label,
                    "move": move.kind,
                    "description": move.description,
                    "old_selection": list(old_selection),
                    "new_selection": list(move.new_selection),
                    "gain": gain,
                    "objective_total": objective_total,
                    "timestamp": time.time(),
                }
            )
        if max_steps and steps >= max_steps:
            return steps


def initial_selections(
    rows: Sequence[dict[str, Any]],
    samples: Sequence[Sample],
    args: argparse.Namespace,
    rng: random.Random,
) -> list[tuple[int, ...]]:
    selections: list[tuple[int, ...]] = []
    for row, sample in zip(rows, samples):
        if args.initialization == "empty":
            selection: tuple[int, ...] = ()
        elif args.initialization == "random-singleton":
            selection = (
                rng.choice(sorted(sample.required_indices))
                if sample.required_indices else rng.randrange(len(sample.segments)),
            )
        else:
            raw = row.get(args.indices_field, [])
            if not isinstance(raw, list):
                raise ValueError(
                    f"row {sample.row_index + 1}: existing indices must be a list"
                )
            valid = sorted(
                {
                    int(value)
                    for value in raw
                    if not isinstance(value, bool)
                    and 0 <= int(value) < len(sample.segments)
                }
            )[: sample.budget]
            if len(valid) < args.min_keywords:
                available = [i for i in range(len(sample.segments)) if i not in valid]
                rng.shuffle(available)
                valid.extend(available[: args.min_keywords - len(valid)])
            selection = tuple(sorted(valid))
        selections.append(selection)
    return selections


def run_restart(
    rows: Sequence[dict[str, Any]],
    samples: Sequence[Sample],
    cache: SelectionEmbeddingCache,
    args: argparse.Namespace,
    restart: int,
    lambda_repulsion: float,
    mu_sparsity: float,
    history: SearchHistoryWriter | None = None,
) -> tuple[SearchState, dict[str, Any]]:
    rng = random.Random(args.seed + restart * 1_000_003)
    state_class = MaxSimState if args.similarity_mode == "maxsim" else SearchState
    state = state_class(
        samples,
        initial_selections(rows, samples, args, rng),
        cache,
        lambda_repulsion,
        mu_sparsity,
    )
    started = time.perf_counter()
    initial_parts = state.objective()
    if history is not None:
        history.write(
            {
                "event": "restart_start",
                "restart": restart,
                "seed": args.seed + restart * 1_000_003,
                "objective": initial_parts.to_dict(),
                "timestamp": time.time(),
            }
        )
    if args.search_scope == "global":
        forward_steps = global_phase(
            state, add_moves, rng, args.gain_epsilon, args.max_forward_steps,
            history, restart, "forward"
        )
    else:
        forward_steps = coordinate_phase(
            state,
            add_moves,
            rng,
            args.gain_epsilon,
            args.max_coordinate_sweeps,
            args.max_forward_steps,
            history,
            restart,
            "forward",
        )
    local_steps = 0
    if args.local_search == "add-drop-swap":
        factory = lambda search_state, index: local_moves(
            search_state, index, args.min_keywords
        )
        if args.search_scope == "global":
            local_steps = global_phase(
                state, factory, rng, args.gain_epsilon, args.max_local_steps,
                history, restart, "local"
            )
        else:
            local_steps = coordinate_phase(
                state,
                factory,
                rng,
                args.gain_epsilon,
                args.max_coordinate_sweeps,
                args.max_local_steps,
                history,
                restart,
                "local",
            )
    parts = state.objective()
    summary = {
        "restart": restart,
        "seed": args.seed + restart * 1_000_003,
        "forward_steps": forward_steps,
        "local_steps": local_steps,
        "elapsed_seconds": time.perf_counter() - started,
        "objective": parts.to_dict(),
        "selection_size_counts": dict(Counter(map(len, state.selections))),
    }
    if history is not None:
        history.write(
            {
                "event": "restart_end",
                "restart": restart,
                "forward_steps": forward_steps,
                "local_steps": local_steps,
                "objective": parts.to_dict(),
                "elapsed_seconds": summary["elapsed_seconds"],
                "timestamp": time.time(),
            }
        )
    return state, summary


def run_multirestart(
    rows: Sequence[dict[str, Any]],
    samples: Sequence[Sample],
    cache: SelectionEmbeddingCache,
    args: argparse.Namespace,
    lambda_repulsion: float,
    mu_sparsity: float,
    history: SearchHistoryWriter | None = None,
) -> tuple[SearchState, list[dict[str, Any]]]:
    best: SearchState | None = None
    best_value = -math.inf
    summaries: list[dict[str, Any]] = []
    for restart in range(args.restarts):
        state, summary = run_restart(
            rows,
            samples,
            cache,
            args,
            restart,
            lambda_repulsion,
            mu_sparsity,
            history,
        )
        summaries.append(summary)
        value = state.objective().contrastive_sparse
        print(
            f"restart={restart + 1}/{args.restarts} F={value:.6f} "
            f"A={state.objective().attraction:.6f} "
            f"R={state.objective().repulsion:.6f} "
            f"P={state.objective().sparsity}"
        )
        if value > best_value:
            best = state
            best_value = value
    assert best is not None
    return best, summaries


def labeled_rows(
    rows: Sequence[dict[str, Any]],
    samples: Sequence[Sample],
    state: SearchState,
    args: argparse.Namespace,
    source: str,
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for row, sample, selection in zip(rows, samples, state.selections):
        updated = dict(row)
        updated[args.indices_field] = list(selection)
        updated[args.keywords_field] = [sample.segments[index] for index in selection]
        updated["heuristic_label_source"] = source
        updated["heuristic_keyword_budget"] = sample.budget
        output.append(updated)
    return output


def main() -> None:
    args = parse_args()
    if args.required_indices_field and args.initialization != "random-singleton":
        raise ValueError("--required-indices-field requires --initialization random-singleton")
    if args.max_keywords < 1 or args.min_keywords < 0:
        raise ValueError("max-keywords must be positive and min-keywords non-negative")
    if args.min_keywords > args.max_keywords:
        raise ValueError("min-keywords cannot exceed max-keywords")
    if args.restarts < 1 or args.embedding_batch_size < 1:
        raise ValueError("restarts and embedding-batch-size must be positive")
    if args.lambda_repulsion < 0 or args.mu_sparsity < 0:
        raise ValueError("lambda-repulsion and mu-sparsity must be non-negative")
    rows = load_jsonl(args.input)
    if args.limit > 0:
        rows = rows[: args.limit]
    samples = build_samples(rows, args)
    label_counts = Counter(sample.label for sample in samples)
    separator = infer_separator(samples, args.separator)
    print(
        f"rows={len(rows)} classes={len(label_counts)} "
        f"multi_sample_classes={sum(value > 1 for value in label_counts.values())} "
        f"separator={separator!r}"
    )

    if args.similarity_mode == "maxsim":
        from generate_specificity_labels import Vectors
        from keyword_maxsim import KeywordTable
        cache = KeywordTable([s.segments for s in samples],
                             Vectors(args.embedding_model, args.device, args.embedding_batch_size),
                             args.max_keywords, [""])
    else:
        encoder = TextEncoder(args.embedding_model, args.device, args.embedding_batch_size)
        cache = SelectionEmbeddingCache(samples, encoder, separator)
    history = SearchHistoryWriter(args.history_output)
    try:
        best, summaries = run_multirestart(
            rows,
            samples,
            cache,
            args,
            args.lambda_repulsion,
            args.mu_sparsity,
            history,
        )
    finally:
        history.close()
    output_rows = labeled_rows(
        rows, samples, best, args, "heuristic_mr_contrastive_sparse"
    )
    write_jsonl(args.output, output_rows)

    within_summary: dict[str, Any] | None = None
    if args.within_class_output is not None:
        within_best, within_restarts = run_multirestart(
            rows, samples, cache, args, 0.0, 0.0
        )
        write_jsonl(
            args.within_class_output,
            labeled_rows(
                rows, samples, within_best, args, "heuristic_mr_within_class_only"
            ),
        )
        within_summary = {
            "output": str(args.within_class_output),
            "best_objective": within_best.objective().to_dict(),
            "restarts": within_restarts,
        }

    audit = {
        "method": "Heuristic-MR",
        "input": str(args.input),
        "output": str(args.output),
        "sample_count": len(samples),
        "class_count": len(label_counts),
        "multi_sample_class_count": sum(value > 1 for value in label_counts.values()),
        "singleton_class_count": sum(value == 1 for value in label_counts.values()),
        "settings": {
            "history_output": str(args.history_output) if args.history_output else None,
            "label_field": args.label_field,
            "segments_field": args.segments_field,
            "indices_field": args.indices_field,
            "keywords_field": args.keywords_field,
            "max_keywords": args.max_keywords,
            "min_keywords": args.min_keywords,
            "lambda_repulsion": args.lambda_repulsion,
            "mu_sparsity": args.mu_sparsity,
            "restarts": args.restarts,
            "seed": args.seed,
            "initialization": args.initialization,
            "search_scope": args.search_scope,
            "local_search": args.local_search,
            "local_search_rule": "best-improvement",
            "separator": separator,
            "similarity_mode": args.similarity_mode,
            "canonical_order": "ascending original segment index",
        },
        "best_objective": best.objective().to_dict(),
        "selection_size_counts": dict(Counter(map(len, best.selections))),
        "empty_label_count": sum(not value for value in best.selections),
        "restarts": summaries,
        "within_class_baseline": within_summary,
        "embedding_cache": {"unique_keyword_vectors": len(cache.index)} if args.similarity_mode == "maxsim" else {
            "selection_states": len(cache.state_vectors),
            "unique_concatenated_texts": len(cache.text_vectors),
        },
        "notes": [
            "Gains and objectives use the selected pairwise similarity.",
            "The empty selection is encoded as emb(''), exactly as concat(empty).",
            "Coordinate mode changes move scheduling, not the objective or marginal gain.",
            "Singleton classes have no attraction signal and are optimized by repulsion/sparsity only.",
            "Raw pair sums are not class-balanced; tune lambda for the dataset size.",
        ],
    }
    args.audit.parent.mkdir(parents=True, exist_ok=True)
    args.audit.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"output={args.output}")
    print(f"audit={args.audit}")


if __name__ == "__main__":
    main()
