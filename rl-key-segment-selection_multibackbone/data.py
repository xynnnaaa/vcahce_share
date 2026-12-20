import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset


@dataclass
class SegmentPair:
    segments_a: list[str]
    segments_b: list[str]
    correct: float
    metadata: dict[str, Any]


@dataclass
class PromptSample:
    key: str
    segments: list[str]
    id_set: str
    prompt: str
    pair_index: str
    response: str
    question_keyword_indices: list[int]
    question_keywords: list[str]
    dataset_name: str = ""


def _side_value(metadata: dict[str, Any], field: str, side: str) -> Any:
    value = metadata.get(field)
    if isinstance(value, dict) and side in value:
        return value.get(side)
    return metadata.get(f"{field}_{side}")


def _prompt_key(row: SegmentPair, side: str) -> str:
    metadata = row.metadata or {}
    pair_index = _side_value(metadata, "pair_index", side)
    if pair_index is not None and str(pair_index).strip():
        return f"pair_index:{str(pair_index).strip()}"
    prompt = _side_value(metadata, "prompt", side)
    if prompt is not None and str(prompt).strip():
        return f"prompt:{str(prompt).strip()}"
    segments = row.segments_a if side == "a" else row.segments_b
    return "segments:" + "\u241f".join(segments)


def _list_side_value(metadata: dict[str, Any], field: str, side: str) -> list[Any]:
    value = _side_value(metadata, field, side)
    return list(value) if isinstance(value, list) else []


def _prompt_sample(row: SegmentPair, side: str) -> PromptSample:
    metadata = row.metadata or {}
    return PromptSample(
        key=_prompt_key(row, side),
        dataset_name=str(_side_value(metadata, "dataset_name", side) or metadata.get("dataset_name", "")),
        segments=list(row.segments_a if side == "a" else row.segments_b),
        id_set=str(_side_value(metadata, "id", side) or "").strip(),
        prompt=str(_side_value(metadata, "prompt", side) or ""),
        pair_index=str(_side_value(metadata, "pair_index", side) or ""),
        response=str(_side_value(metadata, "response", side) or ""),
        question_keyword_indices=[
            int(value)
            for value in _list_side_value(
                metadata, "llm_question_keyword_indices", side
            )
        ],
        question_keywords=[
            str(value)
            for value in _list_side_value(metadata, "llm_question_keywords", side)
        ],
    )


def _make_pair(
    anchor: PromptSample,
    partner: PromptSample,
    label: float,
    *,
    group_id: str,
    role: str,
) -> SegmentPair:
    return SegmentPair(
        segments_a=list(anchor.segments),
        segments_b=list(partner.segments),
        correct=float(label),
        metadata={
            "prompt_a": anchor.prompt,
            "prompt_b": partner.prompt,
            "id_a": anchor.id_set,
            "id_b": partner.id_set,
            "pair_index_a": anchor.pair_index,
            "pair_index_b": partner.pair_index,
            "response_a": anchor.response,
            "response_b": partner.response,
            "llm_question_keyword_indices": {
                "a": list(anchor.question_keyword_indices),
                "b": list(partner.question_keyword_indices),
            },
            "llm_question_keywords": {
                "a": list(anchor.question_keywords),
                "b": list(partner.question_keywords),
            },
            "dynamic_anchor_key": anchor.key,
            "dynamic_sample_group": group_id,
            "dynamic_sample_role": role,
        },
    )


class DynamicPromptPairSampler:
    """Construct prompt-level class pools and sample grouped positive/negative pairs."""

    def __init__(
        self,
        rows: list[SegmentPair],
        seed: int = 42,
        prompt_catalog: list[PromptSample] | None = None,
    ):
        self._rng = random.Random(int(seed))
        self.prompts: dict[str, PromptSample] = {}
        explicit_negative: dict[str, set[str]] = {}
        for row in rows:
            sample_a = _prompt_sample(row, "a")
            sample_b = _prompt_sample(row, "b")
            for sample in (sample_a, sample_b):
                existing = self.prompts.get(sample.key)
                if existing is not None and existing.id_set != sample.id_set:
                    raise ValueError(
                        f"Prompt {sample.key} has conflicting ID_Set values: "
                        f"{existing.id_set!r} and {sample.id_set!r}"
                    )
                self.prompts.setdefault(sample.key, sample)
            if float(row.correct) == 0.0:
                explicit_negative.setdefault(sample_a.key, set()).add(sample_b.key)
                explicit_negative.setdefault(sample_b.key, set()).add(sample_a.key)

        if prompt_catalog is not None:
            self.prompts = {sample.key: sample for sample in prompt_catalog}

        by_id: dict[str, list[str]] = {}
        for key, sample in self.prompts.items():
            by_id.setdefault(sample.id_set, []).append(key)

        self.positive_keys: dict[str, list[str]] = {}
        self.negative_keys: dict[str, list[str]] = {}
        all_keys = list(self.prompts)
        for key, anchor in self.prompts.items():
            blocked = explicit_negative.get(key, set())
            positives = [
                candidate
                for candidate in by_id.get(anchor.id_set, [])
                if candidate != key and candidate not in blocked
            ]
            negatives = [
                candidate
                for candidate in all_keys
                if candidate != key
                and (
                    self.prompts[candidate].id_set != anchor.id_set
                    or candidate in blocked
                )
            ]
            if positives and negatives:
                self.positive_keys[key] = positives
                self.negative_keys[key] = negatives

        self.hard_pools: dict[str, list[str]] = {}
        self.hard_ratio = 0.0
        self.negative_counts: dict[str, int] = {}
        self.anchor_keys = sorted(self.positive_keys)
        if not self.anchor_keys:
            raise ValueError(
                "Dynamic prompt sampling requires at least one prompt with both "
                "positive and negative candidate pairs"
            )

    def __len__(self) -> int:
        return len(self.anchor_keys)

    def sample(self, anchor_indices: list[int]) -> list[SegmentPair]:
        pairs: list[SegmentPair] = []
        for index in anchor_indices:
            key = self.anchor_keys[int(index) % len(self.anchor_keys)]
            anchor = self.prompts[key]
            positive = self.prompts[self._rng.choice(self.positive_keys[key])]
            candidates = self.negative_keys[key]
            source = "random"
            if self.hard_ratio and self._rng.random() < self.hard_ratio:
                hard = self.hard_pools.get(key)
                if hard:
                    candidates, source = hard, "hard"
                else:
                    source = "fallback"
            negative = self.prompts[self._rng.choice(candidates)]
            group_id = f"{key}:{self._rng.getrandbits(64):016x}"
            pairs.append(
                _make_pair(
                    anchor, positive, 1.0,
                    group_id=group_id, role="positive",
                )
            )
            pairs.append(
                _make_pair(
                    anchor, negative, 0.0,
                    group_id=group_id, role="negative",
                )
            )
            if self.hard_pools:
                pairs[-1].metadata["negative_sampling"] = source
                self.negative_counts[source] = self.negative_counts.get(source, 0) + 1
        return pairs


def _segments(value: Any, field: str) -> list[str]:
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
            if isinstance(decoded, list):
                value = decoded
        except json.JSONDecodeError:
            value = [value]
    if not isinstance(value, list):
        raise ValueError(f"{field} must be a JSON list of strings")
    result = [str(item).strip() for item in value if str(item).strip()]
    if not result:
        raise ValueError(f"{field} must contain at least one non-empty segment")
    return result


def load_jsonl(path: str | Path) -> list[SegmentPair]:
    path = Path(path)
    try:
        objects = _load_json_objects(path)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON/JSONL in {path}: {exc}") from exc

    rows: list[SegmentPair] = []
    for row_no, obj in enumerate(objects, 1):
        if not isinstance(obj, dict):
            raise ValueError(f"{path}: object {row_no} must be a JSON object")
        if "segments_a" not in obj or "segments_b" not in obj or "correct" not in obj:
            raise ValueError(
                f"{path}: object {row_no}: required fields are segments_a, segments_b, correct"
            )
        label = float(obj["correct"])
        if label not in (0.0, 1.0):
            raise ValueError(f"{path}: object {row_no}: correct must be 0 or 1")
        rows.append(
            SegmentPair(
                segments_a=_segments(obj["segments_a"], "segments_a"),
                segments_b=_segments(obj["segments_b"], "segments_b"),
                correct=label,
                metadata={k: v for k, v in obj.items() if k not in {"segments_a", "segments_b", "correct"}},
            )
        )
    if not rows:
        raise ValueError(f"No samples found in {path}")
    return rows


def apply_prompt_catalog_id_overrides(
    rows: list[SegmentPair], catalog_path: str | Path
) -> dict[str, int]:
    """Apply reviewed prompt-level ID_Set values to pair metadata by pair_index."""
    path = Path(catalog_path)
    objects = _load_json_objects(path)
    overrides: dict[str, str] = {}
    for row_no, obj in enumerate(objects, 1):
        if not isinstance(obj, dict):
            raise ValueError(f"{path}: object {row_no} must be a JSON object")
        raw_pair_index = obj.get("pair_index")
        pair_index = str(
            row_no - 1 if raw_pair_index is None or str(raw_pair_index).strip() == ""
            else raw_pair_index
        ).strip()
        id_set = str(
            obj.get("id_set", obj.get("ID_Set", obj.get("label_id", ""))) or ""
        ).strip()
        if not pair_index or not id_set:
            raise ValueError(
                f"{path}: object {row_no} requires non-empty pair_index and id_set"
            )
        previous = overrides.get(pair_index)
        if previous is not None and previous != id_set:
            raise ValueError(
                f"{path}: pair_index {pair_index!r} has conflicting id_set "
                f"values {previous!r} and {id_set!r}"
            )
        overrides[pair_index] = id_set

    matched_indices: set[str] = set()
    changed_fields = 0
    for row in rows:
        metadata = row.metadata or {}
        for side in ("a", "b"):
            pair_index = str(metadata.get(f"pair_index_{side}", "") or "").strip()
            if pair_index not in overrides:
                continue
            matched_indices.add(pair_index)
            field = f"id_{side}"
            reviewed_id = overrides[pair_index]
            if str(metadata.get(field, "") or "").strip() != reviewed_id:
                metadata[field] = reviewed_id
                changed_fields += 1

    unmatched = set(overrides) - matched_indices
    return {
        "catalog_rows": len(objects),
        "matched_pair_indices": len(matched_indices),
        "changed_id_fields": changed_fields,
        "supplemental_pair_indices": len(unmatched),
    }


def load_prompt_catalog(
    path: str | Path,
    *,
    stopwords: set[str] | None = None,
    max_segments_per_prompt: int = 0,
) -> list[PromptSample]:
    """Load the reviewed independent-prompt catalog used by dynamic sampling."""
    path = Path(path)
    objects = _load_json_objects(path)
    samples: list[PromptSample] = []
    folded_stopwords = (
        {word.casefold() for word in stopwords} if stopwords is not None else None
    )
    seen_keys: set[str] = set()
    overlong_skipped = 0
    for row_no, obj in enumerate(objects, 1):
        if not isinstance(obj, dict):
            raise ValueError(f"{path}: object {row_no} must be a JSON object")
        raw_pair_index = obj.get("pair_index")
        pair_index = str(
            row_no - 1 if raw_pair_index is None or str(raw_pair_index).strip() == ""
            else raw_pair_index
        ).strip()
        id_set = str(
            obj.get("id_set", obj.get("ID_Set", obj.get("label_id", ""))) or ""
        ).strip()
        key = str(obj.get("prompt_key", "") or "").strip()
        if not key and pair_index:
            key = f"pair_index:{pair_index}"
        if not key or not pair_index or not id_set:
            raise ValueError(
                f"{path}: object {row_no} requires prompt_key/pair_index and id_set"
            )
        if key in seen_keys:
            raise ValueError(f"{path}: duplicate prompt_key {key!r}")
        seen_keys.add(key)
        raw_segments = _segments(obj.get("segments"), "segments")
        raw_question_indices = {
            int(value) for value in obj.get("llm_question_keyword_indices", [])
        }
        segments: list[str] = []
        question_keyword_indices: list[int] = []
        for old_index, segment in enumerate(raw_segments):
            segment = segment.strip()
            if not segment or (
                folded_stopwords is not None
                and segment.casefold() in folded_stopwords
            ):
                continue
            new_index = len(segments)
            segments.append(segment)
            if old_index in raw_question_indices:
                question_keyword_indices.append(new_index)
        if not segments:
            continue
        if max_segments_per_prompt > 0 and len(segments) > max_segments_per_prompt:
            overlong_skipped += 1
            continue

        samples.append(
            PromptSample(
                key=key,
                dataset_name=str(obj.get("dataset_name") or ""),
                segments=segments,
                id_set=id_set,
                prompt=str(obj.get("prompt", "") or ""),
                pair_index=pair_index,
                response=str(obj.get("response", "") or ""),
                question_keyword_indices=question_keyword_indices,
                question_keywords=[
                    str(value) for value in obj.get("llm_question_keywords", [])
                ],
            )
        )
    if not samples:
        raise ValueError(f"No prompt samples found in {path}")
    if max_segments_per_prompt > 0:
        print(
            f"[prompt_catalog] max_segments_per_prompt={max_segments_per_prompt} "
            f"kept={len(samples)} overlong_skipped={overlong_skipped}"
        )
    return samples


def _load_json_objects(path: Path) -> list[Any]:
    """Load strict JSONL, a JSON array, or pretty-printed JSON object stream."""
    text = path.read_text(encoding="utf-8-sig")
    objects: list[Any] = []

    jsonl_error: json.JSONDecodeError | None = None
    for line_no, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            objects.append(json.loads(line))
        except json.JSONDecodeError as exc:
            jsonl_error = json.JSONDecodeError(
                f"{path}:{line_no}: {exc.msg}", exc.doc, exc.pos
            )
            break
    if jsonl_error is None:
        return objects

    stripped = text.strip()
    if not stripped:
        return []
    decoder = json.JSONDecoder()
    first, index = decoder.raw_decode(stripped)
    if isinstance(first, list):
        remainder = stripped[index:].strip()
        if remainder:
            raise jsonl_error
        return first

    objects = [first]
    length = len(stripped)
    while index < length:
        while index < length and stripped[index].isspace():
            index += 1
        if index >= length:
            break
        obj, index = decoder.raw_decode(stripped, index)
        objects.append(obj)
    return objects


class SegmentPairDataset(Dataset):
    def __init__(self, rows: list[SegmentPair]):
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> SegmentPair:
        return self.rows[index]


def collate_segment_pairs(batch: list[SegmentPair]) -> dict[str, Any]:
    return {
        "segments_a": [x.segments_a for x in batch],
        "segments_b": [x.segments_b for x in batch],
        "correct": torch.tensor([x.correct for x in batch], dtype=torch.float32),
        "metadata": [x.metadata for x in batch],
    }
