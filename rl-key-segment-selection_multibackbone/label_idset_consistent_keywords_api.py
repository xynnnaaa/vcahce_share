"""Relabel prompt keywords with ID-set consistency and RL-style BGE auditing.

For every multi-prompt ID set, the script first asks an API for a shared intent
prototype.  It then labels each prompt under that prototype, embeds the directly
concatenated selected keywords with the same BGE family used by RL, and retries
low-similarity labels with high-consistency in-group references. In Chinese
mode singleton labels are copied from existing labels; in English mode they
are labeled through the API as well.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from openai import OpenAI
from tqdm.auto import tqdm

from english_stopwords import ENGLISH_KEY_SEGMENT_STOPWORDS


CACHE_VERSION = 9
PROTOTYPE_SYSTEM = """
你是语义缓存数据的类别归纳专家。输入是一组具有相同 ID_Set 的客服对话样本，因此这些样本应表达可以复用同一回答的相同核心业务意图。请忽略措辞、具体编号、联系方式和无关对话历史，归纳这一组共享的业务对象、用户诉求和处理类别。
仅输出严格 JSON：{"intent":"简洁的共享意图","concepts":["共享概念1","共享概念2"]}。concepts 选择 2 到 6 个，不要输出解释或 Markdown。
""".strip()

LABEL_SYSTEM = """
你是语义缓存关键词标注专家。你会收到一个 Prompt、已有候选分词、该样本所属 ID_Set 的共享意图原型，以及若干同组参考标签。请从 candidates 中选择能够同时表达该样本自身语义和组级共享类别的关键词，使同 ID_Set 样本将关键词按原顺序直接拼接后具有较高语义相似度。

规则：
1. 只能输出 candidates 中已有索引，不得创造或改写词语。
2. 通常选择 2 到 4 个，只有完整表达共享意图确实需要时才可增加到 6 个；候选不足或确实只有一个有效词时允许 1 个。
3. 优先选择与 group_prototype 对齐的最小共享概念集合，尽量形成“业务对象/产品 + 核心操作或问题 + 关键类别属性”。
4. 必须保留区分该 ID_Set 的核心类别词，不要只选具体数字、TOKEN、联系方式、代词、虚词、礼貌词或泛化词。
5. 参考标签用于统一语义，不要求字面完全相同；候选中没有参考词时选择语义最接近的词。例如同组原型是“云服务器更换地域”时，“更换/切换/改/转区”和“地域/地区/区域/地址/节点”属于可对齐表达。
6. 如果候选中已有更直接的共享类别词，不要选择购买、申请、价格、优惠、联系方式、具体国家城市或其他只属于单条样本的细节。
7. 不要为了提高表面相似度而选择与当前 Prompt 无关的词；但必须优先覆盖组级共享意图，而不是对话中的次要背景。

仅输出严格 JSON：{"indices":[0,2]}，不要输出解释或 Markdown。
""".strip()

REVISION_SYSTEM = """
你正在复审语义缓存关键词标签。当前标签与同 ID_Set 组中心的 BGE 余弦相似度偏低。请结合共享意图和高一致性参考标签重新选择，使结果既忠实于当前 Prompt，又更稳定地表达同组共享类别。只能选择 candidates 中的索引，通常 2 到 6 个，确实只有一个有效候选时允许 1 个。排除虚词、编号、联系方式和无类别意义的词。仅输出严格 JSON：{"indices":[0,2]}。
""".strip()

ENGLISH_PROTOTYPE_SYSTEM = """
You create group-level intent prototypes for semantic-cache training data. All
samples with the same id_set are expected to be answer-compatible and share a
central meaning. Ignore wording differences, identifiers, contact details,
incidental examples, and unrelated context. Infer the shared object, request,
operation, and distinguishing attributes without assuming any business domain.

Treat task scaffolding and input/output instructions as non-semantic noise, even
when every sample in the group repeats or paraphrases them. Never include these
in the intent or concepts: requests to read a passage or narrative; references
to questions, queries, answers, or their count/order; JSON/XML/Markdown/schema,
keys, formatting, or "output only" requirements; fallback strings such as
"Unknown"; and generic phrases such as "using the supplied information".
Instead, identify what the passage is about and what facts, entities,
relationships, comparisons, events, or calculations the questions actually ask
for. A useful prototype must distinguish this id_set from other prompts that use
the same reading-comprehension and output-format template.

When a passage describes a focal event but mentions earlier, later, or background
events, identify the participants and attributes of the focal event separately.
For sports, distinguish the current matchup teams from a previous or next
opponent mentioned only as context. For conflicts, distinguish the principal
sides of the focal conflict from background allies, predecessors, or later
participants.

Return strict JSON only:
{"intent":"concise shared intent","concepts":["concept 1","concept 2"]}
Use 2 to 6 concepts and do not return Markdown or an explanation.
""".strip()

ENGLISH_LABEL_SYSTEM = """
You select SFT keyword labels for a semantic-cache selector. You receive one
English prompt, pre-segmented candidate words or phrases, its id_set prototype,
and possibly reference labels from answer-compatible samples. Select candidate
indices that minimally and faithfully express both this prompt and the shared
group intent.

Rules:
1. Select only indices present in candidates. Never invent, rewrite, split, or
   merge a candidate.
2. Respect min_keywords and max_keywords. Prefer the smallest sufficient set.
3. Prefer content words or phrases expressing the object, operation/problem,
   and attributes that distinguish the shared intent.
4. Do not select identifiers, contact details, formatting artifacts, generic
   filler, or sample-specific details unless they define the shared intent.
5. References encourage semantic consistency, not identical wording. Every
   selected candidate must remain faithful to the current prompt.
6. Preserve meaning rather than maximizing superficial lexical overlap.
7. Select at least one candidate that identifies the passage's main subject,
   entity, event, location, or domain. Do not select only question operations,
   outcomes, comparison terms, or generic actions. The remaining candidates
   should capture the most distinguishing facts or question targets shared by
   the id_set.
8. When the prompt describes a specific event involving multiple named
   entities, prefer enough core participants, locations, or time identifiers to
   uniquely identify that event. Do not replace the event identity with only
   scores, distances, measurements, isolated actions, or other local details.
   For example, for a game or conflict, prioritize both opposing sides when
   candidates permit; use scoring plays or casualty details only after the
   event itself is identifiable.
9. Identify the focal event, not merely every named entity in the passage. For
   sports, select both teams in the current matchup and do not substitute a
   previous or next opponent mentioned as background. For conflicts, select the
   principal sides of the conflict being questioned rather than incidental
   allies or participants from another event.
10. If different id_sets can concern the same matchup or focal event, use the
    remaining candidates for the question set's distinctive targets, such as
    field goals versus touchdowns, player statistics versus team totals, or
    chronology versus casualties. Do not rely on the matchup entities alone.

Return strict JSON only: {"indices":[0,2]}. Do not return Markdown or prose.
""".strip()

ENGLISH_REVISION_SYSTEM = """
Review an English semantic-cache SFT label whose embedding similarity to its
same-id_set group is below the requested threshold, or whose group is too close
to a different id_set. Using the group prototype, high-consistency references,
and hard-negative labels, choose a more stable and discriminative minimal set
while staying faithful to the current prompt. Do not copy concepts from a hard
negative unless they are genuinely required by the current prompt. Select only
candidate indices and respect the provided keyword bounds. The result must
include at least one candidate naming
the passage's main subject, entity, event, location, or domain; do not return
only operations, outcomes, or comparison terms. For a specific event involving
multiple named entities, retain enough core participants, location, or time
identifiers to distinguish it from other events in the same domain; do not use
only scores, measurements, or isolated event details. Select the participants
of the focal event rather than previous, next, or background opponents. If the
same focal event can support different question sets, retain the distinctive
question targets as well as the event identity. Return strict JSON only:
{"indices":[0,2]}.
""".strip()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--embedding-model")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--skip-similarity-audit",
        action="store_true",
        help="Run group-aware API labeling without loading BGE or revising by cosine.",
    )
    parser.add_argument("--base-url", default="https://api.openai.com/v1")
    parser.add_argument("--model", default="gpt-5.5")
    parser.add_argument(
        "--language", choices=["chinese", "english"], default="chinese",
        help=(
            "Labeling mode. English uses domain-neutral English instructions, "
            "space-joined similarity text, and API-labels singleton idsets."
        ),
    )
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    parser.add_argument("--proxy", default=None)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--max-completion-tokens", type=int, default=1024)
    parser.add_argument("--max-api-calls", type=int, default=0)
    parser.add_argument("--min-keywords", type=int, default=2)
    parser.add_argument("--max-keywords", type=int, default=6)
    parser.add_argument("--prototype-samples", type=int, default=20)
    parser.add_argument("--reference-samples", type=int, default=5)
    parser.add_argument("--similarity-threshold", type=float, default=0.70)
    parser.add_argument(
        "--negative-margin-threshold", type=float, default=0.0,
        help=(
            "Minimum same-idset minus closest-other-idset cosine margin. "
            "Zero disables hard-negative margin revision."
        ),
    )
    parser.add_argument(
        "--hard-negative-count", type=int, default=3,
        help="Number of closest different idsets included in revision payloads.",
    )
    parser.add_argument("--revision-rounds", type=int, default=1)
    parser.add_argument(
        "--only-idsets",
        default="",
        help="Comma-separated ID sets to process; empty processes all ID sets.",
    )
    parser.add_argument("--source-indices-field", default="llm_prompt_keyword_indices")
    parser.add_argument("--source-keywords-field", default="llm_prompt_keywords")
    parser.add_argument("--indices-field", default="llm_idset_keyword_indices")
    parser.add_argument("--keywords-field", default="llm_idset_keywords")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--use-first-prompt-variant",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "For a prompt field containing a {prompts: [...]} collection, send "
            "only its first complete variant to prototype/label/revision API "
            "calls and expose only matching first-occurrence candidates. "
            "Original segment indices are preserved (default: enabled)."
        ),
    )
    parser.add_argument(
        "--id-column", default="id_set",
        help="Input field containing the semantic group ID (e.g. id_set or ID_Set).",
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}: invalid JSON at line {line_number}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}: line {line_number} is not an object")
            rows.append(row)
    return rows


def parse_json_object(text: str) -> dict[str, Any]:
    cleaned = str(text or "").strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", cleaned, re.I | re.S)
    if fenced:
        cleaned = fenced.group(1)
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.S)
        if not match:
            raise
        value = json.loads(match.group(0))
    if not isinstance(value, dict):
        raise ValueError("API response must be a JSON object")
    return value


def digest(kind: str, model: str, payload: dict[str, Any]) -> str:
    value = {
        "version": CACHE_VERSION,
        "kind": kind,
        "model": model,
        "payload": payload,
    }
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def validate_indices(value: Any, count: int, minimum: int, maximum: int) -> list[int]:
    if not isinstance(value, list):
        raise ValueError("indices must be a list")
    indices = []
    seen = set()
    for raw in value:
        if isinstance(raw, bool):
            raise ValueError("boolean is not a valid index")
        index = int(raw)
        if not 0 <= index < count:
            raise ValueError(f"index {index} outside [0, {count})")
        if index not in seen:
            seen.add(index)
            indices.append(index)
    accepted_minimum = 1 if count <= 2 else minimum
    if not accepted_minimum <= len(indices) <= min(maximum, count):
        raise ValueError(
            f"selected {len(indices)}; expected {accepted_minimum}--{min(maximum, count)}"
        )
    return sorted(indices)


class APIClient:
    def __init__(self, args: argparse.Namespace) -> None:
        options: dict[str, Any] = {"timeout": args.timeout, "trust_env": False}
        if args.proxy:
            try:
                http_client = httpx.Client(proxy=args.proxy, **options)
            except TypeError:
                http_client = httpx.Client(proxies=args.proxy, **options)
        else:
            http_client = httpx.Client(**options)
        self.client = OpenAI(
            api_key=args.api_key.strip().strip('"').strip("'"),
            base_url=args.base_url.rstrip("/"),
            http_client=http_client,
            timeout=args.timeout,
            max_retries=0,
        )
        self.model = args.model
        self.max_tokens = args.max_completion_tokens

    def call(self, system: str, payload: dict[str, Any], retries: int) -> dict[str, Any]:
        last_error: Exception | None = None
        for attempt in range(retries + 1):
            try:
                # Some reasoning-capable compatible models count internal
                # reasoning against max_completion_tokens and may truncate an
                # otherwise tiny JSON response. Increase the allowance on
                # retries instead of repeating the same doomed request.
                completion_limit = min(self.max_tokens * (2 ** attempt), 4096)
                response = self.client.chat.completions.create(
                    model=self.model,
                    max_completion_tokens=completion_limit,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
                    ],
                )
                choice = response.choices[0]
                try:
                    return parse_json_object(choice.message.content or "")
                except (json.JSONDecodeError, ValueError) as exc:
                    finish_reason = getattr(choice, "finish_reason", None)
                    raise ValueError(
                        "invalid API JSON response: "
                        f"finish_reason={finish_reason!r}, "
                        f"max_completion_tokens={completion_limit}"
                    ) from exc
            except Exception as exc:
                last_error = exc
                if attempt < retries:
                    time.sleep(min(2 ** attempt, 8))
        raise RuntimeError(f"API call failed after {retries + 1} attempts") from last_error


def load_cache(path: Path) -> dict[str, dict[str, Any]]:
    cache = {}
    if not path.exists():
        return cache
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid cache line {line_number}") from exc
            if record.get("cache_key"):
                cache[str(record["cache_key"])] = record
    return cache


def spread_sample(indexes: list[int], limit: int) -> list[int]:
    if len(indexes) <= limit:
        return indexes
    positions = np.linspace(0, len(indexes) - 1, num=limit, dtype=int)
    return [indexes[int(position)] for position in positions]


def row_identity(row: dict[str, Any], index: int) -> str:
    return str(row.get("prompt_key") or row.get("pair_index") or f"row:{index}")


def row_id_set(row: dict[str, Any], args: argparse.Namespace) -> str:
    return str(row.get(args.id_column, ""))


PROMPT_COLLECTION_PREFIX = re.compile(
    r'^\s*(?:\{\s*)?(?:\\?["\'])?prompts(?:\\?["\'])?\s*:\s*\[\s*',
    re.IGNORECASE,
)


def first_prompt_variant(value: Any) -> tuple[str, bool]:
    """Return the first prompt from a collection-valued prompt cell.

    The source data contains several model-output spellings.  Common member
    boundaries include ``"], "next`` and ``"","next``.  Only the first
    boundary is needed here, avoiding any need to fully repair or expand the
    remaining collection.
    """
    text = str(value or "")
    match = PROMPT_COLLECTION_PREFIX.match(text)
    if not match:
        return text, False
    body = text[match.end():].lstrip()
    if body.startswith('"'):
        body = body[1:]
    boundaries = [
        found.start()
        for pattern in (
            r'"\]\s*,',
            r'""\s*,\s*"',
            r'(?<!\\)"\s*,\s*"',
        )
        if (found := re.search(pattern, body)) is not None
    ]
    if boundaries:
        body = body[:min(boundaries)]
    else:
        body = re.sub(r'"?\s*\]\s*\}\s*$', '', body)
        body = re.sub(r'"?\s*\}\s*$', '', body)
        if body.endswith('"'):
            body = body[:-1]
    # Decode ordinary JSON escapes without failing the labeling run on a
    # malformed wrapper. Prompt content remains usable with the conservative
    # replacements in the fallback.
    try:
        decoded = json.loads('"' + body + '"')
        if isinstance(decoded, str):
            body = decoded
    except json.JSONDecodeError:
        body = (
            body.replace(r'\"', '"')
            .replace(r'\n', '\n')
            .replace(r'\t', '\t')
            .replace(r'\\', '\\')
        )
    return body.strip(), True


def prompt_for_api(row: dict[str, Any], args: argparse.Namespace) -> tuple[str, bool]:
    prompt = str(row.get("prompt", ""))
    if not args.use_first_prompt_variant:
        return prompt, False
    return first_prompt_variant(prompt)


def semantic_match_text(value: str) -> str:
    """Normalize punctuation/spacing for candidate-to-variant membership."""
    return re.sub(r"[^\w]+", " ", str(value).casefold(), flags=re.UNICODE).strip()


def api_candidate_indexes(
    row: dict[str, Any], args: argparse.Namespace, prompt: str, is_collection: bool,
) -> list[int]:
    segments = [str(value) for value in row["segments"]]
    indexes = [
        index for index, segment in enumerate(segments)
        if args.language != "english" or not is_english_scaffolding(segment)
    ]
    if is_collection:
        prompt_text = " " + semantic_match_text(prompt) + " "
        seen: set[str] = set()
        limited: list[int] = []
        for index in indexes:
            normalized = semantic_match_text(segments[index])
            if not normalized or normalized in seen:
                continue
            if " " + normalized + " " not in prompt_text:
                continue
            seen.add(normalized)
            limited.append(index)
        indexes = limited
    if not indexes:
        indexes = list(range(len(segments)))
    return indexes


def prototype_sample_payload(
    row: dict[str, Any], args: argparse.Namespace,
) -> dict[str, Any]:
    prompt, is_collection = prompt_for_api(row, args)
    payload: dict[str, Any] = {
        "prompt": prompt,
        "existing_keywords": source_label(row, args)[1],
    }
    if is_collection:
        payload["prompt_collection_first_variant_used"] = True
    return payload


def source_label(row: dict[str, Any], args: argparse.Namespace) -> tuple[list[int], list[str]]:
    segments = [str(value) for value in row.get("segments", [])]
    raw = row.get(args.source_indices_field, [])
    indices = [
        int(value) for value in raw
        if not isinstance(value, bool) and 0 <= int(value) < len(segments)
    ] if isinstance(raw, list) else []
    indices = sorted(set(indices))
    return indices, [segments[index] for index in indices]


def references_for_group(
    rows: list[dict[str, Any]], indexes: list[int], args: argparse.Namespace,
    exclude: int | None = None, scores: dict[int, float] | None = None,
) -> list[dict[str, Any]]:
    candidates = [index for index in indexes if index != exclude]
    if scores:
        candidates.sort(key=lambda index: scores.get(index, -1.0), reverse=True)
    candidates = candidates[:args.reference_samples]
    result = []
    for index in candidates:
        row = rows[index]
        indices = row.get(args.indices_field)
        if not isinstance(indices, list) or not indices:
            indices, keywords = source_label(row, args)
        else:
            keywords = [str(row["segments"][int(value)]) for value in indices]
        result.append({
            "prompt_key": row_identity(row, index),
            "keywords": keywords,
        })
    return result


def label_payload(
    row: dict[str, Any], prototype: dict[str, Any], references: list[dict[str, Any]],
    args: argparse.Namespace, previous: list[str] | None = None,
    similarity: float | None = None,
    hard_negatives: list[dict[str, Any]] | None = None,
    negative_similarity: float | None = None,
    contrastive_margin: float | None = None,
) -> dict[str, Any]:
    segments = [str(value) for value in row["segments"]]
    api_prompt, is_collection = prompt_for_api(row, args)
    candidate_indexes = api_candidate_indexes(
        row, args, api_prompt, is_collection
    )
    payload: dict[str, Any] = {
        "id_set": row_id_set(row, args),
        "group_prototype": {
            "intent": prototype["intent"],
            "concepts": prototype["concepts"],
        },
        "prompt": api_prompt,
        "min_keywords": min(args.min_keywords, len(candidate_indexes)),
        "max_keywords": min(args.max_keywords, len(candidate_indexes)),
        "candidates": [
            {"index": index, "segment": segment}
            for index, segment in enumerate(segments)
            if index in candidate_indexes
        ],
        "high_consistency_references": references,
    }
    if is_collection:
        payload["prompt_collection_first_variant_used"] = True
    if previous is not None:
        payload["previous_keywords"] = previous
        payload["previous_mean_same_idset_similarity"] = similarity
    if hard_negatives:
        payload["hard_negative_idsets"] = hard_negatives
        payload["closest_other_idset_similarity"] = negative_similarity
        payload["same_minus_other_margin"] = contrastive_margin
        payload["required_margin"] = args.negative_margin_threshold
    return payload


def is_english_scaffolding(candidate: str) -> bool:
    """Reject a complete candidate made only from task-format stopwords.

    This never rejects a phrase merely because it contains one stopword. For
    example, ``How many more marriages`` is retained because ``marriages`` is
    semantic content, while ``a JSON object`` and ``the six questions`` are
    rejected as complete scaffolding candidates.
    """
    folded = candidate.strip().casefold()
    if folded in ENGLISH_KEY_SEGMENT_STOPWORDS:
        return True
    tokens = re.findall(r"[a-z0-9]+(?:'[a-z]+)?", folded)
    if not tokens:
        return False

    def forms(token: str) -> set[str]:
        values = {token}
        if len(token) > 3 and token.endswith("ies"):
            values.add(token[:-3] + "y")
        if len(token) > 3 and token.endswith("s"):
            values.add(token[:-1])
        return values

    return all(
        token.isdigit()
        or any(form in ENGLISH_KEY_SEGMENT_STOPWORDS for form in forms(token))
        for token in tokens
    )


def encode_texts(texts: list[str], model_name: str, device: str) -> np.ndarray:
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(model_name, device=device)
        return np.asarray(model.encode(
            texts, batch_size=128, normalize_embeddings=True,
            show_progress_bar=True,
        ), dtype=np.float32)
    except ImportError:
        import torch
        from transformers import AutoModel, AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name).to(device).eval()
        batches = []
        for start in range(0, len(texts), 128):
            tokens = tokenizer(
                texts[start:start + 128], padding=True, truncation=True,
                max_length=512, return_tensors="pt",
            ).to(device)
            with torch.no_grad():
                hidden = model(**tokens).last_hidden_state
                mask = tokens["attention_mask"].unsqueeze(-1)
                vectors = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
                vectors = torch.nn.functional.normalize(vectors, dim=1)
            batches.append(vectors.cpu().numpy())
        return np.concatenate(batches).astype(np.float32)


def similarity_scores(
    rows: list[dict[str, Any]], groups: dict[str, list[int]],
    args: argparse.Namespace, indices_field: str | None = None,
) -> tuple[dict[int, float], dict[str, float]]:
    label_field = indices_field or args.indices_field
    texts = []
    valid_indexes = []
    for index, row in enumerate(rows):
        indices = row.get(label_field, [])
        if isinstance(indices, list) and indices:
            segments = [str(value) for value in row["segments"]]
            separator = " " if args.language == "english" else ""
            texts.append(separator.join(
                segments[int(value)] for value in sorted(set(indices))
            ))
            valid_indexes.append(index)
    if not texts:
        return {}, {}
    vectors = encode_texts(texts, args.embedding_model, args.device)
    by_index = {index: vectors[position] for position, index in enumerate(valid_indexes)}
    scores: dict[int, float] = {}
    group_means: dict[str, float] = {}
    for id_set, indexes in groups.items():
        available = [index for index in indexes if index in by_index]
        if len(available) < 2:
            for index in available:
                scores[index] = 1.0
            group_means[id_set] = 1.0
            continue
        matrix = np.stack([by_index[index] for index in available])
        pairwise = matrix @ matrix.T
        values = (pairwise.sum(axis=1) - 1.0) / (len(available) - 1)
        for index, value in zip(available, values):
            scores[index] = float(value)
        group_means[id_set] = float(values.mean())
    return scores, group_means


def contrastive_similarity_scores(
    rows: list[dict[str, Any]], groups: dict[str, list[int]],
    args: argparse.Namespace,
) -> tuple[
    dict[int, float], dict[str, float], dict[str, float],
    dict[str, float], dict[str, list[tuple[str, float]]],
]:
    """Compute same-group scores and closest different-group centroid scores."""
    texts: list[str] = []
    valid_indexes: list[int] = []
    for index, row in enumerate(rows):
        if row_id_set(row, args) not in groups:
            continue
        indices = row.get(args.indices_field, [])
        if isinstance(indices, list) and indices:
            segments = [str(value) for value in row["segments"]]
            separator = " " if args.language == "english" else ""
            texts.append(separator.join(
                segments[int(value)] for value in sorted(set(indices))
            ))
            valid_indexes.append(index)
    if not texts:
        return {}, {}, {}, {}, {}

    vectors = encode_texts(texts, args.embedding_model, args.device)
    by_index = {index: vectors[pos] for pos, index in enumerate(valid_indexes)}
    same_scores: dict[int, float] = {}
    group_means: dict[str, float] = {}
    centroids: dict[str, np.ndarray] = {}
    for id_set, indexes in groups.items():
        available = [index for index in indexes if index in by_index]
        if not available:
            continue
        matrix = np.stack([by_index[index] for index in available])
        if len(available) == 1:
            same_scores[available[0]] = 1.0
            group_means[id_set] = 1.0
        else:
            pairwise = matrix @ matrix.T
            values = (pairwise.sum(axis=1) - 1.0) / (len(available) - 1)
            for index, value in zip(available, values):
                same_scores[index] = float(value)
            group_means[id_set] = float(values.mean())
        center = matrix.mean(axis=0)
        norm = float(np.linalg.norm(center))
        if norm > 0:
            centroids[id_set] = center / norm

    negative_scores: dict[str, float] = {}
    margins: dict[str, float] = {}
    hard_negatives: dict[str, list[tuple[str, float]]] = {}
    for id_set, center in centroids.items():
        ranked = sorted(
            (
                (other_id, float(center @ other_center))
                for other_id, other_center in centroids.items()
                if other_id != id_set
            ),
            key=lambda item: item[1],
            reverse=True,
        )
        if not ranked:
            continue
        hard_negatives[id_set] = ranked[:args.hard_negative_count]
        negative_scores[id_set] = ranked[0][1]
        margins[id_set] = group_means[id_set] - ranked[0][1]
    return same_scores, group_means, negative_scores, margins, hard_negatives


def hard_negative_payloads(
    rows: list[dict[str, Any]], groups: dict[str, list[int]],
    prototypes: dict[str, dict[str, Any]], ranked: list[tuple[str, float]],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for id_set, similarity in ranked:
        examples: list[list[str]] = []
        seen: set[tuple[str, ...]] = set()
        for index in groups[id_set]:
            keywords = tuple(str(value) for value in rows[index].get(args.keywords_field, []))
            if keywords and keywords not in seen:
                seen.add(keywords)
                examples.append(list(keywords))
            if len(examples) >= args.reference_samples:
                break
        prototype = prototypes.get(id_set, {})
        result.append({
            "id_set": id_set,
            "centroid_similarity": similarity,
            "intent": prototype.get("intent", ""),
            "concepts": prototype.get("concepts", []),
            "keyword_examples": examples,
        })
    return result


def write_output(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    # On Windows, antivirus/indexers/editors can briefly hold the destination
    # open and make an otherwise valid atomic replace fail with WinError 5.
    # Retry the replace without rewriting or discarding the completed temp file.
    last_error: PermissionError | None = None
    for attempt in range(8):
        try:
            temporary.replace(path)
            return
        except PermissionError as exc:
            last_error = exc
            if attempt < 7:
                time.sleep(min(0.25 * (2 ** attempt), 2.0))
    raise PermissionError(
        f"could not replace output after 8 attempts; close any program viewing "
        f"{path} and rerun. Completed temporary output remains at {temporary}"
    ) from last_error


def main() -> None:
    args = parse_args()
    if args.language == "english":
        prototype_system = ENGLISH_PROTOTYPE_SYSTEM
        label_system = ENGLISH_LABEL_SYSTEM
        revision_system = ENGLISH_REVISION_SYSTEM
    else:
        prototype_system = PROTOTYPE_SYSTEM
        label_system = LABEL_SYSTEM
        revision_system = REVISION_SYSTEM
    if not args.input.is_file():
        raise FileNotFoundError(args.input)
    if args.input.resolve() == args.output.resolve():
        raise ValueError("--output must differ from --input")
    if not args.api_key.strip():
        raise ValueError("provide --api-key or set OPENAI_API_KEY")
    if not args.skip_similarity_audit and not args.embedding_model:
        raise ValueError("--embedding-model is required unless --skip-similarity-audit is used")
    if not 1 <= args.min_keywords <= args.max_keywords:
        raise ValueError("invalid keyword bounds")
    if not 0.0 <= args.similarity_threshold <= 1.0:
        raise ValueError("--similarity-threshold must be in [0, 1]")
    if not 0.0 <= args.negative_margin_threshold <= 2.0:
        raise ValueError("--negative-margin-threshold must be in [0, 2]")
    if args.hard_negative_count < 1:
        raise ValueError("--hard-negative-count must be >= 1")

    rows = read_jsonl(args.input)
    groups: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        if not isinstance(row.get("segments"), list) or not row["segments"]:
            raise ValueError(f"row {index + 1}: missing non-empty segments")
        groups[row_id_set(row, args)].append(index)
    requested_idsets = {
        value.strip() for value in args.only_idsets.split(",") if value.strip()
    }
    if requested_idsets:
        missing = requested_idsets - set(groups)
        if missing:
            raise ValueError(f"--only-idsets not found in input: {sorted(missing)}")
        target_groups = {
            id_set: indexes for id_set, indexes in groups.items()
            if id_set in requested_idsets
        }
    else:
        target_groups = dict(groups)

    cache = load_cache(args.cache)
    client = APIClient(args)
    api_calls = 0
    args.cache.parent.mkdir(parents=True, exist_ok=True)

    def cached_call(kind: str, system: str, payload: dict[str, Any]) -> dict[str, Any] | None:
        nonlocal api_calls
        key = digest(f"{args.language}:{kind}", args.model, payload)
        if key in cache:
            return cache[key]["result"]
        if args.max_api_calls and api_calls >= args.max_api_calls:
            return None
        result = client.call(system, payload, args.retries)
        record = {
            "cache_key": key,
            "kind": kind,
            "model": args.model,
            "payload": payload,
            "result": result,
        }
        with args.cache.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        cache[key] = record
        api_calls += 1
        if api_calls % 20 == 0:
            print(f"api_calls={api_calls}")
        return result

    prototypes: dict[str, dict[str, Any]] = {}
    for id_set, indexes in tqdm(
        target_groups.items(),
        total=len(target_groups),
        desc="Prototypes",
        unit="idset",
        dynamic_ncols=True,
    ):
        if len(indexes) == 1 and args.language == "chinese":
            source_indices, source_keywords = source_label(rows[indexes[0]], args)
            rows[indexes[0]][args.indices_field] = source_indices
            rows[indexes[0]][args.keywords_field] = source_keywords
            rows[indexes[0]]["llm_idset_label_source"] = "singleton_copy"
            continue
        sample_indexes = spread_sample(indexes, args.prototype_samples)
        payload = {
            "id_set": id_set,
            "group_size": len(indexes),
            "samples": [
                prototype_sample_payload(rows[index], args)
                for index in sample_indexes
            ],
        }
        result = cached_call("prototype", prototype_system, payload)
        if result is None:
            continue
        intent = str(result.get("intent", "")).strip()
        concepts = result.get("concepts")
        if not intent or not isinstance(concepts, list) or not concepts:
            raise ValueError(f"invalid prototype response for id_set={id_set}: {result}")
        prototypes[id_set] = {
            "intent": intent,
            "concepts": [str(value).strip() for value in concepts if str(value).strip()],
        }

    initial_total = sum(
        len(indexes) for id_set, indexes in target_groups.items()
        if not (len(indexes) == 1 and args.language == "chinese")
        and id_set in prototypes
    )
    with tqdm(
        total=initial_total,
        desc="Initial labels",
        unit="prompt",
        dynamic_ncols=True,
    ) as progress:
        for id_set, indexes in target_groups.items():
            if (len(indexes) == 1 and args.language == "chinese") or id_set not in prototypes:
                continue
            prototype = prototypes[id_set]
            progress.set_postfix_str(f"idset={id_set}", refresh=False)
            for index in indexes:
                row = rows[index]
                payload = label_payload(
                    row, prototype,
                    references_for_group(rows, indexes, args, exclude=index), args,
                )
                result = cached_call("initial_label", label_system, payload)
                if result is not None:
                    segments = [str(value) for value in row["segments"]]
                    indices = validate_indices(
                        result.get("indices"), len(segments),
                        min(args.min_keywords, len(segments)), args.max_keywords,
                    )
                    row[args.indices_field] = indices
                    row[args.keywords_field] = [segments[value] for value in indices]
                    row["llm_idset_label_source"] = "group_initial"
                progress.update(1)
            write_output(args.output, rows)

    for revision_round in range(
        1, (0 if args.skip_similarity_audit else args.revision_rounds) + 1
    ):
        (
            scores, group_means, negative_scores, margins, hard_negatives,
        ) = contrastive_similarity_scores(rows, target_groups, args)
        low_same_indexes = {
            index for id_set, indexes in target_groups.items() if len(indexes) > 1
            for index in indexes
            if index in scores and scores[index] < args.similarity_threshold
            and id_set in prototypes
        }
        low_margin_groups = {
            id_set for id_set, margin in margins.items()
            if args.negative_margin_threshold > 0
            and margin < args.negative_margin_threshold
            and id_set in prototypes
        }
        low_margin_indexes = {
            index for id_set in low_margin_groups
            for index in target_groups[id_set]
            if rows[index].get(args.indices_field)
        }
        low_indexes = sorted(low_same_indexes | low_margin_indexes)
        print(
            f"revision_round={revision_round} "
            f"low_same_similarity={len(low_same_indexes)} "
            f"low_margin_groups={len(low_margin_groups)} "
            f"revision_prompts={len(low_indexes)} "
            f"same_threshold={args.similarity_threshold} "
            f"margin_threshold={args.negative_margin_threshold}"
        )
        if not low_indexes:
            break
        for index in tqdm(
            low_indexes,
            desc=f"Revision {revision_round}",
            unit="prompt",
            dynamic_ncols=True,
        ):
            row = rows[index]
            id_set = row_id_set(row, args)
            indexes = groups[id_set]
            previous = [str(value) for value in row.get(args.keywords_field, [])]
            payload = label_payload(
                row, prototypes[id_set],
                references_for_group(rows, indexes, args, exclude=index, scores=scores),
                args, previous=previous, similarity=scores[index],
                hard_negatives=hard_negative_payloads(
                    rows, target_groups, prototypes,
                    hard_negatives.get(id_set, []), args,
                ),
                negative_similarity=negative_scores.get(id_set),
                contrastive_margin=margins.get(id_set),
            )
            result = cached_call(
                f"revision_{revision_round}", revision_system, payload
            )
            if result is None:
                continue
            segments = [str(value) for value in row["segments"]]
            indices = validate_indices(
                result.get("indices"), len(segments),
                min(args.min_keywords, len(segments)), args.max_keywords,
            )
            row[args.indices_field] = indices
            row[args.keywords_field] = [segments[value] for value in indices]
            row["llm_idset_label_source"] = f"group_revision_{revision_round}"
        write_output(args.output, rows)

    if args.skip_similarity_audit:
        scores: dict[int, float] = {}
        group_means: dict[str, float] = {}
        negative_scores: dict[str, float] = {}
        margins: dict[str, float] = {}
        hard_negatives: dict[str, list[tuple[str, float]]] = {}
        source_scores: dict[int, float] = {}
        source_group_means: dict[str, float] = {}
    else:
        (
            scores, group_means, negative_scores, margins, hard_negatives,
        ) = contrastive_similarity_scores(rows, target_groups, args)
        source_scores, source_group_means = similarity_scores(
            rows, target_groups, args, indices_field=args.source_indices_field
        )
    args.audit.parent.mkdir(parents=True, exist_ok=True)
    with args.audit.open("w", encoding="utf-8", newline="\n") as handle:
        for index, row in enumerate(rows):
            id_set = row_id_set(row, args)
            if id_set not in target_groups:
                continue
            record = {
                "row_index": index,
                "prompt_key": row_identity(row, index),
                "id_set": id_set,
                "id_set_size": len(groups[id_set]),
                "keywords": row.get(args.keywords_field, []),
                "source_mean_same_idset_similarity": source_scores.get(index),
                "mean_same_idset_similarity": scores.get(index),
                "similarity_improvement": (
                    scores[index] - source_scores[index]
                    if index in scores and index in source_scores else None
                ),
                "source_id_set_mean_pairwise_similarity": source_group_means.get(id_set),
                "id_set_mean_pairwise_similarity": group_means.get(id_set),
                "closest_other_id_set": (
                    hard_negatives[id_set][0][0]
                    if hard_negatives.get(id_set) else None
                ),
                "closest_other_id_set_similarity": negative_scores.get(id_set),
                "same_minus_other_margin": margins.get(id_set),
                "hard_negative_id_sets": [
                    {"id_set": other_id, "similarity": similarity}
                    for other_id, similarity in hard_negatives.get(id_set, [])
                ],
                "label_source": row.get("llm_idset_label_source", "unresolved"),
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    write_output(args.output, rows)
    target_indexes = [index for indexes in target_groups.values() for index in indexes]
    unresolved = sum(not rows[index].get(args.indices_field) for index in target_indexes)
    low = sum(
        score < args.similarity_threshold
        for index, score in scores.items()
        if len(target_groups[row_id_set(rows[index], args)]) > 1
    )
    low_margin_groups = sum(
        margin < args.negative_margin_threshold
        for margin in margins.values()
    ) if args.negative_margin_threshold > 0 else 0
    print(
        f"rows={len(rows)} target_rows={len(target_indexes)} "
        f"target_id_sets={len(target_groups)} api_calls_this_run={api_calls}"
    )
    print(
        f"unresolved={unresolved} low_similarity_after_revision={low} "
        f"low_margin_groups_after_revision={low_margin_groups}"
    )
    print(f"output={args.output}")
    print(f"audit={args.audit}")


if __name__ == "__main__":
    main()
