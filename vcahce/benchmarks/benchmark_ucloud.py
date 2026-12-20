"""Run the vCache benchmark on the labeled UCloud customer-service dataset.

The UCloud CSV already contains the three fields needed for an offline semantic
cache benchmark:

* ``prompt``: contextualized customer question
* ``response``: ground-truth customer-service answer
* ``ID_Set``: reusable-answer class used to judge cache-hit correctness

Embeddings are computed by vCache at runtime, while responses are read directly
from the CSV, so this entry point does not invoke an LLM for cache misses.
"""

from __future__ import annotations

import argparse
from collections import Counter, OrderedDict, defaultdict
import csv
import json
import math
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import torch



if __package__:
    from .selector_tokenizer import benchmark_segmenter, configure_selector_filter, training_segmenter
else:
    from selector_tokenizer import benchmark_segmenter, configure_selector_filter, training_segmenter


BENCHMARKS_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = BENCHMARKS_DIR.parents[3]
DEFAULT_DATASET = (
    WORKSPACE_DIR
    / "Ucloud"
    / "semcache(1)"
    / "semcache"
    / "ucloud"
    / "ucloud_labeled_desensitized.csv"
)
REQUIRED_COLUMNS = {"prompt", "ID_Set"}
RESPONSE_COLUMN_CANDIDATES = (
    "response", "label", "response_llama_3_8b", "ID_Set"
)
DEFAULT_CHINESE_EMBEDDING_MODEL = Path(
    "/data2/zhengzishan/models/chinese-modernbert-large-wwm"
)


class HardNegativeSampler:
    """Pickle compatibility shim for checkpoints from experiment-local trainers.

    The selector checkpoint stores the training environment, including a
    dynamically injected hard-negative sampler. Inference only reads the
    selector weights, but torch must resolve this class while unpickling.
    """

    pass


# Checkpoints from local training wrappers contain globals named either
# ``__main__.HardNegativeSampler`` or
# ``benchmarks.benchmark_ucloud.HardNegativeSampler``. Make the shim
# available under both names whether this module is run with ``-m`` or imported.
_benchmark_module = sys.modules[__name__]
_main_module = sys.modules.get("__main__")
if _main_module is not None:
    setattr(_main_module, "HardNegativeSampler", HardNegativeSampler)
sys.modules.setdefault("benchmarks.benchmark_ucloud", _benchmark_module)


class JevSimilarityScorer:
    """Use Jev to score cache-relevant semantic similarity between prompts."""

    def __init__(
        self,
        *,
        api_key: str,
        endpoint: str,
        model: str,
        timeout: float,
        retries: int,
        fail_open: bool,
        send_model: bool = True,
    ):
        self.api_key = api_key
        self.endpoint = endpoint
        self.model = model
        self.timeout = float(timeout)
        self.retries = int(retries)
        self.fail_open = bool(fail_open)
        self.send_model = bool(send_model)
        self.cache = {}
        self.stats = Counter()

    @staticmethod
    def _extract_score(payload: dict) -> float:
        answer = payload["answers"]["semantic_match"]
        value = answer["noul"] if isinstance(answer, dict) else answer
        if isinstance(value, dict):
            for key in ("probability", "score", "true"):
                if key in value:
                    value = value[key]
                    break
        return float(value)

    def score(self, *, cached_query: str, new_query: str) -> dict:
        key = (str(cached_query), str(new_query))
        if key in self.cache:
            self.stats["cache_hits"] += 1
            return {**self.cache[key], "decision_cache_hit": True}

        body = {
            "state": {
                "cached_query": str(cached_query),
                "new_query": str(new_query),
            },
            "questions": {
                "semantic_match": {
                    "type": "noul",
                    "instructions": (
                        "Do `cached_query` and `new_query` express the same "
                        "cache-relevant request?"
                    ),
                    "criteria": {
                        "true": (
                            "The two queries request the same information or operation "
                            "under the same material entities, values, conditions, and scope"
                        ),
                        "false": (
                            "The queries differ in requested information or operation, "
                            "material entity, value, condition, scope, or intent"
                        ),
                    },
                }
            },
        }
        # A self-hosted OpenJev server already selects its model at startup and
        # accepts System One requests without a model field. Hosted TypeSafe /
        # DigitalOcean endpoints require the model field.
        if self.send_model:
            body["model"] = self.model
        encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
        last_error = None
        started = time.perf_counter()
        for attempt in range(self.retries + 1):
            headers = {"Content-Type": "application/json"}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            request = urllib.request.Request(
                self.endpoint,
                data=encoded,
                headers=headers,
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                score = self._extract_score(payload)
                if not math.isfinite(score) or not 0.0 <= score <= 1.0:
                    raise ValueError(
                        f"Jev returned an invalid Noul probability: {score!r}"
                    )
                result = {
                    "score": score,
                    "error": None,
                    "attempts": attempt + 1,
                    "latency_ms": (time.perf_counter() - started) * 1000.0,
                    "decision_cache_hit": False,
                }
                self.stats["api_calls"] += 1
                self.stats["scores_returned"] += 1
                self.cache[key] = result
                return result
            except Exception as error:
                last_error = error
                self.stats["api_calls"] += 1
                if attempt < self.retries:
                    time.sleep(min(2.0 ** attempt, 4.0))

        self.stats["errors"] += 1
        result = {
            "score": None,
            "error": f"{type(last_error).__name__}: {last_error}",
            "attempts": self.retries + 1,
            "latency_ms": (time.perf_counter() - started) * 1000.0,
            "decision_cache_hit": False,
        }
        return result


class KeySegmentSelectorEmbeddingEngine:
    """vCache embedding engine using the trained word selector before BGE encoding."""

    def __init__(
        self, inner_engine, checkpoint_path: Path, max_k: int = 0, min_k: int = 1,
        remove_stopwords: bool = False, require_question_keyword: bool = False,
        similarity_mode: str = "concatenated_cosine",
        history_only_with_api_question_keywords: bool = False,
        api_question_keywords_by_prompt: dict[str, list[str]] | None = None,
        direct_concat_selected_keywords: bool = False,
        space_concat_selected_keywords: bool = False,
        selector_mode: str = "auto",
        word_tokenizer: str | None = None,
        distinct_words: bool = False,
        filter_profile: str = "standard",
    ):
        import torch
        import torch.nn.functional as F

        self._torch = torch
        self._F = F
        self._inner_engine = inner_engine
        self._distinct_words = distinct_words
        base = getattr(inner_engine, "embedding_model", None)
        if base is None:
            base = getattr(getattr(inner_engine, "_inner_engine", None), "embedding_model", None)
        if base is None:
            raise RuntimeError("Key selector requires the underlying BGE embedding model")
        self._base = base
        # In the server layout, vcahce and rl-key-segment-selection are siblings:
        #   /home/.../Semantic_Caching_MVR/vcahce/
        #   /home/.../Semantic_Caching_MVR/rl-key-segment-selection/
        selector_candidates = []
        configured_selector_dir = os.environ.get("KEY_SELECTOR_SOURCE_DIR", "").strip()
        if configured_selector_dir:
            selector_candidates.append(Path(configured_selector_dir).expanduser())
        selector_candidates.extend([
            Path(__file__).resolve().parents[2] / "rl-key-segment-selection_multibackbone",
            Path(__file__).resolve().parents[2] / "rl-key-segment-selection",
            Path(__file__).resolve().parents[2]
            / "semcache"
            / "ucloud"
            / "rl-key-segment-selection_multibackbone",
            Path(__file__).resolve().parents[2]
            / "semcache"
            / "ucloud"
            / "rl-key-segment-selection",
            Path(__file__).resolve().parents[3] / "Ucloud" / "MVR-Cache" / "rl-key-segment-selection_multibackbone",
            Path(__file__).resolve().parents[3] / "Ucloud" / "MVR-Cache" / "rl-key-segment-selection",
        ])
        selector_dir = next((path for path in selector_candidates if path.is_dir()), selector_candidates[0])
        if not selector_dir.is_dir():
            raise FileNotFoundError(
                "Key selector source directory not found. Checked: "
                + ", ".join(str(path) for path in selector_candidates)
            )
        # RL4CO/Lightning checkpoints may contain pickled references to modules
        # such as KeySegmentEnv, KeySegmentPolicy, etc.  When this benchmark is
        # launched from vcahce/benchmarks, that sibling source directory is not
        # on sys.path, so torch.load would fail with:
        #   ModuleNotFoundError: No module named 'KeySegmentEnv'
        selector_dir_str = str(selector_dir)
        if selector_dir_str not in sys.path:
            sys.path.insert(0, selector_dir_str)
        import importlib.util
        policy_path = selector_dir / "model.py"
        policy_spec = importlib.util.spec_from_file_location("ucloud_key_selector_policy", policy_path)
        if policy_spec is None or policy_spec.loader is None:
            raise ImportError(f"Cannot load selector model from {policy_path}")
        policy_module = importlib.util.module_from_spec(policy_spec)
        sys.modules["ucloud_key_selector_policy"] = policy_module
        policy_spec.loader.exec_module(policy_module)
        SegmentPointerPolicy = policy_module.SegmentPointerPolicy
        # Older selector source trees only contain the original keyword
        # pointer.  Keep them usable for SFT/keyword checkpoints; require the
        # newer class lazily only when the checkpoint is actually start_end.
        StartEndSegmentPointerPolicy = getattr(
            policy_module, "StartEndSegmentPointerPolicy", None
        )
        seg_path = selector_dir / "segment_prompts.py"
        spec = importlib.util.spec_from_file_location("key_selector_segment_prompts", seg_path)
        segment_module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(segment_module)
        self._segment_prompt = (
            benchmark_segmenter(segment_module) if filter_profile == "standard"
            else training_segmenter(segment_module, filter_profile)
        )
        self._filter_profile = filter_profile
        self._selector_stopwords = set(
            getattr(segment_module, "KEY_SEGMENT_STOPWORDS", set())
        )
        self._segmenter_source = str(seg_path)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        saved_args = checkpoint.get("args", {}) if isinstance(checkpoint, dict) else {}
        if not isinstance(saved_args, dict):
            saved_args = vars(saved_args) if hasattr(saved_args, "__dict__") else {}
        selector_config = (
            checkpoint.get("selector_config", {}) if isinstance(checkpoint, dict) else {}
        )
        architecture = str(
            selector_config.get("architecture", "native_transformer")
        )
        backbone_model = selector_config.get("backbone_model")
        train_backbone = bool(selector_config.get("train_backbone", False))
        lora_rank = int(selector_config.get("lora_rank", 0))
        lora_alpha = float(selector_config.get("lora_alpha", 16.0))
        lora_dropout = float(selector_config.get("lora_dropout", 0.05))
        lora_targets = tuple(selector_config.get(
            "lora_targets", ["q_proj", "k_proj", "v_proj", "o_proj"]
        ))
        embedding_dim = int(getattr(self._base.model.config, "hidden_size"))
        selector_state = None
        if isinstance(checkpoint, dict) and "selector_state_dict" in checkpoint:
            # Teacher-forcing SFT checkpoint produced by
            # train_key_segment_selector_teacher_forcing.py.  Its trainable
            # module is the same SegmentPointerPolicy used by vCache; only the
            # outer checkpoint field name differs from the RL trainers.
            selector_state = checkpoint["selector_state_dict"]
            self._max_k = (
                int(max_k) if max_k > 0 else int(saved_args.get("max_k", 0) or 0)
            )
            hidden = int(saved_args.get("hidden_dim", 256))
            layers = int(saved_args.get("encoder_layers", 2))
            heads = int(saved_args.get("attention_heads", 4))
        elif isinstance(checkpoint, dict) and "policy_state_dict" in checkpoint:
            selector_state = checkpoint["policy_state_dict"]
            self._max_k = int(max_k) if max_k > 0 else int(saved_args.get("max_k", 0))
            hidden = int(saved_args.get("hidden_dim", 256))
            layers = int(saved_args.get("encoder_layers", 2))
            heads = int(saved_args.get("attention_heads", 4))
        elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            # New RL4CO/Lightning checkpoint.  It stores the whole Lightning
            # module state, where the actual selector is under "policy.selector.".
            full_state = checkpoint["state_dict"]
            selector_state = {
                key.removeprefix("policy.selector."): value
                for key, value in full_state.items()
                if key.startswith("policy.selector.")
            }
            if not selector_state:
                raise KeyError(
                    "No policy.selector.* weights found in RL4CO checkpoint: "
                    f"{checkpoint_path}"
                )
            project_weight = selector_state.get("project.weight")
            hidden = int(project_weight.shape[0]) if project_weight is not None else 256
            layer_ids = []
            for key in selector_state:
                match = re.match(r"contextualizer\.layers\.(\d+)\.", key)
                if match:
                    layer_ids.append(int(match.group(1)))
            layers = max(layer_ids) + 1 if layer_ids else 2
            heads = int(saved_args.get("attention_heads", 4))
            # RL4CO checkpoints do not currently persist CLI args in the same
            # shape as the old hand-written trainer.  If the user passes
            # --key-selector-max-k it wins; otherwise default to the variable
            # selector mode used by the model.
            self._max_k = int(max_k) if max_k > 0 else int(saved_args.get("max_k", 0))
        else:
            raise KeyError(
                "Unsupported key selector checkpoint format. Expected either "
                "SFT 'selector_state_dict', RL 'policy_state_dict', or "
                "Lightning 'state_dict'."
            )
        hidden = int(selector_config.get("hidden_dim", hidden))
        layers = int(selector_config.get("encoder_layers", layers))
        heads = int(selector_config.get("attention_heads", heads))
        checkpoint_mode = str(selector_config.get("mode", "")).strip().lower()
        if not checkpoint_mode:
            checkpoint_mode = (
                "start_end"
                if any(key.startswith("end_key.") for key in selector_state)
                else "keywords"
            )
        requested_mode = str(selector_mode).strip().lower()
        if requested_mode not in {"auto", "keywords", "start_end"}:
            raise ValueError(f"Unsupported key selector mode: {selector_mode}")
        if requested_mode != "auto" and requested_mode != checkpoint_mode:
            raise ValueError(
                f"Requested selector mode {requested_mode!r} conflicts with "
                f"checkpoint mode {checkpoint_mode!r}"
            )
        self._selector_mode = checkpoint_mode
        self._word_tokenizer = word_tokenizer
        if int(max_k) <= 0:
            self._max_k = int(selector_config.get("max_k", self._max_k))
        if checkpoint_mode == "start_end" and StartEndSegmentPointerPolicy is None:
            raise RuntimeError(
                "This checkpoint uses selector mode 'start_end', but the resolved "
                f"selector source {policy_path} does not define "
                "StartEndSegmentPointerPolicy. Update model.py or set "
                "KEY_SELECTOR_SOURCE_DIR to the updated selector directory."
            )
        policy_cls = (
            StartEndSegmentPointerPolicy
            if checkpoint_mode == "start_end"
            else SegmentPointerPolicy
        )
        self._policy = policy_cls(
            embedding_dim,
            hidden,
            layers,
            heads,
            architecture=architecture,
            backbone_model=backbone_model,
            train_backbone=train_backbone,
            backbone_lora_rank=lora_rank,
            backbone_lora_alpha=lora_alpha,
            backbone_lora_dropout=lora_dropout,
            backbone_lora_targets=lora_targets,
            **(
                {
                    "min_span_length": int(
                        selector_config.get("min_span_length", 1)
                    ),
                    "allow_overlapping_spans": bool(
                        selector_config.get("allow_overlapping_spans", False)
                    ),
                }
                if checkpoint_mode == "start_end"
                else {}
            ),
        )
        missing, unexpected = self._policy.load_state_dict(
            selector_state,
            strict=not (architecture == "hf_transformer" and not train_backbone),
        )
        invalid_missing = [
            key for key in missing if not key.startswith("contextualizer.")
        ]
        if invalid_missing or unexpected:
            raise RuntimeError(
                "Selector checkpoint/model mismatch: "
                f"missing={invalid_missing}, unexpected={list(unexpected)}"
            )
        device = next(self._base.model.parameters()).device
        self._policy.to(device).eval()
        self._device = device
        self._min_k = max(1, int(min_k))
        self._remove_stopwords = bool(remove_stopwords)
        self._require_question_keyword = bool(require_question_keyword)
        self._similarity_mode = str(similarity_mode)
        self._max_segment_length = int(selector_config.get("max_segment_length", 128))
        self._history_only_with_api_question_keywords = bool(
            history_only_with_api_question_keywords
        )
        self._api_question_keywords_by_prompt = api_question_keywords_by_prompt or {}
        if direct_concat_selected_keywords and space_concat_selected_keywords:
            raise ValueError(
                "Direct and space-separated keyword concatenation are mutually exclusive"
            )
        self._selected_text_separator = (
            "" if direct_concat_selected_keywords
            else (
                " "
                if space_concat_selected_keywords or self._selector_mode == "start_end"
                else "\n"
            )
        )
        if self._similarity_mode not in {"concatenated_cosine", "maxsim"}:
            raise ValueError(f"Unsupported selector similarity mode: {self._similarity_mode}")
        self._cache = OrderedDict()
        self._selected_keywords = {}

    @torch.no_grad()
    def _encode(self, texts: list[str], *, max_length=None):
        options = {"max_length": max_length} if max_length is not None else {}
        inputs = self._base.tokenizer(texts, padding=True, truncation=True, return_tensors="pt", **options)
        inputs = {key: value.to(self._device) for key, value in inputs.items()}
        output = self._base.model(**inputs).last_hidden_state
        mask = inputs["attention_mask"].unsqueeze(-1).to(output.dtype)
        pooled = (output * mask).sum(1) / mask.sum(1).clamp_min(1.0)
        return self._F.normalize(pooled.float(), dim=-1)

    def get_embedding(self, prompt: str) -> list[float]:
        """Return the original BGE vector used for coarse ANN retrieval."""
        return self._base_embedding(prompt).tolist()

    def _base_embedding(self, prompt: str):
        key = "__base__" + str(prompt or "")
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        embedding = self._encode([str(prompt or "")])[0].detach().cpu().numpy().astype(np.float32)
        self._cache[key] = embedding
        return embedding

    def _join_selected_keywords(self, keywords: list[str]) -> str:
        return self._selected_text_separator.join(str(word) for word in keywords)

    def get_selected_embedding(self, prompt: str) -> list[float]:
        """Select words, concatenate them, and return the refined BGE vector."""
        key = str(prompt or "")
        cache_key = "__selected__" + key
        cached = self._cache.get(cache_key)
        if cached is not None:
            self._cache.move_to_end(cache_key)
            return cached.tolist()
        self._select_keywords(key)
        selected_text = self._selected_keywords[key]["selected_text"]
        embedding = (self._encode([selected_text])[0].detach().cpu().numpy().astype(np.float32)
                     if selected_text else self._base_embedding(key))
        self._cache[cache_key] = embedding
        while len(self._cache) > 100_000:
            self._cache.popitem(last=False)
        return embedding.tolist()

    def _encode_candidates(self, texts):
        if self._similarity_mode == "maxsim":
            return self._encode(texts, max_length=self._max_segment_length)
        return self._encode(texts)

    def _select_keywords(self, key: str):
        selector_input, api_question_keywords, selection_scope = self._selector_input(key)
        # At inference time do not inject [历史]/[当前问题] prefixes into the
        # selector input or into the re-encoded concatenated text.
        segments = self._segment_prompt(
            selector_input, granularity="word",
            word_tokenizer=self._word_tokenizer or ("jieba" if re.search(r"[\u3400-\u9fff]", selector_input) else "spacy"),
            keep_section=False,
            remove_stopwords=self._remove_stopwords,
        )
        # Defense in depth: filter once more in the benchmark adapter. This
        # prevents stale JSON/candidate data or module-import ambiguity from
        # allowing obvious stopwords (e.g. 吗) into selector actions.
        if self._remove_stopwords:
            segments = [
                segment for segment in segments
                if segment.strip() not in self._selector_stopwords
            ]
        segments = [segment.strip() for segment in segments if segment.strip()]
        if not segments:
            # A query containing only stopwords has no selectable keyword.
            # Use its ordinary BGE embedding without reintroducing filtered
            # words into the selector candidates or audit output.
            selected_text = self._join_selected_keywords(api_question_keywords)
            self._selected_keywords[key] = {
                "all_segments": [], "selected_indices": [],
                "selected_keywords": api_question_keywords,
                "selected_spans": [],
                "selected_text": selected_text,
                "api_question_keywords": api_question_keywords,
                "selection_scope": selection_scope,
                "stopword_filter_enabled": self._remove_stopwords or self._filter_profile != "standard",
                "segmenter_source": self._segmenter_source,
                "selector_mode": self._selector_mode,
            }
            return
        if os.environ.get("KEY_SELECTOR_LONG_CANDIDATES") == "1":
            word_embeddings = self._torch.cat([
                self._encode_candidates(segments[start:start + 256])
                for start in range(0, len(segments), 256)
            ]).unsqueeze(0)
        else:
            word_embeddings = self._encode_candidates(segments).unsqueeze(0)
        valid = self._torch.ones(1, len(segments), dtype=self._torch.bool, device=self._device)
        distinct_options = {}
        if self._distinct_words:
            if self._selector_mode != "keywords" or self._require_question_keyword:
                raise ValueError("Distinct-word decoding currently supports unconstrained keyword selection")
            groups = {}
            group_ids = [
                groups.setdefault(segment.strip().casefold(), len(groups)) for segment in segments
            ]
            distinct_options["distinct_group_ids"] = self._torch.tensor(
                [group_ids], device=self._device
            )
        selection = self._policy.select(
            word_embeddings,
            valid,
            self._max_k,
            greedy=True,
            min_k=self._min_k,
            required_mask=self._question_mask(selector_input, segments),
            require_one_from_mask=(
                self._require_question_keyword
                and not self._history_only_with_api_question_keywords
            ),
            **distinct_options,
        )
        indices = sorted({int(i) for i, keep in zip(selection.indices[0].tolist(), selection.selected_mask[0].tolist()) if keep})
        selected_keywords = [segments[i] for i in indices] or [segments[0]]
        selected_spans = []
        span_mask = getattr(selection, "span_mask", None)
        span_starts = getattr(selection, "span_starts", None)
        span_ends = getattr(selection, "span_ends", None)
        if span_mask is not None and span_starts is not None and span_ends is not None:
            for start, end, keep in zip(
                span_starts[0].tolist(),
                span_ends[0].tolist(),
                span_mask[0].tolist(),
            ):
                if keep:
                    selected_spans.append({
                        "start": int(start),
                        "end": int(end),
                        "text": " ".join(segments[int(start):int(end)]),
                    })
        if api_question_keywords:
            seen = {str(word).strip() for word in selected_keywords if str(word).strip()}
            for word in api_question_keywords:
                normalized = str(word).strip()
                if normalized and normalized not in seen:
                    selected_keywords.append(normalized)
                    seen.add(normalized)
        selected_text = self._join_selected_keywords(selected_keywords)
        self._selected_keywords[key] = {
            "all_segments": segments,
            "selected_indices": indices,
            "selected_keywords": selected_keywords,
            "selected_spans": selected_spans,
            "selected_text": selected_text,
            "api_question_keywords": api_question_keywords,
            "selection_scope": selection_scope,
            "stopword_filter_enabled": self._remove_stopwords or self._filter_profile != "standard",
            "segmenter_source": self._segmenter_source,
            "selector_mode": self._selector_mode,
        }

    def _question_mask(self, prompt: str, segments: list[str]):
        matches = list(re.finditer(r"\[当前问题\]\s*[:：]\s*", str(prompt), re.I))
        question = str(prompt)[matches[-1].end():] if matches else str(prompt)
        folded = question.casefold()
        flags = [segment.strip().casefold() in folded for segment in segments]
        return self._torch.tensor(
            [flags], dtype=self._torch.bool, device=self._device
        )

    def _selector_input(self, prompt: str) -> tuple[str, list[str], str]:
        if not self._history_only_with_api_question_keywords:
            return prompt, [], "full_prompt"
        question, history = UCloudQDocTimedEmbeddingEngine.split_prompt(prompt)
        if history.strip():
            return (
                history.strip(),
                list(self._api_question_keywords_by_prompt.get(prompt.strip(), [])),
                "history_plus_api_question_keywords",
            )
        return question.strip() or prompt, [], "question_only"

    def get_selected_segment_embeddings(self, prompt: str):
        """Return normalized embeddings for each selected lexical segment."""
        key = str(prompt or "")
        cache_key = "__selected_segments__" + key
        cached = self._cache.get(cache_key)
        if cached is not None:
            self._cache.move_to_end(cache_key)
            return cached
        details = self.get_selection_details(key)
        words = list(details.get("selected_keywords", []) or [])
        if details.get("generated_summary", "").strip():
            words.append(details["generated_summary"])
        if words:
            matrix = self._encode_candidates(words).detach().cpu().numpy().astype(np.float32)
        else:
            matrix = self._base_embedding(key)[None, :]
        self._cache[cache_key] = matrix
        while len(self._cache) > 100_000:
            self._cache.popitem(last=False)
        return matrix

    def selector_similarity(self, query_prompt: str, candidate_prompt: str) -> float:
        if self._similarity_mode == "maxsim":
            query = self.get_selected_segment_embeddings(query_prompt)
            candidate = self.get_selected_segment_embeddings(candidate_prompt)
            pairwise = query @ candidate.T
            return float(0.5 * (pairwise.max(axis=1).mean() + pairwise.max(axis=0).mean()))
        query = np.asarray(self.get_selected_embedding(query_prompt), dtype=np.float32)
        candidate = np.asarray(self.get_selected_embedding(candidate_prompt), dtype=np.float32)
        query /= max(float(np.linalg.norm(query)), 1e-12)
        candidate /= max(float(np.linalg.norm(candidate)), 1e-12)
        return float(np.dot(query, candidate))

    def get_selection_details(self, prompt: str) -> dict:
        key = str(prompt or "")
        if self._similarity_mode == "maxsim":
            if key not in self._selected_keywords:
                self._select_keywords(key)
        else:
            self.get_selected_embedding(prompt)
        return dict(self._selected_keywords.get(key, {}))

    @staticmethod
    def display_keywords(details: dict) -> list[str]:
        # The selector was trained with section prefixes, but audit output should
        # show the actual lexical words only.
        return [re.sub(r"^\[[^\]]+\]\s*", "", str(x)).strip()
                for x in details.get("selected_keywords", [])]

    def display_selected_text(self, details: dict) -> str:
        return self._join_selected_keywords(self.display_keywords(details))


class KeywordGeneratorEmbeddingEngine(KeySegmentSelectorEmbeddingEngine):
    """Use generated keywords for reranking while keeping the coarse BGE index."""

    def __init__(self, inner_engine, args):
        import torch
        import torch.nn.functional as F

        from benchmarks.keyword_generator_loader import load_keyword_generator

        self._torch = torch
        self._F = F
        self._base = getattr(inner_engine, "embedding_model", None)
        if self._base is None:
            self._base = getattr(getattr(inner_engine, "_inner_engine", None), "embedding_model", None)
        if self._base is None:
            raise RuntimeError("Keyword generation requires the underlying BGE model")
        self._device = next(self._base.model.parameters()).device
        self._generator = load_keyword_generator(self._device, args)
        self._similarity_mode = "concatenated_cosine"
        self._selected_text_separator = (
            "" if args.selector_direct_concat_keywords else " " if args.selector_space_concat_keywords else "\n"
        )
        self._cache = OrderedDict()
        self._selected_keywords = {}

    def get_selected_embedding(self, prompt: str) -> list[float]:
        key = str(prompt or "")
        cache_key = "__selected__" + key
        cached = self._cache.get(cache_key)
        if cached is not None:
            self._cache.move_to_end(cache_key)
            return cached.tolist()
        generated, _ = self._generator.generate([key], sample=False)
        result = generated[0]
        selected_text = self._join_selected_keywords(result.keywords)
        embedding = (
            self._encode([selected_text])[0].detach().cpu().numpy().astype(np.float32)
            if result.keywords else self._base_embedding(key)
        )
        self._selected_keywords[key] = {
            "selected_keywords": result.keywords,
            "selected_text": selected_text,
            "selector_mode": "generator",
            "generation_error": result.error,
            "generation_fallback": result.error is not None,
        }
        self._cache[cache_key] = embedding
        self._cache.move_to_end(cache_key)
        while len(self._cache) > 100_000:
            self._cache.popitem(last=False)
        return embedding.tolist()


class KeySelectorRerankPolicy:
    """Factory marker; the concrete subclass is created after benchmark import."""


class UCloudQDocTimedEmbeddingEngine:
    """Encode current question and dialogue history separately.

    Concatenating the independently normalized, square-root-weighted vectors
    makes ordinary cosine search exactly equal to the weighted sum of the two
    cosine similarities.
    """

    CURRENT_MARKER = "[当前问题]:"
    HISTORY_MARKER = "[对话历史]:"
    TOKEN_ONLY_PATTERN = re.compile(r"^(?:\s*\[TOKEN\]\s*)+$", re.IGNORECASE)

    def __init__(
        self,
        inner_engine,
        question_weight: float,
        cache_size: int = 20_000,
        joint_question_history: bool = False,
    ):
        self._inner_engine = inner_engine
        self.question_weight = float(question_weight)
        self.joint_question_history = bool(joint_question_history)
        self._time_sum_s = 0.0
        self._cache_size = int(cache_size)
        self._component_cache: OrderedDict[str, np.ndarray] = OrderedDict()

    @classmethod
    def split_prompt(cls, prompt: str) -> tuple[str, str]:
        text = str(prompt or "").strip()
        if cls.CURRENT_MARKER not in text:
            return text, text
        prefix, question = text.rsplit(cls.CURRENT_MARKER, 1)
        history = prefix.strip()
        if history.startswith(cls.HISTORY_MARKER):
            history = history[len(cls.HISTORY_MARKER):].strip()
        question = question.strip()
        return question or text, history

    @classmethod
    def is_token_only_question(cls, question: str) -> bool:
        """Whether the complete current question contains only [TOKEN]."""
        return bool(cls.TOKEN_ONLY_PATTERN.fullmatch(str(question or "").strip()))

    def reset_timing(self) -> None:
        self._time_sum_s = 0.0

    def get_timing(self) -> float:
        return float(self._time_sum_s)

    def _normalized_embedding(self, text: str) -> np.ndarray:
        key = str(text or "").strip()
        cached = self._component_cache.get(key)
        if cached is not None:
            self._component_cache.move_to_end(key)
            return cached
        vector = np.asarray(self._inner_engine.get_embedding(key), dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vector))
        normalized = vector / norm if norm > 0.0 else vector
        self._component_cache[key] = normalized
        self._component_cache.move_to_end(key)
        while len(self._component_cache) > self._cache_size:
            self._component_cache.popitem(last=False)
        return normalized

    def get_embedding(self, prompt: str) -> list[float]:
        import time

        started = time.time()
        question, history = self.split_prompt(prompt)

        # Optional ablation: encode dialogue history and current question once
        # as one text instead of encoding two components and combining vectors.
        # Keep explicit markers so the encoder can distinguish their roles.
        if self.joint_question_history:
            if history.strip():
                joint_text = (
                    f"{self.HISTORY_MARKER} {history.strip()}\n"
                    f"{self.CURRENT_MARKER} {question.strip()}"
                )
            else:
                joint_text = question.strip()
            combined = self._normalized_embedding(joint_text)
            self._time_sum_s += time.time() - started
            return combined.tolist()

        # [TOKEN] alone contains no business intent. If dialogue history is
        # available, use it as the entire retrieval representation. If it is
        # absent as well, return a zero vector so the sample cannot create a
        # high-confidence semantic-cache hit.
        if self.is_token_only_question(question):
            if not history.strip():
                reference = self._normalized_embedding(question)
                combined = np.zeros(reference.size * 2, dtype=np.float32)
            else:
                history_vector = self._normalized_embedding(history)
                combined = np.concatenate(
                    [np.zeros_like(history_vector), history_vector]
                ).astype(np.float32)
            self._time_sum_s += time.time() - started
            return combined.tolist()

        question_vector = self._normalized_embedding(question)
        # Preserve the previous first-turn behaviour for ordinary questions.
        history_vector = self._normalized_embedding(history or question)
        q_scale = math.sqrt(self.question_weight)
        d_scale = math.sqrt(1.0 - self.question_weight)
        combined = np.concatenate(
            [q_scale * question_vector, d_scale * history_vector]
        ).astype(np.float32)
        self._time_sum_s += time.time() - started
        return combined.tolist()


def _dataset_frame(path: Path):
    import pandas as pd

    suffix = path.suffix.casefold()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".csv":
        return pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    raise ValueError(
        f"Unsupported UCloud dataset format {path.suffix!r}; expected .csv or .parquet"
    )


def _response_column(path: Path) -> str:
    columns = set(_dataset_frame(path).columns)
    for column in RESPONSE_COLUMN_CANDIDATES:
        if column in columns:
            return column
    raise ValueError(
        f"UCloud dataset needs one response/label column from "
        f"{list(RESPONSE_COLUMN_CANDIDATES)}; available columns: {sorted(columns)}"
    )


def _validate_dataset(path: Path) -> int:
    if not path.is_file():
        raise FileNotFoundError(f"UCloud dataset not found: {path}")

    frame = _dataset_frame(path)
    columns = set(frame.columns)
    missing = REQUIRED_COLUMNS - columns
    if missing:
        raise ValueError(
            f"UCloud dataset is missing columns {sorted(missing)}; "
            f"available columns: {sorted(columns)}"
        )
    _response_column(path)

    row_count = len(frame)
    empty_prompt = frame["prompt"].isna() | frame["prompt"].astype(str).str.strip().eq("")
    if empty_prompt.any():
        first_index = int(empty_prompt.to_numpy().nonzero()[0][0])
        raise ValueError(f"Empty prompt at dataset row {first_index + 1}")
    numeric_ids = __import__("pandas").to_numeric(frame["ID_Set"], errors="coerce")
    invalid_id = numeric_ids.isna()
    if invalid_id.any():
        first_index = int(invalid_id.to_numpy().nonzero()[0][0])
        raise ValueError(
            f"Invalid ID_Set at dataset row {first_index + 1}: "
            f"{frame.iloc[first_index]['ID_Set']!r}"
        )

    if row_count == 0:
        raise ValueError(f"UCloud dataset is empty: {path}")
    return row_count


def _parse_keyword_cell(value) -> list[str]:
    text = str(value or "").strip()
    if not text:
        return []
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = [part.strip() for part in re.split(r"[,，\n]+", text) if part.strip()]
    if isinstance(parsed, dict):
        values = []
        for side in ("a", "b"):
            raw = parsed.get(side, [])
            if isinstance(raw, list):
                values.extend(raw)
        parsed = values
    if not isinstance(parsed, list):
        return []
    result = []
    seen = set()
    for item in parsed:
        keyword = str(item or "").strip()
        if keyword and keyword not in seen:
            seen.add(keyword)
            result.append(keyword)
    return result


def _load_api_question_keywords(
    paths: list[Path], column: str,
) -> dict[str, list[str]]:
    keywords_by_prompt: dict[str, list[str]] = {}
    for path in paths:
        with path.open("r", encoding="utf-8-sig", newline="") as csv_file:
            reader = csv.DictReader(csv_file)
            columns = set(reader.fieldnames or [])
            if column not in columns:
                raise ValueError(
                    f"API question keyword column {column!r} not found in {path}; "
                    f"available columns: {sorted(columns)}"
                )
            for row in reader:
                prompt = str(row.get("prompt", "") or "").strip()
                if not prompt:
                    continue
                keywords = _parse_keyword_cell(row.get(column, ""))
                if keywords:
                    keywords_by_prompt[prompt] = keywords
    return keywords_by_prompt


def _prepare_shuffled_dataset(path: Path, seed: int) -> Path:
    """Write a deterministic shuffled copy without modifying the source dataset."""
    output_dir = Path(os.environ.get("TMPDIR") or "/tmp") / "ucloud_shuffle"
    output_dir.mkdir(parents=True, exist_ok=True)
    if path.suffix.casefold() == ".parquet":
        frame = _dataset_frame(path).sample(frac=1.0, random_state=seed).reset_index(drop=True)
        output_path = output_dir / f"{path.stem}_shuffled_seed{seed}_pid{os.getpid()}.parquet"
        frame.to_parquet(output_path, index=False)
        return output_path

    with path.open("r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    random.Random(seed).shuffle(rows)

    output_path = output_dir / f"{path.stem}_shuffled_seed{seed}_pid{os.getpid()}.csv"
    with output_path.open("w", encoding="utf-8-sig", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return output_path


def _prepare_repeated_idset_dataset(path: Path, seed: int, shuffle: bool) -> tuple[Path, int, int]:
    """Filter singleton ID_Set rows into an internal benchmark temporary CSV."""
    with path.open("r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    counts = Counter(str(row.get("ID_Set", "")).strip() for row in rows)
    filtered_rows = [
        row for row in rows
        if counts[str(row.get("ID_Set", "")).strip()] > 1
    ]
    removed = len(rows) - len(filtered_rows)
    if not filtered_rows:
        raise ValueError(
            "No rows remain after excluding ID_Set values that occur only once"
        )
    if shuffle:
        random.Random(seed).shuffle(filtered_rows)

    output_dir = BENCHMARKS_DIR / "tmp" / "ucloud_repeated_idsets"
    output_dir.mkdir(parents=True, exist_ok=True)
    order_label = f"shuffled_seed{seed}" if shuffle else "source_order"
    output_path = output_dir / f"{path.stem}_repeated_only_{order_label}.csv"
    with output_path.open("w", encoding="utf-8-sig", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(filtered_rows)
    return output_path, len(filtered_rows), removed


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the vCache Local benchmark on the labeled UCloud CSV."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
        help=f"UCloud CSV path (default: {DEFAULT_DATASET})",
    )
    parser.add_argument("--delta", type=float, default=0.05)
    parser.add_argument(
        "--reuse-decision-mode",
        choices=("threshold", "jev"),
        default="threshold",
        help=(
            "Similarity source: embedding cosine similarity or TypeSafe Jev "
            "semantic similarity; both use the original dynamic vCache policy."
        ),
    )
    parser.add_argument(
        "--jev-api-key-env",
        default="MODEL_ACCESS_KEY",
        help="Environment variable containing the Jev API key.",
    )
    parser.add_argument(
        "--jev-endpoint",
        default="https://inference.do-ai.run/v1/systemone",
    )
    parser.add_argument("--jev-model", default="typesafe-jev-1.13.0")
    parser.add_argument(
        "--jev-local",
        action="store_true",
        help=(
            "Use a self-hosted OpenJev-compatible /v1/systemone server: no "
            "Bearer key and no model field are sent."
        ),
    )
    parser.add_argument(
        "--jev-local-endpoint",
        default="http://127.0.0.1:8009/v1/systemone",
        help="Self-hosted endpoint used with --jev-local.",
    )
    parser.add_argument(
        "--jev-threshold",
        type=float,
        default=0.05,
        help="Deprecated compatibility option; Jev no longer applies a fixed reuse threshold.",
    )
    parser.add_argument("--jev-timeout", type=float, default=60.0)
    parser.add_argument("--jev-retries", type=int, default=2)
    parser.add_argument(
        "--jev-fail-open",
        action="store_true",
        help=(
            "On Jev failure, fall back to the retrieved embedding similarity. "
            "By default a failed Jev call supplies similarity zero."
        ),
    )
    parser.add_argument(
        "--min-observations",
        type=int,
        default=1,
        help="Observations required before vCache may exploit (default: 1).",
    )
    parser.add_argument(
        "--question-weight",
        type=float,
        default=0.7,
        help="Weight of question cosine; dialogue-history weight is 1-w (default: 0.7).",
    )
    parser.add_argument(
        "--joint-question-history-embedding",
        "--combined-prompt-embedding",
        dest="joint_question_history_embedding",
        action="store_true",
        help=(
            "Encode dialogue history and current question together as one text. "
            "When enabled, --question-weight is ignored for retrieval."
        ),
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Rows to process; defaults to all rows.",
    )
    parser.add_argument(
        "--warm-cache-dataset",
        type=Path,
        default=None,
        help=(
            "Optional training CSV used to warm the same in-memory vCache before "
            "the benchmark dataset is evaluated. Warm-up rows affect cache/policy "
            "state but are excluded from all reported test metrics."
        ),
    )
    parser.add_argument(
        "--warm-cache-max-samples",
        type=int,
        default=None,
        help="Maximum warm-up rows; defaults to every row in --warm-cache-dataset.",
    )
    parser.add_argument(
        "--cache-size",
        type=int,
        default=100_000,
        help="MRU cache capacity (default: 100000).",
    )
    parser.add_argument(
        "--embedding-model-path",
        type=Path,
        default=DEFAULT_CHINESE_EMBEDDING_MODEL,
        help=f"Local Chinese BGE model directory (default: {DEFAULT_CHINESE_EMBEDDING_MODEL}).",
    )
    parser.add_argument(
        "--key-selector-checkpoint",
        type=Path,
        default=None,
        help="Optional trained key-segment selector checkpoint. Enables word selection before BGE encoding.",
    )
    parser.add_argument("--key-generator-model", help="Local causal LM for keyword generation.")
    parser.add_argument("--key-generator-checkpoint", type=Path, help="Optional RL generator LoRA checkpoint.")
    parser.add_argument("--key-generator-max-input-tokens", type=int, default=2048)
    parser.add_argument("--key-generator-max-new-tokens", type=int, default=48)
    parser.add_argument(
        "--key-selector-mode",
        choices=("auto", "keywords", "start_end"),
        default="auto",
        help=(
            "Selector output structure. auto restores it from checkpoint "
            "metadata/weights; start_end uses English contiguous spans."
        ),
    )
    parser.add_argument(
        "--key-selector-max-k",
        type=int,
        default=0,
        help=(
            "Normal maximum selected words; 0 uses the checkpoint value. "
            "Question-keyword enforcement may add one supplemental word."
        ),
    )
    parser.add_argument(
        "--key-selector-min-k", type=int, default=1,
        help="Minimum selected words before the selector may STOP (default: 1).",
    )
    parser.add_argument(
        "--selector-filter-profile", choices=("auto", "classification", "function-words", "standard"), default="auto",
        help="Auto matches SemBenchmarkClassification training. Standard uses tokenizer and stopword flags.",
    )
    parser.add_argument(
        "--selector-word-tokenizer", choices=("english", "jieba", "auto", "spacy", "spacy-noun-chunks"),
        default="auto",
        help="Default: spaCy for English datasets, Jieba for Chinese. Use english for regex tokenization.",
    )
    parser.add_argument("--selector-distinct-words", action="store_true")
    parser.add_argument(
        "--selector-remove-stopwords",
        action="store_true",
        help="Remove the same pronouns, particles, connectors, and polite fillers used during selector training.",
    )
    parser.add_argument(
        "--selector-require-question-keyword",
        action="store_true",
        help=(
            "Require at least one selected current-question word when the "
            "prompt has a usable current-question candidate."
        ),
    )
    parser.add_argument(
        "--selector-history-only-with-api-question-keywords",
        action="store_true",
        help=(
            "For prompts with dialogue history, run the trained selector only "
            "on the history text and append API-selected current-question "
            "keywords from the CSV. Prompts without history run the selector "
            "on the current question only."
        ),
    )
    parser.add_argument(
        "--selector-direct-concat-keywords",
        action="store_true",
        help=(
            "After key-selector keyword selection, concatenate selected "
            "keywords directly with no separator before BGE encoding. Default "
            "uses newline separators."
        ),
    )
    parser.add_argument(
        "--selector-space-concat-keywords",
        action="store_true",
        help=(
            "After key-selector keyword selection, join selected keywords with "
            "one ASCII space before BGE encoding. Recommended for English "
            "keyword selectors. Mutually exclusive with "
            "--selector-direct-concat-keywords."
        ),
    )
    parser.add_argument(
        "--api-question-keywords-column",
        default="llm_question_keywords",
        help=(
            "CSV column containing API-selected current-question keywords for "
            "--selector-history-only-with-api-question-keywords "
            "(default: llm_question_keywords)."
        ),
    )
    parser.add_argument(
        "--selector-rerank-top-k", type=int, default=10,
        help="Number of original-BGE ANN candidates to rerank with the key selector.",
    )
    parser.add_argument(
        "--selector-similarity-mode", "--similarity-mode",
        choices=("concatenated_cosine", "maxsim"),
        default="concatenated_cosine",
        help="Selector rerank similarity; must match training (default: concatenated_cosine).",
    )
    parser.add_argument(
        "--selector-audit-sample-limit", type=int, default=100,
        help="Only include keyword details for the last N requests in classification audit (default: 100).",
    )
    parser.add_argument(
        "--wrong-candidate-audit-limit", type=int, default=100,
        help=(
            "Save detailed wrong-ID_Set retrieval comparisons for at most N requests "
            "in both ordinary and key-selector vCache modes; 0 disables this audit "
            "(default: 100)."
        ),
    )
    parser.add_argument(
        "--exclude-same-dialogue-id",
        action="store_true",
        help=(
            "Exclude cached candidates whose dialogue_id is the same as the "
            "current request before nearest-neighbor selection."
        ),
    )
    parser.add_argument(
        "--dialogue-id-column",
        default="dialogue_id",
        help="CSV column used by --exclude-same-dialogue-id (default: dialogue_id).",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Embedding device passed through as BGE_DEVICE, e.g. cuda or cpu.",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducible vCache decisions (default: 42).",
    )
    parser.add_argument(
        "--shuffle",
        action="store_true",
        help=(
            "Deterministically shuffle all dataset rows before the benchmark. "
            "The original CSV is never modified."
        ),
    )
    parser.add_argument(
        "--exclude-singleton-idsets",
        "--repeated-idsets-only",
        dest="exclude_singleton_idsets",
        action="store_true",
        help=(
            "Exclude every row whose ID_Set occurs only once in the supplied "
            "benchmark CSV. The source CSV is unchanged; filtering uses an "
            "internal temporary file."
        ),
    )
    parser.add_argument(
        "--reusable-only-metrics",
        "--reusable-only-hit-rate",
        dest="reusable_only_metrics",
        action="store_true",
        help=(
            "Calculate the primary hit rate, precision, recall, F1, accuracy and "
            "false-hit rate only over requests whose ID_Set appeared earlier. "
            "Retrieval is unchanged and overall metrics are still saved."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Result root. By default, use a separate directory named from the "
            "Chinese embedding model and question weight."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    source_dataset_path = args.dataset.expanduser().resolve()
    source_row_count = _validate_dataset(source_dataset_path)
    warm_cache_dataset_path = None
    warm_cache_row_count = 0
    if args.warm_cache_dataset is not None:
        warm_cache_dataset_path = args.warm_cache_dataset.expanduser().resolve()
        warm_cache_row_count = _validate_dataset(warm_cache_dataset_path)
        if args.warm_cache_max_samples is not None and args.warm_cache_max_samples <= 0:
            raise ValueError("--warm-cache-max-samples must be greater than zero")
    singleton_rows_removed = 0
    if args.exclude_singleton_idsets:
        dataset_path, row_count, singleton_rows_removed = _prepare_repeated_idset_dataset(
            source_dataset_path, args.seed, args.shuffle
        )
    else:
        row_count = source_row_count
        dataset_path = (
            _prepare_shuffled_dataset(source_dataset_path, args.seed)
            if args.shuffle else source_dataset_path
        )
    max_samples = row_count if args.max_samples is None else args.max_samples
    if max_samples <= 0:
        raise ValueError("--max-samples must be greater than zero")
    if args.cache_size <= 0:
        raise ValueError("--cache-size must be greater than zero")
    if args.min_observations <= 0:
        raise ValueError("--min-observations must be greater than zero")
    if not 0.0 <= args.question_weight <= 1.0:
        raise ValueError("--question-weight must be between zero and one")

    # benchmark.py reads several overrides while it is imported.
    os.environ["VCACHE_DATASET"] = str(dataset_path)
    os.environ["VCACHE_PROMPT_COLUMN"] = "prompt"
    os.environ["VCACHE_RESPONSE_COLUMN"] = _response_column(source_dataset_path)
    os.environ["VCACHE_ID_COLUMN"] = "ID_Set"
    os.environ["VCACHE_MODES"] = "vcache"
    os.environ["VCACHE_MAX_SAMPLES"] = str(min(max_samples, row_count))
    if warm_cache_dataset_path is not None:
        os.environ["VCACHE_WARM_CACHE_DATASET"] = str(warm_cache_dataset_path)
        warm_limit = (
            warm_cache_row_count
            if args.warm_cache_max_samples is None
            else min(args.warm_cache_max_samples, warm_cache_row_count)
        )
        os.environ["VCACHE_WARM_CACHE_MAX_SAMPLES"] = str(warm_limit)
    else:
        os.environ.pop("VCACHE_WARM_CACHE_DATASET", None)
        os.environ.pop("VCACHE_WARM_CACHE_MAX_SAMPLES", None)
    os.environ["VCACHE_EMBEDDING_MODEL"] = "GTE"
    os.environ["VCACHE_MIN_OBSERVATIONS"] = str(args.min_observations)
    os.environ["VCACHE_REUSABLE_ONLY_HIT_RATE"] = str(
        int(args.reusable_only_metrics)
    )
    os.environ["BGE_TRUST_REMOTE_CODE"] = "1"
    os.environ["BGE_MODEL_PATH"] = str(args.embedding_model_path.expanduser().resolve())
    if args.output_dir is not None:
        output_dir = args.output_dir.expanduser().resolve()
    else:
        model_dir_name = args.embedding_model_path.name.replace("/", "_")
        weight_label = f"{args.question_weight:.3f}".replace(".", "p")
        retrieval_label = (
            "joint_qhistory" if args.joint_question_history_embedding
            else f"qdoc_w{weight_label}"
        )
        output_dir = (
            BENCHMARKS_DIR
            / "results"
            / f"ucloud_labeled_{model_dir_name}_{retrieval_label}"
        )
    os.environ["VCACHE_OUTPUT_DIR"] = str(output_dir)
    if args.device:
        os.environ["BGE_DEVICE"] = args.device

    try:
        from benchmarks import benchmark as bm
    except ModuleNotFoundError:
        import benchmark as bm  # Direct execution from the benchmarks directory.

    jev_verifier = None
    if args.reuse_decision_mode == "jev":
        if args.jev_timeout <= 0:
            raise ValueError("--jev-timeout must be greater than zero")
        if args.jev_retries < 0:
            raise ValueError("--jev-retries must be non-negative")
        if args.jev_local:
            args.jev_endpoint = args.jev_local_endpoint
            jev_api_key = ""
        else:
            jev_api_key = os.environ.get(args.jev_api_key_env, "").strip()
        if not args.jev_local and not jev_api_key:
            raise ValueError(
                f"Jev mode requires API key environment variable {args.jev_api_key_env!r}"
            )
        jev_verifier = JevSimilarityScorer(
            api_key=jev_api_key,
            endpoint=args.jev_endpoint,
            model=args.jev_model,
            timeout=args.jev_timeout,
            retries=args.jev_retries,
            fail_open=args.jev_fail_open,
            send_model=not args.jev_local,
        )

    def _process_with_reuse_gate(policy, prompt, base_process):
        """Optionally replace retrieved cosine similarity with a Jev score."""
        if jev_verifier is None:
            return base_process()

        original_get_knn = policy.cache.get_knn
        decision = {}

        def jev_similarity_get_knn(*args, **kwargs):
            neighbors = list(original_get_knn(*args, **kwargs))
            if not neighbors:
                return neighbors

            embedding_similarity, embedding_id = neighbors[0]
            try:
                metadata = policy.cache.get_metadata(embedding_id=embedding_id)
                result = jev_verifier.score(
                    cached_query=str(getattr(metadata, "prompt", "") or ""),
                    new_query=str(prompt),
                )
            except Exception as error:
                result = {
                    "score": None,
                    "error": f"{type(error).__name__}: {error}",
                    "attempts": 0,
                    "latency_ms": 0.0,
                    "decision_cache_hit": False,
                }

            jev_score = result.get("score")
            if jev_score is None:
                jev_score = float(embedding_similarity) if args.jev_fail_open else 0.0
                result["fallback_similarity"] = float(jev_score)

            decision.update(result)
            decision["embedding_similarity"] = float(embedding_similarity)
            decision["similarity_score"] = float(jev_score)
            neighbors[0] = (float(jev_score), embedding_id)
            return neighbors

        policy.cache.get_knn = jev_similarity_get_knn
        try:
            result = base_process()
        finally:
            policy.cache.get_knn = original_get_knn

        trace = dict(getattr(policy, "last_decision_trace", {}) or {})
        trace.update({
            "reuse_decision_mode": "jev_similarity_dynamic_policy",
            "jev_invoked": bool(decision),
            "jev_model": args.jev_model,
            "jev_local": bool(args.jev_local),
            "jev_score": decision.get("score"),
            "embedding_similarity": decision.get("embedding_similarity"),
            "decision_similarity_score": decision.get("similarity_score"),
            "jev_fallback_similarity": decision.get("fallback_similarity"),
            "jev_error": decision.get("error"),
            "jev_attempts": decision.get("attempts"),
            "jev_latency_ms": decision.get("latency_ms"),
            "jev_decision_cache_hit": decision.get("decision_cache_hit", False),
            "jev_fallback_to_embedding_on_error": bool(args.jev_fail_open),
        })
        policy.last_decision_trace = trace
        return result

    if args.selector_rerank_top_k <= 0:
        raise ValueError("--selector-rerank-top-k must be greater than zero")
    if args.selector_audit_sample_limit < 0:
        raise ValueError("--selector-audit-sample-limit must be non-negative")
    if args.wrong_candidate_audit_limit < 0:
        raise ValueError("--wrong-candidate-audit-limit must be non-negative")
    if args.key_selector_min_k < 1:
        raise ValueError("--key-selector-min-k must be >= 1")
    if args.key_selector_max_k > 0 and args.key_selector_min_k > args.key_selector_max_k:
        raise ValueError("--key-selector-min-k cannot exceed --key-selector-max-k")
    if (
        args.selector_history_only_with_api_question_keywords
        and args.key_selector_checkpoint is None
    ):
        raise ValueError(
            "--selector-history-only-with-api-question-keywords requires "
            "--key-selector-checkpoint"
        )

    if args.key_generator_checkpoint is not None and not args.key_generator_model:
        raise ValueError("--key-generator-checkpoint requires --key-generator-model")
    if args.key_generator_model and (
        args.key_selector_checkpoint is not None
        or args.selector_history_only_with_api_question_keywords
        or args.selector_similarity_mode != "concatenated_cosine"
        or args.key_selector_mode not in ("auto", "keywords")
        or (args.selector_direct_concat_keywords and args.selector_space_concat_keywords)
    ):
        raise ValueError("Keyword generation requires concatenated cosine and a single keyword source")
    if args.key_generator_model and args.key_selector_max_k == 0:
        args.key_selector_max_k = 2
        if args.key_selector_min_k > 2:
            raise ValueError("Specify --key-selector-max-k when min-k exceeds 2")
    keyword_rerank_enabled = args.key_selector_checkpoint is not None or bool(args.key_generator_model)
    api_question_keywords_by_prompt = {}
    if args.selector_history_only_with_api_question_keywords:
        keyword_sources = [source_dataset_path]
        if warm_cache_dataset_path is not None:
            keyword_sources.append(warm_cache_dataset_path)
        api_question_keywords_by_prompt = _load_api_question_keywords(
            keyword_sources, args.api_question_keywords_column
        )

    prompt_dialogue_ids = defaultdict(set)
    if args.exclude_same_dialogue_id:
        dialogue_sources = [source_dataset_path]
        if warm_cache_dataset_path is not None:
            dialogue_sources.append(warm_cache_dataset_path)
        for dialogue_source in dialogue_sources:
            with dialogue_source.open("r", encoding="utf-8-sig", newline="") as csv_file:
                reader = csv.DictReader(csv_file)
                columns = set(reader.fieldnames or [])
                if args.dialogue_id_column not in columns:
                    raise ValueError(
                        f"--exclude-same-dialogue-id requires column "
                        f"{args.dialogue_id_column!r} in {dialogue_source}; "
                        f"available columns: {sorted(columns)}"
                    )
                for row in reader:
                    prompt_value = str(row.get("prompt", "") or "").strip()
                    dialogue_value = str(
                        row.get(args.dialogue_id_column, "") or ""
                    ).strip()
                    if prompt_value and dialogue_value:
                        prompt_dialogue_ids[prompt_value].add(dialogue_value)

    def _dialogue_ids(prompt):
        return prompt_dialogue_ids.get(str(prompt or "").strip(), set())

    def _is_same_dialogue(query_prompt, candidate_prompt):
        if not args.exclude_same_dialogue_id:
            return False
        query_ids = _dialogue_ids(query_prompt)
        candidate_ids = _dialogue_ids(candidate_prompt)
        return bool(query_ids and candidate_ids and query_ids.intersection(candidate_ids))

    wrong_candidate_audit_samples = []
    wrong_candidate_mismatch_count = {"count": 0}

    def _cached_metadata_snapshot(policy):
        try:
            return list(policy.cache.get_all_embedding_metadata_objects())
        except Exception:
            try:
                storage = policy.cache.embedding_metadata_storage
                return list(storage.get_all_embedding_metadata_objects())
            except Exception:
                return []

    def _get_knn_excluding_same_dialogue(
        policy, prompt, k, *, get_knn_fn=None, metadata_objects=None,
    ):
        """Return the first k eligible neighbors and the number filtered out."""
        get_knn_fn = get_knn_fn or policy.cache.get_knn
        if not args.exclude_same_dialogue_id:
            return get_knn_fn(prompt=prompt, k=k), 0
        metadata_objects = (
            list(metadata_objects)
            if metadata_objects is not None
            else _cached_metadata_snapshot(policy)
        )
        excluded_capacity = sum(
            1
            for meta in metadata_objects
            if _is_same_dialogue(prompt, getattr(meta, "prompt", ""))
        )
        request_k = min(len(metadata_objects), int(k) + excluded_capacity)
        if request_k <= 0:
            return [], 0
        raw_candidates = get_knn_fn(prompt=prompt, k=request_k)
        eligible = []
        filtered_count = 0
        for score, embedding_id in raw_candidates:
            try:
                metadata = policy.cache.get_metadata(embedding_id=embedding_id)
                candidate_prompt = str(getattr(metadata, "prompt", "") or "")
            except Exception:
                candidate_prompt = ""
            if _is_same_dialogue(prompt, candidate_prompt):
                filtered_count += 1
                continue
            eligible.append((score, embedding_id))
            if len(eligible) >= k:
                break
        return eligible, filtered_count

    def _best_same_id_candidate(
        metadata_objects, *, label_id_set, query, embedding_fn,
        selected_embedding_id=None, detail_fn=None, query_prompt=None,
    ):
        try:
            label_id = int(label_id_set)
        except (TypeError, ValueError):
            return None
        best = None
        for meta in metadata_objects:
            try:
                if int(getattr(meta, "id_set", -999999)) != label_id:
                    continue
            except (TypeError, ValueError):
                continue
            embedding_id = getattr(meta, "embedding_id", None)
            if selected_embedding_id is not None and embedding_id == selected_embedding_id:
                continue
            candidate_prompt = str(getattr(meta, "prompt", "") or "")
            if not candidate_prompt:
                continue
            if query_prompt is not None and _is_same_dialogue(query_prompt, candidate_prompt):
                continue
            try:
                refined = np.asarray(embedding_fn(candidate_prompt), dtype=np.float32)
                refined /= max(float(np.linalg.norm(refined)), 1e-12)
                score = float(np.dot(query, refined))
            except Exception:
                continue
            if best is None or score > best["similarity"]:
                details = detail_fn(candidate_prompt) if detail_fn else None
                best = {
                    "embedding_id": int(embedding_id) if embedding_id is not None else None,
                    "id_set": label_id,
                    "prompt": candidate_prompt,
                    "response": str(getattr(meta, "response", "") or ""),
                    "similarity": score,
                    "selected_keywords": (
                        details.get("selected_keywords") if details is not None else None
                    ),
                    "selected_text": (
                        " ".join(details.get("selected_keywords", []))
                        if details is not None else None
                    ),
                }
        return best

    def _audit_slot_available():
        return len(wrong_candidate_audit_samples) < args.wrong_candidate_audit_limit

    selector_query_stats = None
    if keyword_rerank_enabled:
        selector_audit_counter = {"count": 0}
        selector_audit_total = min(max_samples, row_count)
        # Count the selected keywords once per benchmark query. Candidate
        # prompts evaluated during top-k reranking must not inflate this mean.
        selector_query_stats = {
            "query_count": 0,
            "selected_count_sum": 0,
            "unique_selected_count_sum": 0,
            "selected_count_min": None,
            "selected_count_max": None,
            "selected_count_distribution": Counter(),
            "generation_errors": Counter(),
        }
        class SelectorRerankPolicy(bm.VerifiedDecisionPolicy):
            def _best_correct_cached_candidate(
                self, *, label_id_set, query_prompt, engine, selected_embedding_id=None,
                metadata_objects=None,
            ):
                """Return the best cached item with the same ID_Set as the current row.

                This is used whenever retrieval selects a candidate whose ID_Set is
                different from the current row, regardless of whether the Bayesian
                policy ultimately accepts that candidate as a cache hit.  It lets
                FP and FN/miss audits compare the retrieved wrong candidate with the
                best theoretically correct item that was already in the cache.
                """
                try:
                    label_id = int(label_id_set)
                except (TypeError, ValueError):
                    return None
                if metadata_objects is None:
                    metadata_objects = _cached_metadata_snapshot(self)
                best = None
                for meta in metadata_objects:
                    try:
                        if int(getattr(meta, "id_set", -999999)) != label_id:
                            continue
                    except (TypeError, ValueError):
                        continue
                    embedding_id = getattr(meta, "embedding_id", None)
                    if selected_embedding_id is not None and embedding_id == selected_embedding_id:
                        continue
                    candidate_prompt = str(getattr(meta, "prompt", "") or "")
                    if not candidate_prompt:
                        continue
                    if query_prompt is not None and _is_same_dialogue(
                        query_prompt, candidate_prompt
                    ):
                        continue
                    try:
                        score = engine.selector_similarity(query_prompt, candidate_prompt)
                    except Exception:
                        continue
                    if best is None or score > best["selector_similarity"]:
                        details = engine.get_selection_details(candidate_prompt)
                        best = {
                            "embedding_id": int(embedding_id) if embedding_id is not None else None,
                            "id_set": label_id,
                            "prompt": candidate_prompt,
                            "response": str(getattr(meta, "response", "") or ""),
                            "selector_similarity": score,
                            "selected_keywords": engine.display_keywords(details),
                            "selected_text": engine.display_selected_text(details),
                        }
                return best

            def process_request(self, prompt, system_prompt, id_set):
                if self.cache is None:
                    raise ValueError("Policy has not been setup")
                # Snapshot before super().process_request(): on a cache miss the
                # policy may add the current query to the cache, which must not
                # be mistaken for a previously cached correct candidate.
                pre_request_metadata = _cached_metadata_snapshot(self)
                request_index = selector_audit_counter["count"]
                selector_audit_counter["count"] += 1
                engine = self.cache.embedding_engine
                query_details = engine.get_selection_details(prompt)
                query_keywords = engine.display_keywords(query_details)
                selected_count = len(query_keywords)
                unique_selected_count = len({
                    str(word).strip().casefold() for word in query_keywords
                    if str(word).strip()
                })
                selector_query_stats["query_count"] += 1
                if error := query_details.get("generation_error"):
                    selector_query_stats["generation_errors"][error] += 1
                selector_query_stats["selected_count_sum"] += selected_count
                selector_query_stats["unique_selected_count_sum"] += unique_selected_count
                old_min = selector_query_stats["selected_count_min"]
                old_max = selector_query_stats["selected_count_max"]
                selector_query_stats["selected_count_min"] = (
                    selected_count if old_min is None else min(old_min, selected_count)
                )
                selector_query_stats["selected_count_max"] = (
                    selected_count if old_max is None else max(old_max, selected_count)
                )
                selector_query_stats["selected_count_distribution"][selected_count] += 1
                candidates, same_dialogue_filtered = _get_knn_excluding_same_dialogue(
                    self,
                    prompt,
                    args.selector_rerank_top_k,
                    metadata_objects=pre_request_metadata,
                )
                if candidates and hasattr(engine, "get_selected_embedding"):
                    reranked = []
                    for coarse_score, embedding_id in candidates:
                        try:
                            metadata = self.cache.get_metadata(embedding_id=embedding_id)
                            candidate_prompt = str(getattr(metadata, "prompt", "") or "")
                            reranked.append((
                                engine.selector_similarity(prompt, candidate_prompt),
                                embedding_id,
                            ))
                        except Exception:
                            continue
                    if reranked:
                        best = max(reranked, key=lambda item: item[0])
                        selected_candidate = self.cache.get_metadata(embedding_id=best[1])
                        candidate_prompt = str(getattr(selected_candidate, "prompt", "") or "")
                        selected_candidate_id_set = getattr(selected_candidate, "id_set", None)
                        candidate_details = engine.get_selection_details(candidate_prompt)
                        original_get_knn = self.cache.get_knn
                        self.cache.get_knn = lambda prompt, k: [best]
                        try:
                            result = _process_with_reuse_gate(
                                self,
                                prompt,
                                lambda: super(SelectorRerankPolicy, self).process_request(
                                    prompt, system_prompt, id_set
                                ),
                            )
                            trace = dict(getattr(self, "last_decision_trace", {}) or {})
                            trace.update({
                                "retrieval_mode": "coarse_bge_topk_then_key_selector_rerank",
                                "selector_similarity_mode": args.selector_similarity_mode,
                                "coarse_top_k": int(args.selector_rerank_top_k),
                                "exclude_same_dialogue_id": bool(args.exclude_same_dialogue_id),
                                "query_dialogue_ids": sorted(_dialogue_ids(prompt)),
                                "cached_dialogue_ids": sorted(_dialogue_ids(candidate_prompt)),
                                "same_dialogue_candidates_filtered": int(same_dialogue_filtered),
                                "rerank_similarity": float(best[0]),
                                "query_prompt_full": str(prompt),
                                "cached_prompt_full": candidate_prompt,
                                "selector_stopword_filter_enabled": bool(
                                    query_details.get("stopword_filter_enabled", False)
                                ),
                                "selector_segmenter_source": query_details.get("segmenter_source"),
                                # Selection details are cheap because both
                                # embeddings were already computed for reranking.
                                # Keep them for every classification-audit row,
                                # not only the tail sample or wrong candidates.
                                "query_selected_keywords": engine.display_keywords(query_details),
                                "query_selected_text": engine.display_selected_text(query_details),
                                "cached_selected_keywords": engine.display_keywords(candidate_details),
                                "cached_selected_text": engine.display_selected_text(candidate_details),
                            })
                            candidate_id_mismatch = False
                            try:
                                candidate_id_mismatch = (
                                    selected_candidate_id_set is not None
                                    and int(selected_candidate_id_set) != int(id_set)
                                )
                            except (TypeError, ValueError):
                                candidate_id_mismatch = False
                            correct_candidate = None
                            if not candidate_id_mismatch:
                                # The retrieved candidate itself is the
                                # theoretical correct same-ID_Set item.
                                correct_candidate = {
                                    "embedding_id": int(best[1]),
                                    "id_set": int(id_set),
                                    "prompt": candidate_prompt,
                                    "response": str(getattr(selected_candidate, "response", "") or ""),
                                    "selector_similarity": float(best[0]),
                                    "selected_keywords": engine.display_keywords(candidate_details),
                                    "selected_text": engine.display_selected_text(candidate_details),
                                }
                            else:
                                wrong_candidate_mismatch_count["count"] += 1
                                trace["retrieved_candidate_id_mismatch"] = True
                                trace["wrong_candidate_audit_included"] = False
                                correct_candidate = self._best_correct_cached_candidate(
                                    label_id_set=id_set,
                                    engine=engine,
                                    selected_embedding_id=best[1],
                                    metadata_objects=pre_request_metadata,
                                    query_prompt=prompt,
                                )
                                if _audit_slot_available():
                                    trace["wrong_candidate_audit_included"] = True
                            if correct_candidate is not None:
                                trace.update({
                                    "wrong_hit_correct_cached_candidate_found": True,
                                    "correct_cached_embedding_id": correct_candidate["embedding_id"],
                                    "correct_cached_id_set": correct_candidate["id_set"],
                                    "correct_cached_prompt_full": correct_candidate["prompt"],
                                    "correct_cached_response": correct_candidate["response"],
                                    "correct_cached_selector_similarity": correct_candidate["selector_similarity"],
                                    "correct_cached_selected_keywords": correct_candidate["selected_keywords"],
                                    "correct_cached_selected_text": correct_candidate["selected_text"],
                                })
                            else:
                                trace.update({
                                    "wrong_hit_correct_cached_candidate_found": False,
                                    "correct_cached_embedding_id": None,
                                    "correct_cached_id_set": int(id_set) if str(id_set).strip() else None,
                                    "correct_cached_prompt_full": None,
                                    "correct_cached_response": None,
                                    "correct_cached_selector_similarity": None,
                                    "correct_cached_selected_keywords": None,
                                    "correct_cached_selected_text": None,
                                })
                            keep_selector_debug = (
                                args.selector_audit_sample_limit > 0
                                and request_index >= max(0, selector_audit_total - args.selector_audit_sample_limit)
                            )
                            if trace.get("wrong_candidate_audit_included"):
                                wrong_candidate_audit_samples.append({
                                    "audit_index": len(wrong_candidate_audit_samples),
                                    "retrieval_mode": trace.get("retrieval_mode"),
                                    "final_cache_hit": bool(result[0]),
                                    "current_id_set": int(id_set),
                                    "retrieved_id_set": (
                                        int(selected_candidate_id_set)
                                        if selected_candidate_id_set is not None else None
                                    ),
                                    "query_prompt_full": str(prompt),
                                    "query_selected_keywords": trace.get("query_selected_keywords"),
                                    "wrong_cached_prompt_full": candidate_prompt,
                                    "wrong_cached_selected_keywords": trace.get("cached_selected_keywords"),
                                    "wrong_cached_similarity": float(best[0]),
                                    "correct_cached_candidate_found": trace.get("wrong_hit_correct_cached_candidate_found"),
                                    "correct_cached_id_set": trace.get("correct_cached_id_set"),
                                    "correct_cached_prompt_full": trace.get("correct_cached_prompt_full"),
                                    "correct_cached_response": trace.get("correct_cached_response"),
                                    "correct_cached_similarity": trace.get("correct_cached_selector_similarity"),
                                    "correct_cached_selected_keywords": trace.get("correct_cached_selected_keywords"),
                                })
                            if keep_selector_debug:
                                trace.update({
                                    "coarse_candidates": [
                                        {"embedding_id": int(eid), "coarse_similarity": float(score)}
                                        for score, eid in candidates
                                    ],
                                    "selector_audit_sample_index": request_index,
                                })
                            self.last_decision_trace = trace
                            return result
                        finally:
                            self.cache.get_knn = original_get_knn
                # Empty-cache or rerank-failure fallback. Preserve query/candidate
                # selector details here as well so every retained audit sample
                # has the same schema.
                original_get_knn = self.cache.get_knn
                fallback_filter_count = {"value": 0}
                if args.exclude_same_dialogue_id:
                    def filtered_fallback_get_knn(prompt, k):
                        eligible, filtered = _get_knn_excluding_same_dialogue(
                            self,
                            prompt,
                            k,
                            get_knn_fn=original_get_knn,
                            metadata_objects=pre_request_metadata,
                        )
                        fallback_filter_count["value"] = filtered
                        return eligible
                    self.cache.get_knn = filtered_fallback_get_knn
                try:
                    result = _process_with_reuse_gate(
                        self,
                        prompt,
                        lambda: super(SelectorRerankPolicy, self).process_request(
                            prompt, system_prompt, id_set
                        ),
                    )
                finally:
                    self.cache.get_knn = original_get_knn
                trace = dict(getattr(self, "last_decision_trace", {}) or {})
                fallback_candidate = result[2]
                fallback_prompt = str(getattr(fallback_candidate, "prompt", "") or "")
                fallback_id_set = getattr(fallback_candidate, "id_set", None)
                fallback_embedding_id = getattr(fallback_candidate, "embedding_id", None)
                fallback_details = (
                    engine.get_selection_details(fallback_prompt)
                    if fallback_prompt else {}
                )
                trace.update({
                    "retrieval_mode": "selector_fallback_or_empty_cache",
                    "exclude_same_dialogue_id": bool(args.exclude_same_dialogue_id),
                    "query_dialogue_ids": sorted(_dialogue_ids(prompt)),
                    "cached_dialogue_ids": sorted(_dialogue_ids(fallback_prompt)),
                    "same_dialogue_candidates_filtered": int(
                        fallback_filter_count["value"]
                    ),
                    "query_prompt_full": str(prompt),
                    "cached_prompt_full": fallback_prompt or None,
                    "query_selected_keywords": engine.display_keywords(query_details),
                    "query_selected_text": engine.display_selected_text(query_details),
                    "cached_selected_keywords": (
                        engine.display_keywords(fallback_details) if fallback_prompt else None
                    ),
                    "cached_selected_text": (
                        engine.display_selected_text(fallback_details)
                        if fallback_prompt else None
                    ),
                })
                correct_candidate = None
                if fallback_prompt:
                    fallback_similarity = engine.selector_similarity(
                        prompt, fallback_prompt
                    )
                    try:
                        fallback_matches = int(fallback_id_set) == int(id_set)
                    except (TypeError, ValueError):
                        fallback_matches = False
                    if fallback_matches:
                        correct_candidate = {
                            "embedding_id": fallback_embedding_id,
                            "id_set": int(id_set),
                            "prompt": fallback_prompt,
                            "response": str(getattr(fallback_candidate, "response", "") or ""),
                            "selector_similarity": fallback_similarity,
                            "selected_keywords": engine.display_keywords(fallback_details),
                            "selected_text": engine.display_selected_text(fallback_details),
                        }
                    else:
                        trace["retrieved_candidate_id_mismatch"] = True
                        correct_candidate = self._best_correct_cached_candidate(
                            label_id_set=id_set,
                            engine=engine,
                            selected_embedding_id=fallback_embedding_id,
                            metadata_objects=pre_request_metadata,
                            query_prompt=prompt,
                        )
                if correct_candidate is not None:
                    trace.update({
                        "wrong_hit_correct_cached_candidate_found": True,
                        "correct_cached_embedding_id": correct_candidate["embedding_id"],
                        "correct_cached_id_set": correct_candidate["id_set"],
                        "correct_cached_prompt_full": correct_candidate["prompt"],
                        "correct_cached_response": correct_candidate["response"],
                        "correct_cached_selector_similarity": correct_candidate["selector_similarity"],
                        "correct_cached_selected_keywords": correct_candidate["selected_keywords"],
                        "correct_cached_selected_text": correct_candidate["selected_text"],
                    })
                else:
                    trace.update({
                        "wrong_hit_correct_cached_candidate_found": False,
                        "correct_cached_embedding_id": None,
                        "correct_cached_id_set": int(id_set) if str(id_set).strip() else None,
                        "correct_cached_prompt_full": None,
                        "correct_cached_response": None,
                        "correct_cached_selector_similarity": None,
                        "correct_cached_selected_keywords": None,
                        "correct_cached_selected_text": None,
                    })
                self.last_decision_trace = trace
                return result

        bm._make_verified_decision_policy = lambda delta: SelectorRerankPolicy(delta=delta)
    else:
        class OrdinaryWrongCandidateAuditPolicy(bm.VerifiedDecisionPolicy):
            """Verified vCache policy with bounded wrong-ID_Set diagnostics."""

            def process_request(self, prompt, system_prompt, id_set):
                if self.cache is None:
                    raise ValueError("Policy has not been setup")
                pre_request_metadata = _cached_metadata_snapshot(self)
                original_get_knn = self.cache.get_knn
                ordinary_filter_count = {"value": 0}
                if args.exclude_same_dialogue_id:
                    def filtered_ordinary_get_knn(prompt, k):
                        eligible, filtered = _get_knn_excluding_same_dialogue(
                            self,
                            prompt,
                            k,
                            get_knn_fn=original_get_knn,
                            metadata_objects=pre_request_metadata,
                        )
                        ordinary_filter_count["value"] = filtered
                        return eligible
                    self.cache.get_knn = filtered_ordinary_get_knn
                try:
                    result = _process_with_reuse_gate(
                        self,
                        prompt,
                        lambda: super(OrdinaryWrongCandidateAuditPolicy, self).process_request(
                            prompt, system_prompt, id_set
                        ),
                    )
                finally:
                    self.cache.get_knn = original_get_knn
                candidate = result[2]
                candidate_id_set = getattr(candidate, "id_set", None)
                candidate_embedding_id = getattr(candidate, "embedding_id", None)
                candidate_prompt = str(getattr(candidate, "prompt", "") or "")
                try:
                    candidate_id_mismatch = (
                        candidate_id_set is not None
                        and int(candidate_id_set) != int(id_set)
                    )
                except (TypeError, ValueError):
                    candidate_id_mismatch = False
                trace = dict(getattr(self, "last_decision_trace", {}) or {})
                trace.update({
                    "retrieval_mode": "ordinary_vcache_nearest_neighbor",
                    "exclude_same_dialogue_id": bool(args.exclude_same_dialogue_id),
                    "query_dialogue_ids": sorted(_dialogue_ids(prompt)),
                    "cached_dialogue_ids": sorted(_dialogue_ids(candidate_prompt)),
                    "same_dialogue_candidates_filtered": int(
                        ordinary_filter_count["value"]
                    ),
                    "retrieved_candidate_id_mismatch": bool(candidate_id_mismatch),
                    "wrong_candidate_audit_included": False,
                    "query_prompt_full": str(prompt),
                    "cached_prompt_full": candidate_prompt,
                    "query_selected_keywords": None,
                    "query_selected_text": None,
                    "cached_selected_keywords": None,
                    "cached_selected_text": None,
                })
                query = None
                retrieved_similarity = trace.get("similarity_score")
                correct_candidate = None
                if candidate_prompt:
                    engine = self.cache.embedding_engine
                    try:
                        query = np.asarray(engine.get_embedding(prompt), dtype=np.float32)
                        query /= max(float(np.linalg.norm(query)), 1e-12)
                        retrieved_vec = np.asarray(
                            engine.get_embedding(candidate_prompt), dtype=np.float32
                        )
                        retrieved_vec /= max(float(np.linalg.norm(retrieved_vec)), 1e-12)
                        retrieved_similarity = float(np.dot(query, retrieved_vec))
                    except Exception:
                        query = None
                    try:
                        candidate_matches = int(candidate_id_set) == int(id_set)
                    except (TypeError, ValueError):
                        candidate_matches = False
                    if candidate_matches:
                        correct_candidate = {
                            "embedding_id": candidate_embedding_id,
                            "id_set": int(id_set),
                            "prompt": candidate_prompt,
                            "response": str(getattr(candidate, "response", "") or ""),
                            "similarity": retrieved_similarity,
                        }
                    elif query is not None:
                        correct_candidate = _best_same_id_candidate(
                            pre_request_metadata,
                            label_id_set=id_set,
                            query=query,
                            embedding_fn=engine.get_embedding,
                            selected_embedding_id=candidate_embedding_id,
                            query_prompt=prompt,
                        )
                trace["rerank_similarity"] = retrieved_similarity
                if correct_candidate is not None:
                    trace.update({
                        "wrong_hit_correct_cached_candidate_found": True,
                        "correct_cached_embedding_id": correct_candidate["embedding_id"],
                        "correct_cached_id_set": correct_candidate["id_set"],
                        "correct_cached_prompt_full": correct_candidate["prompt"],
                        "correct_cached_response": correct_candidate["response"],
                        "correct_cached_selector_similarity": correct_candidate["similarity"],
                        "correct_cached_selected_keywords": None,
                        "correct_cached_selected_text": None,
                    })
                else:
                    trace.update({
                        "wrong_hit_correct_cached_candidate_found": False,
                        "correct_cached_embedding_id": None,
                        "correct_cached_id_set": int(id_set),
                        "correct_cached_prompt_full": None,
                        "correct_cached_response": None,
                        "correct_cached_selector_similarity": None,
                        "correct_cached_selected_keywords": None,
                        "correct_cached_selected_text": None,
                    })

                if candidate_id_mismatch:
                    wrong_candidate_mismatch_count["count"] += 1
                if candidate_id_mismatch and _audit_slot_available() and candidate_prompt:
                    trace["wrong_candidate_audit_included"] = True
                    wrong_candidate_audit_samples.append({
                        "audit_index": len(wrong_candidate_audit_samples),
                        "retrieval_mode": trace["retrieval_mode"],
                        "final_cache_hit": bool(result[0]),
                        "current_id_set": int(id_set),
                        "retrieved_id_set": int(candidate_id_set),
                        "query_prompt_full": str(prompt),
                        "query_selected_keywords": None,
                        "wrong_cached_prompt_full": candidate_prompt,
                        "wrong_cached_selected_keywords": None,
                        "wrong_cached_similarity": retrieved_similarity,
                        "correct_cached_candidate_found": trace["wrong_hit_correct_cached_candidate_found"],
                        "correct_cached_id_set": trace["correct_cached_id_set"],
                        "correct_cached_prompt_full": trace["correct_cached_prompt_full"],
                        "correct_cached_response": trace["correct_cached_response"],
                        "correct_cached_similarity": trace["correct_cached_selector_similarity"],
                        "correct_cached_selected_keywords": None,
                    })
                self.last_decision_trace = trace
                return result

        bm._make_verified_decision_policy = (
            lambda delta: OrdinaryWrongCandidateAuditPolicy(delta=delta)
        )

    random.seed(args.seed)
    np.random.seed(args.seed)
    bm.torch.manual_seed(args.seed)
    if bm.torch.cuda.is_available():
        bm.torch.cuda.manual_seed_all(args.seed)

    # benchmark.py constructs TimedEmbeddingEngine inside its baseline runner.
    # Replace that constructor for this dedicated entry point only.
    if args.key_generator_model:
        bm.TimedEmbeddingEngine = lambda inner: KeywordGeneratorEmbeddingEngine(inner, args)
        print(f"Keyword generator reranking enabled: {args.key_generator_model}")
    elif args.key_selector_checkpoint is not None:
        selector_checkpoint = args.key_selector_checkpoint.expanduser().resolve()
        if not selector_checkpoint.is_file():
            raise FileNotFoundError(f"Key selector checkpoint not found: {selector_checkpoint}")
        configure_selector_filter(args, source_dataset_path, selector_checkpoint)
        print(f"Selector candidate tokenizer: {args.selector_word_tokenizer}")
        bm.TimedEmbeddingEngine = lambda inner: KeySegmentSelectorEmbeddingEngine(
            inner, selector_checkpoint, max_k=args.key_selector_max_k,
            min_k=args.key_selector_min_k,
            remove_stopwords=args.selector_remove_stopwords,
            require_question_keyword=args.selector_require_question_keyword,
            similarity_mode=args.selector_similarity_mode,
            history_only_with_api_question_keywords=(
                args.selector_history_only_with_api_question_keywords
            ),
            api_question_keywords_by_prompt=api_question_keywords_by_prompt,
            direct_concat_selected_keywords=args.selector_direct_concat_keywords,
            space_concat_selected_keywords=args.selector_space_concat_keywords,
            selector_mode=args.key_selector_mode,
            word_tokenizer=args.selector_word_tokenizer,
            filter_profile=args.selector_filter_profile,
            distinct_words=args.selector_distinct_words,
        )
        print(f"Key selector retrieval enabled: {selector_checkpoint}")
    else:
        bm.TimedEmbeddingEngine = lambda inner: UCloudQDocTimedEmbeddingEngine(
            inner,
            question_weight=args.question_weight,
            joint_question_history=args.joint_question_history_embedding,
        )

    bm.RUN_COMBINATIONS = [
        (
            bm.EmbeddingModel.GTE,
            bm.LargeLanguageModel.LLAMA_3_8B,
            bm.Dataset.LOCAL_FILTERED_LMARENA,  # Path is overridden by VCACHE_DATASET.
            bm.GeneratePlotsOnly.NO,
            bm.BenchmarkComparisonSimilarityEvaluator(),
            bm.MRUEvictionPolicy(
                max_size=args.cache_size,
                watermark=0.99,
                eviction_percentage=0.1,
            ),
            min(max_samples, row_count),
        )
    ]
    bm.BASELINES_TO_RUN = [bm.Baseline.VCacheLocal]
    bm.DELTAS = [args.delta]
    bm.STATIC_THRESHOLDS = []
    bm.CONFIDENCE_INTERVALS_ITERATIONS = 1
    bm.MAX_VECTOR_DB_CAPACITY = max(args.cache_size, min(max_samples, row_count))

    if args.key_generator_model:
        retrieval_description = "Retrieval: full-prompt BGE index with generated-keyword cosine reranking\n"
    elif args.joint_question_history_embedding:
        retrieval_description = (
            "Retrieval representation: one embedding of dialogue history + current question "
            "(--question-weight ignored)\n"
        )
    else:
        retrieval_description = (
            f"Retrieval score: {args.question_weight:.3f} * cosine(current questions) + "
            f"{1.0 - args.question_weight:.3f} * cosine(dialogue histories)\n"
            "Dynamic [TOKEN] rule: token-only questions use dialogue history only; "
            "without history they are forced away from cache hits\n"
        )

    print(
        f"UCloud source dataset: {source_dataset_path}\n"
        f"UCloud benchmark dataset: {dataset_path}\n"
        f"Row order: {'shuffled with seed ' + str(args.seed) if args.shuffle else 'source order'}\n"
        f"ID_Set scope: {'repeated ID_Set values only' if args.exclude_singleton_idsets else 'all ID_Set values'}\n"
        f"Rows available: {source_row_count}; singleton rows removed: {singleton_rows_removed}; "
        f"rows selected: {min(max_samples, row_count)}\n"
        f"Warm cache: "
        f"{str(warm_cache_dataset_path) + ' (' + str(min(args.warm_cache_max_samples or warm_cache_row_count, warm_cache_row_count)) + ' rows)' if warm_cache_dataset_path is not None else 'disabled'}\n"
        f"Result root: {output_dir}\n"
        f"Minimum observations before exploit: {args.min_observations}\n"
        f"Similarity and decision policy: "
        f"{('Jev ' + args.jev_model + ' similarity with original dynamic policy') if jev_verifier is not None else 'embedding similarity with original dynamic policy'}\n"
        f"Primary metric scope: "
        f"{'reusable ID_Set positions only' if args.reusable_only_metrics else 'all requests'}\n"
        f"Same-dialogue candidate exclusion: "
        f"{'enabled via column ' + repr(args.dialogue_id_column) if args.exclude_same_dialogue_id else 'disabled'}\n"
        f"Selector history/API-question hybrid: "
        f"{'enabled, ' + str(len(api_question_keywords_by_prompt)) + ' prompts with API question keywords loaded from column ' + repr(args.api_question_keywords_column) if args.selector_history_only_with_api_question_keywords else 'disabled'}\n"
        f"{retrieval_description}"
        f"Correctness: current ID_Set == cached ID_Set"
    )
    bm.main()

    if jev_verifier is not None:
        jev_summary_path = output_dir / "jev_reuse_summary.json"
        jev_summary_path.parent.mkdir(parents=True, exist_ok=True)
        jev_summary_path.write_text(
            json.dumps(
                {
                    "mode": "jev_similarity_dynamic_policy",
                    "endpoint": args.jev_endpoint,
                    "model": args.jev_model,
                    "local": bool(args.jev_local),
                    "fixed_jev_threshold_used": False,
                    "fallback_to_embedding_on_error": bool(args.jev_fail_open),
                    "timeout": float(args.jev_timeout),
                    "retries": int(args.jev_retries),
                    "stats": dict(jev_verifier.stats),
                    "unique_decisions_cached": len(jev_verifier.cache),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Jev reuse summary: {jev_summary_path}")

    wrong_candidate_audit_path = output_dir / "wrong_candidate_audit.json"
    wrong_candidate_audit_path.parent.mkdir(parents=True, exist_ok=True)
    wrong_candidate_audit_path.write_text(
        json.dumps(
            {
                "audit_limit": int(args.wrong_candidate_audit_limit),
                "total_wrong_id_set_candidates_seen": int(
                    wrong_candidate_mismatch_count["count"]
                ),
                "saved_sample_count": len(wrong_candidate_audit_samples),
                "truncated": (
                    wrong_candidate_mismatch_count["count"]
                    > len(wrong_candidate_audit_samples)
                ),
                "samples": wrong_candidate_audit_samples,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Wrong-candidate audit: {wrong_candidate_audit_path}")

    if selector_query_stats is not None:
        query_count = int(selector_query_stats["query_count"])
        denominator = max(1, query_count)
        summary = {
            "query_count": query_count,
            "average_selected_count": (
                float(selector_query_stats["selected_count_sum"]) / denominator
            ),
            "average_unique_selected_count": (
                float(selector_query_stats["unique_selected_count_sum"]) / denominator
            ),
            "minimum_selected_count": selector_query_stats["selected_count_min"],
            "maximum_selected_count": selector_query_stats["selected_count_max"],
            "selected_count_distribution": {
                str(key): int(value)
                for key, value in sorted(
                    selector_query_stats["selected_count_distribution"].items()
                )
            },
            "min_k": int(args.key_selector_min_k),
            "max_k": int(args.key_selector_max_k),
            "selector_mode": "generator" if args.key_generator_model else str(args.key_selector_mode),
            "filter_profile": args.selector_filter_profile if args.key_selector_checkpoint else None,
            "word_tokenizer": None if args.key_generator_model else args.selector_word_tokenizer,
            "checkpoint": (
                str(args.key_generator_checkpoint.expanduser().resolve()) if args.key_generator_checkpoint
                else str(args.key_selector_checkpoint.expanduser().resolve()) if args.key_selector_checkpoint
                else None
            ),
            "counting_scope": "one key-selection result per benchmark query; rerank candidates excluded",
        }
        if args.key_generator_model:
            summary["generator_model"] = args.key_generator_model
            errors = selector_query_stats["generation_errors"]
            summary["generation_errors"] = dict(errors)
            summary["generation_fallback_rate"] = sum(errors.values()) / denominator
        output_dir.mkdir(parents=True, exist_ok=True)
        stats_path = output_dir / "key_selector_selection_stats.json"
        with stats_path.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        print(
            "Key selector query statistics:\n"
            f"  queries={query_count}\n"
            f"  average_selected_count={summary['average_selected_count']:.4f}\n"
            f"  average_unique_selected_count={summary['average_unique_selected_count']:.4f}\n"
            f"  min={summary['minimum_selected_count']} "
            f"max={summary['maximum_selected_count']}\n"
            f"  distribution={summary['selected_count_distribution']}\n"
            f"  saved_to={stats_path}"
        )


if __name__ == "__main__":
    main()
