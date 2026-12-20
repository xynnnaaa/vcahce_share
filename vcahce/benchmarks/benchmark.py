"""

This script is designed to benchmark the performance of vCache against several baselines.
It evaluates cache hit rates, accuracy, latency, and other metrics across different configurations.

The primary configuration is done by modifying the global variables in the Benchmark Config section:

1.  `RUN_COMBINATIONS`: This is the most important setting. It's a list of tuples, where each tuple
    defines a complete benchmark scenario to run. Each tuple contains:
    - `EmbeddingModel`: The embedding model to use (e.g., `EmbeddingModel.GTE`).
    - `LargeLanguageModel`: The large language model to use (e.g., `LargeLanguageModel.GPT_4O_MINI`).
    - `Dataset`: The dataset for the benchmark. The string values correspond to Hugging Face dataset
        repository IDs (e.g., 'vCache/SemBenchmarkSearchQueries'). These datasets will be automatically
        downloaded and cached by the `datasets` library on the first run.
    - `GeneratePlotsOnly`: Set to `GeneratePlotsOnly.YES` to skip the benchmark and only regenerate
        plots from existing results.
    - `SimilarityEvaluator`: The strategy for comparing semantic similarity (e.g., `StringComparisonSimilarityEvaluator`,
        `BenchmarkComparisonSimilarityEvaluator`).
    - `EvictionPolicy`: The cache eviction policy to use (e.g., `SCUEvictionPolicy`).
    - `int`: The maximum number of samples to process

2.  `BASELINES_TO_RUN`: A list to specify which caching strategies to evaluate. Every baseline is run
    for every run combination. Comment out or remove baselines you don't want to run. Available baselines
    include `VCacheLocal`, `GPTCache`, `BerkeleyEmbedding`, etc.

3.  `STATIC_THRESHOLDS`: A list of floating-point values for the similarity thresholds used by static policies
    like GPTCache and BerkeleyEmbedding. The benchmark will run once for each threshold in this list.

4.  `DELTAS`: A list of floating-point values for the `delta` parameter used by dynamic policies
    like vCache. The benchmark will run once for each delta in this list.

Additional configuration variables:

5.  `CONFIDENCE_INTERVALS_ITERATIONS`: Number of iterations to run each configuration for calculating
    confidence intervals in statistical analysis.

6.  `DISABLE_PROGRESS_BAR`: Set to `True` to disable the progress bar during benchmark execution.

7.  `KEEP_SPLIT`: Determines how many samples to keep from the dataset for evaluation. This controls
    the size of the test set used in the benchmark.

8.  `MAX_VECTOR_DB_CAPACITY`: Maximum capacity for the vector database.

9.  `PLOT_FONT_SIZE`: Font size used in generated plots and visualizations.

"""

import json
import logging
import os
import sys
import importlib.util
import re
import time
import unittest
import ast
import copy
import random
import warnings
from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional, Tuple

# Some Transformers/BERT versions emit this deprecation warning on every
# forward pass. Repetition corrupts tqdm's single-line display; suppress only
# this known warning and leave all other warnings visible.
warnings.filterwarnings(
    "ignore",
    message=r".*encoder_attention_mask.*deprecated.*4\.55\.0.*",
    category=FutureWarning,
)


def _atomic_dump_json(filepath: str, data, **kwargs) -> None:
    """Write JSON without exposing a partially-written destination file."""
    tmp_filepath = f"{filepath}.tmp.{os.getpid()}"
    try:
        with open(tmp_filepath, "w", encoding="utf-8") as json_file:
            json.dump(data, json_file, **kwargs)
            json_file.flush()
            os.fsync(json_file.fileno())
        os.replace(tmp_filepath, filepath)
    finally:
        if os.path.exists(tmp_filepath):
            os.remove(tmp_filepath)


def _split_ucloud_question_history(prompt: str | None) -> tuple[str, str]:
    """Split UCloud's marked prompt; return an empty history for other data."""
    text = str(prompt or "").strip()
    current_marker = "[当前问题]:"
    history_marker = "[对话历史]:"
    if current_marker not in text:
        return text, ""
    prefix, question = text.rsplit(current_marker, 1)
    history = prefix.strip()
    if history.startswith(history_marker):
        history = history[len(history_marker):].strip()
    return question.strip(), history

# 确保可以导入 vcache 模块
# 添加 vcahce 目录到 Python 路径（benchmarks 的父目录）
benchmarks_dir = os.path.dirname(os.path.abspath(__file__))
vcahce_dir = os.path.dirname(benchmarks_dir)
if vcahce_dir not in sys.path:
    sys.path.insert(0, vcahce_dir)

import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from tqdm import tqdm
import threading
import benchmarks._plotter_individual as _plotter_individual_mod
import benchmarks._plotter_combined as _plotter_combined_mod
from benchmarks._plotter_combined import generate_combined_plots
from benchmarks._plotter_individual import generate_individual_plots
from benchmarks._plotter_helper import convert_to_dataframe_from_benchmark
from benchmarks.common.comparison import (
    answers_have_same_meaning_llm,
    answers_have_same_meaning_static,
)
from vcache.config import VCacheConfig
from vcache.inference_engine.strategies.benchmark import (
    BenchmarkInferenceEngine,
)
from vcache.inference_engine.strategies.silicon_flow import SiliconFlowInferenceEngine
from vcache.main import VCache
from vcache.vcache_core.cache.embedding_engine.embedding_engine import (
    EmbeddingEngine,
)
from vcache.vcache_core.cache.embedding_engine.strategies.benchmark import (
    BenchmarkEmbeddingEngine,
)
from vcache.vcache_core.cache.embedding_engine.strategies.bge import (
    BGEEmbeddingEngine,
)
from vcache.vcache_core.cache.embedding_engine.strategies.silicon_flow import (
    SiliconFlowEmbeddingEngine,
)
from vcache.vcache_core.splitter.embedding_model import (
    EmbeddingModel as BGEEmbeddingModel,
)
from vcache.vcache_core.cache.embedding_store.embedding_metadata_storage import (
    InMemoryEmbeddingMetadataStorage,
)
from vcache.vcache_core.cache.embedding_store.embedding_metadata_storage.embedding_metadata_obj import (
    EmbeddingMetadataObj,
)
from vcache.vcache_core.cache.embedding_store.vector_db import (
    HNSWLibVectorDB,
    SimilarityMetricType,
)
from vcache.vcache_core.cache.eviction_policy.eviction_policy import EvictionPolicy
from vcache.vcache_core.cache.eviction_policy.strategies.mru import MRUEvictionPolicy
from vcache.vcache_core.similarity_evaluator import SimilarityEvaluator
from vcache.vcache_core.similarity_evaluator.strategies.benchmark_comparison import (
    BenchmarkComparisonSimilarityEvaluator,
)
from vcache.vcache_core.similarity_evaluator.strategies.llm_comparison import (
    LLMComparisonSimilarityEvaluator,
)
from vcache.vcache_core.similarity_evaluator.strategies.string_comparison import (
    StringComparisonSimilarityEvaluator,
)
from vcache.vcache_policy.strategies.benchmark_iid_verified import (
    BenchmarkVerifiedIIDDecisionPolicy,
)
from vcache.vcache_policy.strategies.benchmark_sigmoid_only import (
    SigmoidOnlyDecisionPolicy,
)
from vcache.vcache_policy.strategies.benchmark_sigmoid_probability import (
    SigmoidProbabilityDecisionPolicy,
)
from vcache.vcache_policy.strategies.benchmark_static import (
    BenchmarkStaticDecisionPolicy,
)
from vcache.vcache_policy.strategies.benchmark_verified_global import (
    BenchmarkVerifiedGlobalDecisionPolicy,
)
from vcache.vcache_policy.strategies.verified import (
    VerifiedDecisionPolicy,
    _Action,
)
from vcache.vcache_policy.strategies.verified_splitter import (
    VerifiedSplitterDecisionPolicy,
)
from vcache.vcache_policy.vcache_policy import VCachePolicy
from vcache.vcache_core.splitter.MaxSimSplitter import MaxSimSplitter

repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
results_dir = os.path.abspath(
    os.path.expanduser(
        os.environ.get("VCACHE_OUTPUT_DIR", os.path.join(repo_root, "benchmarks", "results"))
    )
)
if not os.path.exists(results_dir):
    os.makedirs(results_dir)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s:%(message)s",
    handlers=[
        logging.FileHandler(os.path.join(results_dir, "benchmark.log"), encoding="utf-8"),
        logging.StreamHandler(sys.stderr),
    ],
)


def _env_flag_any(names: List[str], default: str = "0") -> bool:
    for name in names:
        val = os.getenv(name)
        if val is not None:
            return val not in ("", "0", "false", "False")
    return default not in ("", "0", "false", "False")


def _env_int_any(names: List[str], default: str) -> int:
    for name in names:
        val = os.getenv(name)
        if val is not None and str(val).strip() != "":
            return int(val)
    return int(default)


def _truncate_for_log(text: str, max_len: int) -> str:
    if max_len <= 0:
        return text
    if len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."


def _single_line(text: str) -> str:
    return " ".join(str(text).split())


def _coerce_embedding(candidate_embedding) -> List[float] | None:
    if candidate_embedding is None:
        return None

    if isinstance(candidate_embedding, torch.Tensor):
        candidate_embedding = candidate_embedding.tolist()
    elif isinstance(candidate_embedding, np.ndarray):
        candidate_embedding = candidate_embedding.tolist()
    elif isinstance(candidate_embedding, str):
        s = candidate_embedding.strip()
        if s == "":
            return []
        try:
            candidate_embedding = json.loads(s)
        except Exception:
            candidate_embedding = ast.literal_eval(s)

    if isinstance(candidate_embedding, list) or isinstance(candidate_embedding, tuple):
        out: List[float] = []
        for val in candidate_embedding:
            out.append(float(val))
        return out

    raise ValueError(
        f"Unsupported embedding type for candidate_embedding: {type(candidate_embedding).__name__}"
    )


_CACHED_BGE_EMBEDDER_BY_DEVICE: Dict[str | None, BGEEmbeddingModel] = {}
_CACHED_MAXSIM_SPLITTER_BY_DEVICE: Dict[Tuple[str, str], MaxSimSplitter] = {}


def _make_verified_decision_policy(delta: float) -> VerifiedDecisionPolicy:
    try:
        return VerifiedDecisionPolicy(delta=delta, always_cache=ALWAYS_CACHE)
    except TypeError as e:
        if "always_cache" not in str(e):
            raise
        return VerifiedDecisionPolicy(delta=delta)


class POQDQueryRerankVerifiedDecisionPolicy(VerifiedDecisionPolicy):
    def __init__(
        self,
        delta: float = 0.01,
        *,
        candidate_k: int = 10,
        poqd_dataset_name: str = "crepe",
        poqd_use_phi: bool = False,
        prob_agg: str = "prod",
        max_query_segments: int = 12,
        max_candidate_segments: int = 8,
        always_cache: bool = False,
    ):
        try:
            super().__init__(delta=delta, always_cache=always_cache)
        except TypeError as e:
            if "always_cache" not in str(e):
                raise
            super().__init__(delta=delta)
        self.candidate_k = int(candidate_k)
        self.poqd_dataset_name = str(poqd_dataset_name)
        self.poqd_use_phi = bool(poqd_use_phi)
        self.prob_agg = str(prob_agg)
        self.max_query_segments = int(max_query_segments)
        self.max_candidate_segments = int(max_candidate_segments)

        self._poqd_prompt_utils = None
        self._poqd_dessert_utils = None

    def _load_module_from_path(self, module_name: str, file_path: str):
        spec = importlib.util.spec_from_file_location(module_name, file_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Unable to load module spec for {module_name} from {file_path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def _ensure_poqd_modules_loaded(self) -> None:
        if (
            self._poqd_prompt_utils is not None
            and self._poqd_dessert_utils is not None
        ):
            return

        project_root = os.path.dirname(repo_root)

        searched_roots: List[str] = []
        poqd_root: str | None = None
        poqd_repo_candidates = [
            "POQD-ICML25-img_retrieval",
            "POQD-ICML25",
        ]
        cur = project_root
        while True:
            searched_roots.append(cur)
            for repo_name in poqd_repo_candidates:
                candidate = os.path.join(
                    cur,
                    repo_name,
                    "Decompose_retrieval",
                )
                if os.path.exists(candidate):
                    poqd_root = candidate
                    break
            if poqd_root is not None:
                break
            parent = os.path.dirname(cur)
            if parent == cur:
                break
            cur = parent

        if poqd_root is None:
            raise FileNotFoundError(
                "Unable to locate POQD Decompose_retrieval directory. "
                "Expected one of: "
                + ", ".join([f"{n}/Decompose_retrieval" for n in poqd_repo_candidates])
                + ". Searched under: "
                + ", ".join(searched_roots)
            )

        prompt_utils_path = os.path.join(poqd_root, "LLM4split", "prompt_utils.py")
        dessert_utils_path = os.path.join(poqd_root, "dessert_minheap_torch.py")

        if not os.path.exists(prompt_utils_path):
            raise FileNotFoundError(f"POQD prompt_utils.py not found: {prompt_utils_path}")
        if not os.path.exists(dessert_utils_path):
            raise FileNotFoundError(f"POQD dessert_minheap_torch.py not found: {dessert_utils_path}")

        self._poqd_prompt_utils = self._load_module_from_path(
            "poqd_prompt_utils_policy",
            prompt_utils_path,
        )
        self._poqd_dessert_utils = self._load_module_from_path(
            "poqd_dessert_utils_policy",
            dessert_utils_path,
        )

    def _normalize_text(self, s: str) -> str:
        s = str(s or "")
        s = s.replace("\n", " ")
        s = re.sub(r"\s+", " ", s)
        return s.strip().lower()

    def _tokenize(self, s: str) -> set[str]:
        s = self._normalize_text(s)
        return set(re.findall(r"\w+", s))

    def _can_embed_arbitrary_text(self) -> bool:
        if self.cache is None:
            return False
        eng = getattr(self.cache, "embedding_engine", None)
        if eng is None:
            return False
        # Offline benchmark engine ignores `text` and only returns the pre-set embedding.
        # That makes it impossible to compute per-segment embeddings.
        return not hasattr(eng, "set_next_embedding")

    def _embed_segments(self, segments: List[str]) -> Optional[np.ndarray]:
        if self.cache is None:
            raise ValueError("Policy cache is not initialized")
        if not segments:
            raise ValueError("Cannot embed empty segments")
        if not self._can_embed_arbitrary_text():
            raise ValueError(
                "Embedding engine does not support online embedding for arbitrary text; "
                "ensure vCache is configured with a real embedding engine (e.g., BGEEmbeddingEngine)."
            )

        vecs: list[np.ndarray] = []
        for s in segments:
            emb = self.cache.embedding_engine.get_embedding(s)
            v = np.asarray(emb, dtype=np.float32)
            if v.ndim != 1 or v.shape[0] == 0:
                raise ValueError("Embedding engine returned empty/invalid embedding")
            n = float(np.linalg.norm(v))
            if n > 0:
                v = v / n
            vecs.append(v)
        if not vecs:
            raise ValueError("No embeddings produced for segments")
        return np.stack(vecs, axis=0)

    def _poqd_embedding_similarity(self, query_segs: List[str], cand_segs: List[str]) -> Optional[float]:
        q = self._embed_segments(query_segs)
        c = self._embed_segments(cand_segs)

        self._ensure_poqd_modules_loaded()
        sim_t = self._poqd_dessert_utils.dot_scores(
            torch.from_numpy(q),
            torch.from_numpy(c),
        )
        sim = sim_t.detach().cpu().numpy()
        # Per-query-seg best matching candidate seg
        per = np.max(sim, axis=1) if sim.size > 0 else np.zeros((q.shape[0],), dtype=np.float32)

        if self.prob_agg == "prod":
            # POQD often uses non-negative probabilities; clamp negatives.
            per = np.clip(per, 0.0, 1.0)
            # geometric mean of per-seg max similarities
            if per.shape[0] == 0:
                return 0.0
            return float(np.exp(np.mean(np.log(np.clip(per, 1e-12, 1.0)))))

        if self.prob_agg == "sum":
            if per.shape[0] == 0:
                return 0.0
            # mean to keep scale comparable
            return float(np.mean(np.clip(per, -1.0, 1.0)))

        # default: max
        return float(np.max(per)) if per.shape[0] > 0 else 0.0

    def _heuristic_decompose_prompt(self, prompt: str, *, max_segments: int = 8) -> List[str]:
        if prompt is None:
            return []
        text = " ".join(str(prompt).split())
        if not text:
            return []

        text = re.sub(r"[\u2022\u00b7\u25cf\u25aa\u25e6]+", " ", text)
        parts = re.split(r"(?:[\n\r]+|[\.\!\?;:。！？；：]+)", text)
        out: List[str] = []
        for p in parts:
            p = p.strip()
            if len(p) < 3:
                continue
            out.append(p)
            if max_segments > 0 and len(out) >= int(max_segments):
                break
        return out if out else [text]

    def _poqd_decompose_query(self, prompt: str, *, max_segments: int = 12) -> List[str]:
        text = " ".join(str(prompt or "").split())
        if not text:
            return []

        self._ensure_poqd_modules_loaded()
        response = self._poqd_prompt_utils.obtain_response_from_openai(
            dataset_name=self.poqd_dataset_name,
            query=text,
            use_phi=self.poqd_use_phi,
        )
        response_str = str(response or "").strip()
        if response_str == "":
            raise ValueError("POQD decomposition returned empty response")

        segs = re.split(r"\\|", response_str)
        segs = [s.strip() for s in segs if isinstance(s, str) and s.strip()]
        if max_segments > 0:
            segs = segs[: int(max_segments)]
        if not segs:
            raise ValueError("POQD decomposition produced no segments")
        return segs

    def _maxsim_token_similarity(self, query_segs: List[str], cand_segs: List[str]) -> float:
        if not query_segs or not cand_segs:
            return 0.0

        cand_tokens = [self._tokenize(s) for s in cand_segs]
        cand_tokens = [t for t in cand_tokens if t]
        if not cand_tokens:
            return 0.0

        score_sum = 0.0
        denom = 0
        for qs in query_segs:
            qt = self._tokenize(qs)
            if not qt:
                continue
            best = 0.0
            for ct in cand_tokens:
                inter = len(qt.intersection(ct))
                union = len(qt.union(ct))
                s = float(inter / union) if union else 0.0
                if s > best:
                    best = s
            score_sum += best
            denom += 1

        if denom <= 0:
            return 0.0
        return float(score_sum / denom)

    def _poqd_rerank_scores(
        self,
        query_segs: List[str],
        candidate_segs_list: List[List[str]],
    ) -> Optional[List[float]]:
        q = self._embed_segments(query_segs)

        # For each candidate, compute per-subquery max similarity against its segments.
        per_subq_scores_by_cand: List[np.ndarray] = []
        for cand_segs in candidate_segs_list:
            c = self._embed_segments(cand_segs)
            self._ensure_poqd_modules_loaded()
            sim_t = self._poqd_dessert_utils.dot_scores(
                torch.from_numpy(q),
                torch.from_numpy(c),
            )
            sim = sim_t.detach().cpu().numpy()

            per = (
                np.max(sim, axis=1)
                if sim.size > 0
                else np.zeros((q.shape[0],), dtype=np.float32)
            )
            per_subq_scores_by_cand.append(per.astype(np.float32, copy=False))

        if not per_subq_scores_by_cand:
            raise ValueError("No candidate scores computed")

        # Shape: [num_subq, num_cand]
        mat = np.stack(per_subq_scores_by_cand, axis=1)
        eps = np.float32(1e-6)

        # Match retrieval_utils behavior: normalize over candidates for each sub-query.
        if self.prob_agg == "prod":
            mat = np.clip(mat, 0.0, None)
        mat = np.maximum(mat, eps)
        denom = np.sum(mat, axis=1, keepdims=True)
        denom = np.maximum(denom, eps)
        mat = mat / denom

        # Aggregate across sub-queries to get a single score per candidate.
        if self.prob_agg == "prod":
            scores = np.mean(mat, axis=0)
        else:
            # retrieval_utils uses dataset-specific heuristic (trec-covid uses mean, others often max)
            if str(self.poqd_dataset_name).lower() == "trec-covid":
                scores = np.mean(mat, axis=0)
            else:
                scores = np.max(mat, axis=0)

        return [float(x) for x in scores.tolist()]

    def _select_nn_by_poqd_rerank(self, prompt: str) -> tuple[Optional[float], Optional[int], Optional[EmbeddingMetadataObj]]:
        if self.cache is None:
            return None, None, None

        k = max(1, int(self.candidate_k))
        knn = self.cache.get_knn(prompt=prompt, k=k)

        if not knn:
            return None, None, None

        query_segs = self._poqd_decompose_query(prompt, max_segments=self.max_query_segments)

        metas: List[EmbeddingMetadataObj] = []
        cand_ids: List[int] = []
        cand_segs_list: List[List[str]] = []

        for db_score, embedding_id in knn:
            try:
                meta = self.cache.get_metadata(embedding_id=embedding_id)
            except Exception:
                continue
            cand_prompt = getattr(meta, "prompt", "") or ""
            cand_segs = self._heuristic_decompose_prompt(
                cand_prompt,
                max_segments=self.max_candidate_segments,
            )
            metas.append(meta)
            cand_ids.append(int(embedding_id))
            cand_segs_list.append(cand_segs)

        if not metas:
            raise ValueError("No candidate metadata available for reranking")

        scores = self._poqd_rerank_scores(query_segs, cand_segs_list)

        best_idx = int(np.argmax(np.asarray(scores, dtype=np.float32)))
        best_score = float(scores[best_idx])
        best_id = int(cand_ids[best_idx])
        best_meta = metas[best_idx]

        if best_score is None or best_id is None or best_meta is None:
            raise ValueError("Failed to select best candidate during rerank")

        return best_score, best_id, best_meta

    def process_request(
        self, prompt: str, system_prompt: Optional[str], id_set: int
    ) -> tuple[bool, str, EmbeddingMetadataObj]:
        if self.inference_engine is None or self.cache is None:
            raise ValueError("Policy has not been setup")

        try:
            similarity_score, embedding_id, nn_metadata = self._select_nn_by_poqd_rerank(prompt)
        except Exception as e:
            logging.exception("POQD rerank failed")
            raise

        if nn_metadata is None or similarity_score is None or embedding_id is None:
            response = self.inference_engine.create(prompt=prompt, system_prompt=system_prompt)
            self.cache.add(prompt=prompt, response=response, id_set=id_set)
            return False, response, EmbeddingMetadataObj(embedding_id=-1, response="")

        action = self.bayesian.select_action(similarity_score=float(similarity_score), metadata=nn_metadata)

        if action == _Action.EXPLOIT:
            return True, nn_metadata.response, nn_metadata

        response = self.inference_engine.create(prompt=prompt, system_prompt=system_prompt)
        self._VerifiedDecisionPolicy__update_cache(
            response=response,
            nn_metadata=nn_metadata,
            similarity_score=float(similarity_score),
            embedding_id=int(embedding_id),
            prompt=prompt,
            label_id_set=id_set,
        )
        return False, response, nn_metadata


class TimedEmbeddingEngine(EmbeddingEngine):
    def __init__(self, inner_engine: EmbeddingEngine):
        self._inner_engine = inner_engine
        self._time_sum_s = 0.0

    def reset_timing(self):
        self._time_sum_s = 0.0

    def get_timing(self) -> float:
        return float(self._time_sum_s)

    def get_embedding(self, text: str) -> List[float]:
        t0 = time.time()
        emb = self._inner_engine.get_embedding(text)
        self._time_sum_s += time.time() - t0
        return emb


########################################################################################################################
### Available Classes ##################################################################################################
########################################################################################################################


class EmbeddingModel(Enum):
    """Enumeration of available embedding models for benchmarking.

    Each enum value contains a tuple with:
    - Column name prefix in datasets
    - Model display name
    - Data type (float32/float16)
    - Embedding dimension
    """

    GTE = ("emb_gte", "GteLargeENv1_5", "float32", 1024)
    GTE_FT = ("emb_gte_ft", "GteLargeENv1_5", "float32", 1024)
    E5_MISTRAL_7B = ("emb_e5_mistral_7b", "E5_Mistral_7B_Instruct", "float16", 4096)
    E5_LARGE_V2 = ("emb_e5_large_v2", "E5_Large_v2", "float16", 512)
    E5_LARGE_V2_FT = ("emb_e5_large_v2_ft", "E5_Large_v2", "float16", 512)
    OPENAI_TEXT_EMBEDDING_SMALL = (
        "emb_text-embedding-3-small",
        "text-embedding-3-small",
        "float16",
        1536,
    )


class LargeLanguageModel(Enum):
    """Enumeration of available large language models for benchmarking.

    Each enum value contains a tuple with:
    - Column name prefix in datasets
    - Model display name
    - Data type (float16)
    - Context length (None for variable)
    """

    LLAMA_3_8B = ("response_llama_3_8b", "Llama_3_8B_Instruct", "float16", None)
    LLAMA_3_70B = ("response_llama_3_70b", "Llama_3_70B_Instruct", "float16", None)
    LLAMA_3_70B_VLLM = (
        "response_llama_3_70b_vllm",
        "Llama_3_70B_Instruct_VLLM",
        "float16",
        None,
    )
    GPT_4O_MINI = ("response_gpt-4o-mini", "GPT-4o-mini", "float16", None)
    GPT_4_1_NANO = ("response_gpt-4.1-nano", "GPT-4.1-nano", "float16", None)
    GPT_4_1 = ("response_gpt-4.1", "gpt-4.1-2025-04-14", "float16", None)


class Baseline(Enum):
    """Enumeration of available caching baselines for comparison.

    Each baseline represents a different caching strategy:
    - GPTCache: Static threshold-based caching
    - VCacheLocal: vCache with local threshold adaptation (original vCache version)
    - VCacheGlobal: vCache with global threshold adaptation
    - BerkeleyEmbedding: Fine-tuned embeddings with static threshold
    - VCacheBerkeleyEmbedding: vCache with fine-tuned embeddings
    - IID: Independent and Identically Distributed threshold policy
    - SigmoidProbability: Sigmoid probability-based threshold policy
    - SigmoidOnly: Sigmoid only-based threshold policy
    """

    GPTCache = "GPTCache"
    VCacheLocal = "vCacheLocal"
    VCacheLocalPOQD = "vCacheLocalPOQD"
    VCacheGlobal = "vCacheGlobal"
    VCacheSplitter = "vCacheSplitter"
    VCacheToken = "vCacheToken"
    VCacheColBERT = "vCacheColBERT"
    BerkeleyEmbedding = "BerkeleyEmbedding"
    IID = "IID"
    SigmoidProbability = "SigmoidProbability"
    SigmoidOnly = "SigmoidOnly"
    VCacheBerkeleyEmbedding = "VCacheBerkeleyEmbedding"
    NoCache = "NoCache"


_BASELINE_LEGACY_PLOT_COLORS: Dict[Baseline, str] = {
    Baseline.VCacheLocal: "#37A9EC",
    Baseline.VCacheLocalPOQD: "#E377C2",
    Baseline.VCacheSplitter: "#9B59B6",
    Baseline.VCacheToken: "#1F77B4",
    Baseline.VCacheColBERT: "#FF7F0E",
}


PLOT_COLOR_BY_BASELINE: Dict[Baseline, str] = {
    Baseline.GPTCache: "#C23B48",                    # GPTCache - red (from _plotter_combined.py)
    Baseline.VCacheLocal: "#37A9EC",                 # vCache - blue (from _plotter_combined.py)
    Baseline.VCacheLocalPOQD: "#E377C2",             # Keep original
    Baseline.VCacheSplitter: "#9B59B6",              # MVR-cache - purple (from _plotter_combined.py)
    Baseline.VCacheGlobal: "#8CBE94",                # vCache (Ablation) - green (from _plotter_combined.py)
    Baseline.VCacheToken: "#1F77B4",                 # Keep original
    Baseline.VCacheColBERT: "#56B4E9",               # Keep original
    Baseline.BerkeleyEmbedding: "#3B686A",           # Fine-tuned Embedding - dark cyan (from _plotter_combined.py)
    Baseline.VCacheBerkeleyEmbedding: "#EDBE24",     # vCache + FT - yellow (from _plotter_combined.py)
    Baseline.SigmoidProbability: "#89D572",          # Sigmoid Probability - light green (from _plotter_combined.py)
    Baseline.SigmoidOnly: "#E2A043",                 # Sigmoid Only - orange (from _plotter_combined.py)
}


_MATPLOTLIB_COLOR_TRANSLATION: Dict[str, str] = {}
_MATPLOTLIB_COLOR_PATCH_INSTALLED: bool = False


def _install_matplotlib_color_translation_patch() -> None:
    global _MATPLOTLIB_COLOR_PATCH_INSTALLED
    if _MATPLOTLIB_COLOR_PATCH_INSTALLED:
        return

    try:
        from matplotlib.axes import Axes
        from matplotlib.lines import Line2D
    except Exception:
        return

    def _tr(val):
        if isinstance(val, str):
            mapped = _MATPLOTLIB_COLOR_TRANSLATION.get(val)
            if isinstance(mapped, str):
                return mapped
        return val

    _orig_axes_plot = Axes.plot
    _orig_axes_scatter = Axes.scatter
    _orig_axes_fill_between = Axes.fill_between
    _orig_axes_hlines = Axes.hlines
    _orig_axes_vlines = Axes.vlines
    _orig_axes_errorbar = Axes.errorbar
    _orig_axes_bar = Axes.bar
    _orig_line2d_init = Line2D.__init__

    def _patched_plot(self, *args, **kwargs):
        if "color" in kwargs:
            kwargs["color"] = _tr(kwargs.get("color"))
        return _orig_axes_plot(self, *args, **kwargs)

    def _patched_scatter(self, *args, **kwargs):
        if "c" in kwargs:
            kwargs["c"] = _tr(kwargs.get("c"))
        if "color" in kwargs:
            kwargs["color"] = _tr(kwargs.get("color"))
        return _orig_axes_scatter(self, *args, **kwargs)

    def _patched_fill_between(self, *args, **kwargs):
        for k in ("color", "facecolor", "edgecolor"):
            if k in kwargs:
                kwargs[k] = _tr(kwargs.get(k))
        return _orig_axes_fill_between(self, *args, **kwargs)

    def _patched_hlines(self, *args, **kwargs):
        if "colors" in kwargs:
            kwargs["colors"] = _tr(kwargs.get("colors"))
        return _orig_axes_hlines(self, *args, **kwargs)

    def _patched_vlines(self, *args, **kwargs):
        if "colors" in kwargs:
            kwargs["colors"] = _tr(kwargs.get("colors"))
        return _orig_axes_vlines(self, *args, **kwargs)

    def _patched_errorbar(self, *args, **kwargs):
        if "color" in kwargs:
            kwargs["color"] = _tr(kwargs.get("color"))
        if "ecolor" in kwargs:
            kwargs["ecolor"] = _tr(kwargs.get("ecolor"))
        return _orig_axes_errorbar(self, *args, **kwargs)

    def _patched_bar(self, *args, **kwargs):
        if "color" in kwargs:
            kwargs["color"] = _tr(kwargs.get("color"))
        if "edgecolor" in kwargs:
            kwargs["edgecolor"] = _tr(kwargs.get("edgecolor"))
        return _orig_axes_bar(self, *args, **kwargs)

    def _patched_line2d_init(self, *args, **kwargs):
        if "color" in kwargs:
            kwargs["color"] = _tr(kwargs.get("color"))
        if "markerfacecolor" in kwargs:
            kwargs["markerfacecolor"] = _tr(kwargs.get("markerfacecolor"))
        if "markeredgecolor" in kwargs:
            kwargs["markeredgecolor"] = _tr(kwargs.get("markeredgecolor"))
        return _orig_line2d_init(self, *args, **kwargs)

    Axes.plot = _patched_plot
    Axes.scatter = _patched_scatter
    Axes.fill_between = _patched_fill_between
    Axes.hlines = _patched_hlines
    Axes.vlines = _patched_vlines
    Axes.errorbar = _patched_errorbar
    Axes.bar = _patched_bar
    Line2D.__init__ = _patched_line2d_init

    _MATPLOTLIB_COLOR_PATCH_INSTALLED = True


def _apply_plot_color_overrides() -> None:
    try:
        legacy_to_new: Dict[str, str] = {}
        for baseline, desired_color in PLOT_COLOR_BY_BASELINE.items():
            legacy = _BASELINE_LEGACY_PLOT_COLORS.get(baseline)
            if not legacy:
                continue
            if not isinstance(desired_color, str):
                continue
            legacy_to_new[legacy] = desired_color

        _MATPLOTLIB_COLOR_TRANSLATION.clear()
        _MATPLOTLIB_COLOR_TRANSLATION.update(legacy_to_new)
        _install_matplotlib_color_translation_patch()

        cmap = getattr(_plotter_combined_mod, "__SOFT_COLOR_MAP", None)
        if isinstance(cmap, dict):
            for legacy, desired_color in legacy_to_new.items():
                cmap[legacy] = desired_color

        # Best-effort: keep individual plots visually consistent with the chosen vCache color.
        vcache_color = PLOT_COLOR_BY_BASELINE.get(Baseline.VCacheLocal)
        if isinstance(vcache_color, str):
            try:
                setattr(_plotter_individual_mod, "__COLOR_VCACHE", vcache_color)
            except Exception:
                pass
    except Exception:
        return


class Dataset(Enum):
    """Enumeration of available datasets for benchmarking.

    Supports both HuggingFace datasets (with repository IDs) and custom datasets
    (with relative paths from benchmarks/your_datasets/).
    """

    # HuggingFace: https://huggingface.co/datasets/vCache/SemBenchmarkClassification
    SEM_BENCHMARK_CLASSIFICATION = "vCache/SemBenchmarkClassification"
    # HuggingFace: https://huggingface.co/datasets/vCache/SemBenchmarkLmArena
    SEM_BENCHMARK_ARENA = "vCache/SemBenchmarkLmArena"
    # HuggingFace: https://huggingface.co/datasets/vCache/SemBenchmarkSearchQueries
    SEM_BENCHMARK_SEARCH_QUERIES = "vCache/SemBenchmarkSearchQueries"
    # HuggingFace: https://huggingface.co/datasets/vCache/SemBenchmarkCombo
    SEM_BENCHMARK_COMBO = "vCache/SemBenchmarkCombo"
    # Example for custom dataset. The path is relative to 'benchmarks/your_datasets/'
    CUSTOM_EXAMPLE = "your_datasets/your_custom_dataset.parquet"
    LOCAL_FILTERED_LMARENA = "/data1/zhengzishan/datasets/movie/movie_reviews_for_benchmark.csv"


class GeneratePlotsOnly(Enum):
    """Enumeration for controlling whether to run benchmarks or only generate p  lots.

    YES: Skip benchmark execution and only generate plots from existing results
    NO: Run full benchmark and generate plots
    """

    YES = True
    NO = False


########################################################################################################################
### Benchmark Config ###################################################################################################
########################################################################################################################

CONFIDENCE_INTERVALS_ITERATIONS: int = 1
DISABLE_PROGRESS_BAR: bool = False
KEEP_SPLIT: int = 100
MAX_VECTOR_DB_CAPACITY: int = 1600000
PLOT_FONT_SIZE: int = 50

RUN_COMBINATIONS: List[
    Tuple[
        EmbeddingModel,
        LargeLanguageModel,
        Dataset,
        GeneratePlotsOnly,
        SimilarityEvaluator,
        EvictionPolicy,
        int,
    ]
] = [
    # vCache Paper: Figure 4 and 5 (top row)
    # (
    #     EmbeddingModel.E5_LARGE_V2,
    #     LargeLanguageModel.GPT_4O_MINI,
    #     Dataset.SEM_BENCHMARK_ARENA,
    #     GeneratePlotsOnly.NO,
    #     BenchmarkComparisonSimilarityEvaluator(),
    #     MRUEvictionPolicy(max_size=100000, watermark=0.99, eviction_percentage=0.1),
    #     60000,
    # ),
    # vCache Paper: Figure 4 and 5 (bottom row)
    # (
    #     EmbeddingModel.GTE,
    #     LargeLanguageModel.LLAMA_3_8B,
    #     Dataset.SEM_BENCHMARK_CLASSIFICATION,
    #     GeneratePlotsOnly.NO,
    #     StringComparisonSimilarityEvaluator(),
    #     MRUEvictionPolicy(max_size=100000, watermark=0.99, eviction_percentage=0.1),
    #     45000,
    # ),
    # vCache Paper: Figure 6 and 7
    # (
    #     EmbeddingModel.GTE,
    #     LargeLanguageModel.LLAMA_3_8B,
    #     Dataset.SEM_BENCHMARK_SEARCH_QUERIES,
    #     GeneratePlotsOnly.NO,
    #     BenchmarkComparisonSimilarityEvaluator(),
    #     MRUEvictionPolicy(max_size=160000, watermark=0.99, eviction_percentage=0.1),
    #     150000,
    # ),
    # Custom Dataset
    # (
    #     EmbeddingModel.OPENAI_TEXT_EMBEDDING_SMALL,
    #     LargeLanguageModel.GPT_4_1,
    #     Dataset.CUSTOM_EXAMPLE,
    #     GeneratePlotsOnly.NO,
    #     LLMComparisonSimilarityEvaluator(
    #         inference_engine=SiliconFlowInferenceEngine(temperature=0.0)
    #     ),
    #     MRUEvictionPolicy(max_size=2000, watermark=0.99, eviction_percentage=0.1),
    #     50,
    # ),
    # vCache Paper: Figure X (Third embedding model ablation)
    # (
    #     EmbeddingModel.OPENAI_TEXT_EMBEDDING_SMALL,
    #     LargeLanguageModel.GPT_4_1_NANO,
    #     Dataset.SEM_BENCHMARK_ARENA,
    #     GeneratePlotsOnly.NO,
    #     BenchmarkComparisonSimilarityEvaluator(),
    #     MRUEvictionPolicy(max_size=100000, watermark=0.99, eviction_percentage=0.1),
    #     60000,
    # ),
    # vCache Paper: Figure X (SemBenchmarkCombo)
    # (
    #     EmbeddingModel.GTE,
    #     LargeLanguageModel.LLAMA_3_8B,
    #     Dataset.SEM_BENCHMARK_COMBO,
    #     GeneratePlotsOnly.NO,
    #     BenchmarkComparisonSimilarityEvaluator(),
    #     MRUEvictionPolicy(max_size=100000, watermark=0.99, eviction_percentage=0.1),
    #     27500,
    # ),
    # (
    #     EmbeddingModel.E5_LARGE_V2,
    #     LargeLanguageModel.GPT_4O_MINI,
    #     Dataset.LOCAL_FILTERED_LMARENA,
    #     GeneratePlotsOnly.NO,
    #     BenchmarkComparisonSimilarityEvaluator(),
    #     MRUEvictionPolicy(max_size=100000, watermark=0.99, eviction_percentage=0.1),
    #     60000,
    # ),
       (
        EmbeddingModel.GTE,
        LargeLanguageModel.LLAMA_3_8B,
        Dataset.LOCAL_FILTERED_LMARENA,
        GeneratePlotsOnly.NO,
        BenchmarkComparisonSimilarityEvaluator(),
        MRUEvictionPolicy(max_size=1600000, watermark=0.99, eviction_percentage=0.1),
        1600000,  # Full movie-review run; dataset has about 1.43M samples.
    ),
    
]

BASELINES_TO_RUN: List[Baseline] = [
    Baseline.VCacheLocal,
    # Baseline.VCacheLocalPOQD,
    # Baseline.GPTCache,
    # Baseline.VCacheSplitter,
    # Baseline.VCacheToken,
    # Baseline.VCacheColBERT,
    # Baseline.IID,
    # Baseline.BerkeleyEmbedding,
    # Baseline.SigmoidProbability,
    # Baseline.SigmoidOnly,
    # Baseline.VCacheBerkeleyEmbedding,
]

STATIC_THRESHOLDS: List[float] = [0.90]

DELTAS: List[float] = [0.05]

# Environment overrides used by run_benchmark.sh. Direct Python execution keeps
# the source defaults above for backward compatibility.
CONFIDENCE_INTERVALS_ITERATIONS = int(os.environ.get("VCACHE_ITERATIONS", str(CONFIDENCE_INTERVALS_ITERATIONS)))
DISABLE_PROGRESS_BAR = _env_flag_any(["VCACHE_DISABLE_PROGRESS_BAR"], default=str(int(DISABLE_PROGRESS_BAR)))
REUSABLE_ONLY_HIT_RATE = _env_flag_any(
    ["VCACHE_REUSABLE_ONLY_HIT_RATE"], default="0"
)
KEEP_SPLIT = int(os.environ.get("VCACHE_KEEP_SPLIT", str(KEEP_SPLIT)))
MAX_VECTOR_DB_CAPACITY = int(os.environ.get("VCACHE_MAX_CAPACITY", str(MAX_VECTOR_DB_CAPACITY)))
DELTAS = [float(v.strip()) for v in os.environ.get("VCACHE_DELTAS", ",".join(map(str, DELTAS))).split(",") if v.strip()]

_BASELINE_BY_NAME = {
    "vcache": Baseline.VCacheLocal,
    "vcache-local": Baseline.VCacheLocal,
    "gptcache": Baseline.GPTCache,
    "splitter": Baseline.VCacheSplitter,
    "iid": Baseline.IID,
    "berkeley": Baseline.BerkeleyEmbedding,
    "sigmoid-probability": Baseline.SigmoidProbability,
    "sigmoid-only": Baseline.SigmoidOnly,
}
_requested_modes = os.environ.get("VCACHE_MODES", "").strip()
if _requested_modes:
    try:
        BASELINES_TO_RUN = [_BASELINE_BY_NAME[v.strip().lower()] for v in _requested_modes.split(",") if v.strip()]
    except KeyError as exc:
        raise ValueError(f"Unsupported mode {exc.args[0]!r}; choose from {sorted(_BASELINE_BY_NAME)}") from exc

# VCACHE_RUN_POQD: bool = os.environ.get("VCACHE_RUN_POQD", "0").strip() in {"1", "true", "True"}

ALWAYS_CACHE: bool = os.environ.get("ALWAYS_CACHE", "0").strip() in {"1", "true", "True"}

# SPLITTER_CHECKPOINT: str | None = os.environ.get("SPLITTER_CHECKPOINT","/home/zhengzishan/checkpointsClassi_15k/epoch=9-step=520.ckpt")
# SPLITTER_DEVICE: str = os.environ.get("SPLITTER_DEVICE", "cuda")
# SPLITTER_CANDIDATE_SELECTION: str = os.environ.get("SPLITTER_CANDIDATE_SELECTION", "top_k")
# SPLITTER_CANDIDATE_K: int = int(os.environ.get("SPLITTER_CANDIDATE_K", "10"))
# SPLITTER_USE_CACHED_CANDIDATE_SEGMENTS: bool = (
#     os.environ.get("SPLITTER_USE_CACHED_CANDIDATE_SEGMENTS", "1").strip() in {"1", "true", "True"}
# )

# SPLITTER_CANDIDATE_SELECTIONS = ["top_k"]
# SPLITTER_CANDIDATE_KS = [10]


########################################################################################################################
### Benchmark Class ####################################################################################################
########################################################################################################################
class Benchmark(unittest.TestCase):
    """Main benchmark class for evaluating vCache performance against baselines.

    This class extends unittest.TestCase to leverage testing infrastructure while
    providing comprehensive benchmarking capabilities. It handles dataset loading,
    cache evaluation, statistics collection, and result serialization.

    The benchmark evaluates caching strategies by comparing cache hits/misses,
    accuracy (true/false positives/negatives), and latency between direct inference
    and cached inference across different datasets and model configurations.

    Attributes:
        vcache: The vCache instance being benchmarked
        embedding_model: Tuple containing embedding model configuration
        llm_model: Tuple containing LLM model configuration
        filepath: Path to the dataset file
        output_folder_path: Directory for saving results
        timestamp: Timestamp for result file naming
        threshold: Static threshold value (for static policies)
        delta: Delta parameter (for dynamic policies)
        is_static_threshold: Whether using static or dynamic threshold
        eviction_policy: Cache eviction policy instance
        is_custom_dataset: Whether using custom dataset format
    """

    def __init__(self, vcache: VCache):
        super().__init__()
        self.vcache: VCache = vcache
        self.embedding_model: Tuple[str, str, str, int] = None
        self.llm_model: Tuple[str, str, str, int] = None
        self.filepath: str = None
        self.output_folder_path: str = None
        self.timestamp: str = None
        self.threshold: float = None
        self.delta: float = None
        self.is_static_threshold: bool = None
        self.eviction_policy: EvictionPolicy = None
        self.is_custom_dataset: bool = False
        self._llm_response_col: str | None = None
        self._llm_latency_col: str | None = None
        self._emb_col: str | None = None
        self._emb_latency_col: str | None = None
        
        # For tracking longest prompts
        self._longest_prompts_set: set = set()
        self._longest_prompts_details: list = []
        self._prompt_statistics_file: str | None = None

        self._trace = _env_flag_any(["VCACHE_TRACE", "COLBERT_TRACE"], default="0")
        self._trace_full = _env_flag_any(
            ["VCACHE_TRACE_FULL", "COLBERT_TRACE_FULL"], default="0"
        )
        self._trace_every = _env_int_any(
            ["VCACHE_TRACE_EVERY", "COLBERT_TRACE_EVERY"], default="100"
        )
        self._trace_max = _env_int_any(
            ["VCACHE_TRACE_MAX", "COLBERT_TRACE_MAX"], default="50"
        )
        self._trace_topk = _env_int_any(
            ["VCACHE_TRACE_TOPK", "COLBERT_TRACE_TOPK"], default="5"
        )
        self._trace_text = _env_flag_any(
            ["VCACHE_TRACE_TEXT", "COLBERT_TRACE_TEXT"], default="1"
        )
        self._trace_text_maxlen = _env_int_any(
            ["VCACHE_TRACE_TEXT_MAXLEN", "COLBERT_TRACE_TEXT_MAXLEN"], default="200"
        )
        self._trace_debug = _env_flag_any(
            ["VCACHE_TRACE_DEBUG", "COLBERT_TRACE_DEBUG"], default="0"
        )
        self._trace_calls = 0
        self._trace_emitted = 0

        self._poqd_prompt_utils = None
        self._poqd_retrieval_utils = None

        # JSON logging for all benchmark samples and parameters
        self.debug_params_log_file = "benchmark_debug_params.json"
        # Clear/Initialize the log file at startup
        with open(self.debug_params_log_file, "w", encoding="utf-8") as f:
            f.write("[]")
        self._debug_params_lock = threading.Lock()
    
    def load_longest_prompts_from_statistics(self, statistics_file: str, top_n: int = 10) -> None:
        """Load the longest prompts from a statistics JSON file.
        
        Args:
            statistics_file: Path to the JSON file containing prompt statistics
            top_n: Number of longest prompts to track (default: 10)
        """
        if not os.path.exists(statistics_file):
            logging.warning(f"Statistics file not found: {statistics_file}")
            return
        
        try:
            with open(statistics_file, 'r', encoding='utf-8') as f:
                stats = json.load(f)
            
            longest_prompts = stats.get('longest_prompts', [])
            if not longest_prompts:
                logging.warning(f"No 'longest_prompts' field found in {statistics_file}")
                return
            
            # Extract prompts (take top_n)
            for item in longest_prompts[:top_n]:
                prompt = item.get('prompt', '')
                if prompt:
                    self._longest_prompts_set.add(prompt)
            
            self._prompt_statistics_file = statistics_file
            logging.info(f"Loaded {len(self._longest_prompts_set)} longest prompts from {statistics_file}")
            
        except Exception as e:
            logging.error(f"Failed to load statistics file {statistics_file}: {e}")
    
    def _record_longest_prompt_details(
        self,
        prompt: str,
        is_cache_hit: bool,
        cache_response: str,
        nn_metadata: EmbeddingMetadataObj,
        similarity_score: float | None = None,
    ) -> None:
        """Record details for longest prompts.
        
        Args:
            prompt: The query prompt
            is_cache_hit: Whether this was a cache hit
            cache_response: The response returned (from cache or LLM)
            nn_metadata: Metadata of the nearest neighbor
            similarity_score: Similarity score with the nearest neighbor
        """
        if prompt not in self._longest_prompts_set:
            return
        
        # Get NN prompt and response
        nn_prompt = getattr(nn_metadata, 'prompt', None) or ''
        nn_response = getattr(nn_metadata, 'response', None) or ''
        nn_embedding_id = getattr(nn_metadata, 'embedding_id', -1)
        nn_observations = getattr(nn_metadata, 'observations', [])
        
        # Try to get similarity score from policy if not provided
        if similarity_score is None:
            try:
                policy = self.vcache.vcache_policy
                if hasattr(policy, '_debug_top3_candidates') and policy._debug_top3_candidates:
                    # Get similarity from top3 candidates
                    for meta, sim in policy._debug_top3_candidates:
                        if getattr(meta, 'embedding_id', None) == nn_embedding_id:
                            similarity_score = sim
                            break
            except Exception:
                pass
        
        detail = {
            'query_prompt': prompt,
            'query_prompt_length': len(prompt),
            'is_cache_hit': is_cache_hit,
            'cache_response': cache_response,
            'cache_response_length': len(cache_response) if cache_response else 0,
            'nn_embedding_id': nn_embedding_id,
            'nn_prompt': nn_prompt,
            'nn_prompt_length': len(nn_prompt) if nn_prompt else 0,
            'nn_response': nn_response,
            'nn_response_length': len(nn_response) if nn_response else 0,
            'similarity_score': similarity_score,
            'nn_observations_count': len(nn_observations) if nn_observations else 0,
        }
        
        self._longest_prompts_details.append(detail)

    def _load_module_from_path(self, module_name: str, file_path: str):
        spec = importlib.util.spec_from_file_location(module_name, file_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Unable to load module spec for {module_name} from {file_path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def _ensure_poqd_modules_loaded(self) -> None:
        if self._poqd_prompt_utils is not None and self._poqd_retrieval_utils is not None:
            return

        project_root = os.path.dirname(repo_root)
        poqd_root = os.path.join(project_root, "POQD-ICML25-img_retrieval", "Decompose_retrieval")
        prompt_utils_path = os.path.join(poqd_root, "LLM4split", "prompt_utils.py")
        retrieval_utils_path = os.path.join(poqd_root, "retrieval_utils.py")

        self._poqd_prompt_utils = self._load_module_from_path(
            "poqd_prompt_utils",
            prompt_utils_path,
        )
        self._poqd_retrieval_utils = self._load_module_from_path(
            "poqd_retrieval_utils",
            retrieval_utils_path,
        )

    def _poqd_decompose_prompt(
        self,
        prompt: str,
        *,
        dataset_name: str = "crepe",
        use_phi: bool = False,
        max_segments: int = 12,
    ) -> List[str]:
        if prompt is None:
            return []
        text = " ".join(str(prompt).split())
        if not text:
            return []

        try:
            self._ensure_poqd_modules_loaded()
            response = self._poqd_prompt_utils.obtain_response_from_openai(
                dataset_name=dataset_name,
                query=text,
                use_phi=use_phi,
            )

            if response is None:
                return self._heuristic_decompose_prompt(text, max_segments=max_segments)

            response_str = str(response).strip()
            if response_str == "":
                return self._heuristic_decompose_prompt(text, max_segments=max_segments)

            segs = self._poqd_retrieval_utils.decompose_single_query(
                response_str,
                reg_pattern="\\|",
            )
            segs = [s.strip() for s in segs if isinstance(s, str) and s.strip()]
            if max_segments > 0:
                segs = segs[: int(max_segments)]
            return segs if segs else self._heuristic_decompose_prompt(text, max_segments=max_segments)
        except Exception:
            return self._heuristic_decompose_prompt(text, max_segments=max_segments)

    def _heuristic_decompose_prompt(
        self,
        prompt: str,
        *,
        max_segments: int = 8,
        min_segment_chars: int = 3,
    ) -> List[str]:
        if prompt is None:
            return []
        text = " ".join(str(prompt).split())
        if not text:
            return []

        text = re.sub(r"[\u2022\u00b7\u25cf\u25aa\u25e6]+", " ", text)
        parts = re.split(r"(?:[\n\r]+|[\.\!\?;:。！？；：]+)", text)
        out: List[str] = []
        for p in parts:
            p = p.strip()
            if len(p) < int(min_segment_chars):
                continue
            out.append(p)
            if max_segments > 0 and len(out) >= int(max_segments):
                break

        if out:
            return out
        return [text]

    def _heuristic_decomp_similarity(
        self,
        *,
        query: str,
        cached_prompt: str,
        max_segments: int = 8,
    ) -> float:
        def _tok(s: str) -> set[str]:
            s = " ".join(str(s or "").split()).lower()
            return set(re.findall(r"\w+", s))

        q_segs = self._heuristic_decompose_prompt(query, max_segments=max_segments)
        c_segs = self._heuristic_decompose_prompt(cached_prompt, max_segments=max_segments)
        if not q_segs and not c_segs:
            return 0.0
        if not q_segs or not c_segs:
            return 0.0

        c_tokens = [_tok(s) for s in c_segs]
        if not c_tokens:
            return 0.0

        score_sum = 0.0
        denom = 0
        for qs in q_segs:
            qt = _tok(qs)
            if not qt:
                continue
            best = 0.0
            for ct in c_tokens:
                if not ct:
                    continue
                inter = len(qt.intersection(ct))
                union = len(qt.union(ct))
                s = float(inter / union) if union else 0.0
                if s > best:
                    best = s
            score_sum += best
            denom += 1

        if denom <= 0:
            return 0.0
        return float(score_sum / denom)

    def _trace_vcache_knn(
        self,
        *,
        prompt: str,
        candidate_embedding: List[float] | None,
    ) -> None:
        self._trace_calls += 1
        should_trace = (
            (self._trace or self._trace_full)
            and (self._trace_every <= 1 or (self._trace_calls % self._trace_every) == 0)
            and (self._trace_max <= 0 or self._trace_emitted < self._trace_max)
        )
        if not should_trace:
            return

        cache = getattr(getattr(self.vcache, "vcache_policy", None), "cache", None)
        if cache is None:
            return

        embedding_engine = getattr(getattr(self.vcache, "vcache_config", None), "embedding_engine", None)
        can_use_offline_embedding = embedding_engine is not None and hasattr(
            embedding_engine, "set_next_embedding"
        )

        k = max(1, int(self._trace_topk))
        try:
            # Prefer using prompt-based KNN.
            # For live-embedding runs (no offline embedding column), callers may pass an empty
            # candidate_embedding list (e.g. []), which would fail shape checks once the index is
            # initialized. Prompt-based KNN avoids this and always matches the embedding_engine
            # used by vCache for the current request.
            coerced_embedding = None
            if can_use_offline_embedding and candidate_embedding is not None:
                coerced_embedding = _coerce_embedding(candidate_embedding)

            use_candidate = (
                can_use_offline_embedding
                and coerced_embedding is not None
                and len(coerced_embedding) > 0
                and hasattr(cache, "get_knn_from_embedding")
            )
            if use_candidate:
                knn = cache.get_knn_from_embedding(coerced_embedding, k=k)
            else:
                knn = cache.get_knn(prompt=prompt, k=k)
        except Exception:
            if self._trace_debug:
                logging.exception(
                    "VCACHE TRACE: knn failed (k=%s candidate_len=%s)",
                    k,
                    (
                        len(candidate_embedding)
                        if (candidate_embedding is not None and hasattr(candidate_embedding, "__len__"))
                        else None
                    ),
                )
            return

        self._trace_emitted += 1

        ids = [int(x[1]) for x in knn]
        scores = [float(x[0]) for x in knn]

        if self._trace_full and self._trace_text:
            q_text = _truncate_for_log(_single_line(prompt), self._trace_text_maxlen)
            nn_text = None
            if len(ids) > 0:
                try:
                    nn_meta = cache.get_metadata(ids[0])
                    nn_text = getattr(nn_meta, "prompt", None)
                except Exception:
                    nn_text = None

            if nn_text is not None:
                nn_text = _truncate_for_log(_single_line(nn_text), self._trace_text_maxlen)

            logging.info("VCACHE TRACE FULL: query_text=%r", q_text)
            logging.info(
                "VCACHE TRACE FULL: nn_id=%s nn_text=%r",
                (ids[0] if len(ids) > 0 else None),
                nn_text,
            )

        logging.info(
            "VCACHE TRACE: top%d ids=%s ranks=%s scores=%s",
            len(ids),
            ids,
            list(range(1, len(ids) + 1)),
            scores,
        )

    def stats_set_up(self):
        """Initialize statistics tracking lists and create output directory.

        Sets up all the necessary data structures for tracking benchmark metrics
        including cache hits/misses, true/false positives/negatives, latency
        measurements, and advanced statistics from the caching policy.

        Note:
            This method must be called before running the benchmark to ensure
            proper statistics collection.
        """
        self.cache_hit_list: List[int] = []
        self.cache_miss_list: List[int] = []
        self.tp_list: List[int] = []
        self.fp_list: List[int] = []
        self.tn_list: List[int] = []
        self.fn_list: List[int] = []
        self.ground_truth_reusable_list: List[int] = []
        self._seen_id_set_counts: Dict[str, int] = {}
        self.hit_audit_samples: List[Dict] = []
        self.hit_audit_limit = max(0, int(os.getenv("VCACHE_HIT_AUDIT_LIMIT", "100")))
        self.cache_miss_audit_samples: List[Dict] = []
        self.cache_miss_audit_limit = max(
            0, int(os.getenv("VCACHE_MISS_AUDIT_SAMPLE_LIMIT", "100"))
        )
        self._cache_miss_seen = 0
        self._cache_miss_audit_rng = random.Random(42)
        self.latency_direct_list: List[float] = []
        self.latency_vcache_list: List[float] = []
        self.observations_dict: Dict[str, Dict[str, float]] = {}
        self.gammas_dict: Dict[str, float] = {}
        self.t_hats_dict: Dict[str, float] = {}
        self.t_primes_dict: Dict[str, float] = {}
        self.var_ts_dict: Dict[str, float] = {}

        if self.output_folder_path and not os.path.exists(self.output_folder_path):
            os.makedirs(self.output_folder_path)

    def _get_checkpoint_stats(self) -> Dict[str, List]:
        return {
            "cache_hit_list": self.cache_hit_list,
            "cache_miss_list": self.cache_miss_list,
            "tp_list": self.tp_list,
            "fp_list": self.fp_list,
            "tn_list": self.tn_list,
            "fn_list": self.fn_list,
            "ground_truth_reusable_list": self.ground_truth_reusable_list,
            "seen_id_set_counts": self._seen_id_set_counts,
            "hit_audit_samples": self.hit_audit_samples,
            "cache_miss_audit_samples": self.cache_miss_audit_samples,
            "latency_direct_list": self.latency_direct_list,
            "latency_vcache_list": self.latency_vcache_list,
        }

    def _metric_scoped_plot_view(self):
        """Return a full-length view whose metrics ignore non-reusable rows."""
        if not REUSABLE_ONLY_HIT_RATE:
            return self

        view = copy.copy(self)
        eligible = [int(flag) for flag in self.ground_truth_reusable_list]
        for attribute in (
            "cache_hit_list",
            "cache_miss_list",
            "tp_list",
            "fp_list",
            "tn_list",
            "fn_list",
        ):
            values = getattr(self, attribute)
            setattr(
                view,
                attribute,
                [
                    value * eligible[index] if index < len(eligible) else 0
                    for index, value in enumerate(values)
                ],
            )
        view.metric_eligible_list = eligible
        view.metric_scope = "reusable_only"
        return view

    def _hit_classification_summary(self) -> Dict[str, float | int]:
        """Return the cumulative confusion matrix and derived metrics."""
        overall_tp = int(sum(self.tp_list))
        overall_fp = int(sum(self.fp_list))
        overall_tn = int(sum(self.tn_list))
        overall_fn = int(sum(self.fn_list))
        overall_total = overall_tp + overall_fp + overall_tn + overall_fn
        overall_hits = overall_tp + overall_fp
        reusable = int(sum(self.ground_truth_reusable_list))
        reusable_tp = int(sum(
            int(value) * int(flag)
            for value, flag in zip(self.tp_list, self.ground_truth_reusable_list)
        ))
        reusable_fp = int(sum(
            int(value) * int(flag)
            for value, flag in zip(self.fp_list, self.ground_truth_reusable_list)
        ))
        reusable_tn = int(sum(
            int(value) * int(flag)
            for value, flag in zip(self.tn_list, self.ground_truth_reusable_list)
        ))
        reusable_fn = int(sum(
            int(value) * int(flag)
            for value, flag in zip(self.fn_list, self.ground_truth_reusable_list)
        ))
        reusable_hits = reusable_tp + reusable_fp

        if REUSABLE_ONLY_HIT_RATE:
            tp, fp, tn, fn = reusable_tp, reusable_fp, reusable_tn, reusable_fn
            total = reusable
            scope = "reusable_only"
        else:
            tp, fp, tn, fn = overall_tp, overall_fp, overall_tn, overall_fn
            total = overall_total
            scope = "all"

        hits = tp + fp
        precision = tp / hits if hits else 0.0
        recall_denominator = reusable if REUSABLE_ONLY_HIT_RATE else (
            reusable if reusable else tp + fn
        )
        recall = tp / recall_denominator if recall_denominator else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

        overall_hit_rate = overall_hits / overall_total if overall_total else 0.0
        reusable_only_hit_rate = reusable_hits / reusable if reusable else 0.0
        overall_precision = overall_tp / overall_hits if overall_hits else 0.0
        overall_recall = (
            overall_tp / reusable if reusable
            else (overall_tp / (overall_tp + overall_fn) if (overall_tp + overall_fn) else 0.0)
        )
        overall_f1 = (
            2 * overall_precision * overall_recall / (overall_precision + overall_recall)
            if (overall_precision + overall_recall) else 0.0
        )
        return {
            "true_positives": tp,
            "false_positives": fp,
            "true_negatives": tn,
            "false_negatives": fn,
            "processed": total,
            "cache_hits": hits,
            "cache_hit_rate": (
                reusable_only_hit_rate if REUSABLE_ONLY_HIT_RATE else overall_hit_rate
            ),
            "cache_hit_rate_scope": scope,
            "metric_cache_hits": hits,
            "metric_processed": total,
            "overall_true_positives": overall_tp,
            "overall_false_positives": overall_fp,
            "overall_true_negatives": overall_tn,
            "overall_false_negatives": overall_fn,
            "overall_processed": overall_total,
            "overall_cache_hits": overall_hits,
            "overall_cache_hit_rate": overall_hit_rate,
            "overall_hit_precision": overall_precision,
            "overall_recall": overall_recall,
            "overall_f1_score": overall_f1,
            "overall_accuracy": (
                (overall_tp + overall_tn) / overall_total if overall_total else 0.0
            ),
            "overall_false_hit_rate": (
                overall_fp / overall_total if overall_total else 0.0
            ),
            "reusable_only_true_positives": reusable_tp,
            "reusable_only_false_positives": reusable_fp,
            "reusable_only_true_negatives": reusable_tn,
            "reusable_only_false_negatives": reusable_fn,
            "reusable_only_cache_hits": reusable_hits,
            "reusable_only_cache_hit_rate": reusable_only_hit_rate,
            "hit_precision": precision,
            "recall": recall,
            "f1_score": f1,
            "accuracy": (tp + tn) / total if total else 0.0,
            "false_hit_rate": fp / total if total else 0.0,
            "ground_truth_reusable": reusable,
            "theoretical_max_hit_rate": (
                1.0 if REUSABLE_ONLY_HIT_RATE and reusable else
                (reusable / overall_total if overall_total else 0.0)
            ),
            "correct_hit_coverage": tp / reusable if reusable else 0.0,
        }

    def _print_classification_summary(self) -> None:
        s = self._hit_classification_summary()
        print(
            "Cache classification summary:\n"
            f"  Hit-rate scope={s['cache_hit_rate_scope']}, "
            f"eligible={s['metric_processed']}, Hits={s['metric_cache_hits']} "
            f"({s['cache_hit_rate'] * 100:.2f}%)\n"
            f"  Overall hits={s['overall_cache_hits']}/{s['overall_processed']} "
            f"({s['overall_cache_hit_rate'] * 100:.2f}%), "
            f"reusable-only hits={s['reusable_only_cache_hits']}/"
            f"{s['ground_truth_reusable']} "
            f"({s['reusable_only_cache_hit_rate'] * 100:.2f}%)\n"
            f"  TP={s['true_positives']}, FP={s['false_positives']}, "
            f"TN={s['true_negatives']}, FN={s['false_negatives']}\n"
            f"  Precision={s['hit_precision'] * 100:.2f}%, "
            f"Recall={s['recall'] * 100:.2f}%, "
            f"F1={s['f1_score'] * 100:.2f}%, "
            f"Accuracy={s['accuracy'] * 100:.2f}%, "
            f"False-hit rate={s['false_hit_rate'] * 100:.2f}%\n"
            f"  Overall TP={s['overall_true_positives']}, "
            f"FP={s['overall_false_positives']}, "
            f"TN={s['overall_true_negatives']}, "
            f"FN={s['overall_false_negatives']}, "
            f"Precision={s['overall_hit_precision'] * 100:.2f}%\n"
            f"  Ground-truth reusable={s['ground_truth_reusable']} "
            f"(theoretical max hit rate={s['theoretical_max_hit_rate'] * 100:.2f}%), "
            f"correct-hit coverage={s['correct_hit_coverage'] * 100:.2f}%"
        )

    def _restore_checkpoint_stats(self, stats: Dict[str, List]) -> None:
        for name in (
            "cache_hit_list",
            "cache_miss_list",
            "tp_list",
            "fp_list",
            "tn_list",
            "fn_list",
            "ground_truth_reusable_list",
            "hit_audit_samples",
            "latency_direct_list",
            "latency_vcache_list",
        ):
            setattr(self, name, list(stats.get(name, [])))
        self._seen_id_set_counts = {
            str(key): int(value)
            for key, value in stats.get("seen_id_set_counts", {}).items()
        }

    def _save_resume_checkpoint(
        self, checkpoint_file: str, idx: int, seen: int, hits: int
    ) -> None:
        slot = (seen // 100) % 2
        policy = self.vcache.vcache_policy
        callback_queue = getattr(policy, "callback_queue", None)
        if callback_queue is not None:
            callback_queue.join()
        policy.cache.save_checkpoint(self.output_folder_path, slot)
        checkpoint_data = {
            "last_processed_idx": idx,
            "seen": seen,
            "hits": hits,
            "stats": self._get_checkpoint_stats(),
            "cache_slot": slot,
            "timestamp": datetime.now().isoformat(),
        }
        _atomic_dump_json(checkpoint_file, checkpoint_data)

    def _load_resume_checkpoint(self, checkpoint_file: str) -> Tuple[int, int, int]:
        if not os.path.exists(checkpoint_file):
            return 0, 0, 0
        try:
            with open(checkpoint_file, "r", encoding="utf-8") as checkpoint_handle:
                checkpoint_data = json.load(checkpoint_handle)
            if "cache_slot" not in checkpoint_data:
                raise ValueError("checkpoint has no cache snapshot; restart is required")
            self.vcache.vcache_policy.cache.load_checkpoint(
                self.output_folder_path, int(checkpoint_data["cache_slot"])
            )
            self._restore_checkpoint_stats(checkpoint_data.get("stats", {}))
            start_idx = int(checkpoint_data.get("last_processed_idx", -1)) + 1
            seen = int(checkpoint_data.get("seen", start_idx))
            hits = int(checkpoint_data.get("hits", 0))
            logging.info(f"[CHECKPOINT] Resuming from index {start_idx}")
            logging.info(f"[CHECKPOINT] Restored cache entries: {self.vcache.vcache_policy.cache.vector_db_size()}")
            logging.info(f"[CHECKPOINT] Restored stats: {len(self.cache_hit_list)} entries")
            return start_idx, seen, hits
        except Exception as e:
            logging.warning(f"[CHECKPOINT] Failed to restore checkpoint: {e}, starting from beginning")
            return 0, 0, 0

    def get_vcache_answer(
        self,
        *,
        prompt: str,
        candidate_embedding: List[float],
        label_response: str,
        system_prompt: str = "",
        id_set: int = -1,
    ):
        embedding_engine = self.vcache.vcache_config.embedding_engine
        if hasattr(embedding_engine, "set_next_embedding"):
            candidate_embedding = _coerce_embedding(candidate_embedding)
            embedding_engine.set_next_embedding(candidate_embedding or [])

        inference_engine = self.vcache.vcache_config.inference_engine
        if hasattr(inference_engine, "set_next_response"):
            inference_engine.set_next_response(label_response)

        t0 = time.time()
        try:
            is_cache_hit, response, response_metadata, nn_metadata = (
                self.vcache.infer_with_cache_info(
                    prompt=prompt,
                    system_prompt=system_prompt,
                    id_set=id_set,
                )
            )
        except Exception as e:
            logging.error("Error getting vCache answer. Check vCache logs for more details.")
            raise e

        total_s = time.time() - t0

        emb_s = 0.0
        if hasattr(embedding_engine, "get_timing"):
            try:
                emb_s = float(embedding_engine.get_timing())
            except Exception:
                emb_s = 0.0

        latency_vcache_logic = max(0.0, float(total_s) - float(emb_s))
        return is_cache_hit, response, response_metadata, nn_metadata, latency_vcache_logic

    def get_vcache_answer_custom(self, *, prompt: str, system_prompt: str = "", id_set: int = -1):
        t0 = time.time()
        is_cache_hit, response, response_metadata, nn_metadata = self.vcache.infer_with_cache_info(
            prompt=prompt,
            system_prompt=system_prompt,
            id_set=id_set,
        )
        latency_vcache = time.time() - t0
        return is_cache_hit, response, response_metadata, nn_metadata, float(latency_vcache)

    def run_benchmark_loop_custom(self, data_entries: List[Dict], max_samples: int):
        """Run benchmark loop for custom datasets with live inference.

        This method processes custom datasets that only contain prompts, requiring
        live inference calls to both the embedding and language models. It compares
        direct inference (no cache) against vCache inference for each prompt.

        Args:
            data_entries: List of dictionaries containing dataset entries. Each entry
                must have a 'prompt' key.
            max_samples: Maximum number of samples to process from the dataset.

        Note:
            Custom datasets use live model calls, so this method will make actual
            API calls to embedding and inference engines. Ensure proper API keys
            and rate limits are configured.
        """
        logging.info("Running benchmark loop for custom dataset")
        logging.info(f"[DEBUG] inference_engine type: {type(self.vcache.vcache_config.inference_engine).__name__}")
        logging.info(f"[DEBUG] inference_engine: {self.vcache.vcache_config.inference_engine}")
        
        # 增量保存配置
        SAVE_INTERVAL = max(1, int(os.getenv("VCACHE_CHECKPOINT_INTERVAL", "5000")))
        checkpoint_file = os.path.join(self.output_folder_path, "checkpoint.json")
        
        # 尝试从 checkpoint 恢复
        start_idx, seen, hits = self._load_resume_checkpoint(checkpoint_file)
                # 恢复统计信息
        
        pbar = tqdm(
            total=min(max_samples, len(data_entries)) - start_idx,
            desc="Processing entries",
            disable=DISABLE_PROGRESS_BAR,
            initial=0,
        )

        for idx, data_entry in enumerate(data_entries):
            # 跳过已处理的数据
            if idx < start_idx:
                continue
                
            if idx >= max_samples:
                break

            # 1) Get Data
            prompt: str = data_entry["prompt"]

            # 2.1) Direct Inference (No Cache) - Live call
            start_time = time.time()

            label_response = self.vcache.vcache_config.inference_engine.create(prompt)
            latency_direct = time.time() - start_time

            # 2.2) vCache Inference (With Cache)
            (
                is_cache_hit,
                cache_response,
                response_metadata,
                nn_metadata,
                latency_vcache,
            ) = self.get_vcache_answer_custom(prompt=prompt)

            # This is important for the async logic
            time.sleep(0.002)

            # 3) Update Stats
            self.update_stats(
                is_cache_hit=is_cache_hit,
                label_response=label_response,
                cache_response=cache_response,
                label_id_set=-1,  # Custom datasets don't have id_set
                response_metadata=response_metadata,
                nn_metadata=nn_metadata,
                latency_direct=latency_direct,
                latency_vcache=latency_vcache,
                prompt=prompt,  # Add prompt for longest prompt tracking
            )

            seen += 1
            hits += int(is_cache_hit)
            
            # 增量保存
            if seen % SAVE_INTERVAL == 0:
                try:
                    # 保存 checkpoint
                    self._save_resume_checkpoint(checkpoint_file, idx, seen, hits)
                    
                    # 保存中间结果
                    self.save_results()
                    logging.info(f"[CHECKPOINT] Saved at index {idx}, processed {seen} samples, hit rate: {hits/seen*100:.2f}%")
                except Exception as e:
                    logging.warning(f"[CHECKPOINT] Failed to save: {e}")
            
            is_last_entry = idx + 1 >= min(max_samples, len(data_entries))
            if (not DISABLE_PROGRESS_BAR) and (seen % 50 == 0 or seen == 1 or is_last_entry):
                hit_summary = self._hit_classification_summary()
                pbar.set_postfix(
                    hits=hit_summary["metric_cache_hits"],
                    hit_rate=f"{hit_summary['cache_hit_rate'] * 100:.2f}%",
                    TP=hit_summary["true_positives"],
                    FP=hit_summary["false_positives"],
                    hit_precision=f"{hit_summary['hit_precision'] * 100:.2f}%",
                )

            pbar.update(1)

        pbar.close()

        self._print_classification_summary()
        
        # 最终保存
        try:
            self.save_results()
            # 删除 checkpoint 文件
            if os.path.exists(checkpoint_file):
                os.remove(checkpoint_file)
            logging.info(f"[CHECKPOINT] Benchmark completed, checkpoint file removed")
        except Exception as e:
            logging.error(f"Failed to save final results: {e}")

    def run_benchmark_loop(self, data_entries: List[Dict], max_samples: int):
        """Run benchmark loop for pre-computed datasets from HuggingFace.

        This method processes datasets that contain pre-computed embeddings and
        responses, avoiding the need for live model calls. It extracts embeddings
        and responses from the dataset and uses them to simulate the caching
        behavior.

        Args:
            data_entries: List of dictionaries containing dataset entries. Each entry
                must contain prompt, pre-computed embeddings, responses, and latency
                measurements.
            max_samples: Maximum number of samples to process from the dataset.

        Note:
            This method uses pre-computed embeddings and responses from the dataset,
            making it much faster than the custom dataset approach but limiting it
            to specific model combinations available in the dataset.
        """
        logging.info("=" * 80)

        self._warm_cache_from_config()
        logging.info("Running benchmark loop with PRECOMPUTED data")
        logging.info("=" * 80)
        logging.info(f"Mode: OFFLINE (using precomputed embeddings and responses)")
        logging.info(f"Embedding column: {self._emb_col}")
        logging.info(f"Response column: {self._llm_response_col}")
        logging.info(f"Max samples: {max_samples}")
        logging.info(f"Inference engine: {type(self.vcache.vcache_config.inference_engine).__name__}")
        
        embedding_engine = self.vcache.vcache_config.embedding_engine
        if hasattr(embedding_engine, "set_next_embedding"):
            logging.info(f"Embedding engine: BenchmarkEmbeddingEngine (will inject precomputed embeddings)")
        else:
            logging.info(f"Embedding engine: {type(embedding_engine).__name__} (will compute embeddings in real-time)")
        
        logging.info("=" * 80)
        
        # 增量保存配置
        SAVE_INTERVAL = max(1, int(os.getenv("VCACHE_CHECKPOINT_INTERVAL", "5000")))
        checkpoint_file = os.path.join(self.output_folder_path, "checkpoint.json")
        
        # 尝试从 checkpoint 恢复
        start_idx, seen, hits = self._load_resume_checkpoint(checkpoint_file)
                # 恢复统计信息
        
        pbar = tqdm(
            total=min(max_samples, len(data_entries)) - start_idx,
            desc="Processing entries",
            disable=DISABLE_PROGRESS_BAR,
            initial=0,
        )
        logging.info(f"Loaded {len(data_entries)} entries")

        for idx, data_entry in enumerate(data_entries):
            # 跳过已处理的数据
            if idx < start_idx:
                continue
                
            if idx >= max_samples:
                break

            # 1) Get Data
            prompt: str = data_entry["prompt"]
            system_prompt_col = os.environ.get("VCACHE_SYSTEM_PROMPT_COLUMN", "output_format")
            system_prompt: str = data_entry.get(system_prompt_col, "")

            embedding_engine = self.vcache.vcache_config.embedding_engine

            emb_key = self._emb_col or self.embedding_model[0]
            emb_lat_key = self._emb_latency_col or (emb_key + "_lat")
            llm_key = self._llm_response_col or self.llm_model[0]
            llm_lat_key = self._llm_latency_col or (llm_key + "_lat")

            if hasattr(embedding_engine, "set_next_embedding"):
                emb_generation_latency_from_dataset: float = (
                    float(data_entry[emb_lat_key]) if emb_lat_key in data_entry else 0.0
                )
            else:
                emb_generation_latency_from_dataset = 0.0

            llm_generation_latency: float = (
                float(data_entry[llm_lat_key]) if llm_lat_key in data_entry else 0.0
            )

            # 2.1) Direct Inference (No Cache)
            raw_label_response = data_entry[llm_key]
            label_response: str = (
                "" if pd.isna(raw_label_response) else str(raw_label_response)
            )
            latency_direct: float = llm_generation_latency

            # 2.2) vCache Inference (With Cache)
            candidate_embedding = data_entry.get(emb_key, None)
            if candidate_embedding is None and hasattr(embedding_engine, "set_next_embedding"):
                raise ValueError(
                    f"Dataset is missing embedding column '{emb_key}' required for offline embedding injection."
                )

            if (not hasattr(embedding_engine, "set_next_embedding")) and hasattr(
                embedding_engine, "reset_timing"
            ):
                embedding_engine.reset_timing()

            configured_id_col = os.environ.get("VCACHE_ID_COLUMN", "")
            label_id_set: int = data_entry.get(configured_id_col, -1) if configured_id_col else -1
            if label_id_set == -1:
                label_id_set = data_entry.get("id_set", -1)
            if label_id_set == -1:
                label_id_set: int = data_entry.get("ID_Set", -1)

            (
                is_cache_hit,
                cache_response,
                response_metadata,
                nn_metadata,
                latency_vcache_logic,
            ) = self.get_vcache_answer(
                prompt=prompt,
                candidate_embedding=candidate_embedding or [],
                label_response=label_response,
                system_prompt=system_prompt,
                id_set=label_id_set,
            )

            if hasattr(embedding_engine, "set_next_embedding"):
                emb_generation_latency = emb_generation_latency_from_dataset
            elif hasattr(embedding_engine, "get_timing"):
                emb_generation_latency = float(embedding_engine.get_timing())
            else:
                emb_generation_latency = 0.0

            latency_vcache: float = latency_vcache_logic + float(emb_generation_latency)
            if not is_cache_hit:
                latency_vcache += llm_generation_latency

            # This is important for the async logic
            time.sleep(0.002)

            # 3) Update Stats
            self.update_stats(
                is_cache_hit=is_cache_hit,
                label_response=label_response,
                cache_response=cache_response,
                label_id_set=label_id_set,
                response_metadata=response_metadata,
                nn_metadata=nn_metadata,
                latency_direct=latency_direct,
                latency_vcache=latency_vcache,
                prompt=prompt,  # Add prompt for longest prompt tracking
            )

            seen += 1
            hits += int(is_cache_hit)
            
            # 增量保存
            if seen % SAVE_INTERVAL == 0:
                try:
                    # 保存 checkpoint
                    self._save_resume_checkpoint(checkpoint_file, idx, seen, hits)
                    
                    # 保存中间结果
                    self.save_results()
                    logging.info(f"[CHECKPOINT] Saved at index {idx}, processed {seen} samples, hit rate: {hits/seen*100:.2f}%")
                except Exception as e:
                    logging.warning(f"[CHECKPOINT] Failed to save: {e}")
            
            is_last_entry = idx + 1 >= min(max_samples, len(data_entries))
            if (not DISABLE_PROGRESS_BAR) and (seen % 50 == 0 or seen == 1 or is_last_entry):
                hit_summary = self._hit_classification_summary()
                pbar.set_postfix(
                    hits=hit_summary["metric_cache_hits"],
                    hit_rate=f"{hit_summary['cache_hit_rate'] * 100:.2f}%",
                    TP=hit_summary["true_positives"],
                    FP=hit_summary["false_positives"],
                    hit_precision=f"{hit_summary['hit_precision'] * 100:.2f}%",
                )

            pbar.update(1)

        pbar.close()

        self._print_classification_summary()
        
        # 最终保存
        try:
            self.save_results()
            # 删除 checkpoint 文件
            if os.path.exists(checkpoint_file):
                os.remove(checkpoint_file)
            logging.info(f"[CHECKPOINT] Benchmark completed, checkpoint file removed")
        except Exception as e:
            logging.error(f"Failed to save final results: {e}")

    def _warm_cache_from_config(self) -> None:
        """Replay an optional training CSV into vCache without updating test metrics."""
        warm_path = os.environ.get("VCACHE_WARM_CACHE_DATASET", "").strip()
        if not warm_path:
            return
        if not os.path.isfile(warm_path):
            raise FileNotFoundError(f"Warm-cache dataset not found: {warm_path}")

        if warm_path.endswith(".csv"):
            warm_df = pd.read_csv(warm_path)
        elif warm_path.endswith(".parquet"):
            warm_df = pd.read_parquet(warm_path)
        else:
            raise ValueError(f"Unsupported warm-cache dataset format: {warm_path}")

        prompt_col = os.environ.get("VCACHE_PROMPT_COLUMN", "prompt")
        response_col = self._llm_response_col or os.environ.get(
            "VCACHE_RESPONSE_COLUMN", "response"
        )
        id_col = os.environ.get("VCACHE_ID_COLUMN", "ID_Set")
        missing = [c for c in (prompt_col, response_col, id_col) if c not in warm_df.columns]
        if missing:
            raise ValueError(
                f"Warm-cache dataset is missing columns {missing}; available: {list(warm_df.columns)}"
            )

        configured_limit = int(
            os.environ.get("VCACHE_WARM_CACHE_MAX_SAMPLES", str(len(warm_df)))
        )
        warm_entries = warm_df.head(max(0, configured_limit)).to_dict("records")
        embedding_engine = self.vcache.vcache_config.embedding_engine
        system_prompt_col = os.environ.get("VCACHE_SYSTEM_PROMPT_COLUMN", "output_format")

        logging.info(
            "Warming vCache from %s (%d rows); warm-up rows are excluded from metrics",
            warm_path,
            len(warm_entries),
        )
        pbar = tqdm(
            total=len(warm_entries),
            desc="Warming cache",
            disable=DISABLE_PROGRESS_BAR,
        )
        warm_hits = 0
        for entry in warm_entries:
            raw_prompt = entry.get(prompt_col, "")
            prompt = "" if pd.isna(raw_prompt) else str(raw_prompt)
            raw_response = entry.get(response_col, "")
            response = "" if pd.isna(raw_response) else str(raw_response)
            raw_id = entry.get(id_col, -1)
            try:
                id_set = -1 if pd.isna(raw_id) else int(raw_id)
            except (TypeError, ValueError):
                id_set = -1
            raw_system_prompt = entry.get(system_prompt_col, "")
            system_prompt = "" if pd.isna(raw_system_prompt) else str(raw_system_prompt)

            candidate_embedding = entry.get(self._emb_col, None) if self._emb_col else None
            if hasattr(embedding_engine, "set_next_embedding") and candidate_embedding is None:
                raise ValueError(
                    f"Warm-cache dataset lacks required embedding column {self._emb_col!r}"
                )
            is_hit, _, _, _, _ = self.get_vcache_answer(
                prompt=prompt,
                candidate_embedding=candidate_embedding or [],
                label_response=response,
                system_prompt=system_prompt,
                id_set=id_set,
            )
            warm_hits += int(is_hit)
            if id_set != -1:
                id_key = str(id_set)
                self._seen_id_set_counts[id_key] = (
                    self._seen_id_set_counts.get(id_key, 0) + 1
                )
            pbar.update(1)
        pbar.close()
        logging.info(
            "Warm cache complete: processed=%d, warm hits=%d, subsequent test metrics start at zero",
            len(warm_entries),
            warm_hits,
        )

    def test_run_benchmark(self, max_samples):
        """Main benchmark execution method that loads data and runs evaluation.

        This method serves as the main entry point for benchmark execution. It
        determines whether to use custom or pre-computed datasets, loads the
        appropriate data, runs the benchmark loop, and generates results.

        Args:
            max_samples: Maximum number of samples to process from the dataset.

        Raises:
            ValueError: If required parameters (filepath, embedding_model, llm_model)
                are not set.
            FileNotFoundError: If the specified dataset file cannot be found.
            Exception: For any other errors during benchmark execution.

        Note:
            Results are automatically saved to JSON and plots are generated upon
            successful completion.
        """
        if not self.filepath or not self.embedding_model or not self.llm_model:
            raise ValueError(
                f"Required parameters not set: filepath: {self.filepath}, embedding_model: {self.embedding_model}, or llm_model: {self.llm_model}"
            )

        try:
            if self.is_custom_dataset:
                logging.info(f"Loading custom dataset: {self.filepath}")
                if self.filepath.endswith(".csv"):
                    try:
                        df = pd.read_csv(self.filepath)
                    except Exception as e:
                        logging.warning(
                            f"Default CSV parser failed ({type(e).__name__}: {e}). Retrying with python engine."
                        )
                        try:
                            df = pd.read_csv(
                                self.filepath,
                                engine="python",
                                on_bad_lines="skip",
                                low_memory=False,
                            )
                        except TypeError:
                            df = pd.read_csv(
                                self.filepath,
                                engine="python",
                                error_bad_lines=False,
                                warn_bad_lines=True,
                                low_memory=False,
                            )
                elif self.filepath.endswith(".parquet"):
                    df = pd.read_parquet(self.filepath)
                else:
                    raise ValueError(
                        f"Unsupported file format (not .csv or .parquet) for custom dataset: {self.filepath}"
                    )

                if isinstance(
                    self.vcache.vcache_config.similarity_evaluator,
                    BenchmarkComparisonSimilarityEvaluator,
                ):
                    id_col = None
                    configured_id_col = os.environ.get("VCACHE_ID_COLUMN", "")
                    if configured_id_col and configured_id_col in df.columns:
                        id_col = configured_id_col
                    elif "ID_Set" in df.columns:
                        id_col = "ID_Set"
                    elif "id_set" in df.columns:
                        id_col = "id_set"

                    has_usable_ids = False
                    if id_col is not None:
                        try:
                            s = pd.to_numeric(df[id_col], errors="coerce").fillna(-1)
                            has_usable_ids = bool((s.astype(int) != -1).any())
                        except Exception:
                            has_usable_ids = False

                    if not has_usable_ids:
                        self.vcache.vcache_config.similarity_evaluator = (
                            StringComparisonSimilarityEvaluator()
                        )
                        try:
                            self.vcache.vcache_policy.similarity_evaluator = (
                                self.vcache.vcache_config.similarity_evaluator
                            )
                        except Exception:
                            pass
                        logging.info(
                            "Custom dataset has no usable ID_Set/id_set values; switched to StringComparisonSimilarityEvaluator (label equality after normalization)."
                        )

                data_iterator = df.to_dict("records")
                prompt_col = os.environ.get("VCACHE_PROMPT_COLUMN", "prompt")
                if prompt_col not in df.columns:
                    raise ValueError(
                        f"Prompt column {prompt_col!r} not found. Available columns: {list(df.columns)}"
                    )
                
                # 清理数据：确保 prompt 列是字符串，处理 NaN 值
                for entry in data_iterator:
                    if prompt_col in entry:
                        # 将 NaN 或 None 转换为空字符串，其他值转换为字符串
                        if pd.isna(entry[prompt_col]) or entry[prompt_col] is None:
                            entry["prompt"] = ""
                        else:
                            entry["prompt"] = str(entry[prompt_col])
                
                logging.info(f"Custom dataset loaded: {len(data_iterator)} entries")

                emb_col = self.embedding_model[0]
                llm_col = self.llm_model[0]

                def _pick_col(candidates: List[str]) -> str | None:
                    for c in candidates:
                        if c and c in df.columns:
                            return c
                    return None

                llm_display = self.llm_model[1]
                # Try multiple column name patterns to find the response column
                llm_resp_col = _pick_col([
                    os.environ.get("VCACHE_RESPONSE_COLUMN", ""),
                    llm_col,                          # e.g., "response_llama_3_8b"
                    llm_display,                      # e.g., "Llama_3_8B_Instruct"
                    llm_display.lower(),              # e.g., "llama_3_8b_instruct"
                    llm_display + "_response",        # e.g., "Llama_3_8B_Instruct_response"
                    llm_display.lower() + "_response" # e.g., "llama_3_8b_instruct_response"
                ])
                requested_response_col = os.environ.get("VCACHE_RESPONSE_COLUMN", "")
                if requested_response_col and requested_response_col not in df.columns:
                    raise ValueError(
                        f"Response column {requested_response_col!r} not found. Available columns: {list(df.columns)}"
                    )
                
                logging.info(f"[OFFLINE MODE CHECK] Looking for answer column...")
                logging.info(f"[OFFLINE MODE CHECK] Candidates: {[llm_col, llm_display, llm_display.lower(), llm_display + '_response']}")
                logging.info(f"[OFFLINE MODE CHECK] Found column: {llm_resp_col}")
                
                llm_lat_col = None
                if llm_resp_col is not None:
                    llm_lat_col = _pick_col([
                        os.environ.get("VCACHE_RESPONSE_LATENCY_COLUMN", ""),
                        llm_resp_col + "_lat",        # e.g., "Llama_3_8B_Instruct_response_lat"
                        llm_col + "_lat",             # e.g., "response_llama_3_8b_lat"
                        llm_display + "_lat",         # e.g., "Llama_3_8B_Instruct_lat"
                        llm_display.lower() + "_lat", # e.g., "llama_3_8b_instruct_lat"
                        llm_display + "_response_lat", # e.g., "Llama_3_8B_Instruct_response_lat"
                    ])
                    
                    logging.info(f"[OFFLINE MODE CHECK] Found latency column: {llm_lat_col}")
                    logging.info(f"[OFFLINE MODE CHECK] ✓ Using OFFLINE mode - will read answers from CSV column '{llm_resp_col}'")

                emb_lat_col = _pick_col([
                    emb_col + "_lat",
                    self.embedding_model[1] + "_lat",
                    self.embedding_model[1].lower() + "_lat",
                ])
                emb_value_col = _pick_col([
                    os.environ.get("VCACHE_EMBEDDING_COLUMN", ""),
                    emb_col,
                    self.embedding_model[1],
                    self.embedding_model[1].lower(),
                ])
                requested_embedding_col = os.environ.get("VCACHE_EMBEDDING_COLUMN", "")
                if requested_embedding_col and requested_embedding_col not in df.columns:
                    raise ValueError(
                        f"Embedding column {requested_embedding_col!r} not found. Available columns: {list(df.columns)}"
                    )
                
                # 添加详细的 embedding 检测日志
                logging.info(f"[EMBEDDING MODE CHECK] Looking for embedding column...")
                logging.info(f"[EMBEDDING MODE CHECK] Candidates: {[emb_col, self.embedding_model[1], self.embedding_model[1].lower()]}")
                logging.info(f"[EMBEDDING MODE CHECK] Found embedding column: {emb_value_col}")
                logging.info(f"[EMBEDDING MODE CHECK] Found embedding latency column: {emb_lat_col}")
                
                if emb_value_col is not None:
                    logging.info(f"[EMBEDDING MODE CHECK] ✓ Using PRECOMPUTED embeddings from CSV column '{emb_value_col}'")
                    logging.info(f"[EMBEDDING MODE CHECK] ✓ Will use BenchmarkEmbeddingEngine (offline mode)")
                    logging.info(f"[EMBEDDING MODE CHECK] ✓ No real-time embedding computation needed!")
                else:
                    logging.info(f"[EMBEDDING MODE CHECK] ✗ No embedding column found")
                    logging.info(f"[EMBEDDING MODE CHECK] ✗ Will compute embeddings in real-time (may be slow)")
                    logging.info(f"[EMBEDDING MODE CHECK] ✗ Cache will grow and KNN search will slow down")

                if llm_resp_col is not None:
                    if not hasattr(
                        self.vcache.vcache_config.inference_engine, "set_next_response"
                    ):
                        self.vcache.vcache_config.inference_engine = BenchmarkInferenceEngine()
                    if llm_lat_col is None:
                        logging.warning(
                            "No LLM latency column found; direct-inference latency will be recorded as 0.0 seconds."
                        )

                    # Persist resolved columns for use inside run_benchmark_loop
                    self._llm_response_col = llm_resp_col
                    self._llm_latency_col = llm_lat_col
                    self._emb_col = emb_value_col
                    self._emb_latency_col = emb_lat_col

                    self.run_benchmark_loop(data_iterator, max_samples)
                else:
                    # No labeled responses in the CSV -> must run live LLM inference
                    # Use local transformers instead of vLLM
                    logging.info(f"[OFFLINE MODE CHECK] ✗ No answer column found - using ONLINE mode (will call LLM)")
                    logging.info(f"[OFFLINE MODE CHECK] Available columns: {list(df.columns)}")
                    use_local_transformers = os.environ.get("USE_LOCAL_TRANSFORMERS", "1").strip() in ("1", "true", "True", "yes")
                    
                    if use_local_transformers:
                        from vcache.inference_engine.strategies.transformers_local import TransformersLocalInferenceEngine
                        
                        # Model configuration
                        local_model_dir = os.environ.get(
                            "LOCAL_MODEL_DIR", os.path.expanduser("~/.cache/vcache/models")
                        )
                        model_name = os.environ.get("LOCAL_MODEL_NAME", "Qwen/Qwen2.5-7B-Instruct")
                        local_model_path = os.path.join(local_model_dir, model_name.replace("/", "--"))
                        
                        # Check if model exists locally, if not download it
                        if not os.path.exists(local_model_path):
                            logging.info(f"Model not found at {local_model_path}, downloading from HuggingFace...")
                            try:
                                from huggingface_hub import snapshot_download
                                os.makedirs(local_model_dir, exist_ok=True)
                                snapshot_download(
                                    repo_id=model_name,
                                    local_dir=local_model_path,
                                    local_dir_use_symlinks=False,
                                )
                                logging.info(f"Model downloaded successfully to {local_model_path}")
                            except Exception as e:
                                logging.error(f"Failed to download model: {e}")
                                logging.info("Using model name directly (will download to cache)")
                                local_model_path = model_name
                        else:
                            logging.info(f"Using local model from {local_model_path}")
                        
                        # Initialize transformers inference engine
                        device = os.environ.get("INFERENCE_DEVICE", "cuda:0")
                        logging.info(f"[DEBUG] Before setting inference_engine: {type(self.vcache.vcache_config.inference_engine).__name__}")
                        
                        transformers_engine = TransformersLocalInferenceEngine(
                            model_name_or_path=local_model_path,
                            device=device,
                            temperature=float(os.environ.get("LOCAL_MODEL_TEMPERATURE", "0.8")),
                            max_new_tokens=int(os.environ.get("LOCAL_MODEL_MAX_NEW_TOKENS", "512")),
                        )
                        
                        # 重要：需要同时更新 config 和 policy 中的 inference_engine
                        self.vcache.vcache_config.inference_engine = transformers_engine
                        self.vcache.vcache_policy.inference_engine = transformers_engine
                        
                        logging.info(f"[DEBUG] After setting inference_engine in config: {type(self.vcache.vcache_config.inference_engine).__name__}")
                        logging.info(f"[DEBUG] After setting inference_engine in policy: {type(self.vcache.vcache_policy.inference_engine).__name__}")
                        logging.info(f"Initialized Transformers with model: {local_model_path}, device: {device}")
                    else:
                        # Use online API (SiliconFlow)
                        llm_model_name = os.environ.get(
                            "API_MODEL_NAME", self.llm_model[1].lower()
                        )
                        self.vcache.vcache_config.inference_engine = SiliconFlowInferenceEngine(
                            model_name=llm_model_name,
                            base_url=os.environ.get(
                                "API_BASE_URL",
                                "https://dashscope.aliyuncs.com/compatible-mode/v1",
                            ),
                            temperature=float(os.environ.get("API_TEMPERATURE", "0.3")),
                        )
                        self.vcache.vcache_policy.inference_engine = (
                            self.vcache.vcache_config.inference_engine
                        )
                        logging.info(f"Using SiliconFlow with model: {llm_model_name}")
                    
                    self.run_benchmark_loop_custom(data_iterator, max_samples)
            elif "/" in self.filepath:
                logging.info(f"Loading Hugging Face dataset: {self.filepath}")
                # Optional HF auth token to avoid rate limits (works with HF mirror too).
                # Prefer setting this in your shell: `export HF_TOKEN=...`
                hf_token = os.environ.get("HF_TOKEN") or os.environ.get(
                    "HUGGINGFACEHUB_API_TOKEN"
                )
                data_iterator = load_dataset(
                    self.filepath, split=f"train[:{max_samples}]", token=hf_token
                )
                self.run_benchmark_loop(data_iterator, max_samples)

        except FileNotFoundError as e:
            logging.error(f"Benchmark dataset file not found: {e}")
            raise
        except Exception:
            logging.exception("Error processing benchmark")
            raise

        self.dump_results_to_json()

        _apply_plot_color_overrides()
        generate_individual_plots(
            self._metric_scoped_plot_view(),
            font_size=PLOT_FONT_SIZE,
            is_static=self.is_static_threshold,
            parameter=self.threshold if self.is_static_threshold else self.delta,
        )

    def update_stats(
        self,
        *,
        is_cache_hit: bool,
        label_response: str,
        cache_response: str,
        label_id_set: int,
        response_metadata: EmbeddingMetadataObj,
        nn_metadata: EmbeddingMetadataObj,
        latency_direct: float,
        latency_vcache: float,
        prompt: str | None = None,
        similarity_score: float | None = None,
    ):
        # Record longest prompt details if applicable
        if prompt is not None and self._longest_prompts_set:
            self._record_longest_prompt_details(
                prompt=prompt,
                is_cache_hit=is_cache_hit,
                cache_response=cache_response,
                nn_metadata=nn_metadata,
                similarity_score=similarity_score,
            )
        
        labeled = label_id_set != -1
        id_key = str(label_id_set) if labeled else None
        ground_truth_reusable = bool(
            labeled and self._seen_id_set_counts.get(id_key, 0) > 0
        )
        self.ground_truth_reusable_list.append(int(ground_truth_reusable))

        candidate_metadata = response_metadata if is_cache_hit else nn_metadata
        candidate_id_set = getattr(candidate_metadata, "id_set", -999999)
        candidate_prompt = getattr(candidate_metadata, "prompt", None)
        candidate_response = getattr(candidate_metadata, "response", "")
        policy = getattr(self.vcache, "vcache_policy", None)
        decision_trace = dict(getattr(policy, "last_decision_trace", {}) or {})

        if is_cache_hit:
            self.cache_hit_list.append(1)
            self.cache_miss_list.append(0)
            if labeled:
                cache_response_correct = int(label_id_set) == int(candidate_id_set)
            else:
                cache_response_correct = answers_have_same_meaning_static(
                    label_response, cache_response
                )
            classification = "TP" if cache_response_correct else "FP"
        else:
            self.cache_hit_list.append(0)
            self.cache_miss_list.append(1)
            if labeled:
                # Ground truth is cache availability, independent of which item
                # happened to be the nearest neighbour.
                classification = "FN" if ground_truth_reusable else "TN"
            else:
                nn_response_correct = answers_have_same_meaning_static(
                    label_response, candidate_response
                )
                classification = "FN" if nn_response_correct else "TN"

        self.tp_list.append(int(classification == "TP"))
        self.fp_list.append(int(classification == "FP"))
        self.tn_list.append(int(classification == "TN"))
        self.fn_list.append(int(classification == "FN"))

        # Try to expose the score already retained by the policy without
        # performing an additional nearest-neighbour query.
        if similarity_score is None:
            trace_similarity = decision_trace.get("similarity_score")
            if trace_similarity is not None:
                try:
                    similarity_score = float(trace_similarity)
                except (TypeError, ValueError):
                    similarity_score = None
        if similarity_score is None:
            try:
                candidates = getattr(self.vcache.vcache_policy, "_debug_top3_candidates", None) or []
                candidate_embedding_id = getattr(candidate_metadata, "embedding_id", None)
                for metadata, score in candidates:
                    if getattr(metadata, "embedding_id", None) == candidate_embedding_id:
                        similarity_score = float(score)
                        break
            except Exception:
                similarity_score = None

        # Retain every hit/error (TP/FP/FN); only abundant TN examples are
        # bounded. Cache misses additionally use reservoir sampling so costly
        # component-level diagnostics are computed only for retained samples.
        keep_in_main_audit = (
            classification != "TN"
            or len(self.hit_audit_samples) < self.hit_audit_limit
        )
        cache_miss_reservoir_index = None
        if (
            not is_cache_hit
            and ground_truth_reusable
            and self.cache_miss_audit_limit > 0
        ):
            self._cache_miss_seen += 1
            if len(self.cache_miss_audit_samples) < self.cache_miss_audit_limit:
                cache_miss_reservoir_index = len(self.cache_miss_audit_samples)
            else:
                replace_index = self._cache_miss_audit_rng.randrange(
                    self._cache_miss_seen
                )
                if replace_index < self.cache_miss_audit_limit:
                    cache_miss_reservoir_index = replace_index

        if keep_in_main_audit or cache_miss_reservoir_index is not None:
            current_question, current_history = _split_ucloud_question_history(prompt)
            candidate_question, candidate_history = _split_ucloud_question_history(candidate_prompt)
            evaluator = getattr(answers_have_same_meaning_static, "__self__", None)
            score_fn = getattr(evaluator, "score", None)
            try:
                response_similarity = (
                    float(score_fn(label_response, candidate_response))
                    if score_fn and candidate_response else None
                )
            except Exception:
                response_similarity = None

            question_similarity = None
            history_similarity = None
            nominal_weighted_similarity = None
            retrieval_formula_mode = None
            try:
                embedding_engine = self.vcache.vcache_config.embedding_engine
                split_prompt = getattr(embedding_engine, "split_prompt", None)
                normalized_embedding = getattr(
                    embedding_engine, "_normalized_embedding", None
                )
                if split_prompt and normalized_embedding and candidate_prompt:
                    current_q, current_h = split_prompt(prompt)
                    candidate_q, candidate_h = split_prompt(candidate_prompt)
                    current_q_vec = np.asarray(normalized_embedding(current_q))
                    candidate_q_vec = np.asarray(normalized_embedding(candidate_q))
                    current_h_vec = np.asarray(
                        normalized_embedding(current_h or current_q)
                    )
                    candidate_h_vec = np.asarray(
                        normalized_embedding(candidate_h or candidate_q)
                    )
                    question_similarity = float(current_q_vec @ candidate_q_vec)
                    history_similarity = float(current_h_vec @ candidate_h_vec)
                    question_weight = float(
                        getattr(embedding_engine, "question_weight", 0.7)
                    )
                    nominal_weighted_similarity = float(
                        question_weight * question_similarity
                        + (1.0 - question_weight) * history_similarity
                    )
                    token_only = getattr(
                        embedding_engine, "is_token_only_question", lambda _: False
                    )
                    retrieval_formula_mode = (
                        "token_only_history_dynamic"
                        if token_only(current_q)
                        else "weighted_question_plus_history"
                    )
            except Exception as component_error:
                decision_trace.setdefault(
                    "component_similarity_error", repr(component_error)
                )

            top_k_candidates = list(decision_trace.get("top_k_candidates", []) or [])
            correct_id_best_rank = None
            for top_k_candidate in top_k_candidates:
                try:
                    if int(top_k_candidate.get("id_set")) == int(label_id_set):
                        correct_id_best_rank = int(top_k_candidate.get("rank"))
                        break
                except (TypeError, ValueError):
                    continue
            audit_sample = {
                    "sample_index": len(self.cache_hit_list) - 1,
                    "classification": classification,
                    "ground_truth_reusable": ground_truth_reusable if labeled else None,
                    "current_id_set": label_id_set if labeled else None,
                    "candidate_id_set": candidate_id_set if candidate_id_set != -999999 else None,
                    "current_prompt": prompt,
                    "current_question": current_question,
                    "current_dialogue_history": current_history,
                    "candidate_prompt": candidate_prompt,
                    "candidate_question": candidate_question,
                    "candidate_dialogue_history": candidate_history,
                    "cached_prompt": candidate_prompt,
                    "nearest_neighbor_prompt": candidate_prompt,
                    "current_response": label_response,
                    "candidate_response": candidate_response,
                    "cached_response": candidate_response,
                    "nearest_neighbor_response": candidate_response,
                    "nearest_neighbor_id_set": candidate_id_set if candidate_id_set != -999999 else None,
                    "retrieval_similarity": similarity_score,
                    "question_similarity": question_similarity,
                    "history_similarity": history_similarity,
                    "nominal_weighted_similarity": nominal_weighted_similarity,
                    "retrieval_formula_mode": retrieval_formula_mode,
                    "response_similarity": response_similarity,
                    "dynamic_threshold_t_hat": decision_trace.get("t_hat"),
                    "bayesian_tau": decision_trace.get("tau"),
                    "bayesian_random_draw_u": decision_trace.get("random_draw_u"),
                    "bayesian_action": decision_trace.get("bayesian_action"),
                    "decision_reason": decision_trace.get("decision_reason"),
                    "observation_count": decision_trace.get("observation_count"),
                    "min_observations": decision_trace.get("min_observations"),
                    "top_k_candidates": top_k_candidates,
                    "correct_id_present_in_top_k": correct_id_best_rank is not None,
                    "correct_id_best_rank": correct_id_best_rank,
                    # Optional key-selector rerank diagnostics.  These are
                    # populated by benchmark_ucloud when selector mode is on.
                    "retrieval_mode": decision_trace.get("retrieval_mode"),
                    "selector_similarity_mode": decision_trace.get("selector_similarity_mode"),
                    "coarse_top_k": decision_trace.get("coarse_top_k"),
                    "coarse_candidates": decision_trace.get("coarse_candidates"),
                    "rerank_similarity": decision_trace.get("rerank_similarity"),
                    "query_prompt_full": decision_trace.get("query_prompt_full"),
                    "cached_prompt_full": decision_trace.get("cached_prompt_full"),
                    "query_selected_keywords": decision_trace.get("query_selected_keywords"),
                    "query_selected_text": decision_trace.get("query_selected_text"),
                    "cached_selected_keywords": decision_trace.get("cached_selected_keywords"),
                    "cached_selected_text": decision_trace.get("cached_selected_text"),
                    # Whenever selector retrieval chose a candidate with a
                    # different ID_Set, these fields describe the best
                    # already-cached item with the correct ID_Set. This is
                    # populated even if the policy ultimately rejects the wrong
                    # candidate, so it is available for both FP and miss/FN
                    # retrieval diagnostics.
                    "retrieved_candidate_id_mismatch": decision_trace.get("retrieved_candidate_id_mismatch"),
                    "wrong_candidate_audit_included": decision_trace.get("wrong_candidate_audit_included"),
                    "wrong_hit_correct_cached_candidate_found": decision_trace.get("wrong_hit_correct_cached_candidate_found"),
                    "correct_cached_embedding_id": decision_trace.get("correct_cached_embedding_id"),
                    "correct_cached_id_set": decision_trace.get("correct_cached_id_set"),
                    "correct_cached_prompt_full": decision_trace.get("correct_cached_prompt_full"),
                    "correct_cached_response": decision_trace.get("correct_cached_response"),
                    "correct_cached_selector_similarity": decision_trace.get("correct_cached_selector_similarity"),
                    "correct_cached_selected_keywords": decision_trace.get("correct_cached_selected_keywords"),
                    "correct_cached_selected_text": decision_trace.get("correct_cached_selected_text"),
                    "decision_trace": decision_trace,
                }
            if keep_in_main_audit:
                self.hit_audit_samples.append(audit_sample)

            # Keep a deterministic reservoir sample of reusable cache misses
            # (FN only). TN misses cannot explain reusable-only hit rate.
            if cache_miss_reservoir_index is not None:
                if cache_miss_reservoir_index == len(self.cache_miss_audit_samples):
                    self.cache_miss_audit_samples.append(audit_sample)
                else:
                    self.cache_miss_audit_samples[
                        cache_miss_reservoir_index
                    ] = audit_sample

        if labeled:
            self._seen_id_set_counts[id_key] = self._seen_id_set_counts.get(id_key, 0) + 1

        self.latency_direct_list.append(float(latency_direct))
        self.latency_vcache_list.append(float(latency_vcache))

    def dump_results_to_json(self) -> None:
        """Write the current benchmark metrics and policy diagnostics to JSON."""
        # Initialize dictionaries to avoid NameError during results dumping
        observations_dict: Dict[str, Dict[str, float]] = {}
        gammas_dict: Dict[str, float] = {}
        t_hats_dict: Dict[str, float] = {}
        t_primes_dict: Dict[str, float] = {}
        var_ts_dict: Dict[str, float] = {}

        try:
            metadata_objects: List[EmbeddingMetadataObj] = (
                self.vcache.vcache_config.embedding_metadata_storage.get_all_embedding_metadata_objects()
            )
        except Exception:
            metadata_objects = []

        for metadata_object in metadata_objects:
            try:
                embedding_id = str(metadata_object.embedding_id)
            except Exception:
                continue
            observations_dict[embedding_id] = getattr(metadata_object, "observations", {})
            gammas_dict[embedding_id] = getattr(metadata_object, "gamma", None)
            t_hats_dict[embedding_id] = getattr(metadata_object, "t_hat", None)
            t_primes_dict[embedding_id] = getattr(metadata_object, "t_prime", None)
            var_ts_dict[embedding_id] = getattr(metadata_object, "var_t", None)

        self.observations_dict = observations_dict
        self.gammas_dict = gammas_dict
        self.t_hats_dict = t_hats_dict
        self.t_primes_dict = t_primes_dict
        self.var_ts_dict = var_ts_dict

        try:
            global_observations_dict = self.vcache.vcache_policy.global_observations
            global_gamma = self.vcache.vcache_policy.bayesian.global_gamma
            global_t_hat = self.vcache.vcache_policy.bayesian.global_t_hat
            global_t_prime = self.vcache.vcache_policy.bayesian.global_t_prime
            global_var_t = self.vcache.vcache_policy.bayesian.global_var_t
        except Exception:
            global_observations_dict = {}
            global_gamma = None
            global_t_hat = None
            global_t_prime = None
            global_var_t = None

        metric_eligible_list = (
            [int(flag) for flag in self.ground_truth_reusable_list]
            if REUSABLE_ONLY_HIT_RATE
            else [1] * len(self.cache_hit_list)
        )

        def metric_values(values: List) -> List:
            if not REUSABLE_ONLY_HIT_RATE:
                return list(values)
            return [
                value * metric_eligible_list[index]
                if index < len(metric_eligible_list)
                else 0
                for index, value in enumerate(values)
            ]

        metric_hit_audit_samples = (
            [
                sample for sample in self.hit_audit_samples
                if bool(sample.get("ground_truth_reusable"))
            ]
            if REUSABLE_ONLY_HIT_RATE
            else self.hit_audit_samples
        )

        data = {
            "config": {
                "filepath": self.filepath,
                "embedding_model": self.embedding_model,
                "llm_model": self.llm_model,
                "eviction_policy": str(self.eviction_policy),
                "is_static_threshold": self.is_static_threshold,
                "threshold": self.threshold,
                "delta": self.delta,
                "metric_scope": (
                    "reusable_only" if REUSABLE_ONLY_HIT_RATE else "all"
                ),
            },
            "cache_hit_list": metric_values(self.cache_hit_list),
            "cache_miss_list": metric_values(self.cache_miss_list),
            "tp_list": metric_values(self.tp_list),
            "fp_list": metric_values(self.fp_list),
            "tn_list": metric_values(self.tn_list),
            "fn_list": metric_values(self.fn_list),
            "ground_truth_reusable_list": list(self.ground_truth_reusable_list),
            "metric_eligible_list": metric_eligible_list,
            "overall_cache_hit_list": self.cache_hit_list,
            "overall_cache_miss_list": self.cache_miss_list,
            "overall_tp_list": self.tp_list,
            "overall_fp_list": self.fp_list,
            "overall_tn_list": self.tn_list,
            "overall_fn_list": self.fn_list,
            "overall_ground_truth_reusable_list": self.ground_truth_reusable_list,
            "hit_classification_summary": self._hit_classification_summary(),
            "hit_classification_definition": {
                "ground_truth_reusable": "an earlier processed request has the same ID_Set",
                "TP": "cache hit and returned candidate has the same ID_Set",
                "FP": "cache hit but returned candidate has a different ID_Set",
                "FN": "cache miss although an earlier request has the same ID_Set",
                "TN": "cache miss and no earlier request has the same ID_Set",
                "recall": "TP / ground_truth_reusable for labeled datasets",
                "cache_hit_rate": (
                    "hits among requests with an earlier same-ID_Set / ground_truth_reusable"
                    if REUSABLE_ONLY_HIT_RATE
                    else "all cache hits / all processed requests"
                ),
            },
            "hit_audit_samples": metric_hit_audit_samples,
            "overall_hit_audit_samples": self.hit_audit_samples,
            "latency_direct_list": list(self.latency_direct_list),
            "latency_vectorq_list": list(self.latency_vcache_list),
            "overall_latency_direct_list": self.latency_direct_list,
            "overall_latency_vectorq_list": self.latency_vcache_list,
            "observations_dict": self.observations_dict,
            "gammas_dict": self.gammas_dict,
            "t_hats_dict": self.t_hats_dict,
            "t_primes_dict": self.t_primes_dict,
            "var_ts_dict": self.var_ts_dict,
            "global_observations_dict": global_observations_dict,
            "global_gamma": global_gamma,
            "global_t_hat": global_t_hat,
            "global_t_prime": global_t_prime,
            "global_var_t": global_var_t,
            "longest_prompts_details": self._longest_prompts_details,
        }
        
        # Add statistics file info if loaded
        if self._prompt_statistics_file:
            data["config"]["prompt_statistics_file"] = self._prompt_statistics_file
            data["config"]["longest_prompts_tracked"] = len(self._longest_prompts_set)

        try:
            policy = getattr(self.vcache, "vcache_policy", None)
            if isinstance(policy, VerifiedSplitterDecisionPolicy):
                data["config"]["splitter_candidate_selection"] = getattr(
                    policy, "candidate_selection", None
                )
                data["config"]["splitter_candidate_k"] = getattr(policy, "candidate_k", None)
                data["config"]["splitter_use_cached_candidate_segments"] = getattr(
                    policy, "use_cached_candidate_segments", None
                )
                data["config"]["splitter_device"] = getattr(policy, "device", None)
                data["config"]["splitter_checkpoint"] = SPLITTER_CHECKPOINT
        except Exception:
            pass

        filepath = self.output_folder_path + f"/results_{self.timestamp}.json"
        _atomic_dump_json(filepath, data, indent=4)
        logging.info(f"Results successfully dumped to {filepath}")

        audit_by_classification = {
            name: [
                sample for sample in metric_hit_audit_samples
                if sample.get("classification") == name
            ]
            for name in ("TP", "FP", "TN", "FN")
        }
        overall_audit_by_classification = {
            name: [
                sample for sample in self.hit_audit_samples
                if sample.get("classification") == name
            ]
            for name in ("TP", "FP", "TN", "FN")
        }
        audit_filepath = (
            self.output_folder_path
            + f"/classification_audit_{self.timestamp}.json"
        )
        _atomic_dump_json(
            audit_filepath,
            {
                "source_results": filepath,
                "summary": self._hit_classification_summary(),
                "counts_in_audit_file": {
                    key: len(value) for key, value in audit_by_classification.items()
                },
                "overall_counts_in_audit_file": {
                    key: len(value)
                    for key, value in overall_audit_by_classification.items()
                },
                "samples": audit_by_classification,
                "overall_samples": overall_audit_by_classification,
            },
            ensure_ascii=False,
            indent=2,
        )
        logging.info(f"Classification audit successfully dumped to {audit_filepath}")

        # Compact, non-duplicated selector audit containing every actual error:
        # FP = wrong cache hit; FN = a reusable request that did not hit.
        # The legacy classification audit intentionally retains aliases such as
        # candidate/cached/nearest_neighbor for compatibility.  This file keeps
        # only one representation of the query, retrieved neighbor, and best
        # available same-ID_Set cache candidate.
        compact_error_samples = []
        all_error_samples = sorted(
            overall_audit_by_classification["FP"]
            + overall_audit_by_classification["FN"],
            key=lambda sample: int(sample.get("sample_index", -1)),
        )
        for sample in all_error_samples:
            classification = sample.get("classification")
            correct_found = bool(
                sample.get("wrong_hit_correct_cached_candidate_found")
            )
            compact_error_samples.append(
                {
                    "sample_index": sample.get("sample_index"),
                    "classification": classification,
                    "cache_hit": classification == "FP",
                    "current_id_set": sample.get("current_id_set"),
                    "current_prompt": sample.get("current_prompt"),
                    "current_response": sample.get("current_response"),
                    "query_selected_keywords": sample.get(
                        "query_selected_keywords"
                    ),
                    "retrieved_neighbor": {
                        "id_set": sample.get("candidate_id_set"),
                        "prompt": (
                            sample.get("cached_prompt_full")
                            or sample.get("candidate_prompt")
                        ),
                        "response": sample.get("candidate_response"),
                        "similarity": (
                            sample.get("rerank_similarity")
                            if sample.get("rerank_similarity") is not None
                            else sample.get("retrieval_similarity")
                        ),
                        "selected_keywords": sample.get(
                            "cached_selected_keywords"
                        ),
                    },
                    "expected_correct_cache": {
                        "found": correct_found,
                        "embedding_id": sample.get(
                            "correct_cached_embedding_id"
                        ),
                        "id_set": sample.get("correct_cached_id_set"),
                        "prompt": sample.get("correct_cached_prompt_full"),
                        "response": sample.get("correct_cached_response"),
                        "similarity": sample.get(
                            "correct_cached_selector_similarity"
                        ),
                        "selected_keywords": sample.get(
                            "correct_cached_selected_keywords"
                        ),
                    },
                    "decision": {
                        "reason": sample.get("decision_reason"),
                        "bayesian_action": sample.get("bayesian_action"),
                    },
                }
            )

        compact_error_filepath = (
            self.output_folder_path
            + f"/keyselect_error_audit_{self.timestamp}.json"
        )
        _atomic_dump_json(
            compact_error_filepath,
            {
                "source_classification_audit": audit_filepath,
                "definition": {
                    "FP": "cache hit returned a different ID_Set",
                    "FN": "cache miss although an earlier request had the same ID_Set",
                },
                "contains_all_fp_and_fn": True,
                "false_positive_count": len(
                    overall_audit_by_classification["FP"]
                ),
                "false_negative_count": len(
                    overall_audit_by_classification["FN"]
                ),
                "error_sample_count": len(compact_error_samples),
                "samples": compact_error_samples,
            },
            ensure_ascii=False,
            indent=2,
        )
        logging.info(
            "Compact key-selector error audit successfully dumped to "
            f"{compact_error_filepath} ({len(compact_error_samples)} samples)"
        )

        # Write a compact, deterministic FN sample for diagnosing why requests
        # that had an earlier same-ID_Set item still missed the cache.  Samples
        # are spread over the whole run instead of taking only the first N.
        fn_samples = overall_audit_by_classification["FN"]
        fn_sample_limit = max(
            0, int(os.getenv("VCACHE_FN_AUDIT_SAMPLE_LIMIT", "100"))
        )
        if fn_sample_limit and len(fn_samples) > fn_sample_limit:
            if fn_sample_limit == 1:
                sampled_fn = [fn_samples[len(fn_samples) // 2]]
            else:
                sampled_indices = [
                    round(index * (len(fn_samples) - 1) / (fn_sample_limit - 1))
                    for index in range(fn_sample_limit)
                ]
                sampled_fn = [fn_samples[index] for index in sampled_indices]
        else:
            sampled_fn = list(fn_samples)

        fn_audit_filepath = (
            self.output_folder_path + f"/fn_miss_analysis_{self.timestamp}.json"
        )
        _atomic_dump_json(
            fn_audit_filepath,
            {
                "source_results": filepath,
                "definition": (
                    "FN means the current request had an earlier processed "
                    "request with the same ID_Set, but vCache did not hit."
                ),
                "min_observations_note": (
                    "min_observations=1 only permits exploitation after the "
                    "observation requirement; it does not guarantee a hit. "
                    "Retrieval similarity, the decision threshold, candidate "
                    "selection, and cache eviction still apply."
                ),
                "total_false_negatives": len(fn_samples),
                "sample_limit": fn_sample_limit,
                "sampled_false_negatives": len(sampled_fn),
                "samples": sampled_fn,
            },
            ensure_ascii=False,
            indent=2,
        )
        logging.info(
            f"FN miss analysis successfully dumped to {fn_audit_filepath} "
            f"({len(sampled_fn)}/{len(fn_samples)} FN samples)"
        )

        cache_miss_audit_filepath = (
            self.output_folder_path
            + f"/reusable_cache_miss_analysis_{self.timestamp}.json"
        )
        _atomic_dump_json(
            cache_miss_audit_filepath,
            {
                "source_results": filepath,
                "definition": (
                    "A reusable cache miss is an FN: vCache did not reuse a "
                    "response even though an earlier processed request had "
                    "the same ID_Set. TN samples are deliberately excluded."
                ),
                "selection_rule": (
                    "cache_miss == 1 and ground_truth_reusable == true"
                ),
                "total_reusable_cache_misses_seen": self._cache_miss_seen,
                "reservoir_sample_limit": self.cache_miss_audit_limit,
                "sampled_reusable_cache_misses": len(
                    self.cache_miss_audit_samples
                ),
                "samples": self.cache_miss_audit_samples,
            },
            ensure_ascii=False,
            indent=2,
        )
        logging.info(
            "Reusable cache-miss analysis successfully dumped to "
            f"{cache_miss_audit_filepath} "
            f"({len(self.cache_miss_audit_samples)}/{self._cache_miss_seen} "
            "reusable cache misses sampled)"
        )

    def save_results(self) -> None:
        """Persist an incremental result snapshot for long-running benchmarks."""
        self.dump_results_to_json()


def _ensure_individual_plots_from_existing_results(path: str) -> None:
    if not os.path.exists(path) or not os.path.isdir(path):
        return

    try:
        files = os.listdir(path)
    except Exception:
        return

    results_files = [
        f for f in files if f.startswith("results_") and f.endswith(".json")
    ]
    if not results_files:
        return

    logging.info(f"Checking individual plots in existing results dir: {path}")
    logging.info(f"Files in dir ({path}): {sorted(files)}")
    logging.info(f"Detected results json files: {sorted(results_files)}")

    for results_file in results_files:
        ts = results_file[len("results_") : -len(".json")]
        pdf_1 = f"accuracy_precision_recall_f1_score_{ts}.pdf"
        pdf_2 = f"error_rate_cache_hit_rate_duration_avg_latency_{ts}.pdf"
        pdf1_path = os.path.join(path, pdf_1)
        pdf2_path = os.path.join(path, pdf_2)
        pdf1_exists = os.path.exists(pdf1_path)
        pdf2_exists = os.path.exists(pdf2_path)
        logging.info(
            f"Plot check for results={results_file}: pdf1_exists={pdf1_exists} ({pdf1_path}), pdf2_exists={pdf2_exists} ({pdf2_path})"
        )
        if pdf1_exists and pdf2_exists:
            continue

        logging.info(
            f"Missing individual plots for {path} (results={results_file}). Regenerating PDFs..."
        )

        try:
            with open(os.path.join(path, results_file), "r") as f:
                data = json.load(f)
        except Exception:
            continue

        try:
            b = type("LoadedBenchmark", (), {})()
            b.cache_hit_list = data.get("cache_hit_list", [])
            b.cache_miss_list = data.get("cache_miss_list", [])
            b.tp_list = data.get("tp_list", [])
            b.fp_list = data.get("fp_list", [])
            b.tn_list = data.get("tn_list", [])
            b.fn_list = data.get("fn_list", [])
            b.metric_eligible_list = data.get(
                "metric_eligible_list", [1] * len(b.cache_hit_list)
            )
            b.latency_direct_list = data.get("latency_direct_list", [])
            b.latency_vcache_list = data.get("latency_vectorq_list", [])
            b.observations_dict = data.get("observations_dict", {})
            b.gammas_dict = data.get("gammas_dict", {})
            b.output_folder_path = path
            b.timestamp = ts

            cfg = data.get("config", {})
            b.metric_scope = cfg.get("metric_scope", "all")
            is_static = bool(cfg.get("is_static_threshold", False))
            if is_static:
                parameter = cfg.get("threshold")
            else:
                parameter = cfg.get("delta")

            if parameter is None:
                continue

            df, _ = convert_to_dataframe_from_benchmark(b)

            _plotter_individual_mod.__plot_accuracy_precision_recall_f1_score(
                benchmark=b,
                df=df,
                font_size=PLOT_FONT_SIZE,
            )
            _plotter_individual_mod.__plot_error_rate_cache_hit_rate_duration_avg_latency(
                benchmark=b,
                df=df,
                font_size=PLOT_FONT_SIZE,
                is_static=is_static,
                parameter=float(parameter),
            )
        except Exception:
            logging.exception(
                f"Failed to regenerate individual plots for {path} (results={results_file})"
            )
            continue


########################################################################################################################
### Helper #############################################################################################################
########################################################################################################################


def __run_baseline(
    vcache_policy: VCachePolicy,
    path: str,
    dataset_file: str,
    embedding_model: Tuple[str, str, str, int],
    llm_model: Tuple[str, str, str, int],
    timestamp: str,
    delta: float,
    threshold: float,
    similarity_evaluator: SimilarityEvaluator,
    eviction_policy: EvictionPolicy,
    max_samples: int,
    is_custom_dataset: bool = False,
    splitter_device: str | None = None,
    splitter_candidate_selection: str | None = None,
    splitter_candidate_k: int | None = None,
    splitter_use_cached_candidate_segments: bool | None = None,
):
    use_precomputed_embeddings = False
    if is_custom_dataset and os.path.isfile(dataset_file):
        try:
            dataset_columns = pd.read_csv(dataset_file, nrows=0).columns
            use_precomputed_embeddings = embedding_model[0] in dataset_columns
        except Exception as e:
            logging.warning(f"Failed to inspect embedding columns in {dataset_file}: {e}")

    if is_custom_dataset:
        llm_model_name = llm_model[1].lower()
        embedding_model_name = embedding_model[1].lower()

        bge_embedder = None
        if use_precomputed_embeddings:
            logging.info(
                f"Using precomputed embeddings from CSV column '{embedding_model[0]}'; skipping BGE model loading."
            )
            embedding_engine = BenchmarkEmbeddingEngine()
        else:
            bge_device = os.environ.get("BGE_DEVICE")
            bge_device_key = bge_device if bge_device and bge_device.strip() else None
            bge_embedder = _CACHED_BGE_EMBEDDER_BY_DEVICE.get(bge_device_key)
            if bge_embedder is None:
                bge_embedder = (
                    BGEEmbeddingModel(device=bge_device)
                    if bge_device is not None and bge_device != ""
                    else BGEEmbeddingModel()
                )
                _CACHED_BGE_EMBEDDER_BY_DEVICE[bge_device_key] = bge_embedder
            embedding_engine = TimedEmbeddingEngine(
                BGEEmbeddingEngine(embedding_model=bge_embedder)
            )

        vcache_config: VCacheConfig = VCacheConfig(
            inference_engine=BenchmarkInferenceEngine(),
            embedding_engine=embedding_engine,
            vector_db=HNSWLibVectorDB(
                similarity_metric_type=SimilarityMetricType.COSINE,
                max_capacity=MAX_VECTOR_DB_CAPACITY,
            ),
            embedding_metadata_storage=InMemoryEmbeddingMetadataStorage(),
            similarity_evaluator=similarity_evaluator,
            eviction_policy=eviction_policy,
        )
    else:
        bge_device = os.environ.get("BGE_DEVICE")
        bge_device_key = bge_device if bge_device and bge_device.strip() else None
        bge_embedder = _CACHED_BGE_EMBEDDER_BY_DEVICE.get(bge_device_key)
        if bge_embedder is None:
            bge_embedder = (
                BGEEmbeddingModel(device=bge_device)
                if bge_device is not None and bge_device != ""
                else BGEEmbeddingModel()
            )
            _CACHED_BGE_EMBEDDER_BY_DEVICE[bge_device_key] = bge_embedder
        vcache_config: VCacheConfig = VCacheConfig(
            inference_engine=BenchmarkInferenceEngine(),
            embedding_engine=TimedEmbeddingEngine(
                BGEEmbeddingEngine(embedding_model=bge_embedder)
            ),
            vector_db=HNSWLibVectorDB(
                similarity_metric_type=SimilarityMetricType.COSINE,
                max_capacity=MAX_VECTOR_DB_CAPACITY,
            ),
            embedding_metadata_storage=InMemoryEmbeddingMetadataStorage(),
            similarity_evaluator=similarity_evaluator,
            eviction_policy=eviction_policy,
        )

    # Attach RL MaxSim splitter for the VerifiedSplitterDecisionPolicy baseline.
    if isinstance(vcache_policy, VerifiedSplitterDecisionPolicy):
        if bge_embedder is None:
            raise ValueError(
                "VCacheSplitter requires a real embedding model. "
                "Run it without precomputed-only embedding mode."
            )
        resolved_splitter_device = splitter_device or SPLITTER_DEVICE
        resolved_candidate_selection = (
            splitter_candidate_selection
            if splitter_candidate_selection is not None
            else SPLITTER_CANDIDATE_SELECTION
        )
        resolved_candidate_k = (
            int(splitter_candidate_k)
            if splitter_candidate_k is not None
            else int(SPLITTER_CANDIDATE_K)
        )
        resolved_use_cached_segments = (
            bool(splitter_use_cached_candidate_segments)
            if splitter_use_cached_candidate_segments is not None
            else bool(SPLITTER_USE_CACHED_CANDIDATE_SEGMENTS)
        )

        if getattr(vcache_policy, "splitter", None) is None:
            if not SPLITTER_CHECKPOINT:
                raise ValueError(
                    "SPLITTER_CHECKPOINT is required for VCacheSplitter baseline. "
                    "Set env var SPLITTER_CHECKPOINT=... (checkpoint file or dir)."
                )

            splitter_cache_key = (str(SPLITTER_CHECKPOINT), str(resolved_splitter_device))
            cached_splitter = _CACHED_MAXSIM_SPLITTER_BY_DEVICE.get(splitter_cache_key)
            if cached_splitter is None:
                cached_splitter = MaxSimSplitter(
                    checkpoint_path=SPLITTER_CHECKPOINT,
                    device=resolved_splitter_device,
                    embedding_model=bge_embedder,
                )
                _CACHED_MAXSIM_SPLITTER_BY_DEVICE[splitter_cache_key] = cached_splitter
            vcache_policy.splitter = cached_splitter

        # Ensure policy settings are synced to the global benchmark config.
        vcache_policy.device = resolved_splitter_device
        vcache_policy.candidate_selection = resolved_candidate_selection
        vcache_policy.candidate_k = int(resolved_candidate_k)
        vcache_policy.use_cached_candidate_segments = bool(resolved_use_cached_segments)

    vcache: VCache = VCache(vcache_config, vcache_policy)

    benchmark = Benchmark(vcache)
    benchmark.filepath = dataset_file
    benchmark.embedding_model = embedding_model
    benchmark.llm_model = llm_model
    benchmark.timestamp = timestamp
    benchmark.threshold = threshold if threshold != -1 else None
    benchmark.delta = delta if delta != -1 else None
    benchmark.is_static_threshold = threshold != -1
    benchmark.output_folder_path = path
    benchmark.eviction_policy = eviction_policy
    benchmark.is_custom_dataset = is_custom_dataset
    
    # Load longest prompts from statistics file if provided
    prompt_stats_file = os.environ.get("PROMPT_STATISTICS_FILE")
    if prompt_stats_file and os.path.exists(prompt_stats_file):
        top_n = int(os.environ.get("LONGEST_PROMPTS_TO_TRACK", "10"))
        benchmark.load_longest_prompts_from_statistics(prompt_stats_file, top_n=top_n)

    benchmark.stats_set_up()

    try:
        benchmark.test_run_benchmark(max_samples)
    except Exception:
        logging.exception("Benchmark execution failed")
        raise


########################################################################################################################
### Main ###############################################################################################################
########################################################################################################################


def main():
    """Main function that orchestrates the complete benchmarking process.

    This function serves as the entry point for the benchmarking system. It:
    1. Sets up the benchmarking environment and output directories
    2. Iterates through all configured RUN_COMBINATIONS
    3. For each combination, runs all specified baselines with their parameter sweeps
    4. Generates combined plots comparing all baselines
    5. Logs timing information and completion status

    The function handles multiple baselines including:
    - vCache Local: Dynamic local threshold adaptation
    - vCache Global: Dynamic global threshold adaptation
    - Berkeley Embedding: Fine-tuned embeddings with static thresholds
    - vCache + Berkeley Embedding: vCache with fine-tuned embeddings
    - IID: Independent and Identically Distributed threshold policy
    - GPTCache: Static threshold-based caching

    Note:
        Configuration is controlled through global variables in the "Benchmark Config"
        section. Modify RUN_COMBINATIONS, BASELINES_TO_RUN, and parameter lists to
        customize the benchmarking process.
    """
    benchmarks_dir = os.path.dirname(os.path.abspath(__file__))

    custom_datasets_dir = os.path.join(benchmarks_dir, "your_datasets")
    if not os.path.exists(custom_datasets_dir):
        os.makedirs(custom_datasets_dir, exist_ok=True)
        logging.info(f"Created directory: {custom_datasets_dir}")

    # Log ALWAYS_CACHE configuration
    logging.info(f"[CONFIG] ALWAYS_CACHE mode: {ALWAYS_CACHE}")
    if ALWAYS_CACHE:
        logging.info("  -> MIN_OBSERVATIONS = 3 (faster convergence)")
        logging.info("  -> EXPLOIT: Store new prompt with its own id_set as response")
        logging.info("  -> EXPLORE: Store new prompt with new response (regardless of correctness)")
    else:
        logging.info("  -> MIN_OBSERVATIONS = 6 (more conservative)")
        logging.info("  -> EXPLOIT: Do not store new prompt")
        logging.info("  -> EXPLORE: Only store when cached answer was incorrect")

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")

    for (
        embedding_model,
        llm_model,
        dataset,
        generate_plots_only,
        similarity_evaluator,
        eviction_policy,
        max_samples,
    ) in RUN_COMBINATIONS:
        logging.info(f"[DEBUG] ===== NEW RUN_COMBINATION =====")
        logging.info(f"[DEBUG] embedding_model={embedding_model}")
        logging.info(f"[DEBUG] llm_model={llm_model}")
        logging.info(f"[DEBUG] dataset={dataset}")
        logging.info(f"[DEBUG] generate_plots_only={generate_plots_only}")
        logging.info(f"[DEBUG] max_samples={max_samples}")
        try:
            requested_embedding = os.environ.get("VCACHE_EMBEDDING_MODEL", "").strip()
            requested_llm = os.environ.get("VCACHE_LLM_MODEL", "").strip()
            if requested_embedding:
                embedding_model = EmbeddingModel[requested_embedding.upper().replace("-", "_")]
            if requested_llm:
                llm_model = LargeLanguageModel[requested_llm.upper().replace("-", "_")]
            dataset_value: str = os.environ.get("VCACHE_DATASET", dataset.value)
            if os.environ.get("VCACHE_MAX_SAMPLES"):
                max_samples = int(os.environ["VCACHE_MAX_SAMPLES"])
            is_custom_dataset: bool = (
                dataset_value.startswith("your_datasets")
                or dataset_value.endswith(".csv")
                or dataset_value.endswith(".parquet")
                or os.path.isabs(dataset_value)
                or os.path.exists(dataset_value)
            )

            if is_custom_dataset:
                # For custom datasets we support either:
                # - a relative path under benchmarks/ (e.g. "your_datasets/foo.csv")
                # - an absolute path (e.g. "/data1/.../foo.csv")
                dataset_path = (
                    dataset_value
                    if os.path.isabs(dataset_value) or os.path.exists(dataset_value)
                    else os.path.join(benchmarks_dir, dataset_value)
                )
                dataset_name = os.path.basename(dataset_path)
                base_dataset_name = dataset_name
                
                # 检查是否是 INSERT_ALL 模式，如果是则在 dataset_name 后加上后缀
                is_insert_all_mode = os.environ.get("VCACHE_INSERT_ALL_MODE", "0") == "1"
                if is_insert_all_mode:
                    # 在文件扩展名前插入 _insert_all
                    name_parts = os.path.splitext(dataset_name)
                    dataset_name = f"{name_parts[0]}_insert_all{name_parts[1]}"
                    logging.info(f"[INSERT_ALL] Modified dataset folder name: {dataset_name}")
                
                if not os.path.exists(dataset_path):
                    logging.warning(f"Custom dataset file not found: {dataset_path}")
                    continue
            else:
                dataset_name = dataset_value
                if "/" in dataset_name:  # HuggingFace dataset
                    dataset_path = dataset_name
                    logging.info(f"Using Hugging Face dataset: {dataset_path}")
                else:
                    logging.warning(
                        f"Dataset {dataset_name} not found. Please check the dataset path."
                    )
                    continue

            logging.info(
                f"\nRunning benchmark for dataset: {dataset_name}, embedding model: {embedding_model.value[1]}, LLM model: {llm_model.value[1]}\n"
            )
            start_time_llm_model = time.time()

            if generate_plots_only.value:
                base_results_path = os.path.join(
                    results_dir,
                    dataset_name,
                    embedding_model.value[1],
                    llm_model.value[1],
                )
                if os.path.exists(base_results_path) and os.path.isdir(base_results_path):
                    try:
                        for d in os.listdir(base_results_path):
                            run_dir = os.path.join(base_results_path, d)
                            if os.path.isdir(run_dir):
                                _ensure_individual_plots_from_existing_results(run_dir)
                    except Exception:
                        pass

            #####################################################
            ### Baseline: vCache Local
            if (
                Baseline.VCacheLocal in BASELINES_TO_RUN
                and not generate_plots_only.value
            ):
                logging.info(f"[DEBUG] ===== VCacheLocal Baseline Starting =====")
                logging.info(f"[DEBUG] DELTAS={DELTAS}")
                logging.info(f"[DEBUG] CONFIDENCE_INTERVALS_ITERATIONS={CONFIDENCE_INTERVALS_ITERATIONS}")
                logging.info(f"[DEBUG] dataset_name={dataset_name}")
                logging.info(f"[DEBUG] embedding_model={embedding_model.value[1]}")
                logging.info(f"[DEBUG] llm_model={llm_model.value[1]}")
                logging.info(f"[DEBUG] results_dir={results_dir}")
                
                for delta in DELTAS:
                    logging.info(f"[DEBUG] Processing delta={delta}")
                    for i in range(0, CONFIDENCE_INTERVALS_ITERATIONS):
                        logging.info(f"[DEBUG] Processing iteration i={i} (run {i+1})")
                        
                        path = os.path.join(
                            results_dir,
                            dataset_name,
                            embedding_model.value[1],
                            llm_model.value[1],
                            f"vcache_local_{delta}_run_{i + 1}",
                        )
                        if is_insert_all_mode:
                            run_folder_name = f"vcache_local_{delta}_run_{i + 1}"
                            path_candidates = [
                                path,
                                os.path.join(
                                    results_dir,
                                    base_dataset_name,
                                    embedding_model.value[1],
                                    llm_model.value[1],
                                    f"{run_folder_name}_insert_all",
                                ),
                                os.path.join(
                                    results_dir,
                                    dataset_name,
                                    embedding_model.value[1],
                                    llm_model.value[1],
                                    f"{run_folder_name}_insert_all",
                                ),
                            ]
                            checkpoint_path = next(
                                (
                                    candidate
                                    for candidate in path_candidates
                                    if os.path.exists(os.path.join(candidate, "checkpoint.json"))
                                ),
                                None,
                            )
                            if checkpoint_path is not None:
                                path = checkpoint_path
                                logging.info(f"[INSERT_ALL] Resuming from checkpoint directory: {path}")
                        
                        logging.info(f"[DEBUG] Full path to check: {path}")
                        logging.info(f"[DEBUG] Path exists: {os.path.exists(path)}")
                        if os.path.exists(path):
                            contents = os.listdir(path)
                            logging.info(f"[DEBUG] Path contents ({len(contents)} items): {contents}")
                            logging.info(f"[DEBUG] Path is empty: {len(contents) == 0}")
                        force_rerun_existing = os.environ.get("VCACHE_FORCE_RERUN", "0") == "1"
                        
                        if (
                            os.path.exists(path)
                            and os.listdir(path)
                            and not os.path.exists(os.path.join(path, "checkpoint.json"))
                            and not force_rerun_existing
                        ):
                            logging.info(f"[DEBUG] SKIPPING - Path exists and is not empty: {path}")
                            logging.info(f"[DEBUG] Will regenerate plots from existing data")
                            _ensure_individual_plots_from_existing_results(path)
                            continue

                        if force_rerun_existing and os.path.exists(path) and os.listdir(path):
                            logging.info(f"[DEBUG] VCACHE_FORCE_RERUN=1, running benchmark despite existing files: {path}")
                        else:
                            logging.info(f"[DEBUG] RUNNING BENCHMARK - Path does not exist or is empty")
                        logging.info(
                            f"vCache Local: Using dynamic threshold with delta: {delta}. Run {i + 1} of {CONFIDENCE_INTERVALS_ITERATIONS}"
                        )

                        __run_baseline(
                            vcache_policy=_make_verified_decision_policy(delta=delta),
                            path=path,
                            dataset_file=dataset_path,
                            embedding_model=embedding_model.value,
                            llm_model=llm_model.value,
                            timestamp=timestamp,
                            delta=delta,
                            threshold=-1,
                            similarity_evaluator=similarity_evaluator,
                            eviction_policy=eviction_policy,
                            max_samples=max_samples,
                            is_custom_dataset=is_custom_dataset,
                        )

            #####################################################
            ### Baseline: vCache Local + POQD Rerank
            if (
                Baseline.VCacheLocalPOQD in BASELINES_TO_RUN
                and not generate_plots_only.value
            ):
                for delta in DELTAS:
                    for i in range(0, CONFIDENCE_INTERVALS_ITERATIONS):
                        path = os.path.join(
                            results_dir,
                            dataset_name,
                            embedding_model.value[1],
                            llm_model.value[1],
                            f"vcache_local_poqd_{delta}_run_{i + 1}",
                        )
                        if os.path.exists(path) and os.listdir(path):
                            _ensure_individual_plots_from_existing_results(path)
                            continue

                        if not VCACHE_RUN_POQD:
                            continue

                        logging.info(
                            f"vCache Local POQD: delta={delta}. Run {i + 1} of {CONFIDENCE_INTERVALS_ITERATIONS}"
                        )

                        __run_baseline(
                            vcache_policy=POQDQueryRerankVerifiedDecisionPolicy(
                                delta=delta,
                                candidate_k=max(1, int(os.getenv("VCACHE_POQD_TOPK", "10"))),
                                poqd_dataset_name=str(os.getenv("VCACHE_POQD_DATASET", "crepe")),
                                poqd_use_phi=bool(int(os.getenv("VCACHE_POQD_USE_PHI", "0"))),
                                prob_agg=str(os.getenv("VCACHE_POQD_PROB_AGG", "prod")),
                                always_cache=ALWAYS_CACHE,
                            ),
                            path=path,
                            dataset_file=dataset_path,
                            embedding_model=embedding_model.value,
                            llm_model=llm_model.value,
                            timestamp=timestamp,
                            delta=delta,
                            threshold=-1,
                            similarity_evaluator=similarity_evaluator,
                            eviction_policy=eviction_policy,
                            max_samples=max_samples,
                            is_custom_dataset=is_custom_dataset,
                        )

            #####################################################
            ### Baseline: vCache Splitter (RL MaxSim)
            if (
                Baseline.VCacheSplitter in BASELINES_TO_RUN
                and not generate_plots_only.value
            ):
                for delta in DELTAS:
                    for candidate_selection in SPLITTER_CANDIDATE_SELECTIONS:
                        candidate_ks = (
                            [-1]
                            if candidate_selection == "all"
                            else SPLITTER_CANDIDATE_KS
                        )
                        for candidate_k in candidate_ks:
                            candidate_k_label = "all" if candidate_k == -1 else str(int(candidate_k))
                            for i in range(0, CONFIDENCE_INTERVALS_ITERATIONS):
                                path = os.path.join(
                                    results_dir,
                                    dataset_name,
                                    embedding_model.value[1],
                                    llm_model.value[1],
                                    f"vcache_splitter_{delta}_{candidate_selection}_{candidate_k_label}_run_{i + 1}",
                                )
                                if os.path.exists(path) and os.listdir(path):
                                    _ensure_individual_plots_from_existing_results(path)
                                    continue

                                logging.info(
                                    f"vCache Splitter: delta={delta} candidate_selection={candidate_selection} candidate_k={candidate_k_label}. Run {i + 1} of {CONFIDENCE_INTERVALS_ITERATIONS}"
                                )

                                __run_baseline(
                                    vcache_policy=VerifiedSplitterDecisionPolicy(
                                        delta=delta,
                                        splitter=None,
                                        device=SPLITTER_DEVICE,
                                        candidate_selection=candidate_selection,
                                        candidate_k=(1 if candidate_k == -1 else int(candidate_k)),
                                        use_cached_candidate_segments=bool(
                                            SPLITTER_USE_CACHED_CANDIDATE_SEGMENTS
                                        ),
                                        always_cache=ALWAYS_CACHE,
                                    ),
                                    path=path,
                                    dataset_file=dataset_path,
                                    embedding_model=embedding_model.value,
                                    llm_model=llm_model.value,
                                    timestamp=timestamp,
                                    delta=delta,
                                    threshold=-1,
                                    similarity_evaluator=similarity_evaluator,
                                    eviction_policy=eviction_policy,
                                    max_samples=max_samples,
                                    is_custom_dataset=is_custom_dataset,
                                    splitter_device=SPLITTER_DEVICE,
                                    splitter_candidate_selection=candidate_selection,
                                    splitter_candidate_k=(None if candidate_k == -1 else int(candidate_k)),
                                    splitter_use_cached_candidate_segments=bool(
                                        SPLITTER_USE_CACHED_CANDIDATE_SEGMENTS
                                    ),
                                )

            #####################################################
            ### Baseline: vCache Global
            if (
                Baseline.VCacheGlobal in BASELINES_TO_RUN
                and not generate_plots_only.value
            ):
                for delta in DELTAS:
                    path = os.path.join(
                        results_dir,
                        dataset_name,
                        embedding_model.value[1],
                        llm_model.value[1],
                        f"vcache_global_{delta}",
                    )
                    if os.path.exists(path) and os.listdir(path):
                        _ensure_individual_plots_from_existing_results(path)
                        continue

                    logging.info(
                        f"vCache Global: Using dynamic threshold with delta: {delta}. Run {i + 1} of {CONFIDENCE_INTERVALS_ITERATIONS}"
                    )

                    __run_baseline(
                        vcache_policy=BenchmarkVerifiedGlobalDecisionPolicy(
                            delta=delta
                        ),
                        path=path,
                        dataset_file=dataset_path,
                        embedding_model=embedding_model.value,
                        llm_model=llm_model.value,
                        timestamp=timestamp,
                        delta=delta,
                        threshold=-1,
                        similarity_evaluator=similarity_evaluator,
                        eviction_policy=eviction_policy,
                        max_samples=max_samples,
                        is_custom_dataset=is_custom_dataset,
                    )

            #####################################################
            ### Baseline: Berkeley Embedding
            if (
                Baseline.BerkeleyEmbedding in BASELINES_TO_RUN
                and not generate_plots_only.value
            ):
                for threshold in STATIC_THRESHOLDS:
                    if embedding_model == EmbeddingModel.E5_MISTRAL_7B:
                        logging.info(
                            f"Skipping Berkeley Embedding for {embedding_model.value[1]}. No fine-tuned Berkeley Embedding for this model."
                        )
                        continue

                    if embedding_model == EmbeddingModel.GTE:
                        berkeley_embedding_model = EmbeddingModel.GTE_FT
                    elif embedding_model == EmbeddingModel.E5_LARGE_V2:
                        berkeley_embedding_model = EmbeddingModel.E5_LARGE_V2_FT
                    else:
                        logging.info(
                            f"Skipping Berkeley Embedding for {embedding_model.value[1]}. No fine-tuned Berkeley Embedding for this model."
                        )
                        continue

                    path = os.path.join(
                        results_dir,
                        dataset_name,
                        berkeley_embedding_model.value[1],
                        llm_model.value[1],
                        f"berkeley_embedding_{threshold}",
                    )
                    if os.path.exists(path) and os.listdir(path):
                        _ensure_individual_plots_from_existing_results(path)
                        continue

                    logging.info(
                        f"Berkeley Embedding: Using static threshold: {threshold}"
                    )

                    __run_baseline(
                        vcache_policy=BenchmarkStaticDecisionPolicy(
                            threshold=threshold
                        ),
                        path=path,
                        dataset_file=dataset_path,
                        embedding_model=berkeley_embedding_model.value,
                        llm_model=llm_model.value,
                        timestamp=timestamp,
                        delta=-1,
                        threshold=threshold,
                        similarity_evaluator=similarity_evaluator,
                        eviction_policy=eviction_policy,
                        max_samples=max_samples,
                        is_custom_dataset=is_custom_dataset,
                    )

            #####################################################
            ### Baseline: vCache + Berkeley Embedding
            if (
                Baseline.VCacheBerkeleyEmbedding in BASELINES_TO_RUN
                and not generate_plots_only.value
            ):
                for delta in DELTAS:
                    for i in range(0, CONFIDENCE_INTERVALS_ITERATIONS):
                        if embedding_model == EmbeddingModel.E5_MISTRAL_7B:
                            logging.info(
                                f"Skipping Berkeley Embedding for {embedding_model.value[1]}. No fine-tuned Berkeley Embedding for this model."
                            )
                            continue

                        if embedding_model == EmbeddingModel.GTE:
                            berkeley_embedding_model = EmbeddingModel.GTE_FT
                        elif embedding_model == EmbeddingModel.E5_LARGE_V2:
                            berkeley_embedding_model = EmbeddingModel.E5_LARGE_V2_FT
                        else:
                            logging.info(
                                f"Skipping Berkeley Embedding for {embedding_model.value[1]}. No fine-tuned Berkeley Embedding for this model."
                            )
                            continue

                        path = os.path.join(
                            results_dir,
                            dataset_name,
                            berkeley_embedding_model.value[1],
                            llm_model.value[1],
                            f"vcache_berkeley_embedding_{delta}_run_{i + 1}",
                        )
                        if os.path.exists(path) and os.listdir(path):
                            _ensure_individual_plots_from_existing_results(path)
                            continue

                        logging.info(
                            f"vCache + Berkeley Embedding: Using dynamic threshold with delta: {delta}. Run {i + 1} of {CONFIDENCE_INTERVALS_ITERATIONS}"
                        )

                        __run_baseline(
                            vcache_policy=_make_verified_decision_policy(delta=delta),
                            path=path,
                            dataset_file=dataset_path,
                            embedding_model=berkeley_embedding_model.value,
                            llm_model=llm_model.value,
                            timestamp=timestamp,
                            delta=delta,
                            threshold=-1,
                            similarity_evaluator=similarity_evaluator,
                            eviction_policy=eviction_policy,
                            max_samples=max_samples,
                            is_custom_dataset=is_custom_dataset,
                        )

            #####################################################
            ### Baseline: IID Local
            if Baseline.IID in BASELINES_TO_RUN and not generate_plots_only.value:
                for delta in DELTAS:
                    for i in range(0, CONFIDENCE_INTERVALS_ITERATIONS):
                        path = os.path.join(
                            results_dir,
                            dataset_name,
                            embedding_model.value[1],
                            llm_model.value[1],
                            f"iid_local_{delta}_run_{i + 1}",
                        )
                        if os.path.exists(path) and os.listdir(path):
                            _ensure_individual_plots_from_existing_results(path)
                            continue

                        logging.info(
                            f"IID: Using delta {delta}. Run {i + 1} of {CONFIDENCE_INTERVALS_ITERATIONS}"
                        )

                        __run_baseline(
                            vcache_policy=BenchmarkVerifiedIIDDecisionPolicy(
                                delta=delta
                            ),
                            path=path,
                            dataset_file=dataset_path,
                            embedding_model=embedding_model.value,
                            llm_model=llm_model.value,
                            timestamp=timestamp,
                            delta=delta,
                            threshold=-1,
                            similarity_evaluator=similarity_evaluator,
                            eviction_policy=eviction_policy,
                            max_samples=max_samples,
                            is_custom_dataset=is_custom_dataset,
                        )

            #####################################################
            ### Baseline: GPTCache
            if Baseline.GPTCache in BASELINES_TO_RUN and not generate_plots_only.value:
                for threshold in STATIC_THRESHOLDS:
                    path = os.path.join(
                        results_dir,
                        dataset_name,
                        embedding_model.value[1],
                        llm_model.value[1],
                        f"gptcache_{threshold}",
                    )
                    if os.path.exists(path) and os.listdir(path):
                        _ensure_individual_plots_from_existing_results(path)
                        continue

                    logging.info(f"GPTCache: Using static threshold: {threshold}")

                    __run_baseline(
                        vcache_policy=BenchmarkStaticDecisionPolicy(
                            threshold=threshold
                        ),
                        path=path,
                        dataset_file=dataset_path,
                        embedding_model=embedding_model.value,
                        llm_model=llm_model.value,
                        timestamp=timestamp,
                        delta=-1,
                        threshold=threshold,
                        similarity_evaluator=similarity_evaluator,
                        eviction_policy=eviction_policy,
                        max_samples=max_samples,
                        is_custom_dataset=is_custom_dataset,
                    )

            #####################################################
            ### Baseline: Sigmoid Probability
            if (
                Baseline.SigmoidProbability in BASELINES_TO_RUN
                and not generate_plots_only.value
            ):
                for delta in DELTAS:
                    for i in range(0, CONFIDENCE_INTERVALS_ITERATIONS):
                        path = os.path.join(
                            results_dir,
                            dataset_name,
                            embedding_model.value[1],
                            llm_model.value[1],
                            f"sigmoid_probability_{delta}_run_{i + 1}",
                        )
                        if os.path.exists(path) and os.listdir(path):
                            _ensure_individual_plots_from_existing_results(path)
                            continue

                        logging.info(
                            f"Sigmoid Probability: Using dynamic threshold with delta: {delta}. Run {i + 1} of {CONFIDENCE_INTERVALS_ITERATIONS}"
                        )

                        __run_baseline(
                            vcache_policy=SigmoidProbabilityDecisionPolicy(delta=delta),
                            path=path,
                            dataset_file=dataset_path,
                            embedding_model=embedding_model.value,
                            llm_model=llm_model.value,
                            timestamp=timestamp,
                            delta=delta,
                            threshold=-1,
                            similarity_evaluator=similarity_evaluator,
                            eviction_policy=eviction_policy,
                            max_samples=max_samples,
                            is_custom_dataset=is_custom_dataset,
                        )

            #####################################################
            ### Baseline: Sigmoid Only
            if (
                Baseline.SigmoidOnly in BASELINES_TO_RUN
                and not generate_plots_only.value
            ):
                for delta in DELTAS:
                    for i in range(0, CONFIDENCE_INTERVALS_ITERATIONS):
                        path = os.path.join(
                            results_dir,
                            dataset_name,
                            embedding_model.value[1],
                            llm_model.value[1],
                            f"sigmoid_only_{delta}_run_{i + 1}",
                        )
                        if os.path.exists(path) and os.listdir(path):
                            _ensure_individual_plots_from_existing_results(path)
                            continue

                        logging.info(
                            f"Sigmoid Only: Using dynamic threshold with delta: {delta}. Run {i + 1} of {CONFIDENCE_INTERVALS_ITERATIONS}"
                        )

                        __run_baseline(
                            vcache_policy=SigmoidOnlyDecisionPolicy(delta=delta),
                            path=path,
                            dataset_file=dataset_path,
                            embedding_model=embedding_model.value,
                            llm_model=llm_model.value,
                            timestamp=timestamp,
                            delta=delta,
                            threshold=-1,
                            similarity_evaluator=similarity_evaluator,
                            eviction_policy=eviction_policy,
                            max_samples=max_samples,
                            is_custom_dataset=is_custom_dataset,
                        )

            #####################################################
            _apply_plot_color_overrides()
            generate_combined_plots(
                dataset=dataset_name,
                embedding_model_name=embedding_model.value[1],
                llm_model_name=llm_model.value[1],
                results_dir=results_dir,
                timestamp=timestamp,
                font_size=PLOT_FONT_SIZE,
                keep_split=KEEP_SPLIT,
            )

            end_time_embedding_model = time.time()
            logging.info(
                f"LLM Model Time: {(end_time_embedding_model - start_time_llm_model) / 60:.2f} minutes, {(end_time_embedding_model - start_time_llm_model) / 3600:.4f} hours"
            )

        except Exception:
            logging.exception(
                f"Error running benchmark. Combination {embedding_model.value[1]} {llm_model.value[1]} {dataset.value} failed."
            )
            raise

    total_time = (
        time.time()
        - time.mktime(datetime.strptime(timestamp, "%Y-%m-%d_%H-%M").timetuple())
    ) / 3600
    logging.info(f"All benchmarks completed in {total_time:.2f} hours!")


if __name__ == "__main__":
    main()
  
