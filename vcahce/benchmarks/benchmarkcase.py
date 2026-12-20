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
import hashlib
import logging
import os
import importlib.util
import re
import time
import unittest
import ast
from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from tqdm import tqdm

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
results_dir = os.path.join(repo_root, "benchmarks", "results")
if not os.path.exists(results_dir):
    os.makedirs(results_dir)
logging.basicConfig(
    filename=os.path.join(results_dir, "casesplitter1.log"),
    level=logging.INFO,
    format="%(asctime)s %(levelname)s:%(message)s",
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


def _prompt_hash(text: str) -> str:
    try:
        b = str(text).encode("utf-8", errors="ignore")
    except Exception:
        b = bytes(str(text), "utf-8", errors="ignore")
    return hashlib.sha1(b).hexdigest()[:12]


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
    ):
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
    Baseline.VCacheLocal: "#D55E00",
    Baseline.VCacheLocalPOQD: "#E69F00",
    Baseline.VCacheSplitter: "#009E73",
    Baseline.VCacheToken: "#0072B2",
    Baseline.VCacheColBERT: "#56B4E9",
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
    LOCAL_FILTERED_LMARENA = "/data1/wuyinjun/semantic_cache_dataset/dataset/filtered_sembenchmark_classification.csv"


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
MAX_VECTOR_DB_CAPACITY: int = 150000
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
        EmbeddingModel.E5_LARGE_V2,
        LargeLanguageModel.LLAMA_3_8B,
        Dataset.LOCAL_FILTERED_LMARENA,
        GeneratePlotsOnly.NO,
        BenchmarkComparisonSimilarityEvaluator(),
        MRUEvictionPolicy(max_size=100000, watermark=0.99, eviction_percentage=0.1),
        60000,
    ),
    
]

BASELINES_TO_RUN: List[Baseline] = [
    # Baseline.VCacheLocal,
    #   Baseline.VCacheLocalPOQD,
    # Baseline.GPTCache,
    Baseline.VCacheSplitter,
    # Baseline.VCacheToken,
    # Baseline.VCacheColBERT,
    # Baseline.IID,
    # Baseline.BerkeleyEmbedding,
    # Baseline.SigmoidProbability,
    # Baseline.SigmoidOnly,
    # Baseline.VCacheBerkeleyEmbedding,
]

STATIC_THRESHOLDS: List[float] = [0.80]

DELTAS: List[float] = [0.025]

VCACHE_RUN_POQD: bool = os.environ.get("VCACHE_RUN_POQD", "0").strip() in {"1", "true", "True"}

SPLITTER_CHECKPOINT: str | None = os.environ.get("SPLITTER_CHECKPOINT","/data1/wuyinjun/semantic_cache_dataset/dataset/checkpoint/checkpoints_words_classi/epoch=29-step=1620.ckpt")
SPLITTER_DEVICE: str = os.environ.get("SPLITTER_DEVICE", "cuda")
SPLITTER_CANDIDATE_SELECTION: str = os.environ.get("SPLITTER_CANDIDATE_SELECTION", "top_k")
SPLITTER_CANDIDATE_K: int = int(os.environ.get("SPLITTER_CANDIDATE_K", "10"))
SPLITTER_USE_CACHED_CANDIDATE_SEGMENTS: bool = (
    os.environ.get("SPLITTER_USE_CACHED_CANDIDATE_SEGMENTS", "1").strip() in {"1", "true", "True"}
)

SPLITTER_CANDIDATE_SELECTIONS = ["top_k"]
SPLITTER_CANDIDATE_KS = [10]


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

        self._trace_decision_calls = 0
        self._trace_decision_emitted = 0

        self._poqd_prompt_utils = None
        self._poqd_retrieval_utils = None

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

    def _trace_vcache_decision(
        self,
        *,
        prompt: str,
        is_cache_hit: bool,
        label_response: Optional[str] = None,
        response_metadata: EmbeddingMetadataObj,
        nn_metadata: EmbeddingMetadataObj,
    ) -> None:
        self._trace_decision_calls += 1
        find_examples = _env_flag_any(["VCACHE_FIND_EXAMPLES"], default="0")
        should_trace = (
            (self._trace or self._trace_full)
            and (self._trace_every <= 1 or (self._trace_decision_calls % self._trace_every) == 0)
            and (self._trace_max <= 0 or self._trace_decision_emitted < self._trace_max)
        )
        if (not should_trace) and (not find_examples):
            return

        try:
            self._find_examples_sample_no += 1
        except Exception:
            self._find_examples_sample_no = 1
        sample_no = int(getattr(self, "_find_examples_sample_no", 0))

        if should_trace:
            self._trace_decision_emitted += 1

        q_text = None
        if should_trace and self._trace_text:
            q_text = _truncate_for_log(_single_line(prompt), self._trace_text_maxlen)

        try:
            nn_id = int(getattr(nn_metadata, "embedding_id", -1))
        except Exception:
            nn_id = -1

        try:
            resp_id = int(getattr(response_metadata, "embedding_id", -1))
        except Exception:
            resp_id = -1

        nn_text = None
        if should_trace and self._trace_text:
            try:
                nn_prompt = getattr(nn_metadata, "prompt", None)
                if nn_prompt is None:
                    nn_prompt = getattr(nn_metadata, "response", None)
                if nn_prompt is not None:
                    nn_text = _truncate_for_log(_single_line(nn_prompt), self._trace_text_maxlen)
            except Exception:
                nn_text = None

        if should_trace:
            logging.info(
                "VCACHE DECISION: hit=%s resp_id=%s nn_id=%s query=%r nn_text=%r",
                bool(is_cache_hit),
                resp_id,
                nn_id,
                q_text,
                nn_text,
            )

        if not find_examples:
            return

        sample_nos_raw = str(os.getenv("VCACHE_FIND_EXAMPLES_SAMPLE_NOS", "31,65,66") or "").strip()
        if sample_nos_raw != "":
            target_sample_nos: set[int] = set()
            for part in sample_nos_raw.split(","):
                part = str(part).strip()
                if part == "":
                    continue
                try:
                    target_sample_nos.add(int(part))
                except Exception:
                    continue
            if target_sample_nos and (int(sample_no) not in target_sample_nos):
                return

        try:
            max_examples = _env_int_any(["VCACHE_FIND_EXAMPLES_MAX"], default="50")
        except Exception:
            max_examples = 50

        if max_examples > 0 and self._find_examples_emitted >= max_examples:
            return

        policy = getattr(self.vcache, "vcache_policy", None)
        policy_name = type(policy).__name__ if policy is not None else None
        is_splitter = isinstance(policy, VerifiedSplitterDecisionPolicy)

        nn_prompt_full = getattr(nn_metadata, "prompt", None)
        nn_response_full = getattr(nn_metadata, "response", "")
        cache_response_full = getattr(response_metadata, "response", "")

        nn_correct = None
        cache_correct = None
        if label_response is not None:
            try:
                nn_correct = bool(
                    answers_have_same_meaning_static(str(label_response), str(nn_response_full))
                )
            except Exception:
                nn_correct = None

            try:
                cache_correct = bool(
                    answers_have_same_meaning_static(str(label_response), str(cache_response_full))
                )
            except Exception:
                cache_correct = None

        emit_all = _env_flag_any(["VCACHE_FIND_EXAMPLES_ALL"], default="0")

        # We want to find cases where the retrieved NN is not a true cache (response mismatch),
        # and (in a separate run) where splitter NN matches the label.
        should_emit = False
        tag = None
        if emit_all:
            should_emit = True
            if is_splitter:
                tag = "SPLITTER"
            else:
                tag = "LOCAL"
            if nn_correct is True:
                tag += "_NN_MATCH"
            elif nn_correct is False:
                tag += "_NN_MISMATCH"
            else:
                tag += "_NN_UNKNOWN"
        elif is_splitter:
            if nn_correct is True:
                should_emit = True
                tag = "SPLITTER_NN_MATCH"
        else:
            if nn_correct is False:
                should_emit = True
                tag = "LOCAL_NN_MISMATCH"

        if (not should_emit) or (tag is None):
            return

        self._find_examples_emitted += 1

        try:
            self._find_examples_call_id += 1
        except Exception:
            self._find_examples_call_id = 1
        call_id = int(getattr(self, "_find_examples_call_id", 0))

        idx = getattr(self, "_current_sample_idx", None)
        key = _prompt_hash(prompt)
        run_path = getattr(self, "output_folder_path", None)

        q_log = _truncate_for_log(_single_line(prompt), int(os.getenv("VCACHE_FIND_EXAMPLES_MAXLEN", "400")))
        lab_log = None
        if label_response is not None:
            lab_log = _truncate_for_log(
                _single_line(label_response),
                int(os.getenv("VCACHE_FIND_EXAMPLES_MAXLEN", "400")),
            )

        nn_prompt_log = None
        if nn_prompt_full is not None:
            nn_prompt_log = _truncate_for_log(
                _single_line(nn_prompt_full),
                int(os.getenv("VCACHE_FIND_EXAMPLES_MAXLEN", "400")),
            )

        nn_resp_log = _truncate_for_log(
            _single_line(nn_response_full),
            int(os.getenv("VCACHE_FIND_EXAMPLES_MAXLEN", "400")),
        )
        cache_resp_log = _truncate_for_log(
            _single_line(cache_response_full),
            int(os.getenv("VCACHE_FIND_EXAMPLES_MAXLEN", "400")),
        )

        logging.warning(
            "\n%s\nVCACHE FIND_EXAMPLE [%s]: call_id=%s sample_no=%s idx=%s key=%s policy=%s hit=%s nn_id=%s resp_id=%s nn_correct=%s cache_correct=%s run_path=%r\n%s",
            "=" * 88,
            tag,
            call_id,
            sample_no,
            idx,
            key,
            policy_name,
            bool(is_cache_hit),
            nn_id,
            resp_id,
            nn_correct,
            cache_correct,
            run_path,
            "-" * 88,
        )
        logging.warning("VCACHE FIND_EXAMPLE: current_prompt=%r", q_log)
        logging.warning("VCACHE FIND_EXAMPLE: gold_llm_response=%r", lab_log)
        logging.warning("VCACHE FIND_EXAMPLE: nn_prompt=%r", nn_prompt_log)
        logging.warning("VCACHE FIND_EXAMPLE: nn_response=%r", nn_resp_log)
        logging.warning("VCACHE FIND_EXAMPLE: current_response=%r", cache_resp_log)

        try:
            sim_payload = {
                "sample_no": int(sample_no),
                "nn_id": int(nn_id),
                "single_vector": None,
                "multi_vector": None,
                "segment_similarity": None,
            }

            cache_obj = getattr(policy, "cache", None)
            single_knn_score = None
            single_knn_rank = None
            try:
                if cache_obj is not None and hasattr(cache_obj, "get_knn"):
                    k_single = int(getattr(policy, "candidate_k", 10) or 10)
                    k_single = max(1, k_single)
                    knn_single = cache_obj.get_knn(prompt=str(prompt), k=k_single)
                    for r, (s, eid) in enumerate(knn_single or [], start=1):
                        if int(eid) == int(nn_id):
                            single_knn_score = float(s)
                            single_knn_rank = int(r)
                            break
            except Exception:
                single_knn_score = None
                single_knn_rank = None

            if single_knn_score is not None:
                sim_payload["single_vector"] = {
                    "knn_score": float(single_knn_score),
                    "rank_in_knn": single_knn_rank,
                }

            if is_splitter:
                splitter = getattr(policy, "splitter", None)
                if splitter is not None and nn_prompt_full is not None:
                    try:
                        qt, ct = splitter.split_pair_return_maxsim_tensors(
                            str(prompt), str(nn_prompt_full or "")
                        )
                        mv_score = float(VerifiedSplitterDecisionPolicy._maxsim_from_tensors(qt, ct))
                        sim_payload["multi_vector"] = {"maxsim": mv_score}

                        try:
                            import torch.nn.functional as F

                            q = qt[:-1, :] if int(getattr(qt, "shape", [0])[0]) > 1 else qt
                            c = ct[:-1, :] if int(getattr(ct, "shape", [0])[0]) > 1 else ct
                            if q.ndim == 2 and c.ndim == 2 and int(q.shape[0]) > 0 and int(c.shape[0]) > 0:
                                qn = F.normalize(q.to(dtype=torch.float32), p=2, dim=-1)
                                cn = F.normalize(c.to(dtype=torch.float32, device=qn.device), p=2, dim=-1)
                                sim = torch.mm(qn, cn.T)
                                sim01 = torch.clamp((sim + 1.0) / 2.0, 0.0, 1.0)
                                sim_payload["segment_similarity"] = {
                                    "q_segments": int(q.shape[0]),
                                    "c_segments": int(c.shape[0]),
                                    "sim01": sim01.detach().cpu().tolist(),
                                    "row_max": torch.max(sim01, dim=1).values.detach().cpu().tolist(),
                                    "col_max": torch.max(sim01, dim=0).values.detach().cpu().tolist(),
                                }
                        except Exception:
                            pass
                    except Exception:
                        pass

            logging.warning(
                "VCACHE FIND_EXAMPLE: similarity_scores=%s",
                json.dumps(sim_payload, ensure_ascii=False),
            )
        except Exception:
            pass

        print_cands = _env_flag_any(["VCACHE_FIND_EXAMPLES_PRINT_CANDS"], default="0")
        if print_cands:
            # Buffer candidates (top-k) for inspection (disabled by default)
            try:
                cache_obj = getattr(policy, "cache", None)
                if cache_obj is not None and hasattr(cache_obj, "get_knn"):
                    topk = _env_int_any(["VCACHE_FIND_EXAMPLES_TOPK"], default="1")
                    topk = max(1, int(topk))
                    knn = cache_obj.get_knn(prompt=prompt, k=topk)
                    for rank, (score, emb_id) in enumerate(knn or [], start=1):
                        try:
                            meta = cache_obj.get_metadata(int(emb_id))
                        except Exception:
                            meta = None
                        cand_prompt = getattr(meta, "prompt", None) if meta is not None else None
                        cand_response = getattr(meta, "response", "") if meta is not None else ""
                        cand_prompt_log = None
                        if cand_prompt is not None:
                            cand_prompt_log = _truncate_for_log(
                                _single_line(cand_prompt),
                                int(os.getenv("VCACHE_FIND_EXAMPLES_MAXLEN", "400")),
                            )
                        cand_response_log = _truncate_for_log(
                            _single_line(cand_response),
                            int(os.getenv("VCACHE_FIND_EXAMPLES_MAXLEN", "400")),
                        )
                        logging.warning(
                            "VCACHE FIND_EXAMPLE: cand_rank=%s id=%s score=%s prompt=%r response=%r",
                            int(rank),
                            int(emb_id),
                            float(score),
                            cand_prompt_log,
                            cand_response_log,
                        )
            except Exception:
                pass

        if is_splitter:
            splitter = getattr(policy, "splitter", None)
            if splitter is None:
                logging.warning("VCACHE FIND_EXAMPLE: splitter_segments_failed=%s", "splitter=None")
            else:
                try:
                    seg_q, seg_c = splitter.split_pair_return_segments(
                        str(prompt), str(nn_prompt_full or "")
                    )
                    seg_q_s = " | ".join([str(x) for x in (seg_q or [])])
                    seg_c_s = " | ".join([str(x) for x in (seg_c or [])])
                    maxlen = int(os.getenv("VCACHE_FIND_EXAMPLES_SEG_MAXLEN", "800"))
                    if maxlen > 0:
                        seg_q_s = _truncate_for_log(seg_q_s, maxlen)
                        seg_c_s = _truncate_for_log(seg_c_s, maxlen)
                    logging.warning("VCACHE FIND_EXAMPLE: splitter_segments_query=%r", seg_q_s)
                    logging.warning("VCACHE FIND_EXAMPLE: splitter_segments_candidate=%r", seg_c_s)
                except Exception as e:
                    logging.warning("VCACHE FIND_EXAMPLE: splitter_segments_failed=%s", str(e))

        logging.warning("%s\n", "=" * 88)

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
        self.latency_direct_list: List[float] = []
        self.latency_vcache_list: List[float] = []
        self.observations_dict: Dict[str, Dict[str, float]] = {}
        self.gammas_dict: Dict[str, float] = {}
        self.t_hats_dict: Dict[str, float] = {}
        self.t_primes_dict: Dict[str, float] = {}
        self.var_ts_dict: Dict[str, float] = {}

        if self.output_folder_path and not os.path.exists(self.output_folder_path):
            os.makedirs(self.output_folder_path)

        self._current_sample_idx: Optional[int] = None
        self._find_examples_emitted: int = 0
        self._find_examples_call_id: int = 0
        self._find_examples_sample_no: int = 0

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

        try:
            self._trace_vcache_decision(
                prompt=prompt,
                is_cache_hit=is_cache_hit,
                label_response=label_response,
                response_metadata=response_metadata,
                nn_metadata=nn_metadata,
            )
            self._trace_vcache_knn(prompt=prompt, candidate_embedding=candidate_embedding)
        except Exception:
            if self._trace_debug:
                logging.exception("VCACHE TRACE: decision logging failed")

        total_s = time.time() - t0

        emb_s = 0.0
        if hasattr(embedding_engine, "get_timing"):
            try:
                emb_s = float(embedding_engine.get_timing())
            except Exception:
                emb_s = 0.0

        latency_vcache_logic = max(0.0, float(total_s) - float(emb_s))
        return is_cache_hit, response, response_metadata, nn_metadata, latency_vcache_logic

    def get_vcache_answer_custom(
        self,
        *,
        prompt: str,
        label_response: Optional[str] = None,
        system_prompt: str = "",
        id_set: int = -1,
    ):
        t0 = time.time()
        is_cache_hit, response, response_metadata, nn_metadata = self.vcache.infer_with_cache_info(
            prompt=prompt,
            system_prompt=system_prompt,
            id_set=id_set,
        )
        latency_vcache = time.time() - t0

        try:
            self._trace_vcache_decision(
                prompt=prompt,
                is_cache_hit=is_cache_hit,
                label_response=label_response,
                response_metadata=response_metadata,
                nn_metadata=nn_metadata,
            )
            self._trace_vcache_knn(prompt=prompt, candidate_embedding=None)
        except Exception:
            if self._trace_debug:
                logging.exception("VCACHE TRACE: decision logging failed")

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
        pbar = tqdm(
            total=min(max_samples, len(data_entries)),
            desc="Processing entries",
            disable=DISABLE_PROGRESS_BAR,
        )

        seen = 0
        hits = 0

        for idx, data_entry in enumerate(data_entries):
            if idx >= max_samples:
                break

            self._current_sample_idx = int(idx)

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
            ) = self.get_vcache_answer_custom(prompt=prompt, label_response=label_response)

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
            )

            seen += 1
            hits += int(is_cache_hit)
            if (not DISABLE_PROGRESS_BAR) and (seen % 50 == 0 or seen == 1):
                pbar.set_postfix(hits=hits, hit_rate=f"{(hits / max(seen, 1)) * 100:.2f}%")

            pbar.update(1)

        pbar.close()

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
        logging.info("Running benchmark loop")
        pbar = tqdm(
            total=min(max_samples, len(data_entries)),
            desc="Processing entries",
            disable=DISABLE_PROGRESS_BAR,
        )
        logging.info(f"Loaded {len(data_entries)} entries")

        seen = 0
        hits = 0

        for idx, data_entry in enumerate(data_entries):
            if idx >= max_samples:
                break

            # 1) Get Data
            prompt: str = data_entry["prompt"]
            system_prompt: str = data_entry.get("output_format", "")

            embedding_engine = self.vcache.vcache_config.embedding_engine

            emb_key = self._emb_col or self.embedding_model[0]
            emb_lat_key = self._emb_latency_col or (emb_key + "_lat")
            llm_key = self._llm_response_col or self.llm_model[0]
            llm_lat_key = self._llm_latency_col or (llm_key + "_lat")

            if hasattr(embedding_engine, "set_next_embedding"):
                emb_generation_latency_from_dataset: float = float(data_entry[emb_lat_key])
            else:
                emb_generation_latency_from_dataset = 0.0

            llm_generation_latency: float = float(data_entry[llm_lat_key])

            # 2.1) Direct Inference (No Cache)
            label_response: str = data_entry[llm_key]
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

            label_id_set: int = data_entry.get("id_set", -1)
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
            )

            seen += 1
            hits += int(is_cache_hit)
            if (not DISABLE_PROGRESS_BAR) and (seen % 50 == 0 or seen == 1):
                pbar.set_postfix(hits=hits, hit_rate=f"{(hits / max(seen, 1)) * 100:.2f}%")

            pbar.update(1)

        pbar.close()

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
                    if "ID_Set" in df.columns:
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

                emb_col = self.embedding_model[0]
                llm_col = self.llm_model[0]

                def _pick_col(candidates: List[str]) -> str | None:
                    for c in candidates:
                        if c and c in df.columns:
                            return c
                    return None

                llm_display = self.llm_model[1]
                llm_resp_col = _pick_col([llm_col, llm_display, llm_display.lower()])
                llm_lat_col = None
                if llm_resp_col is not None:
                    llm_lat_col = _pick_col([
                        llm_resp_col + "_lat",
                        llm_col + "_lat",
                        llm_display + "_lat",
                        llm_display.lower() + "_lat",
                    ])

                emb_lat_col = _pick_col([
                    emb_col + "_lat",
                    self.embedding_model[1] + "_lat",
                    self.embedding_model[1].lower() + "_lat",
                ])
                emb_value_col = _pick_col([
                    emb_col,
                    self.embedding_model[1],
                    self.embedding_model[1].lower(),
                ])

                if llm_resp_col is not None:
                    if not hasattr(
                        self.vcache.vcache_config.inference_engine, "set_next_response"
                    ):
                        self.vcache.vcache_config.inference_engine = BenchmarkInferenceEngine()
                    if llm_lat_col is None:
                        raise ValueError(
                            "Custom dataset is missing required LLM latency column for offline benchmark. "
                            f"Tried columns like '{llm_resp_col}_lat'"
                        )

                    # Persist resolved columns for use inside run_benchmark_loop
                    self._llm_response_col = llm_resp_col
                    self._llm_latency_col = llm_lat_col
                    self._emb_col = emb_value_col
                    self._emb_latency_col = emb_lat_col

                    self.run_benchmark_loop(data_iterator, max_samples)
                else:
                    # No labeled responses in the CSV -> must run live LLM inference
                    llm_model_name = self.llm_model[1].lower()
                    self.vcache.vcache_config.inference_engine = SiliconFlowInferenceEngine(
                        model_name=llm_model_name
                    )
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
            return
        except Exception as e:
            logging.error(f"Error processing benchmark: {e}")
            return

        self.dump_results_to_json()

        _apply_plot_color_overrides()
        generate_individual_plots(
            self,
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
    ):
        if is_cache_hit:
            self.cache_hit_list.append(1)
            self.cache_miss_list.append(0)

            if label_id_set != -1:
                cache_response_correct = (
                    int(label_id_set) == int(getattr(response_metadata, "id_set", -999999))
                )
            else:
                cache_response_correct = answers_have_same_meaning_static(
                    label_response, cache_response
                )

            if cache_response_correct:
                self.tp_list.append(1)
                self.fp_list.append(0)
            else:
                self.tp_list.append(0)
                self.fp_list.append(1)

            self.tn_list.append(0)
            self.fn_list.append(0)
        else:
            self.cache_hit_list.append(0)
            self.cache_miss_list.append(1)

            if label_id_set != -1:
                nn_response_correct = (
                    int(label_id_set) == int(getattr(nn_metadata, "id_set", -999999))
                )
            else:
                nn_response_correct = answers_have_same_meaning_static(
                    label_response, getattr(nn_metadata, "response", "")
                )

            self.tp_list.append(0)
            self.fp_list.append(0)
            if nn_response_correct:
                self.tn_list.append(0)
                self.fn_list.append(1)
            else:
                self.tn_list.append(1)
                self.fn_list.append(0)

        self.latency_direct_list.append(float(latency_direct))
        self.latency_vcache_list.append(float(latency_vcache))

    def dump_results_to_json(self):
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

        data = {
            "config": {
                "filepath": self.filepath,
                "embedding_model": self.embedding_model,
                "llm_model": self.llm_model,
                "eviction_policy": str(self.eviction_policy),
                "is_static_threshold": self.is_static_threshold,
                "threshold": self.threshold,
                "delta": self.delta,
            },
            "cache_hit_list": self.cache_hit_list,
            "cache_miss_list": self.cache_miss_list,
            "tp_list": self.tp_list,
            "fp_list": self.fp_list,
            "tn_list": self.tn_list,
            "fn_list": self.fn_list,
            "latency_direct_list": self.latency_direct_list,
            "latency_vectorq_list": self.latency_vcache_list,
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
        }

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
        with open(filepath, "w") as json_file:
            json.dump(data, json_file, indent=4)
        logging.info(f"Results successfully dumped to {filepath}")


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
            b.latency_direct_list = data.get("latency_direct_list", [])
            b.latency_vcache_list = data.get("latency_vectorq_list", [])
            b.observations_dict = data.get("observations_dict", {})
            b.gammas_dict = data.get("gammas_dict", {})
            b.output_folder_path = path
            b.timestamp = ts

            cfg = data.get("config", {})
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
    if is_custom_dataset:
        llm_model_name = llm_model[1].lower()
        embedding_model_name = embedding_model[1].lower()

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
            # embedding_engine=SiliconFlowEmbeddingEngine(model_name=embedding_model_name),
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

    benchmark.stats_set_up()

    try:
        benchmark.test_run_benchmark(max_samples)
    except Exception as e:
        logging.error(f"Error running benchmark: {e}")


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
        try:
            dataset_value: str = dataset.value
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
                for delta in DELTAS:
                    for i in range(0, CONFIDENCE_INTERVALS_ITERATIONS):
                        path = os.path.join(
                            results_dir,
                            dataset_name,
                            embedding_model.value[1],
                            llm_model.value[1],
                            f"vcache_local_{delta}_run_{i + 1}",
                        )
                        if os.path.exists(path) and os.listdir(path):
                            _ensure_individual_plots_from_existing_results(path)
                            continue

                        logging.info(
                            f"vCache Local: Using dynamic threshold with delta: {delta}. Run {i + 1} of {CONFIDENCE_INTERVALS_ITERATIONS}"
                        )

                        __run_baseline(
                            vcache_policy=VerifiedDecisionPolicy(delta=delta),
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
                            vcache_policy=VerifiedDecisionPolicy(delta=delta),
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
                selected_baselines=[b.value for b in BASELINES_TO_RUN],
            )

            end_time_embedding_model = time.time()
            logging.info(
                f"LLM Model Time: {(end_time_embedding_model - start_time_llm_model) / 60:.2f} minutes, {(end_time_embedding_model - start_time_llm_model) / 3600:.4f} hours"
            )

        except Exception:
            logging.exception(
                f"Error running benchmark. Combination {embedding_model.value[1]} {llm_model.value[1]} {dataset.value} failed."
            )

    total_time = (
        time.time()
        - time.mktime(datetime.strptime(timestamp, "%Y-%m-%d_%H-%M").timetuple())
    ) / 3600
    logging.info(f"All benchmarks completed in {total_time:.2f} hours!")


if __name__ == "__main__":
    main()
  