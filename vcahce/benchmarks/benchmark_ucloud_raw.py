"""Run vCache on the raw UCloud QA CSV without ID_Set labels.

Prompt retrieval and answer correctness use the same BGE model instance, but
compare different objects: prompt-to-prompt for retrieval and
response-to-response for correctness. No labeled data or ID_Set is used.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import csv
import os
import threading
from pathlib import Path

import numpy as np


BENCHMARKS_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = (
    Path("/data1/zhengzishan/semcache/ucloud/ucloud_raw_desensitized.csv")
)
REQUIRED_COLUMNS = {"ticket_id", "seq", "prompt", "response"}
DEFAULT_CHINESE_EMBEDDING_MODEL = Path(
    "/data2/zhengzishan/models/chinese-modernbert-large-wwm"
)


class ResponseEmbeddingSimilarityEvaluator:
    """Judge answer reuse using response-embedding cosine similarity."""

    def __init__(self, embedding_model, threshold: float = 0.8, cache_size: int = 10_000):
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("response similarity threshold must be between 0 and 1")
        self.embedding_model = embedding_model
        self.threshold = float(threshold)
        self.cache_size = int(cache_size)
        self._embedding_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._lock = threading.RLock()

    def _embed(self, text: str) -> np.ndarray:
        key = str(text or "").strip()
        with self._lock:
            cached = self._embedding_cache.get(key)
            if cached is not None:
                self._embedding_cache.move_to_end(key)
                return cached
            vector = np.asarray(
                self.embedding_model.get_embedding(key), dtype=np.float32
            ).reshape(-1)
            norm = float(np.linalg.norm(vector))
            normalized = vector / norm if norm > 0.0 else vector
            self._embedding_cache[key] = normalized
            self._embedding_cache.move_to_end(key)
            while len(self._embedding_cache) > self.cache_size:
                self._embedding_cache.popitem(last=False)
            return normalized

    def score(self, response_a: str, response_b: str) -> float:
        a = self._embed(response_a)
        b = self._embed(response_b)
        if a.size == 0 or b.size == 0 or a.shape != b.shape:
            return 0.0
        return float(np.clip(np.dot(a, b), -1.0, 1.0))

    def answers_similar(
        self,
        a: str,
        b: str,
        id_set_a: int | None = None,
        id_set_b: int | None = None,
    ) -> bool:
        del id_set_a, id_set_b
        return self.score(a, b) >= self.threshold


def _prepare_dataset(path: Path) -> tuple[Path, int, int]:
    if not path.is_file():
        raise FileNotFoundError(f"UCloud raw dataset not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        columns = set(reader.fieldnames or [])
        missing = REQUIRED_COLUMNS - columns
        if missing:
            raise ValueError(
                f"Raw UCloud dataset is missing columns {sorted(missing)}; "
                f"available columns: {sorted(columns)}"
            )
        fieldnames = list(reader.fieldnames or [])
        valid_rows = []
        skipped_rows = 0
        for row in reader:
            if not (row.get("prompt") or "").strip() or not (
                row.get("response") or ""
            ).strip():
                skipped_rows += 1
                continue
            valid_rows.append(row)
    if not valid_rows:
        raise ValueError(f"UCloud raw dataset is empty: {path}")
    if skipped_rows == 0:
        return path, len(valid_rows), 0

    tmp_dir = BENCHMARKS_DIR / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    prepared_path = tmp_dir / "ucloud_raw_desensitized.csv"
    staging_path = tmp_dir / "ucloud_raw_desensitized.csv.tmp"
    with staging_path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(valid_rows)
    os.replace(staging_path, prepared_path)
    return prepared_path, len(valid_rows), skipped_rows


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run vCache on raw UCloud QA using response cosine correctness."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--delta", type=float, default=0.05)
    parser.add_argument("--min-observations", type=int, default=1)
    parser.add_argument(
        "--response-similarity-threshold",
        type=float,
        default=0.8,
        help="Minimum response embedding cosine for a correct cache reuse.",
    )
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--cache-size", type=int, default=100_000)
    parser.add_argument(
        "--embedding-model-path",
        type=Path,
        default=DEFAULT_CHINESE_EMBEDDING_MODEL,
        help=f"Local Chinese BGE model directory (default: {DEFAULT_CHINESE_EMBEDDING_MODEL}).",
    )
    parser.add_argument("--device", default=None, help="BGE device: cuda or cpu")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Result root; defaults to vcahce/benchmarks/results.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    source_path = args.dataset.expanduser().resolve()
    dataset_path, row_count, skipped_rows = _prepare_dataset(source_path)
    selected_rows = row_count if args.max_samples is None else args.max_samples
    if selected_rows <= 0:
        raise ValueError("--max-samples must be greater than zero")
    if args.cache_size <= 0:
        raise ValueError("--cache-size must be greater than zero")
    if args.min_observations <= 0:
        raise ValueError("--min-observations must be greater than zero")
    selected_rows = min(selected_rows, row_count)

    os.environ["VCACHE_DATASET"] = str(dataset_path)
    os.environ["VCACHE_PROMPT_COLUMN"] = "prompt"
    os.environ["VCACHE_RESPONSE_COLUMN"] = "response"
    os.environ.pop("VCACHE_ID_COLUMN", None)
    os.environ["VCACHE_MODES"] = "vcache"
    os.environ["VCACHE_MAX_SAMPLES"] = str(selected_rows)
    os.environ["VCACHE_EMBEDDING_MODEL"] = "GTE"
    os.environ["VCACHE_MIN_OBSERVATIONS"] = str(args.min_observations)
    os.environ["BGE_TRUST_REMOTE_CODE"] = "1"
    os.environ["BGE_MODEL_PATH"] = str(args.embedding_model_path.expanduser().resolve())
    if args.device:
        os.environ["BGE_DEVICE"] = args.device.strip()
    if args.output_dir:
        os.environ["VCACHE_OUTPUT_DIR"] = str(args.output_dir.expanduser().resolve())

    try:
        from benchmarks import benchmark as bm
    except ModuleNotFoundError:
        import benchmark as bm

    # Load one model and register it in benchmark.py's model cache. The prompt
    # embedding engine and response evaluator then reference this exact object.
    device_key = args.device.strip() if args.device and args.device.strip() else None
    shared_embedding_model = bm.BGEEmbeddingModel(device=device_key)
    bm._CACHED_BGE_EMBEDDER_BY_DEVICE[device_key] = shared_embedding_model
    evaluator = ResponseEmbeddingSimilarityEvaluator(
        shared_embedding_model,
        threshold=args.response_similarity_threshold,
    )

    # benchmark.py uses this helper for reported confusion-matrix correctness
    # when ID_Set is absent. Keep reporting identical to policy feedback.
    bm.answers_have_same_meaning_static = evaluator.answers_similar
    bm.RUN_COMBINATIONS = [
        (
            bm.EmbeddingModel.GTE,
            bm.LargeLanguageModel.LLAMA_3_8B,
            bm.Dataset.LOCAL_FILTERED_LMARENA,
            bm.GeneratePlotsOnly.NO,
            evaluator,
            bm.MRUEvictionPolicy(
                max_size=args.cache_size,
                watermark=0.99,
                eviction_percentage=0.1,
            ),
            selected_rows,
        )
    ]
    bm.BASELINES_TO_RUN = [bm.Baseline.VCacheLocal]
    bm.DELTAS = [args.delta]
    bm.STATIC_THRESHOLDS = []
    bm.CONFIDENCE_INTERVALS_ITERATIONS = 1
    bm.MAX_VECTOR_DB_CAPACITY = max(args.cache_size, selected_rows)

    print(
        f"UCloud raw source: {source_path}\n"
        f"Prepared dataset: {dataset_path}\n"
        f"Rows available: {row_count}; rows selected: {selected_rows}\n"
        f"Rows skipped for empty prompt/response: {skipped_rows}\n"
        f"Minimum observations before exploit: {args.min_observations}\n"
        f"Retrieval: cosine(prompt_current, prompt_cached)\n"
        f"Correctness: cosine(response_current, response_cached) "
        f">= {args.response_similarity_threshold:.3f} (same model, no ID_Set)"
    )
    bm.main()


if __name__ == "__main__":
    main()
