"""Run vCache Local on fin_llm scenarios 4, 5, 6, 8, and 9.

Each scenario's template and CSV fields are normalized into an offline
``prompt,response`` CSV. Scenario 6 uses exact class-label correctness; the
generative scenarios use response-embedding cosine correctness. No LLM call is
made on cache misses: the dataset target is returned by BenchmarkInferenceEngine.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import csv
import json
import os
from pathlib import Path
import re
import string
import threading

import numpy as np


BENCHMARKS_DIR = Path(__file__).resolve().parent
LOCAL_FIN_LLM_ROOT = BENCHMARKS_DIR.parents[3] / "Ucloud" / "semcache(1)" / "semcache" / "fin_llm"
DEFAULT_FIN_LLM_ROOT = Path("/data1/zhengzishan/semcache/fin_llm")
DEFAULT_EMBEDDING_MODEL = Path("/data2/zhengzishan/models/chinese-modernbert-large-wwm")
SUPPORTED_SCENARIOS = (4, 5, 6, 8, 9)


class ResponseEmbeddingSimilarityEvaluator:
    def __init__(self, embedding_model, threshold: float, cache_size: int = 10_000):
        self.embedding_model = embedding_model
        self.threshold = float(threshold)
        self.cache_size = int(cache_size)
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._lock = threading.RLock()

    def _embed(self, text: str) -> np.ndarray:
        key = str(text or "").strip()
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                return cached
            vector = np.asarray(self.embedding_model.get_embedding(key), dtype=np.float32).reshape(-1)
            norm = float(np.linalg.norm(vector))
            vector = vector / norm if norm > 0.0 else vector
            self._cache[key] = vector
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
            return vector

    def answers_similar(self, a: str, b: str, id_set_a=None, id_set_b=None) -> bool:
        del id_set_a, id_set_b
        av, bv = self._embed(a), self._embed(b)
        if av.size == 0 or av.shape != bv.shape:
            return False
        return float(np.clip(np.dot(av, bv), -1.0, 1.0)) >= self.threshold


class ExactLabelSimilarityEvaluator:
    @staticmethod
    def _normalize(value: str) -> str:
        return str(value or "").strip().lower().translate(str.maketrans("", "", string.whitespace))

    def answers_similar(self, a: str, b: str, id_set_a=None, id_set_b=None) -> bool:
        del id_set_a, id_set_b
        return self._normalize(a) == self._normalize(b)


def _scenario_dir(root: Path, scenario: int) -> Path:
    matches = sorted(root.glob(f"{scenario}_*"))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one directory matching {scenario}_* under {root}, found {matches}"
        )
    return matches[0]


def _fill_template(template: str, values: dict[str, str]) -> str:
    prompt = template
    for key, value in values.items():
        marker = "{" + key + "}"
        if marker not in prompt:
            raise ValueError(f"Template is missing required field {marker}")
        prompt = prompt.replace(marker, str(value))
    return prompt


def _row_to_prompt_response(scenario: int, row: dict, template: str) -> tuple[str, str]:
    clean = {key: "" if value is None else str(value) for key, value in row.items()}
    if scenario == 4:
        return _fill_template(template, {"conversation": clean["conversation"]}), clean["title"]
    if scenario == 5:
        prompt = _fill_template(template, {
            "目标个股": clean["目标个股"],
            "盘前涨跌幅": clean["盘前涨跌幅"],
            "可能的异动原因": clean["可能的异动原因"],
        })
        response = json.dumps(
            {"异动原因": clean.get("异动原因", ""), "异动趋势": clean["异动趋势"]},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return prompt, response
    if scenario == 6:
        return _fill_template(template, {"新闻正文": clean["新闻正文"]}), clean["生图价值"]
    if scenario == 8:
        return _fill_template(template, {"行业": clean["行业"], "文章": clean["文章"]}), clean["问句"]
    if scenario == 9:
        prompt = _fill_template(template, {"输入资料": clean["输入资料"]})
        response = json.dumps(
            {"content": clean["content"], "title": clean["title"]},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return prompt, response
    raise ValueError(f"Unsupported scenario: {scenario}")


def _prepare_scenario(root: Path, scenario: int) -> tuple[Path, int, int]:
    directory = _scenario_dir(root, scenario)
    csv_files = sorted(directory.glob("*.csv"))
    template_files = sorted(directory.glob("*template.txt"))
    if len(csv_files) != 1 or len(template_files) != 1:
        raise ValueError(f"Scenario {scenario} must contain one CSV and one template: {directory}")
    template = template_files[0].read_text(encoding="utf-8")
    output_dir = BENCHMARKS_DIR / "tmp" / "fin_llm"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"fin_llm_scenario_{scenario}.csv"
    staging_path = output_path.with_suffix(".csv.tmp")
    valid = skipped = 0
    with csv_files[0].open("r", encoding="utf-8-sig", newline="") as source, staging_path.open(
        "w", encoding="utf-8", newline=""
    ) as target:
        reader = csv.DictReader(source)
        writer = csv.DictWriter(target, fieldnames=["line_no", "prompt", "response"])
        writer.writeheader()
        for row in reader:
            normalized = {
                key: ("" if value is None or str(value).strip().lower() == "nan" else value)
                for key, value in row.items()
            }
            prompt, response = _row_to_prompt_response(scenario, normalized, template)
            if not prompt.strip() or not response.strip():
                skipped += 1
                continue
            writer.writerow({"line_no": row.get("line_no", valid), "prompt": prompt, "response": response})
            valid += 1
    os.replace(staging_path, output_path)
    if valid == 0:
        raise ValueError(f"Scenario {scenario} has no valid prompt/response rows")
    return output_path, valid, skipped


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run vCache on fin_llm scenarios.")
    parser.add_argument("--scenario", default="all", choices=["all", "4", "5", "6", "8", "9"])
    parser.add_argument("--fin-llm-root", type=Path, default=DEFAULT_FIN_LLM_ROOT)
    parser.add_argument("--embedding-model-path", type=Path, default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--delta", type=float, default=0.05)
    parser.add_argument("--min-observations", type=int, default=1)
    parser.add_argument("--response-similarity-threshold", type=float, default=0.8)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--cache-size", type=int, default=100_000)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    root = args.fin_llm_root.expanduser().resolve()
    if not root.exists() and LOCAL_FIN_LLM_ROOT.exists():
        root = LOCAL_FIN_LLM_ROOT.resolve()
    scenarios = SUPPORTED_SCENARIOS if args.scenario == "all" else (int(args.scenario),)
    if args.min_observations <= 0 or args.cache_size <= 0:
        raise ValueError("--min-observations and --cache-size must be positive")

    prepared = {scenario: _prepare_scenario(root, scenario) for scenario in scenarios}
    output_root = (
        args.output_dir.expanduser().resolve()
        if args.output_dir
        else BENCHMARKS_DIR / "results" / f"fin_llm_{args.embedding_model_path.name}"
    )
    os.environ.update({
        "VCACHE_PROMPT_COLUMN": "prompt",
        "VCACHE_RESPONSE_COLUMN": "response",
        "VCACHE_MODES": "vcache",
        "VCACHE_EMBEDDING_MODEL": "GTE",
        "VCACHE_MIN_OBSERVATIONS": str(args.min_observations),
        "BGE_MODEL_PATH": str(args.embedding_model_path.expanduser().resolve()),
        "BGE_TRUST_REMOTE_CODE": "1",
        "BGE_DEVICE": args.device,
        "VCACHE_OUTPUT_DIR": str(output_root),
    })
    os.environ.pop("VCACHE_ID_COLUMN", None)

    try:
        from benchmarks import benchmark as bm
    except ModuleNotFoundError:
        import benchmark as bm

    device_key = args.device.strip() or None
    shared_model = bm.BGEEmbeddingModel(device=device_key)
    bm._CACHED_BGE_EMBEDDER_BY_DEVICE[device_key] = shared_model
    semantic_evaluator = ResponseEmbeddingSimilarityEvaluator(
        shared_model, args.response_similarity_threshold
    )
    exact_evaluator = ExactLabelSimilarityEvaluator()
    bm.answers_have_same_meaning_static = semantic_evaluator.answers_similar
    bm.BASELINES_TO_RUN = [bm.Baseline.VCacheLocal]
    bm.DELTAS = [args.delta]
    bm.STATIC_THRESHOLDS = []
    bm.CONFIDENCE_INTERVALS_ITERATIONS = 1

    for scenario in scenarios:
        dataset_path, rows, skipped = prepared[scenario]
        selected = rows if args.max_samples is None else min(rows, args.max_samples)
        evaluator = exact_evaluator if scenario == 6 else semantic_evaluator
        bm.answers_have_same_meaning_static = evaluator.answers_similar
        os.environ["VCACHE_DATASET"] = str(dataset_path)
        os.environ["VCACHE_MAX_SAMPLES"] = str(selected)
        bm.MAX_VECTOR_DB_CAPACITY = max(args.cache_size, selected)
        bm.RUN_COMBINATIONS = [(
            bm.EmbeddingModel.GTE,
            bm.LargeLanguageModel.LLAMA_3_8B,
            bm.Dataset.LOCAL_FILTERED_LMARENA,
            bm.GeneratePlotsOnly.NO,
            evaluator,
            bm.MRUEvictionPolicy(max_size=args.cache_size, watermark=0.99, eviction_percentage=0.1),
            selected,
        )]
        print(
            f"\nFIN_LLM scenario {scenario}: {dataset_path}\n"
            f"Rows selected: {selected}/{rows}; skipped: {skipped}\n"
            f"Correctness: {'exact class label' if scenario == 6 else f'response cosine >= {args.response_similarity_threshold:.3f}'}\n"
            f"Result root: {output_root}"
        )
        bm.main()


if __name__ == "__main__":
    main()
