import argparse
import os
from datetime import datetime
from typing import Iterable, List, Optional, Tuple


def _iter_model_result_dirs(results_root: str) -> Iterable[Tuple[str, str, str]]:
    if not os.path.isdir(results_root):
        return

    for dataset in os.listdir(results_root):
        dataset_dir = os.path.join(results_root, dataset)
        if not os.path.isdir(dataset_dir):
            continue

        for embedding in os.listdir(dataset_dir):
            embedding_dir = os.path.join(dataset_dir, embedding)
            if not os.path.isdir(embedding_dir):
                continue

            for llm in os.listdir(embedding_dir):
                llm_dir = os.path.join(embedding_dir, llm)
                if not os.path.isdir(llm_dir):
                    continue

                yield dataset, embedding, llm


def _has_any_results_json(model_results_dir: str) -> bool:
    if not os.path.isdir(model_results_dir):
        return False

    for root, _dirs, files in os.walk(model_results_dir):
        for fn in files:
            if fn.startswith("results") and fn.endswith(".json"):
                return True
    return False


def _should_include(val: str, allowlist: Optional[List[str]]) -> bool:
    if not allowlist:
        return True
    return val in set(allowlist)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-dir",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--dataset",
        action="append",
        default=None,
    )
    parser.add_argument(
        "--embedding",
        action="append",
        default=None,
    )
    parser.add_argument(
        "--llm",
        action="append",
        default=None,
    )
    parser.add_argument(
        "--timestamp",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--keep-split",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--font-size",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--selected-baselines",
        type=str,
        default=None,
        help="Comma-separated list of baseline names, e.g. vCacheLocal,vCacheSplitter",
    )
    parser.add_argument(
        "--with-individual",
        action="store_true",
        help="Also (re)generate individual plots from existing results_*.json in each run dir.",
    )

    parser.add_argument(
        "--plot-max-sample-size",
        type=int,
        default=None,
        help="Max sample size used in sample-size plots. Set <=0 to disable truncation.",
    )
    parser.add_argument(
        "--no-truncate-samples",
        action="store_true",
        help="Disable sample-size truncation in sample-size plots.",
    )

    args = parser.parse_args()

    from benchmarks._plotter_combined import generate_combined_plots

    # Import benchmark.py to reuse the exact same plot color overrides.
    import benchmarks.benchmark as benchmark_mod

    results_root = (
        str(args.results_dir)
        if args.results_dir
        else str(getattr(benchmark_mod, "results_dir", ""))
    )

    if not results_root or not os.path.isdir(results_root):
        raise ValueError(f"results_dir not found: {results_root}")

    timestamp = (
        str(args.timestamp)
        if args.timestamp
        else datetime.now().strftime("%Y-%m-%d_%H-%M")
    )

    keep_split = (
        int(args.keep_split)
        if args.keep_split is not None
        else int(getattr(benchmark_mod, "KEEP_SPLIT", 100))
    )

    font_size = (
        int(args.font_size)
        if args.font_size is not None
        else int(getattr(benchmark_mod, "PLOT_FONT_SIZE", 50))
    )

    if bool(args.no_truncate_samples):
        os.environ["VCACHE_PLOT_MAX_SAMPLE_SIZE"] = "-1"
    elif args.plot_max_sample_size is not None:
        os.environ["VCACHE_PLOT_MAX_SAMPLE_SIZE"] = str(int(args.plot_max_sample_size))

    selected_baselines: Optional[List[str]] = None
    if args.selected_baselines:
        selected_baselines = [s.strip() for s in str(args.selected_baselines).split(",") if s.strip()]

    benchmark_mod._apply_plot_color_overrides()

    # Optionally regenerate individual plots from existing results.
    if bool(args.with_individual):
        ensure_fn = getattr(benchmark_mod, "_ensure_individual_plots_from_existing_results", None)
        if callable(ensure_fn):
            for dataset, embedding, llm in _iter_model_result_dirs(results_root):
                if not _should_include(dataset, args.dataset):
                    continue
                if not _should_include(embedding, args.embedding):
                    continue
                if not _should_include(llm, args.llm):
                    continue

                model_dir = os.path.join(results_root, dataset, embedding, llm)
                if not os.path.isdir(model_dir):
                    continue

                try:
                    for run_name in os.listdir(model_dir):
                        run_dir = os.path.join(model_dir, run_name)
                        if os.path.isdir(run_dir):
                            ensure_fn(run_dir)
                except Exception:
                    continue

    # Combined plots
    for dataset, embedding, llm in _iter_model_result_dirs(results_root):
        if not _should_include(dataset, args.dataset):
            continue
        if not _should_include(embedding, args.embedding):
            continue
        if not _should_include(llm, args.llm):
            continue

        model_dir = os.path.join(results_root, dataset, embedding, llm)
        if not _has_any_results_json(model_dir):
            continue

        benchmark_mod._apply_plot_color_overrides()

        try:
            if selected_baselines is not None:
                generate_combined_plots(
                    dataset=dataset,
                    embedding_model_name=embedding,
                    llm_model_name=llm,
                    results_dir=results_root,
                    timestamp=timestamp,
                    font_size=font_size,
                    keep_split=keep_split,
                    selected_baselines=selected_baselines,
                )
            else:
                # mirror benchmark.py behavior
                generate_combined_plots(
                    dataset=dataset,
                    embedding_model_name=embedding,
                    llm_model_name=llm,
                    results_dir=results_root,
                    timestamp=timestamp,
                    font_size=font_size,
                    keep_split=keep_split,
                    selected_baselines=[b.value for b in getattr(benchmark_mod, "BASELINES_TO_RUN", [])],
                )
        except TypeError:
            # Older signature without selected_baselines
            generate_combined_plots(
                dataset=dataset,
                embedding_model_name=embedding,
                llm_model_name=llm,
                results_dir=results_root,
                timestamp=timestamp,
                font_size=font_size,
                keep_split=keep_split,
            )


if __name__ == "__main__":
    main()
