"""
Plot cache hit rate comparison for different split strategies.
Directly copied from benchmark4SQ.py plotting code.
"""

import json
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import argparse


def convert_to_dataframe_from_json_file(json_data, keep_split: int = 100):
    """
    Convert the json data to a dataframe.
    Copied from _plotter_helper.py
    """
    cache_hit_list = json_data["cache_hit_list"]
    cache_miss_list = json_data["cache_miss_list"]
    tp_list = json_data["tp_list"]
    fp_list = json_data["fp_list"]
    tn_list = json_data["tn_list"]
    fn_list = json_data["fn_list"]
    latency_direct_list = json_data["latency_direct_list"]
    latency_vcache_list = json_data["latency_vectorq_list"]

    chopped_index = 0
    if keep_split > 0 and keep_split < 100:
        chopped_index = int(len(cache_hit_list) * (100 - keep_split) / 100)
        cache_hit_list = cache_hit_list[chopped_index:]
        cache_miss_list = cache_miss_list[chopped_index:]
        tp_list = tp_list[chopped_index:]
        fp_list = fp_list[chopped_index:]
        tn_list = tn_list[chopped_index:]
        fn_list = fn_list[chopped_index:]
        latency_direct_list = latency_direct_list[chopped_index:]
        latency_vcache_list = latency_vcache_list[chopped_index:]

    data = {
        "cache_hit_list": cache_hit_list,
        "cache_miss_list": cache_miss_list,
        "tp_list": tp_list,
        "fp_list": fp_list,
        "tn_list": tn_list,
        "fn_list": fn_list,
        "latency_direct_list": latency_direct_list,
        "latency_vectorq_list": latency_vcache_list,
    }
    df = pd.DataFrame(data)

    metadata = {
        "observations_dict": json_data["observations_dict"],
        "gammas_dict": json_data["gammas_dict"],
    }

    return df, metadata, chopped_index


def compute_cache_hit_rate_cumulative_list(cache_hit_list: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the cumulative cache hit rate.
    Copied from _plotter_helper.py
    """
    cache_hits = cache_hit_list
    cumsum = cache_hits.cumsum()
    indices = np.arange(1, len(cache_hits) + 1)
    cache_hit_rate = cumsum / indices
    return cache_hit_rate


def load_results_from_dir(dir_path: str, keep_split: int = 100):
    """
    Load benchmark results from directory containing results_*.json files.
    """
    if not os.path.exists(dir_path):
        raise FileNotFoundError(f"Directory not found: {dir_path}")
    
    # Find results_*.json file in the directory
    for file_name in os.listdir(dir_path):
        if file_name.startswith("results_") and file_name.endswith(".json"):
            file_path = os.path.join(dir_path, file_name)
            print(f"  Loading: {file_path}")
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            df, metadata, chopped_index = convert_to_dataframe_from_json_file(data, keep_split=keep_split)
            return df, chopped_index
    
    raise FileNotFoundError(f"No results_*.json file found in {dir_path}")


def plot_cache_hit_comparison(
    var_space_dir: str,
    var_key_dir: str,
    var_pun_dir: str,
    vcache_dir: str,
    output_path: str = "cache_hit_comparison.pdf",
    font_size: int = 14,
    keep_split: int = 100
):
    """
    Plot cache hit rate comparison - EXACTLY copied from _plotter_combined.py
    """
    
    # Load all results from directories
    print(f"Loading results from directories...")
    var_space_df, chopped_index = load_results_from_dir(var_space_dir, keep_split)
    var_key_df, _ = load_results_from_dir(var_key_dir, keep_split)
    var_pun_df, _ = load_results_from_dir(var_pun_dir, keep_split)
    vcache_df, _ = load_results_from_dir(vcache_dir, keep_split)
    
    # Compute cumulative cache hit rates (EXACTLY like benchmark)
    print(f"\nComputing cache hit rates...")
    var_space_cache_hit_rates = [
        rate * 100
        for rate in compute_cache_hit_rate_cumulative_list(
            cache_hit_list=var_space_df["cache_hit_list"]
        )
    ]
    var_key_cache_hit_rates = [
        rate * 100
        for rate in compute_cache_hit_rate_cumulative_list(
            cache_hit_list=var_key_df["cache_hit_list"]
        )
    ]
    var_pun_cache_hit_rates = [
        rate * 100
        for rate in compute_cache_hit_rate_cumulative_list(
            cache_hit_list=var_pun_df["cache_hit_list"]
        )
    ]
    vcache_cache_hit_rates = [
        rate * 100
        for rate in compute_cache_hit_rate_cumulative_list(
            cache_hit_list=vcache_df["cache_hit_list"]
        )
    ]
    
    # Adjust sample sizes to account for chopped_index (EXACTLY like benchmark)
    sample_sizes = np.arange(
        chopped_index + 1, chopped_index + len(var_space_cache_hit_rates) + 1
    )
    
    # Print final statistics
    print(f"\nFinal Cache Hit Rates:")
    print(f"  MVR_Cache (space level): {var_space_cache_hit_rates[-1]:.2f}%")
    print(f"  Keyword level: {var_key_cache_hit_rates[-1]:.2f}%")
    print(f"  Sentence level: {var_pun_cache_hit_rates[-1]:.2f}%")
    print(f"  vCache: {vcache_cache_hit_rates[-1]:.2f}%")
    
    # Plot 2: Cache hit rates vs sample size (EXACTLY copied from _plotter_combined.py line 3057)
    plt.figure(figsize=(10, 8))

    # MVR_Cache (space level)
    plt.plot(
        sample_sizes[::5],
        var_space_cache_hit_rates[::5],
        "-",
        color="#E67E22",
        linewidth=2,
        label="MVR_Cache (space level)",
        markersize=1,
    )

    # Keyword level
    plt.plot(
        sample_sizes[::5],
        var_key_cache_hit_rates[::5],
        "-",
        color="#27AE60",
        linewidth=2,
        label="MVR_Cache (keyword level)",
        markersize=1,
    )

    # Sentence level
    plt.plot(
        sample_sizes[::5],
        var_pun_cache_hit_rates[::5],
        "-",
        color="#9B59B6",
        linewidth=2,
        label="MVR_Cache (sentence level)",
        markersize=1,
    )

    # vCache baseline
    plt.plot(
        sample_sizes[::5],
        vcache_cache_hit_rates[::5],
        "-",
        color="#37A9EC",
        linewidth=2,
        label="vCache",
        markersize=1,
    )

    plt.xlabel("Sample Size", fontsize=font_size)
    plt.ylabel("Cache Hit Rate (%)", fontsize=font_size)
    plt.tick_params(axis="both", labelsize=font_size - 2)
    
    # Set x-axis ticks to show every 10000
    max_sample = int(sample_sizes[-1])
    x_ticks = np.arange(0, max_sample + 10000, 10000)
    plt.xticks(x_ticks)
    
    plt.legend(fontsize=font_size, handlelength=1.0, loc='upper left')

    plt.savefig(
        output_path, format="pdf", bbox_inches="tight", transparent=True
    )
    print(f"\nPlot saved to: {output_path}")
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Plot cache hit rate comparison for split strategies')
    parser.add_argument('--var-space-dir', required=True, 
                        help='Path to var_space result directory')
    parser.add_argument('--var-key-dir', required=True, 
                        help='Path to var_key result directory')
    parser.add_argument('--var-pun-dir', required=True, 
                        help='Path to var_pun result directory')
    parser.add_argument('--vcache-dir', required=True, 
                        help='Path to vcache baseline result directory')
    parser.add_argument('--output', default='cache_hit_comparison.pdf', 
                        help='Output plot path (PDF)')
    parser.add_argument('--font-size', type=int, default=14, 
                        help='Font size for plot')
    parser.add_argument('--keep-split', type=int, default=100,
                        help='Percentage of data to keep (default: 100)')
    
    args = parser.parse_args()
    
    plot_cache_hit_comparison(
        var_space_dir=args.var_space_dir,
        var_key_dir=args.var_key_dir,
        var_pun_dir=args.var_pun_dir,
        vcache_dir=args.vcache_dir,
        output_path=args.output,
        font_size=args.font_size,
        keep_split=args.keep_split
    )
