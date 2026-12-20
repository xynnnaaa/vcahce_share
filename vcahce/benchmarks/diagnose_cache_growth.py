"""
诊断脚本：分析 benchmark_movie_review.py 的缓存增长问题

这个脚本会：
1. 监控缓存大小的增长
2. 测量每个样本的处理时间
3. 分析性能下降的原因
"""

import sys
import os
import time
import json
from typing import List, Dict

# 添加 vcahce 目录到 Python 路径
benchmarks_dir = os.path.dirname(os.path.abspath(__file__))
vcahce_dir = os.path.dirname(benchmarks_dir)
sys.path.insert(0, vcahce_dir)

# 配置
MOVIE_REVIEW_CSV = "/data1/zhengzishan/datasets/movie/movie_reviews_for_benchmark.csv"
MAX_SAMPLES = 500  # 只测试前 500 个样本

def main():
    print("=" * 80)
    print("缓存增长诊断工具")
    print("=" * 80)
    
    # 检查数据集
    if not os.path.exists(MOVIE_REVIEW_CSV):
        print(f"错误: 找不到数据集 {MOVIE_REVIEW_CSV}")
        sys.exit(1)
    
    print(f"\n数据集: {MOVIE_REVIEW_CSV}")
    print(f"测试样本数: {MAX_SAMPLES}")
    
    # 设置环境变量（离线模式）
    os.environ["BGE_DEVICE"] = "cuda:0"
    
    # 导入 benchmark
    from benchmark import BenchmarkRunner, EmbeddingModel, LargeLanguageModel, Baseline
    from vcache.vcache_core.cache.eviction_policy.strategies.mru import MRUEvictionPolicy
    from vcache.vcache_core.similarity_evaluator.strategies.string_comparison import StringComparisonSimilarityEvaluator
    
    # 创建 benchmark runner
    print("\n初始化 Benchmark Runner...")
    
    runner = BenchmarkRunner(
        filepath=MOVIE_REVIEW_CSV,
        embedding_model=EmbeddingModel.GTE,
        llm_model=LargeLanguageModel.LLAMA_3_8B,
        baseline=Baseline.VCacheLocal,
        delta=0.01,
        similarity_evaluator=StringComparisonSimilarityEvaluator(),
        eviction_policy=MRUEvictionPolicy(max_capacity=10000),
        output_folder_path=None,
        is_custom_dataset=True,
    )
    
    # 加载数据
    import pandas as pd
    df = pd.read_csv(MOVIE_REVIEW_CSV)
    data_entries = df.to_dict('records')[:MAX_SAMPLES]
    
    print(f"加载了 {len(data_entries)} 条数据")
    
    # 监控指标
    cache_sizes: List[int] = []
    processing_times: List[float] = []
    hit_rates: List[float] = []
    
    print("\n开始处理...")
    print(f"{'样本':<8} {'缓存大小':<12} {'处理时间(ms)':<15} {'命中率(%)':<12}")
    print("-" * 50)
    
    hits = 0
    for idx, data_entry in enumerate(data_entries):
        prompt = data_entry["prompt"]
        
        # 记录开始时间
        start_time = time.time()
        
        # 处理请求
        try:
            is_cache_hit, response, _, _, _ = runner.get_vcache_answer_custom(prompt=prompt)
        except Exception as e:
            print(f"\n错误: {e}")
            break
        
        # 记录处理时间
        processing_time = (time.time() - start_time) * 1000  # 转换为毫秒
        processing_times.append(processing_time)
        
        # 记录缓存大小
        cache_size = runner.vcache.vcache_policy.cache.vector_db_size()
        cache_sizes.append(cache_size)
        
        # 更新命中率
        if is_cache_hit:
            hits += 1
        hit_rate = (hits / (idx + 1)) * 100
        hit_rates.append(hit_rate)
        
        # 每 50 个样本打印一次
        if (idx + 1) % 50 == 0 or idx == 0:
            print(f"{idx+1:<8} {cache_size:<12} {processing_time:<15.2f} {hit_rate:<12.2f}")
    
    # 分析结果
    print("\n" + "=" * 80)
    print("诊断结果")
    print("=" * 80)
    
    print(f"\n1. 缓存增长:")
    print(f"   初始大小: {cache_sizes[0]}")
    print(f"   最终大小: {cache_sizes[-1]}")
    print(f"   增长量: {cache_sizes[-1] - cache_sizes[0]}")
    print(f"   增长率: {((cache_sizes[-1] - cache_sizes[0]) / max(cache_sizes[0], 1)) * 100:.2f}%")
    
    print(f"\n2. 处理时间:")
    print(f"   前 50 个样本平均: {sum(processing_times[:50]) / 50:.2f} ms")
    print(f"   后 50 个样本平均: {sum(processing_times[-50:]) / 50:.2f} ms")
    print(f"   速度下降: {((sum(processing_times[-50:]) / 50) / (sum(processing_times[:50]) / 50) - 1) * 100:.2f}%")
    
    print(f"\n3. 命中率:")
    print(f"   最终命中率: {hit_rates[-1]:.2f}%")
    
    # 保存详细数据
    output_file = os.path.join(benchmarks_dir, "cache_growth_diagnosis.json")
    diagnosis_data = {
        "cache_sizes": cache_sizes,
        "processing_times": processing_times,
        "hit_rates": hit_rates,
        "summary": {
            "initial_cache_size": cache_sizes[0],
            "final_cache_size": cache_sizes[-1],
            "cache_growth": cache_sizes[-1] - cache_sizes[0],
            "avg_time_first_50": sum(processing_times[:50]) / 50,
            "avg_time_last_50": sum(processing_times[-50:]) / 50,
            "final_hit_rate": hit_rates[-1],
        }
    }
    
    with open(output_file, 'w') as f:
        json.dump(diagnosis_data, f, indent=2)
    
    print(f"\n详细数据已保存到: {output_file}")
    
    print("\n结论:")
    print("  如果缓存大小持续增长且处理时间变慢，说明:")
    print("  1. 每次 cache miss 都在添加新的 embedding")
    print("  2. 向量数据库越来越大，KNN 搜索变慢")
    print("  3. 需要考虑:")
    print("     - 使用更激进的缓存策略（提高命中率）")
    print("     - 实现缓存淘汰机制")
    print("     - 使用更高效的向量数据库索引")

if __name__ == "__main__":
    main()
