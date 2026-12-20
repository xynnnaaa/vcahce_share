"""
快速修复脚本：让 benchmark_movie_review.py 使用离线模式

这个脚本会检查数据集是否有必要的列，并给出修复建议。
"""

import pandas as pd
import os

# 配置
MOVIE_REVIEW_CSV = "/data1/zhengzishan/datasets/movie/movie_reviews_for_benchmark.csv"


def check_dataset():
    """检查数据集是否支持离线模式"""
    print("=" * 80)
    print("Movie Review Benchmark 数据集检查")
    print("=" * 80)
    
    if not os.path.exists(MOVIE_REVIEW_CSV):
        print(f"\n✗ 错误: 找不到数据集 {MOVIE_REVIEW_CSV}")
        return False
    
    print(f"\n数据集: {MOVIE_REVIEW_CSV}")
    
    # 读取数据集
    try:
        df = pd.read_csv(MOVIE_REVIEW_CSV, nrows=5)
    except Exception as e:
        print(f"✗ 读取失败: {e}")
        return False
    
    print(f"✓ 数据集读取成功")
    print(f"  总列数: {len(df.columns)}")
    print(f"  列名: {list(df.columns)}")
    
    # 检查必需的列
    required_columns = {
        'prompt': '查询文本',
        'Llama_3_8B_Instruct_response': 'LLM 响应（用于离线模式）',
    }
    
    optional_columns = {
        'emb_gte': 'GTE embedding（用于加速）',
        'emb_gte_lat': 'Embedding 延迟',
        'Llama_3_8B_Instruct_response_lat': 'LLM 延迟',
    }
    
    print(f"\n检查必需列:")
    all_required_present = True
    for col, desc in required_columns.items():
        if col in df.columns:
            print(f"  ✓ {col}: {desc}")
        else:
            print(f"  ✗ {col}: {desc} - 缺失！")
            all_required_present = False
    
    print(f"\n检查可选列:")
    has_embeddings = False
    for col, desc in optional_columns.items():
        if col in df.columns:
            print(f"  ✓ {col}: {desc}")
            if col == 'emb_gte':
                has_embeddings = True
        else:
            print(f"  - {col}: {desc} - 未找到")
    
    # 给出建议
    print("\n" + "=" * 80)
    print("诊断结果")
    print("=" * 80)
    
    if all_required_present:
        print("\n✓ 数据集支持离线模式！")
        
        if has_embeddings:
            print("\n模式: 完全离线（最快）")
            print("  - 使用预计算的 embedding")
            print("  - 使用预计算的 response")
            print("  - 不会越跑越慢")
        else:
            print("\n模式: 半离线（较快）")
            print("  - 需要在线计算 embedding")
            print("  - 使用预计算的 response")
            print("  - 可能会随缓存增长而变慢")
            print("\n建议: 运行以下命令添加预计算的 embedding:")
            print(f"  python vcahce/benchmarks/preprocess_movie_reviews_with_embeddings.py")
        
        print("\n当前配置:")
        print(f"  数据集: {MOVIE_REVIEW_CSV}")
        print(f"  Response 列: Llama_3_8B_Instruct_response")
        
        # 显示示例数据
        print(f"\n示例数据:")
        print(f"  Prompt: {df['prompt'].iloc[0][:80]}...")
        print(f"  Response: {df['Llama_3_8B_Instruct_response'].iloc[0]}")
        
        return True
    else:
        print("\n✗ 数据集不支持离线模式！")
        print("\n缺少必需的列，请运行预处理脚本:")
        print(f"  python vcahce/benchmarks/preprocess_movie_reviews.py")
        return False


def suggest_fixes():
    """给出修复建议"""
    print("\n" + "=" * 80)
    print("解决方案")
    print("=" * 80)
    
    print("\n方案 1: 使用完全离线模式（推荐）")
    print("  优点: 最快，不会越跑越慢")
    print("  步骤:")
    print("    1. 运行: python vcahce/benchmarks/preprocess_movie_reviews_with_embeddings.py")
    print("    2. 修改 benchmark_movie_review.py 中的 MOVIE_REVIEW_CSV 路径")
    print("    3. 运行 benchmark")
    
    print("\n方案 2: 限制缓存大小")
    print("  优点: 简单，不需要预处理")
    print("  缺点: 仍然会有性能下降")
    print("  步骤:")
    print("    在 benchmark_movie_review.py 中添加:")
    print("    ```python")
    print("    from vcache.vcache_core.cache.eviction_policy.strategies.mru import MRUEvictionPolicy")
    print("    eviction_policy = MRUEvictionPolicy(max_capacity=1000)")
    print("    ```")
    
    print("\n方案 3: 减少测试样本数")
    print("  优点: 最简单")
    print("  缺点: 测试不完整")
    print("  步骤:")
    print("    在 benchmark_movie_review.py 中修改:")
    print("    ```python")
    print("    max_samples = 1000  # 减少到 1000 个样本")
    print("    ```")


def main():
    is_ok = check_dataset()
    
    if not is_ok:
        suggest_fixes()
    else:
        print("\n✓ 数据集配置正确，可以运行 benchmark！")
        print("\n运行命令:")
        print("  python vcahce/benchmarks/benchmark_movie_review.py")


if __name__ == "__main__":
    main()
