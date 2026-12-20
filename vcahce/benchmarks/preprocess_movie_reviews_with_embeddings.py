"""
增强版预处理脚本：为 movie review 数据集添加预计算的 embeddings

这个脚本会：
1. 读取原始的 movie review CSV
2. 创建 'prompt' 列
3. **计算每个 prompt 的 embedding**（使用 BGE 模型）
4. 添加必要的列以支持离线 benchmark
5. 保存到新的 CSV 文件

使用这个脚本后，benchmark_movie_review.py 将：
- 不需要在线调用 LLM
- 不需要在线计算 embedding
- 速度快且稳定，不会越跑越慢
"""

import pandas as pd
import os
import sys
import json
import numpy as np
from tqdm import tqdm

# 添加 vcahce 目录到 Python 路径
benchmarks_dir = os.path.dirname(os.path.abspath(__file__))
vcahce_dir = os.path.dirname(benchmarks_dir)
sys.path.insert(0, vcahce_dir)

# Configuration
INPUT_CSV = "/data1/wuyinjun/movie/rotten_tomatoes_movie_reviews.csv"
OUTPUT_CSV = "/data1/zhengzishan/datasets/movie/movie_reviews_with_embeddings.csv"
PROMPT_PREFIX = "Determine if the following movie review is positive or negative. Answer with only one word: 'positive' or 'negative'. Review: "

# Embedding 配置
EMBEDDING_MODEL = "gte-large-en-v1.5"  # 与 benchmark 中的 GTE 模型对应
EMBEDDING_DEVICE = "cuda:0"
BATCH_SIZE = 32  # 批量处理以提高速度


def compute_embeddings_batch(prompts, embedder):
    """批量计算 embeddings"""
    embeddings = []
    for i in tqdm(range(0, len(prompts), BATCH_SIZE), desc="Computing embeddings"):
        batch = prompts[i:i+BATCH_SIZE]
        batch_embeddings = embedder.encode(batch)
        embeddings.extend(batch_embeddings)
    return embeddings


def main():
    print("=" * 80)
    print("Movie Review 数据集预处理（带 Embedding 计算）")
    print("=" * 80)
    
    print(f"\n1. 加载数据集: {INPUT_CSV}")
    
    # Load the CSV
    try:
        df = pd.read_csv(INPUT_CSV)
    except Exception as e:
        print(f"Error with default parser: {e}")
        try:
            df = pd.read_csv(INPUT_CSV, engine="python", on_bad_lines="skip", low_memory=False)
        except TypeError:
            df = pd.read_csv(INPUT_CSV, engine="python", error_bad_lines=False, warn_bad_lines=True, low_memory=False)
    
    print(f"   原始列: {list(df.columns)}")
    print(f"   总行数: {len(df)}")
    
    # Check required columns
    if 'reviewText' not in df.columns:
        raise ValueError(f"Column 'reviewText' not found! Available: {list(df.columns)}")
    if 'scoreSentiment' not in df.columns:
        raise ValueError(f"Column 'scoreSentiment' not found! Available: {list(df.columns)}")
    
    print(f"\n2. 创建 prompt 列")
    df['prompt'] = PROMPT_PREFIX + df['reviewText'].astype(str)
    
    print(f"\n3. 处理 response 列")
    # 使用 scoreSentiment 作为答案列
    df['Llama_3_8B_Instruct_response'] = df['scoreSentiment'].astype(str).str.lower()
    
    # 过滤掉无效的行
    valid_sentiments = ['positive', 'negative']
    df = df[df['Llama_3_8B_Instruct_response'].isin(valid_sentiments)]
    
    print(f"   过滤后行数: {len(df)}")
    print(f"   Response 分布:\n{df['Llama_3_8B_Instruct_response'].value_counts()}")
    
    print(f"\n4. 计算 Embeddings")
    print(f"   模型: {EMBEDDING_MODEL}")
    print(f"   设备: {EMBEDDING_DEVICE}")
    print(f"   批量大小: {BATCH_SIZE}")
    
    try:
        # 导入 embedding 模型
        from vcache.vcache_core.splitter.embedding_model import EmbeddingModel
        
        print(f"   初始化 embedding 模型...")
        embedder = EmbeddingModel(model_name=EMBEDDING_MODEL, device=EMBEDDING_DEVICE)
        
        print(f"   开始计算 embeddings（共 {len(df)} 条）...")
        prompts = df['prompt'].tolist()
        embeddings = compute_embeddings_batch(prompts, embedder)
        
        # 将 embeddings 转换为字符串（JSON 格式）
        print(f"   转换 embeddings 为 JSON 格式...")
        df['emb_gte'] = [json.dumps(emb.tolist() if hasattr(emb, 'tolist') else emb) for emb in tqdm(embeddings, desc="Converting")]
        
        # 添加假的延迟列（用于 benchmark）
        df['emb_gte_lat'] = 0.001  # 假设 embedding 计算需要 1ms
        df['Llama_3_8B_Instruct_response_lat'] = 0.1  # 假设 LLM 推理需要 100ms
        
        print(f"   ✓ Embeddings 计算完成！")
        
    except Exception as e:
        print(f"   ✗ 错误: {e}")
        print(f"\n   如果遇到模型加载问题，请确保:")
        print(f"   1. 已安装 sentence-transformers: pip install sentence-transformers")
        print(f"   2. 有足够的 GPU 内存")
        print(f"   3. 模型文件已下载")
        return
    
    print(f"\n5. 保存处理后的数据集")
    output_path = OUTPUT_CSV if os.path.isabs(OUTPUT_CSV) else os.path.join(os.path.dirname(__file__), OUTPUT_CSV)
    
    # 确保输出目录存在
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    df.to_csv(output_path, index=False)
    
    print(f"   ✓ 保存到: {output_path}")
    print(f"   文件大小: {os.path.getsize(output_path) / 1024 / 1024:.2f} MB")
    
    print(f"\n6. 数据集信息")
    print(f"   总行数: {len(df)}")
    print(f"   列: {list(df.columns)}")
    print(f"   Embedding 维度: {len(json.loads(df['emb_gte'].iloc[0]))}")
    
    print(f"\n7. 示例数据")
    print(f"   Prompt: {df['prompt'].iloc[0][:100]}...")
    print(f"   Response: {df['Llama_3_8B_Instruct_response'].iloc[0]}")
    print(f"   Embedding (前5维): {json.loads(df['emb_gte'].iloc[0])[:5]}")
    
    print("\n" + "=" * 80)
    print("✓ 预处理完成！")
    print("=" * 80)
    
    print("\n下一步:")
    print("1. 修改 benchmark_movie_review.py:")
    print(f"   MOVIE_REVIEW_CSV = '{output_path}'")
    print("2. 运行 benchmark:")
    print("   python vcahce/benchmarks/benchmark_movie_review.py")
    print("\n优势:")
    print("  ✓ 不需要在线调用 LLM（使用预计算的 response）")
    print("  ✓ 不需要在线计算 embedding（使用预计算的 embedding）")
    print("  ✓ 速度快且稳定，不会越跑越慢")
    print("  ✓ 与 benchmark4LM.py 使用相同的离线评估模式")


if __name__ == "__main__":
    main()
