"""
Preprocess rotten_tomatoes_movie_reviews.csv for benchmark.

This script:
1. Reads the original movie review CSV
2. Creates a 'prompt' column by adding prefix to 'reviewText'
3. **预计算所有 prompt 的 embeddings（避免重复计算）**
4. Saves to movie_reviews_for_benchmark.csv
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
INPUT_CSV = "/data1/zhengzishan/datasets/movie/movie_reviews_for_benchmark.csv"
OUTPUT_CSV = "/data1/zhengzishan/datasets/movie/movie_reviews_for_benchmark.csv"
# 修改prompt，要求LLM只回答positive或negative
PROMPT_PREFIX = "Determine if the following movie review is positive or negative. Answer with only one word: 'positive' or 'negative'. Review: "

# Embedding 配置
COMPUTE_EMBEDDINGS = True  # 设置为 True 以预计算 embeddings
EMBEDDING_DEVICE = "cuda:0"
BATCH_SIZE = 64  # 批量处理以提高速度


def compute_embeddings_batch(prompts, embedder):
    """批量计算 embeddings"""
    print(f"\n开始计算 embeddings（共 {len(prompts)} 条）...")
    embeddings = []
    
    for i in tqdm(range(0, len(prompts), BATCH_SIZE), desc="Computing embeddings"):
        batch = prompts[i:i+BATCH_SIZE]
        try:
            # BGEEmbeddingModel 使用 get_embeddings_tensor() 方法批量计算
            # 如果没有这个方法，就逐个计算
            if hasattr(embedder, 'get_embeddings_tensor'):
                batch_embeddings = embedder.get_embeddings_tensor(batch)
                # 转换为列表格式
                if hasattr(batch_embeddings, 'tolist'):
                    batch_embeddings = batch_embeddings.tolist()
                elif isinstance(batch_embeddings, np.ndarray):
                    batch_embeddings = batch_embeddings.tolist()
                embeddings.extend(batch_embeddings)
            else:
                # 逐个计算
                for prompt in batch:
                    emb = embedder.get_embedding(prompt)
                    if hasattr(emb, 'tolist'):
                        emb = emb.tolist()
                    elif isinstance(emb, np.ndarray):
                        emb = emb.tolist()
                    embeddings.append(emb)
        except Exception as e:
            print(f"\n警告: 批次 {i} 计算失败: {e}")
            # 如果批量失败，尝试逐个计算
            for prompt in batch:
                try:
                    emb = embedder.get_embedding(prompt)
                    if hasattr(emb, 'tolist'):
                        emb = emb.tolist()
                    elif isinstance(emb, np.ndarray):
                        emb = emb.tolist()
                    embeddings.append(emb)
                except Exception as e2:
                    print(f"警告: 单个 prompt 计算失败: {e2}")
                    # 添加一个零向量作为占位符（768维，bge-base-en的维度）
                    embeddings.append([0.0] * 768)
    
    return embeddings


def main():
    global COMPUTE_EMBEDDINGS  # 声明为全局变量
    
    print("=" * 80)
    print("Movie Review 数据集预处理")
    print("=" * 80)
    print(f"\n配置:")
    print(f"  输入: {INPUT_CSV}")
    print(f"  输出: {OUTPUT_CSV}")
    print(f"  预计算 Embeddings: {'是' if COMPUTE_EMBEDDINGS else '否'}")
    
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
    
    print(f"  原始列: {list(df.columns)}")
    print(f"  总行数: {len(df)}")
    
    # Check required columns exist
    if 'reviewText' not in df.columns:
        raise ValueError(f"Column 'reviewText' not found! Available: {list(df.columns)}")
    if 'scoreSentiment' not in df.columns:
        raise ValueError(f"Column 'scoreSentiment' not found! Available: {list(df.columns)}")
    
    # Check scoreSentiment values
    print(f"\n2. 检查 scoreSentiment:")
    print(f"  唯一值: {df['scoreSentiment'].unique()}")
    print(f"  分布:\n{df['scoreSentiment'].value_counts()}")
    
    # Create prompt column
    print(f"\n3. 创建 prompt 列")
    df['prompt'] = PROMPT_PREFIX + df['reviewText'].astype(str)
    print(f"  ✓ 创建了 {len(df)} 个 prompts")
    
    # 使用 scoreSentiment 作为答案列（离线模式）
    print(f"\n4. 创建 response 列（离线模式）")
    df['Llama_3_8B_Instruct_response'] = df['scoreSentiment'].astype(str).str.lower()
    
    # 过滤掉无效的行
    valid_sentiments = ['positive', 'negative']
    df = df[df['Llama_3_8B_Instruct_response'].isin(valid_sentiments)]
    
    print(f"  过滤后行数: {len(df)}")
    print(f"  Response 分布:\n{df['Llama_3_8B_Instruct_response'].value_counts()}")
    
    # 添加假的延迟列（离线模式需要）
    df['Llama_3_8B_Instruct_response_lat'] = 0.1  # 假设 LLM 推理需要 100ms
    
    # 预计算 embeddings
    if COMPUTE_EMBEDDINGS:
        print(f"\n5. 预计算 Embeddings")
        print(f"  设备: {EMBEDDING_DEVICE}")
        print(f"  批量大小: {BATCH_SIZE}")
        
        try:
            # 使用与 benchmark 相同的方式加载 BGE 模型
            from vcache.vcache_core.splitter.embedding_model import EmbeddingModel as BGEEmbeddingModel
            
            print(f"  初始化 BGE 模型（使用本地缓存）...")
            
            # 设置环境变量以使用本地模型
            os.environ["BGE_DEVICE"] = EMBEDDING_DEVICE
            
            # 使用默认参数，会自动查找本地模型
            # 不传 model_name，让它自动查找本地路径
            embedder = BGEEmbeddingModel(device=EMBEDDING_DEVICE)
            
            print(f"  ✓ BGE 模型加载成功")
            
            # 批量计算 embeddings
            prompts = df['prompt'].tolist()
            embeddings = compute_embeddings_batch(prompts, embedder)
            
            # 将 embeddings 转换为 JSON 字符串格式
            print(f"\n  转换 embeddings 为 JSON 格式...")
            df['emb_gte'] = [json.dumps(emb) for emb in tqdm(embeddings, desc="Converting")]
            
            # 添加 embedding 延迟列
            df['emb_gte_lat'] = 0.001  # 假设 embedding 计算需要 1ms
            
            print(f"  ✓ Embeddings 计算完成！")
            print(f"  Embedding 维度: {len(embeddings[0])}")
            
        except Exception as e:
            import traceback
            print(f"\n  ✗ Embedding 计算失败: {e}")
            print(f"  详细错误:")
            traceback.print_exc()
            print(f"\n  将保存不带 embedding 的数据集")
            print(f"  注意: 运行 benchmark 时会实时计算 embedding，可能较慢")
            COMPUTE_EMBEDDINGS = False
    else:
        print(f"\n5. 跳过 Embedding 预计算")
        print(f"  注意: 运行 benchmark 时会实时计算 embedding")
    
    # Save to output CSV
    print(f"\n6. 保存处理后的数据集")
    output_path = OUTPUT_CSV if os.path.isabs(OUTPUT_CSV) else os.path.join(os.path.dirname(__file__), OUTPUT_CSV)
    
    # 确保输出目录存在
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    df.to_csv(output_path, index=False)
    
    print(f"  ✓ 保存到: {output_path}")
    print(f"  文件大小: {os.path.getsize(output_path) / 1024 / 1024:.2f} MB")
    
    print(f"\n7. 数据集信息")
    print(f"  总行数: {len(df)}")
    print(f"  列: {list(df.columns)}")
    
    print(f"\n8. 示例数据")
    print(f"  Prompt: {df['prompt'].iloc[0][:100]}...")
    print(f"  Response: {df['Llama_3_8B_Instruct_response'].iloc[0]}")
    if COMPUTE_EMBEDDINGS and 'emb_gte' in df.columns:
        emb_sample = json.loads(df['emb_gte'].iloc[0])
        print(f"  Embedding (前5维): {emb_sample[:5]}")
    
    print("\n" + "=" * 80)
    print("✓ 预处理完成！")
    print("=" * 80)
    
    print(f"\nPrompt 模板: {PROMPT_PREFIX}[reviewText]")
    print(f"Response 列: Llama_3_8B_Instruct_response (from scoreSentiment)")
    
    if COMPUTE_EMBEDDINGS and 'emb_gte' in df.columns:
        print(f"\n✓ 使用完全离线模式:")
        print(f"  - 不需要调用 LLM（使用预计算的 response）")
        print(f"  - 不需要计算 embedding（使用预计算的 embedding）")
        print(f"  - 速度快且稳定，不会越跑越慢！")
    else:
        print(f"\n✓ 使用半离线模式:")
        print(f"  - 不需要调用 LLM（使用预计算的 response）")
        print(f"  - 需要实时计算 embedding")
        print(f"  - 可能会随缓存增长而变慢")
        print(f"\n建议: 重新运行此脚本并设置 COMPUTE_EMBEDDINGS = True")
    
    print(f"\n下一步: 运行 benchmark_movie_review.py")

if __name__ == "__main__":
    main()
