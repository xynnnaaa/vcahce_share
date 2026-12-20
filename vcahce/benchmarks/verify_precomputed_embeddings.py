"""
验证预计算的 embeddings 是否正确
"""
import pandas as pd
import json

MOVIE_REVIEW_CSV = "/data1/zhengzishan/datasets/movie/movie_reviews_for_benchmark.csv"

print("=" * 80)
print("验证预计算的 Embeddings")
print("=" * 80)

try:
    # 读取前几行
    df = pd.read_csv(MOVIE_REVIEW_CSV, nrows=10)
    
    print(f"\n1. 数据集列:")
    print(f"   {list(df.columns)}")
    
    print(f"\n2. 检查必需列:")
    required_cols = {
        'prompt': '查询文本',
        'Llama_3_8B_Instruct_response': 'LLM 响应',
        'Llama_3_8B_Instruct_response_lat': 'LLM 延迟',
        'emb_gte': 'GTE embedding',
        'emb_gte_lat': 'Embedding 延迟',
    }
    
    all_present = True
    for col, desc in required_cols.items():
        if col in df.columns:
            print(f"   ✓ {col}: {desc}")
        else:
            print(f"   ✗ {col}: {desc} - 缺失！")
            all_present = False
    
    if not all_present:
        print(f"\n✗ 数据集不完整，请重新运行预处理脚本")
        exit(1)
    
    print(f"\n3. 验证 embedding 格式:")
    
    # 检查第一个 embedding
    emb_str = df['emb_gte'].iloc[0]
    emb = json.loads(emb_str)
    
    print(f"   Embedding 类型: {type(emb)}")
    print(f"   Embedding 维度: {len(emb)}")
    print(f"   前 5 维: {emb[:5]}")
    
    # 检查所有行是否都有 embedding
    print(f"\n4. 检查完整性:")
    df_full = pd.read_csv(MOVIE_REVIEW_CSV)
    total_rows = len(df_full)
    missing_emb = df_full['emb_gte'].isna().sum()
    missing_resp = df_full['Llama_3_8B_Instruct_response'].isna().sum()
    
    print(f"   总行数: {total_rows:,}")
    print(f"   缺失 embedding: {missing_emb}")
    print(f"   缺失 response: {missing_resp}")
    
    if missing_emb == 0 and missing_resp == 0:
        print(f"\n✓✓✓ 完美！所有数据都有 embedding 和 response")
        print(f"\n5. 运行 benchmark:")
        print(f"   python vcahce/benchmarks/benchmark_movie_review.py")
        print(f"\n   预期行为:")
        print(f"   - 使用预计算的 embedding（不会重复计算）")
        print(f"   - 使用预计算的 response（不会调用 LLM）")
        print(f"   - 速度快且稳定，不会越跑越慢")
    else:
        print(f"\n⚠️  警告: 有 {missing_emb} 行缺少 embedding")
        print(f"   建议重新运行预处理脚本")
    
    print(f"\n6. 示例数据:")
    print(f"   Prompt: {df['prompt'].iloc[0][:80]}...")
    print(f"   Response: {df['Llama_3_8B_Instruct_response'].iloc[0]}")
    print(f"   Embedding (前3维): {emb[:3]}")
    
except FileNotFoundError:
    print(f"\n✗ 找不到数据集: {MOVIE_REVIEW_CSV}")
except Exception as e:
    import traceback
    print(f"\n✗ 错误: {e}")
    traceback.print_exc()

print("\n" + "=" * 80)
