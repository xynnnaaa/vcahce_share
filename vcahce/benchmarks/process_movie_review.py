"""
Preprocess rotten_tomatoes_movie_reviews.csv for benchmark.

This script:
1. Reads the original movie review CSV
2. Creates a 'prompt' column by adding prefix to 'reviewText'
3. Saves to movie_reviews_for_benchmark.csv
"""

import pandas as pd
import os

# Configuration
INPUT_CSV = "/data1/wuyinjun/movie/rotten_tomatoes_movie_reviews.csv"
OUTPUT_CSV = "/data1/zhengzishan/datasets/movie/movie_reviews_for_benchmark.csv"
# 修改prompt，要求LLM只回答positive或negative
PROMPT_PREFIX = "Determine if the following movie review is clearly positive, review:"

def main():
    print(f"Loading dataset from: {INPUT_CSV}")
    
    # Load the CSV
    try:
        df = pd.read_csv(INPUT_CSV)
    except Exception as e:
        print(f"Error with default parser: {e}")
        try:
            df = pd.read_csv(INPUT_CSV, engine="python", on_bad_lines="skip", low_memory=False)
        except TypeError:
            df = pd.read_csv(INPUT_CSV, engine="python", error_bad_lines=False, warn_bad_lines=True, low_memory=False)
    
    print(f"Original columns: {list(df.columns)}")
    print(f"Total rows: {len(df)}")
    
    # Check required columns exist
    if 'reviewText' not in df.columns:
        raise ValueError(f"Column 'reviewText' not found! Available: {list(df.columns)}")
    if 'scoreSentiment' not in df.columns:
        raise ValueError(f"Column 'scoreSentiment' not found! Available: {list(df.columns)}")
    
    # Check scoreSentiment values
    print(f"\nscoreSentiment unique values: {df['scoreSentiment'].unique()}")
    print(f"scoreSentiment value counts:\n{df['scoreSentiment'].value_counts()}")
    
    # Create prompt column
    df['prompt'] = PROMPT_PREFIX + df['reviewText'].astype(str)
    
    # 使用 scoreSentiment 作为答案列（离线模式）
    # 假设 scoreSentiment 的值是 'POSITIVE', 'NEGATIVE' 等
    # 需要转换成小写的 'positive', 'negative'
    df['Llama_3_8B_Instruct_response'] = df['scoreSentiment'].astype(str).str.lower()
    
    # 添加一个假的延迟列（离线模式需要）
    df['Llama_3_8B_Instruct_response_lat'] = 0.0
    
    # 过滤掉无效的行
    valid_sentiments = ['positive', 'negative']
    df = df[df['Llama_3_8B_Instruct_response'].isin(valid_sentiments)]
    
    print(f"\nAfter filtering, rows: {len(df)}")
    print(f"Response value counts:\n{df['Llama_3_8B_Instruct_response'].value_counts()}")
    
    # Save to output CSV
    output_path = OUTPUT_CSV if os.path.isabs(OUTPUT_CSV) else os.path.join(os.path.dirname(__file__), OUTPUT_CSV)
    df.to_csv(output_path, index=False)
    
    print(f"\nProcessed dataset saved to: {output_path}")
    print(f"New columns: {list(df.columns)}")
    print(f"\nSample data:")
    print(f"  Prompt: {df['prompt'].iloc[0][:100]}...")
    print(f"  Response: {df['Llama_3_8B_Instruct_response'].iloc[0]}")
    print(f"\nPrompt template: {PROMPT_PREFIX}[reviewText]")
    print(f"Response column: Llama_3_8B_Instruct_response (from scoreSentiment)")
    print(f"\n✓ 使用离线模式，不需要调用 LLM！")
    print(f"\nDone! Now you can run benchmark_movie_review.py")

if __name__ == "__main__":
    main()
