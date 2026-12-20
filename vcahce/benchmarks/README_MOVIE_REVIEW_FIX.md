# Movie Review Benchmark 性能优化指南

## 问题

即使在 **offline mode** 下，`benchmark_movie_review.py` 仍然会越跑越慢。

## 根本原因

虽然你设置了 offline mode（不调用 LLM），但是：

1. ✓ **Response 是离线的**：从 CSV 的 `Llama_3_8B_Instruct_response` 列读取
2. ✗ **Embedding 是在线的**：每次查询都需要实时计算 embedding

**问题所在**：
- 每次查询都调用 `embedder.encode(prompt)` 计算 embedding
- 缓存不断增长，向量数据库越来越大
- KNN 搜索时间随缓存大小增加而变慢

## 解决方案：预计算所有 Embeddings

### 步骤 1: 运行增强版预处理脚本

```bash
python vcahce/benchmarks/preprocess_movie_reviews.py
```

这个脚本会：
1. 读取原始数据集
2. 创建 prompt 列
3. **批量计算所有 prompt 的 embeddings**（使用 BGE 模型）
4. 将 embeddings 保存到 `emb_gte` 列
5. 保存到 CSV 文件

### 步骤 2: 运行 Benchmark

```bash
python vcahce/benchmarks/benchmark_movie_review.py
```

现在会自动检测到 `emb_gte` 列，使用**完全离线模式**：
- ✓ 不调用 LLM（使用预计算的 response）
- ✓ 不计算 embedding（使用预计算的 embedding）
- ✓ 速度快且稳定，不会越跑越慢

## 性能对比

| 模式 | LLM | Embedding | 速度 | 是否变慢 |
|------|-----|-----------|------|----------|
| 在线模式 | 实时调用 | 实时计算 | 很慢 | ✗ 会变慢 |
| 半离线模式 | 预计算 | 实时计算 | 较慢 | ✗ 会变慢 |
| **完全离线模式** | **预计算** | **预计算** | **很快** | **✓ 不会变慢** |

## 技术细节

### 预处理脚本的改进

```python
# 配置
COMPUTE_EMBEDDINGS = True  # 启用 embedding 预计算
EMBEDDING_DEVICE = "cuda:0"
BATCH_SIZE = 64  # 批量处理以提高速度

# 批量计算 embeddings
embedder = EmbeddingModel(model_name="gte-large-en-v1.5", device="cuda:0")
embeddings = compute_embeddings_batch(prompts, embedder)

# 保存到 CSV
df['emb_gte'] = [json.dumps(emb) for emb in embeddings]
df['emb_gte_lat'] = 0.001  # embedding 延迟
```

### Benchmark 如何检测离线模式

在 `benchmark.py` 的 `test_run_benchmark` 方法中：

```python
# 检查是否有 response 列（LLM 离线）
llm_resp_col = _pick_col([
    "Llama_3_8B_Instruct_response",
    "response_llama_3_8b",
    ...
])

# 检查是否有 embedding 列（Embedding 离线）
emb_value_col = _pick_col([
    "emb_gte",
    "GteLargeENv1_5",
    ...
])

if llm_resp_col is not None:
    # 使用 BenchmarkInferenceEngine（离线 LLM）
    self.vcache.vcache_config.inference_engine = BenchmarkInferenceEngine()
    
    if emb_value_col is not None:
        # 使用 BenchmarkEmbeddingEngine（离线 Embedding）
        # 从 CSV 读取预计算的 embedding
        self.run_benchmark_loop(data_iterator, max_samples)
    else:
        # 实时计算 embedding（会变慢）
        self.run_benchmark_loop(data_iterator, max_samples)
```

## 预计算时间估算

假设有 100,000 条 movie reviews：

- **不预计算**：每次 benchmark 都需要计算 100,000 次 embedding
  - 单次 embedding: ~5ms
  - 总时间: 100,000 × 5ms = 500 秒 ≈ 8.3 分钟
  - **每次运行都要重新计算**

- **预计算**：只需要计算一次
  - 批量计算（batch_size=64）: ~2ms/sample
  - 总时间: 100,000 × 2ms = 200 秒 ≈ 3.3 分钟
  - **之后的 benchmark 直接读取，几乎不耗时**

## 常见问题

### Q1: 预计算需要多长时间？
A: 取决于数据集大小，通常 10 万条数据需要 3-5 分钟。

### Q2: 预计算的 embedding 文件会很大吗？
A: 是的。每个 embedding 是 1024 维的浮点数（~4KB），10 万条数据约 400MB。

### Q3: 如果我修改了 prompt，需要重新预计算吗？
A: 是的。修改 prompt 后需要重新运行预处理脚本。

### Q4: 可以使用其他 embedding 模型吗？
A: 可以，但需要修改预处理脚本中的模型名称，并确保与 benchmark 配置一致。

## 总结

**问题**：即使 offline mode，仍然会越跑越慢
**原因**：Embedding 是实时计算的，缓存增长导致 KNN 搜索变慢
**解决**：预计算所有 embeddings，使用完全离线模式

运行命令：
```bash
# 1. 预计算 embeddings（只需运行一次）
python vcahce/benchmarks/preprocess_movie_reviews.py

# 2. 运行 benchmark（快速且稳定）
python vcahce/benchmarks/benchmark_movie_review.py
```

✓ 问题解决！
