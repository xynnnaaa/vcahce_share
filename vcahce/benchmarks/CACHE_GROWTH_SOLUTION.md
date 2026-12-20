# benchmark_movie_review.py 性能下降问题分析与解决方案

## 问题描述

`benchmark_movie_review.py` 在运行过程中会越跑越慢，而 `benchmark4LM.py` 不会有这个问题。

## 根本原因

### 1. 两个脚本的核心差异

#### `benchmark_movie_review.py` (使用 `run_benchmark_loop_custom`)
```python
# 每次都调用真实的 LLM 推理
label_response = self.vcache.vcache_config.inference_engine.create(prompt)

# 每次都计算真实的 embedding
is_cache_hit, cache_response, ... = self.get_vcache_answer_custom(prompt=prompt)
```

#### `benchmark4LM.py` (使用 `run_benchmark_loop`)
```python
# 使用预计算的 embedding（从数据集读取）
embedding_engine.set_next_embedding(candidate_embedding)

# 使用预计算的 response（从数据集读取）
label_response = data_entry[llm_key]  # 直接从数据集读取
```

### 2. 性能下降的原因

随着处理样本数量增加：

1. **缓存不断增长**
   - 每次 cache miss 都会调用 `cache.add(prompt, response, id_set)`
   - 向量数据库中的 embedding 数量持续增加
   - 内存占用不断增长

2. **KNN 搜索变慢**
   - `cache.get_knn(prompt, k)` 需要在所有 embedding 中搜索
   - 向量数据库越大，搜索时间越长
   - HNSW 索引的构建和查询时间随数据量增加

3. **内存压力增大**
   - 大量 embedding 向量（每个 1024 维）
   - 大量 metadata 对象（prompt + response）
   - 可能触发 GC，进一步降低性能

## 解决方案

### 方案 1: 使用预计算的数据（推荐）

将 movie review 数据集预处理，添加预计算的 embedding 和 response 列：

```python
# 在 preprocess_movie_reviews.py 中添加
import torch
from vcache.vcache_core.splitter.embedding_model import EmbeddingModel

# 初始化 embedding 模型
embedder = EmbeddingModel(model_name="gte-large-en-v1.5", device="cuda:0")

# 为每个 prompt 计算 embedding
df['emb_gte'] = df['prompt'].apply(lambda x: embedder.encode(x).tolist())

# 保存
df.to_csv(output_file, index=False)
```

然后在 `benchmark_movie_review.py` 中设置：
```python
is_custom_dataset = False  # 改为 False，使用预计算模式
```

### 方案 2: 限制缓存大小

使用更激进的淘汰策略：

```python
from vcache.vcache_core.cache.eviction_policy.strategies.mru import MRUEvictionPolicy

# 设置较小的缓存容量
eviction_policy = MRUEvictionPolicy(max_capacity=1000)  # 限制为 1000 条
```

### 方案 3: 批量处理 + 定期清理

修改 `run_benchmark_loop_custom`，添加定期清理：

```python
def run_benchmark_loop_custom(self, data_entries: List[Dict], max_samples: int):
    CACHE_CLEAR_INTERVAL = 500  # 每 500 条清理一次缓存
    
    for idx, data_entry in enumerate(data_entries):
        # ... 处理逻辑 ...
        
        # 定期清理缓存
        if idx > 0 and idx % CACHE_CLEAR_INTERVAL == 0:
            cache_size_before = self.vcache.vcache_policy.cache.vector_db_size()
            # 可以选择部分清理或完全清理
            # self.vcache.vcache_policy.cache.flush()  # 完全清理
            logging.info(f"[CACHE] Cleared cache at index {idx}, size was {cache_size_before}")
```

### 方案 4: 使用更高效的向量数据库

如果数据量很大，考虑使用更高效的向量数据库：

```python
# 使用 Faiss 替代 HNSWLib
from vcache.vcache_core.cache.embedding_store.vector_db import FaissVectorDB

vector_db = FaissVectorDB(
    dimension=1024,
    similarity_metric=SimilarityMetricType.COSINE,
    use_gpu=True,  # 使用 GPU 加速
)
```

### 方案 5: 采样策略

如果不需要处理所有数据，可以采样：

```python
# 在 benchmark_movie_review.py 中
import random

# 随机采样 10% 的数据
df_sampled = df.sample(frac=0.1, random_state=42)
```

## 诊断工具

运行诊断脚本来确认问题：

```bash
python vcahce/benchmarks/diagnose_cache_growth.py
```

这个脚本会：
1. 监控缓存大小的增长
2. 测量每个样本的处理时间
3. 分析性能下降的原因
4. 生成详细的诊断报告

## 性能对比

| 方案 | 速度 | 内存占用 | 准确性 | 实现难度 |
|------|------|----------|--------|----------|
| 预计算数据 | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ |
| 限制缓存大小 | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐ |
| 定期清理 | ⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐ |
| 高效向量库 | ⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ |
| 采样策略 | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐ | ⭐ |

## 推荐方案

**最佳方案：方案 1（预计算数据）**

原因：
1. 与 `benchmark4LM.py` 保持一致的处理方式
2. 避免重复计算 embedding 和 LLM 推理
3. 性能最优，内存占用可控
4. 可以复用预计算结果，加速后续实验

实施步骤：
1. 修改 `preprocess_movie_reviews.py`，添加 embedding 计算
2. 修改 `benchmark_movie_review.py`，设置 `is_custom_dataset=False`
3. 运行 benchmark，验证性能提升

## 总结

`benchmark_movie_review.py` 越跑越慢的根本原因是：
- 使用 `run_benchmark_loop_custom` 进行**在线推理**
- 缓存不断增长，向量数据库越来越大
- KNN 搜索时间随缓存大小线性增长

而 `benchmark4LM.py` 不会有这个问题是因为：
- 使用 `run_benchmark_loop` 进行**离线评估**
- 使用预计算的 embedding 和 response
- 不需要真实的模型调用，速度快且稳定

建议采用**方案 1（预计算数据）**，这是最彻底和高效的解决方案。
