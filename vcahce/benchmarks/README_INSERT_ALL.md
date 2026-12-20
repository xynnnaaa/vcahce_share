# Insert All 模式说明

## 概述

`benchmark_movie_review_insert_all.py` 是一个特殊的 benchmark 模式，它会**将每个 prompt 都插入到缓存中**，无论是 cache hit 还是 cache miss。

## 与普通模式的区别

### 普通模式 (`benchmark_movie_review.py`)

| 场景 | 是否插入缓存 |
|------|-------------|
| Cache Hit (EXPLOIT) | ❌ 不插入 |
| Cache Miss + 答案正确 | ❌ 不插入 |
| Cache Miss + 答案错误 | ✅ 插入 |

**结果**：缓存增长较慢，只有在答案错误时才插入。

### Insert All 模式 (`benchmark_movie_review_insert_all.py`)

| 场景 | 是否插入缓存 |
|------|-------------|
| Cache Hit (EXPLOIT) | ✅ **插入当前 prompt + 正确答案** |
| Cache Miss + 答案正确 | ✅ **插入当前 prompt + 新答案** |
| Cache Miss + 答案错误 | ✅ **插入当前 prompt + 新答案** |

**结果**：缓存快速增长到数据集大小，构建完整的缓存数据库。

## 使用场景

1. **构建完整的缓存数据库**
   - 预先将所有数据插入缓存
   - 用于后续的查询测试

2. **评估理想缓存的性能上限**
   - 假设缓存中已经有所有数据
   - 测试最佳情况下的性能

3. **研究缓存大小对性能的影响**
   - 观察缓存从空到满的性能变化
   - 分析 KNN 搜索时间与缓存大小的关系

## 使用方法

### 1. 预处理数据（必需）

```bash
python vcahce/benchmarks/preprocess_movie_reviews.py
```

这会生成包含预计算 embeddings 的数据集。

### 2. 运行 Insert All Benchmark

```bash
python vcahce/benchmarks/benchmark_movie_review_insert_all.py
```

## 工作原理

### Cache Hit 时 (EXPLOIT)

```python
case _Action.EXPLOIT:
    # 1. 生成当前 prompt 的真实答案
    current_response = self.inference_engine.create(prompt=prompt, system_prompt=system_prompt)
    
    # 2. 插入到缓存（带有正确的 response）
    self.cache.add(prompt=prompt, response=current_response, id_set=id_set)
    
    # 3. 返回缓存的答案（用于评估）
    return True, nn_metadata.response, nn_metadata
```

**关键点**：
- 虽然返回的是缓存的答案（用于评估 cache hit 的准确性）
- 但插入到缓存的是**真实的答案**（通过调用 LLM 获得）
- 这样缓存中存储的永远是正确的答案

### Cache Miss 时 (EXPLORE)

```python
case _Action.EXPLORE:
    # 1. 生成新的 response
    response = self.inference_engine.create(...)
    
    # 2. 更新 nearest neighbor 的 metadata
    self._VerifiedDecisionPolicy__update_cache(...)
    
    # 3. 直接插入新的 prompt 和 response
    self.cache.add(prompt=prompt, response=response, id_set=id_set)
    
    return False, response, nn_metadata
```

## 答案正误的判断

在 Insert All 模式中：

1. **每次都调用 LLM 生成真实答案**
   - 即使是 cache hit，也会生成当前 prompt 的答案
   - 这个答案用于插入缓存

2. **插入的永远是真实答案**
   - Cache hit: 插入当前生成的答案
   - Cache miss: 插入新生成的答案

3. **通过 `id_set` 判断正误**
   - 在 benchmark 中，`id_set` 用于标识同一组的 prompts
   - 如果 `nn_metadata.id_set == id_set`，说明缓存的答案是正确的
   - 这个判断在 `similarity_evaluator` 中完成

4. **后台更新 metadata**
   - 记录 Bayesian 统计信息
   - 用于动态阈值计算

## 性能考虑

### 优点

1. **构建完整缓存**
   - 所有数据都在缓存中
   - 适合评估理想情况

2. **可重复性**
   - 每次运行都会构建相同的缓存
   - 便于对比实验

### 缺点

1. **缓存快速增长**
   - 缓存大小 = 数据集大小
   - 需要更多内存

2. **KNN 搜索变慢**
   - 随着缓存增长，搜索时间增加
   - 但使用预计算的 embeddings 可以缓解

3. **需要调用 LLM**
   - 即使是 cache hit，也要生成答案
   - 但在离线模式下，从 CSV 读取，速度很快

## 配置选项

### 环境变量

```bash
# 启用 Insert All 模式
export VCACHE_INSERT_ALL=1

# 使用预计算的 embeddings（推荐）
# 数据集需要包含 emb_gte 列

# 使用离线模式（推荐）
# 数据集需要包含 Llama_3_8B_Instruct_response 列
```

### 数据集要求

**最佳配置**（完全离线 + Insert All）：
- ✅ `prompt` 列
- ✅ `Llama_3_8B_Instruct_response` 列（预计算的答案）
- ✅ `emb_gte` 列（预计算的 embeddings）
- ✅ `Llama_3_8B_Instruct_response_lat` 列（延迟）
- ✅ `emb_gte_lat` 列（延迟）

这样可以：
- 不需要调用 LLM（从 CSV 读取）
- 不需要计算 embedding（从 CSV 读取）
- 速度最快

## 示例输出

```
================================================================================
电影评论数据集 Benchmark - INSERT ALL 模式
================================================================================

特点:
  - 每个 prompt 都会插入到缓存中
  - 适合构建完整的缓存数据库
  - 适合评估理想缓存的性能上限

1. 检查数据集:
  ✓ 数据集: /data1/zhengzishan/datasets/movie/movie_reviews_for_benchmark.csv
  ✓ 检测到答案列: Llama_3_8B_Instruct_response
  → LLM: 离线模式（不调用 LLM）
  ✓ 检测到 embedding 列: emb_gte
  → Embedding: 离线模式（使用预计算的 embedding）
  → 不会重复计算 embedding，速度快且稳定！

  ✓✓✓ 完全离线模式 - 最快速度！

...

[CONFIG] INSERT_ALL mode: True
  -> Every prompt will be inserted into cache
  -> EXPLOIT: Insert current prompt with correct response
  -> EXPLORE: Insert current prompt with new response
  -> Cache will grow to dataset size
  -> Useful for building complete cache database

[INSERT_ALL] Using InsertAllVerifiedDecisionPolicy
```

## 总结

Insert All 模式是一个强大的工具，用于：
- ✅ 构建完整的缓存数据库
- ✅ 评估理想缓存的性能上限
- ✅ 研究缓存大小对性能的影响

结合预计算的 embeddings 和离线模式，可以实现：
- 🚀 最快的处理速度
- 🚀 完整的缓存覆盖
- 🚀 可重复的实验结果
