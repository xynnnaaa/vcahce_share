# Insert All 模式使用说明

## 快速开始

### 1. 预处理数据（必需）

```bash
python vcahce/benchmarks/preprocess_movie_reviews.py
```

### 2. 运行 Insert All Benchmark

```bash
python vcahce/benchmarks/benchmark_movie_review_insert_all.py
```

## 输出文件夹命名

### 普通模式
```
benchmarks/results/
└── movie_reviews_for_benchmark/
    └── GteLargeENv1_5/
        └── Llama_3_8B_Instruct/
            └── vcache_local_0.05_run_1/
                ├── results.json
                └── plots/
```

### Insert All 模式
```
benchmarks/results/
└── movie_reviews_for_benchmark/
    └── GteLargeENv1_5/
        └── Llama_3_8B_Instruct/
            └── vcache_local_0.05_run_1_insert_all/  ← 注意后缀
                ├── results.json
                └── plots/
```

**关键区别**：文件夹名称带有 `_insert_all` 后缀，方便区分。

## 断点续跑机制

### 工作原理

1. **检测已有数据**
   ```python
   if os.path.exists(path) and os.listdir(path):
       # 路径存在且不为空
       logging.info("SKIPPING - Path exists and is not empty")
       _ensure_individual_plots_from_existing_results(path)
       continue
   ```

2. **自动重新生成图表**
   - 如果检测到已有数据，跳过 benchmark 运行
   - 自动调用 `_ensure_individual_plots_from_existing_results()`
   - 从 `results.json` 重新生成所有图表

### 使用场景

#### 场景 1: 中途停止

```bash
# 运行 benchmark
python vcahce/benchmarks/benchmark_movie_review_insert_all.py

# 假设处理了 5000 条后按 Ctrl+C 停止
# 已处理的数据保存在 results.json 中

# 再次运行
python vcahce/benchmarks/benchmark_movie_review_insert_all.py
# ✓ 检测到已有数据
# ✓ 跳过运行，直接生成图表
```

#### 场景 2: 只想重新生成图表

```bash
# 删除图表文件夹
rm -rf benchmarks/results/.../vcache_local_0.05_run_1_insert_all/plots/

# 保留 results.json

# 再次运行
python vcahce/benchmarks/benchmark_movie_review_insert_all.py
# ✓ 检测到 results.json
# ✓ 重新生成图表
```

#### 场景 3: 完全重新运行

```bash
# 删除整个输出文件夹
rm -rf benchmarks/results/.../vcache_local_0.05_run_1_insert_all/

# 再次运行
python vcahce/benchmarks/benchmark_movie_review_insert_all.py
# ✓ 检测到文件夹不存在
# ✓ 重新运行 benchmark
```

## 日志输出示例

### 首次运行

```
[DEBUG] Full path to check: .../vcache_local_0.05_run_1_insert_all
[DEBUG] Path exists: False
[DEBUG] RUNNING BENCHMARK - Path does not exist or is empty
vCache Local: Using dynamic threshold with delta: 0.05. Run 1 of 1
[INSERT_ALL] Output path: .../vcache_local_0.05_run_1_insert_all
```

### 断点续跑

```
[DEBUG] Full path to check: .../vcache_local_0.05_run_1_insert_all
[DEBUG] Path exists: True
[DEBUG] Path contents (2 items): ['results.json', 'plots']
[DEBUG] Path is empty: False
[DEBUG] SKIPPING - Path exists and is not empty: .../vcache_local_0.05_run_1_insert_all
[DEBUG] Will regenerate plots from existing data
```

## 检查输出结果

### 查看结果文件

```bash
# 查看 JSON 结果
cat benchmarks/results/.../vcache_local_0.05_run_1_insert_all/results.json

# 查看图表
ls benchmarks/results/.../vcache_local_0.05_run_1_insert_all/plots/
```

### 结果文件结构

```
vcache_local_0.05_run_1_insert_all/
├── results.json              # 完整的 benchmark 结果
├── plots/                    # 生成的图表
│   ├── hit_rate.png
│   ├── accuracy.png
│   ├── latency.png
│   └── ...
└── benchmark.log             # 详细日志（如果有）
```

## 对比普通模式和 Insert All 模式

### 运行两个模式

```bash
# 1. 运行普通模式
python vcahce/benchmarks/benchmark_movie_review.py

# 输出: .../vcache_local_0.05_run_1/

# 2. 运行 Insert All 模式
python vcahce/benchmarks/benchmark_movie_review_insert_all.py

# 输出: .../vcache_local_0.05_run_1_insert_all/
```

### 对比结果

```bash
# 查看缓存大小差异
grep "cache_size" benchmarks/results/.../vcache_local_0.05_run_1/results.json
grep "cache_size" benchmarks/results/.../vcache_local_0.05_run_1_insert_all/results.json

# Insert All 模式的缓存会更大（接近数据集大小）
```

## 常见问题

### Q1: 如何强制重新运行？

**A**: 删除输出文件夹
```bash
rm -rf benchmarks/results/.../vcache_local_0.05_run_1_insert_all/
```

### Q2: 如何只重新生成图表？

**A**: 保留 `results.json`，删除 `plots/` 文件夹，然后重新运行
```bash
rm -rf benchmarks/results/.../vcache_local_0.05_run_1_insert_all/plots/
python vcahce/benchmarks/benchmark_movie_review_insert_all.py
```

### Q3: 中途停止后数据保存了吗？

**A**: 部分保存。benchmark 会定期保存 checkpoint（如果实现了），但最终的 `results.json` 只在完成后保存。建议让 benchmark 运行完成。

### Q4: 如何查看是否跳过了运行？

**A**: 查看日志输出
```
[DEBUG] SKIPPING - Path exists and is not empty
```
表示跳过了运行，只重新生成图表。

### Q5: Insert All 模式和普通模式可以同时运行吗？

**A**: 可以！它们输出到不同的文件夹：
- 普通模式: `vcache_local_0.05_run_1/`
- Insert All: `vcache_local_0.05_run_1_insert_all/`

## 性能提示

### 完全离线模式（推荐）

确保数据集包含：
- ✅ `emb_gte` 列（预计算的 embeddings）
- ✅ `Llama_3_8B_Instruct_response` 列（预计算的 responses）

这样可以：
- 🚀 不需要调用 LLM
- 🚀 不需要计算 embedding
- 🚀 速度最快

### 监控进度

```bash
# 实时查看日志
tail -f benchmarks/results/benchmark.log

# 查看缓存增长
watch -n 5 'grep "cache_size" benchmarks/results/.../results.json | tail -1'
```

## 总结

✅ **输出文件夹带有 `_insert_all` 后缀**
- 方便区分普通模式和 Insert All 模式
- 可以同时保留两种模式的结果

✅ **支持断点续跑**
- 检测到已有数据自动跳过
- 自动重新生成图表
- 删除文件夹可以重新运行

✅ **完全离线模式**
- 使用预计算的 embeddings 和 responses
- 速度快且稳定
