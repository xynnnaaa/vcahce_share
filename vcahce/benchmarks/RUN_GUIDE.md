# 电影评论 Benchmark 运行指南

## 问题解决：模块导入错误

### 错误信息
```
ERROR: No module named 'vcache.inference_engine.strategies.transformers_local'
```

### 已修复的问题

1. **添加了 Python 路径设置**
   - 在 `benchmark.py` 开头添加了路径设置（第 51-58 行）
   - 在 `benchmark_movie_review.py` 中修复了路径设置（第 14-17 行）

2. **更新了 __init__.py**
   - 在 `vcache/inference_engine/strategies/__init__.py` 中添加了 `TransformersLocalInferenceEngine` 的导出

## 运行步骤

### 1. 测试导入（推荐先运行）

```bash
cd /home/zhengzishan/Semantic_Caching_MVR/vcahce/benchmarks
python test_import.py
```

应该看到：
```
✓ 成功导入 vcache
✓ 成功导入 TransformersLocalInferenceEngine
✓ 所有导入测试通过！
```

### 2. 诊断结果目录

```bash
python diagnose.py
```

这会告诉你是否有旧结果会导致跳过。

### 3. 清理旧结果（如果需要）

```bash
python check_and_clean.py
```

或手动删除：
```bash
rm -rf /home/zhengzishan/Semantic_Caching_MVR/vcahce/benchmarks/results/movie_reviews_for_benchmark.csv/E5_Large_v2/Llama_3_8B_Instruct/vcache_local_*
```

### 4. 运行 Benchmark

```bash
python benchmark_movie_review.py
```

## 预期输出

### 正常启动
```
================================================================================
电影评论数据集 Benchmark
================================================================================

1. 检查数据集:
  ✓ 数据集: movie_reviews_for_benchmark.csv

2. 检查GPU:
GPU状态:
  GPU 0: XX.XXgb 空闲 / XX.XXgb 总计

3. 配置环境变量:
  USE_LOCAL_TRANSFORMERS=1 (使用transformers，不用vLLM)
  LOCAL_MODEL_NAME=Qwen/Qwen3.5-9B
  INFERENCE_DEVICE=cuda:0 (LLM设备)
  BGE_DEVICE=cuda:0 (Embedding设备)

验证配置:
  ✓ Embedding: 本地BGE (设备: cuda:0)
  ✓ LLM: 本地Transformers (设备: cuda:0)
  ✓ 模型: Qwen/Qwen3.5-9B

[DEBUG] ===== NEW RUN_COMBINATION =====
[DEBUG] embedding_model=EmbeddingModel.E5_LARGE_V2
[DEBUG] llm_model=LargeLanguageModel.LLAMA_3_8B
[DEBUG] dataset=Dataset.LOCAL_FILTERED_LMARENA
[DEBUG] generate_plots_only=GeneratePlotsOnly.NO

[DEBUG] ===== VCacheLocal Baseline Starting =====
[DEBUG] DELTAS=[0.05]
[DEBUG] CONFIDENCE_INTERVALS_ITERATIONS=1
[DEBUG] dataset_name=movie_reviews_for_benchmark.csv
[DEBUG] embedding_model=E5_Large_v2
[DEBUG] llm_model=Llama_3_8B_Instruct

[DEBUG] Processing delta=0.05
[DEBUG] Processing iteration i=0 (run 1)
[DEBUG] Full path to check: /home/.../vcache_local_0.05_run_1
[DEBUG] Path exists: False
[DEBUG] RUNNING BENCHMARK - Path does not exist or is empty

vCache Local: Using dynamic threshold with delta: 0.05. Run 1 of 1

Loading custom dataset: /data1/zhengzishan/datasets/movie/movie_reviews_for_benchmark.csv
Loading model from: /data2/zhengzishan/models/Qwen--Qwen3.5-9B
Model loaded successfully!
```

### 如果模型不存在
```
Model not found at /data2/zhengzishan/models/Qwen--Qwen3.5-9B, downloading from HuggingFace...
Downloading model...
Model downloaded successfully to /data2/zhengzishan/models/Qwen--Qwen3.5-9B
```

## 配置说明

### 当前配置（benchmark.py）

- **Dataset**: `/data1/zhengzishan/datasets/movie/movie_reviews_for_benchmark.csv` (第 847 行)
- **DELTAS**: `[0.05]` (第 981 行)
- **CONFIDENCE_INTERVALS_ITERATIONS**: `1` (第 865 行)
- **BASELINES_TO_RUN**: `[Baseline.VCacheLocal]` (第 964 行)
- **Embedding Model**: `E5_Large_v2` (第 954 行)
- **LLM Model**: `Llama_3_8B_Instruct` (第 955 行，但实际使用本地 Qwen/Qwen3.5-9B)

### 环境变量（benchmark_movie_review.py）

- **USE_LOCAL_TRANSFORMERS**: `1` - 使用 transformers 而不是 vLLM
- **LOCAL_MODEL_NAME**: `Qwen/Qwen3.5-9B` - 使用的模型
- **INFERENCE_DEVICE**: `cuda:0` - LLM 使用的 GPU
- **BGE_DEVICE**: `cuda:0` - Embedding 使用的 GPU

## 修改配置

### 更改模型

编辑 `benchmark_movie_review.py` 第 22 行：
```python
MODEL_NAME = "Qwen/Qwen3.5-9B"  # 改成其他模型
```

### 更改 Delta 值

编辑 `benchmark.py` 第 981 行：
```python
DELTAS: List[float] = [0.05]  # 改成 [0.01, 0.03, 0.05] 等
```

### 更改运行次数

编辑 `benchmark.py` 第 865 行：
```python
CONFIDENCE_INTERVALS_ITERATIONS: int = 1  # 改成 3 或 5
```

## 常见问题

### Q: 仍然报 "No module named 'vcache.inference_engine.strategies.transformers_local'"

A: 运行测试脚本确认：
```bash
python test_import.py
```

如果失败，检查：
1. 是否在正确的目录：`/home/zhengzishan/Semantic_Caching_MVR/vcahce/benchmarks`
2. 文件是否存在：`ls -la ../vcache/inference_engine/strategies/transformers_local.py`
3. Python 版本：`python --version`

### Q: GPU 内存不足

A: 修改 `benchmark_movie_review.py`：
```python
# 使用不同的 GPU
os.environ["INFERENCE_DEVICE"] = "cuda:1"  # 改成其他 GPU
os.environ["BGE_DEVICE"] = "cuda:1"
```

或在 `transformers_local.py` 中使用更小的数据类型：
```python
torch_dtype=torch.float16  # 而不是 bfloat16
```

### Q: 模型下载失败

A: 手动下载模型：
```bash
cd /data2/zhengzishan/models
git lfs install
git clone https://huggingface.co/Qwen/Qwen3.5-9B Qwen--Qwen3.5-9B
```

### Q: Benchmark 仍然被跳过

A: 按顺序执行：
```bash
python diagnose.py          # 查看状态
python check_and_clean.py   # 清理旧结果
python diagnose.py          # 再次确认
python benchmark_movie_review.py  # 运行
```

## 文件清单

### 核心文件
- `benchmark.py` - 主 benchmark 脚本（已修改）
- `benchmark_movie_review.py` - 电影评论启动脚本（已修改）
- `preprocess_movie_reviews.py` - 数据预处理脚本
- `vcache/inference_engine/strategies/transformers_local.py` - 本地推理引擎
- `vcache/inference_engine/strategies/__init__.py` - 导出配置（已修改）

### 辅助工具
- `test_import.py` - 测试模块导入
- `diagnose.py` - 诊断跳过问题
- `check_and_clean.py` - 清理旧结果
- `TROUBLESHOOTING.md` - 问题排查指南
- `RUN_GUIDE.md` - 本文件

## 下一步

1. 运行 `python test_import.py` 确认导入正常
2. 运行 `python diagnose.py` 检查状态
3. 如有需要，运行 `python check_and_clean.py` 清理
4. 运行 `python benchmark_movie_review.py` 开始 benchmark

如果遇到问题，请提供完整的错误日志。
