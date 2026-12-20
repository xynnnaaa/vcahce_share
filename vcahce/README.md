# vCache Benchmark Runner

本仓库用于运行 `benchmarks/benchmark.py`，支持本地 CSV/Parquet、Hugging Face 数据集、离线参考答案、本地大模型在线生成答案以及 OpenAI-compatible API。

默认运行模式为 `vcache`。

## 1. 使用 Poetry 安装

依赖由 `pyproject.toml` 和 `poetry.lock` 管理。benchmark 所需的 PyTorch、datasets 和绘图依赖位于 `benchmarks` 依赖组中，因此必须加上 `--with benchmarks`。

首次安装：

```bash
git clone <your-repository-url>
cd vcahce
poetry install --with benchmarks
chmod +x run_benchmark.sh
```

已经存在 Poetry 环境时，推荐按照 lock 文件同步：

```bash
poetry sync --with benchmarks
```

检查环境：

```bash
poetry env info
poetry run python --version
```

`run_benchmark.sh` 会自动检测 Poetry，并使用 `poetry run python`，不需要手动激活虚拟环境。不要为 Poetry 环境传入 `--conda-env`。

## 2. 数据集模式

`--dataset` 支持：

- 本地 CSV 文件
- 本地 Parquet 文件
- Hugging Face dataset ID

本地文件有两种运行方式。

### 2.1 离线参考答案模式

数据集中已经有 prompt 和参考答案（GT/response）。此模式不调用 LLM。最小 CSV 示例：

```csv
prompt,response
What is 2+2?,4
Capital of France?,Paris
```

运行：

```bash
./run_benchmark.sh \
  --dataset /data/my_dataset.csv \
  --prompt-column prompt \
  --response-column response \
  --max-samples 10000 \
  --output-dir ./results
```

如果数据集还包含预计算 embedding 和 latency，可以完全离线运行：

```bash
./run_benchmark.sh \
  --dataset /data/my_dataset.parquet \
  --prompt-column prompt \
  --response-column response \
  --response-latency-column response_latency \
  --embedding-column embedding \
  --id-column category_id \
  --delta 0.01,0.03,0.05 \
  --bge-device cuda:0
```

`--response-latency-column` 可以省略。省略后 direct LLM latency 会记录为 `0.0`，缓存命中率和答案比较仍然可以计算，但 latency 对比没有实际意义。

`--embedding-column` 也可以省略。省略后程序会使用配置的 BGE 模型实时计算 embedding。

### 2.2 没有离线 GT：调用本地模型

如果数据集只有 prompt，不要传 `--response-column`。默认在线后端是本地 Transformers 模型：

```bash
./run_benchmark.sh \
  --dataset /data/prompts_only.csv \
  --prompt-column prompt \
  --online-backend local \
  --local-model Qwen/Qwen2.5-7B-Instruct \
  --local-model-dir /data/models \
  --inference-device cuda:0 \
  --max-new-tokens 512 \
  --max-samples 100
```

模型不存在时会从 Hugging Face 下载到 `--local-model-dir`。如果模型仓库需要认证：

```bash
export HF_TOKEN="your-token"
```

本地模型模式需要足够的显存。建议先用 `--max-samples 10` 测试。

### 2.3 没有离线 GT：调用 API

API 后端兼容 OpenAI SDK。DashScope 是默认 endpoint。先通过环境变量设置密钥：

```bash
export DASHSCOPE_API_KEY="your-key"
```

然后运行：

```bash
./run_benchmark.sh \
  --dataset /data/prompts_only.csv \
  --prompt-column prompt \
  --online-backend api \
  --api-base-url https://dashscope.aliyuncs.com/compatible-mode/v1 \
  --api-model YOUR_PROVIDER_MODEL_NAME \
  --temperature 0.3 \
  --max-samples 10
```

API key 按以下顺序读取：

1. `SILICONFLOW_API_KEY`
2. `DASHSCOPE_API_KEY`
3. `OPENAI_API_KEY`

API 模式可能为每条 prompt 发起多次付费请求。不要把密钥写进 README、数据集、Dockerfile 或 Git 仓库。

### 2.4 Hugging Face 数据集

```bash
./run_benchmark.sh \
  --dataset vCache/SemBenchmarkLmArena \
  --max-samples 1000
```

## 3. Shell 参数说明

| 参数 | 含义 |
|---|---|
| `--dataset PATH_OR_ID` | 必填。本地 CSV/Parquet 路径或 Hugging Face dataset ID。 |
| `--mode` | 缓存模式，可用逗号分隔多个模式；默认 `vcache`。完整取值见 `--help`。 |
| `--prompt-column` | prompt/query 列名，默认 `prompt`。 |
| `--response-column` | 离线参考答案/GT 列名。没有该列且需要在线生成时必须省略。 |
| `--response-latency-column` | 可选，直接 LLM 响应延迟列，单位为秒；缺失时按 `0.0` 处理。 |
| `--embedding-column` | 可选，预计算 embedding 向量列；缺失时实时计算。 |
| `--id-column` | 可选，语义等价类别 ID。相同 ID 表示答案在标签层面等价。没有可用 ID 时，自定义数据集退回到标准化字符串答案比较。 |
| `--system-prompt-column` | 可选，system prompt/output format 列，默认 `output_format`。 |
| `--delta` | vCache 目标错误率上界。默认 `0.05`，即 5%；支持 `0.01,0.03,0.05` 形式的参数扫描。越小越严格，通常缓存命中率也越低。 |
| `--max-samples` | 最多处理多少行。首次测试建议设为 `10`。 |
| `--iterations` | 每种配置重复次数，默认 `1`。 |
| `--max-capacity` | HNSW 向量缓存最大条目数，默认 `1600000`；越大占用内存越多。 |
| `--embedding-model` | `EmbeddingModel` 枚举名，默认 `GTE`，影响 embedding 模型和离线列名约定。 |
| `--llm-model` | `LargeLanguageModel` 枚举名，默认 `LLAMA_3_8B`，主要用于离线列名约定和结果目录命名。API 实际模型由 `--api-model` 指定。 |
| `--output-dir` | results、日志、图表和 checkpoint 输出目录。 |
| `--checkpoint-interval` | 每处理 N 条保存一次 checkpoint，默认 `5000`。 |
| `--force` | 已存在完整结果目录时仍然重新运行。 |
| `--always-cache` | 启用实验性的 always-cache 插入行为。 |
| `--bge-device` | embedding 设备，例如 `cuda:0` 或 `cpu`。 |
| `--online-backend` | 没有 response 时选择 `local` 或 `api`，默认 `local`。 |
| `--inference-device` | 本地在线 LLM 使用的设备。 |
| `--local-model` | Hugging Face 本地模型 ID。 |
| `--local-model-dir` | 本地模型下载和保存目录。 |
| `--api-model` | API 服务商接受的实际模型名。 |
| `--api-base-url` | OpenAI-compatible API endpoint。 |
| `--temperature` | 在线生成 temperature。 |
| `--max-new-tokens` | 本地模型最大生成 token 数，默认 `512`。 |
| `--poetry` | 强制使用 `poetry run python`，通常不需要显式传入。 |
| `--python PATH` | 绕过 Poetry，使用指定 Python。 |
| `--conda-env NAME` | 强制使用真实存在的 Conda 环境；Poetry 环境不要使用此参数。 |
| `--no-progress` | 关闭 tqdm 进度条。 |
| `--dry-run` | 只显示解析后的配置，不执行 benchmark。 |

查看完整帮助：

```bash
./run_benchmark.sh --help
```


