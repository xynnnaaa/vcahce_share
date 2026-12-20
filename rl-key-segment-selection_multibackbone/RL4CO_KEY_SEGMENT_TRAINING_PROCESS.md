# RL4CO Key Segment Selector Training Process

本文档说明关键词/短句选择模型的 RL4CO 训练版本。代码目录：

```text
D:\university\research\大模型缓存\Ucloud\MVR-Cache\rl-key-segment-selection
```

服务器路径通常对应：

```text
/home/zhengzishan/Semantic_Caching_MVR/rl-key-segment-selection
```

## 1. 文件结构

新的 RL4CO 版本没有放在一个大文件里，而是按 RL4CO 工程结构拆开：

```text
rl-key-segment-selection/
├── train_key_segment_selector_rl4co.py   # 训练入口，只负责组装训练流程
├── KeySegmentGenerator.py                # JSONL segmented samples -> TensorDict
├── KeySegmentEnv.py                      # RL4CO Env，定义 spec / reward / action 语义
├── KeySegmentPolicy.py                   # Pointer Network policy，输出 actions/log_likelihood/reward
├── KeySegmentREINFORCE.py                # RL4CO REINFORCE + BCE calibrator + reward shaping
├── key_segment_utils.py                  # seed、前缀清洗、虚词表
├── data.py                               # JSONL 数据读取
└── model.py                              # Frozen BGE encoder / SegmentPointerPolicy / SigmoidCalibrator
```

原来的可运行版本仍然保留：

```text
train_key_segment_selector.py
```

新的 RL4CO 版本入口是：

```text
train_key_segment_selector_rl4co.py
```

## 2. 输入数据格式

数据由 `data.py` 读取。

代码位置：

```text
Ucloud/MVR-Cache/rl-key-segment-selection/data.py
```

关键函数：

```python
def load_jsonl(path: str | Path) -> list[SegmentPair]:
```

每条 JSONL 样本需要包含：

```json
{
  "segments_a": ["分段1", "分段2", "..."],
  "segments_b": ["分段1", "分段2", "..."],
  "correct": 1
}
```

其中：

- `segments_a`：当前样本 A 的候选分段列表
- `segments_b`：当前样本 B 的候选分段列表
- `correct`：是否应该匹配，通常来自 `ID_Set` 是否相同

也就是说，这里已经假设 prompt 已经被分好词/短句，训练模型只负责从已有分段里选择关键分段。

## 3. 前缀清洗

代码位置：

```text
Ucloud/MVR-Cache/rl-key-segment-selection/key_segment_utils.py
```

函数：

```python
def clean_segment(text: str) -> str:
    text = str(text).strip()
    while text.startswith("[") and "]:" in text[:24]:
        text = text.split("]:", 1)[1].strip()
    return text
```

作用是去掉：

```text
[当前问题]:
[对话历史]:
```

这样训练和 embedding 时不会把这些固定前缀当成关键词。

训练入口里会调用：

代码位置：

```text
Ucloud/MVR-Cache/rl-key-segment-selection/train_key_segment_selector_rl4co.py
```

代码：

```python
train_rows = clean_rows(load_jsonl(args.train_jsonl))
val_rows = clean_rows(load_jsonl(args.validation_jsonl))
test_rows = clean_rows(load_jsonl(args.test_jsonl)) if args.test_jsonl else []
```

## 4. Generator：把样本变成 TensorDict

代码位置：

```text
Ucloud/MVR-Cache/rl-key-segment-selection/KeySegmentGenerator.py
```

核心类：

```python
class KeySegmentGenerator(Generator):
```

它继承 RL4CO 的：

```python
from rl4co.envs.common.utils import Generator
```

主要作用是把一批 JSONL 样本变成 RL4CO 使用的 `TensorDict`。

关键函数：

```python
def from_indices(self, indices: list[int]) -> TensorDict:
```

核心代码：

```python
rows = [self.rows[int(i)] for i in indices]
segments_a = [r.segments_a for r in rows]
segments_b = [r.segments_b for r in rows]
emb_a, mask_a = self.encoder.encode_nested(segments_a, self.device)
emb_b, mask_b = self.encoder.encode_nested(segments_b, self.device)
correct = torch.tensor([r.correct for r in rows], dtype=torch.float32, device=self.device)
```

返回：

```python
TensorDict(
    {
        "segment_embeddings_a": emb_a,
        "segment_mask_a": mask_a,
        "segment_embeddings_b": emb_b,
        "segment_mask_b": mask_b,
        "correct": correct,
        "row_indices": row_indices,
    },
    batch_size=[len(rows)],
    device=self.device,
)
```

字段含义：

- `segment_embeddings_a`：A 中每个分段的 BGE embedding
- `segment_mask_a`：A 的有效分段 mask
- `segment_embeddings_b`：B 中每个分段的 BGE embedding
- `segment_mask_b`：B 的有效分段 mask
- `correct`：标签，1 表示应匹配，0 表示不应匹配
- `row_indices`：原始样本索引，用于 reward 里还原文本

## 5. Env：RL4CO 环境

代码位置：

```text
Ucloud/MVR-Cache/rl-key-segment-selection/KeySegmentEnv.py
```

核心类：

```python
class KeySegmentEnv(RL4COEnvBase):
```

它继承：

```python
from rl4co.envs.common.base import RL4COEnvBase
```

### 5.1 observation_spec / action_spec

代码位置：

```python
def _make_spec(self) -> None:
```

`observation_spec` 来自 Generator 生成的 `TensorDict`：

```python
obs_spec = CompositeSpec(
    {
        key: UnboundedContinuousTensorSpec(
            shape=value.shape,
            dtype=value.dtype,
            device=self.device,
        )
        for key, value in sample.items()
        if isinstance(value, torch.Tensor)
    }
)
```

`action_spec`：

```python
self.action_spec = BoundedTensorSpec(
    low=-1,
    high=max(1, self.action_steps + 1),
    shape=(2 * self.action_steps,),
    dtype=torch.long,
    device=self.device,
)
```

动作含义：

```text
[A 选择的分段 index..., B 选择的分段 index...]
```

如果 `max_k=5`，则 action 长度是 `10`：

```text
A: 5 个选择槽位
B: 5 个选择槽位
```

值为 `-1` 表示 STOP 后没有继续选择。

### 5.2 reward 计算

代码位置：

```python
def _get_reward(self, td: TensorDict, actions: torch.Tensor) -> torch.Tensor:
```

核心逻辑：

```python
texts_a = [self.selected_text(row, actions[i], "a") for i, row in enumerate(rows)]
texts_b = [self.selected_text(row, actions[i], "b") for i, row in enumerate(rows)]
emb_a = self.encoder.encode_flat(texts_a, self.device)
emb_b = self.encoder.encode_flat(texts_b, self.device)
return (emb_a * emb_b).sum(dim=-1)
```

也就是：

1. 根据 action 找到被选中的分段
2. 按原顺序拼接
3. 用 frozen BGE 编码拼接后的文本
4. 计算 cosine similarity

这里没有用 MaxSim。它符合你现在要求的方式：

```text
先选分段 -> 拼接选中的分段 -> 整体 embedding -> cosine similarity
```

### 5.3 长度惩罚和虚词惩罚

代码位置：

```python
def selection_regularizer(self, td: TensorDict, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
```

长度惩罚：

```python
length_penalty = (actions >= 0).float().sum(dim=1) / max(1.0, float(actions.shape[1]))
```

虚词惩罚会检查被选中的分段是否属于 `GENERIC_WORDS`。

虚词表位置：

```text
Ucloud/MVR-Cache/rl-key-segment-selection/key_segment_utils.py
```

代码：

```python
GENERIC_WORDS = {
    "的", "地", "得", "了", "吗", "呢", "啊", "呀", "哦", "嗯",
    "哈", "你好", "您好", "谢谢", "辛苦", "麻烦", "稍等", "请问", "可以",
}
```

注意：这里惩罚的是虚词/礼貌词，不会惩罚业务实体词，比如：

```text
退款
客户经理
服务器
流量包
微信
国外手机号
```

## 6. Policy：Pointer Network 选择分段

代码位置：

```text
Ucloud/MVR-Cache/rl-key-segment-selection/KeySegmentPolicy.py
```

核心类：

```python
class KeySegmentRL4COPolicy(nn.Module):
```

它内部复用了：

```text
Ucloud/MVR-Cache/rl-key-segment-selection/model.py
```

里的：

```python
SegmentPointerPolicy
```

初始化代码：

```python
self.selector = SegmentPointerPolicy(
    embedding_dim=embedding_dim,
    hidden_dim=hidden_dim,
    layers=encoder_layers,
    heads=attention_heads,
)
```

前向过程：

```python
sel_a = self.selector(td["segment_embeddings_a"], td["segment_mask_a"], max_k=max_k, greedy=greedy)
sel_b = self.selector(td["segment_embeddings_b"], td["segment_mask_b"], max_k=max_k, greedy=greedy)
```

输出格式：

```python
return {
    "actions": actions,
    "log_likelihood": log_likelihood,
    "reward": reward,
    "entropy": entropy,
    "info": info,
}
```

这些字段是 RL4CO 的 REINFORCE 训练需要的：

- `actions`：当前策略选择了哪些分段
- `log_likelihood`：这些动作的 log probability，用于策略梯度
- `reward`：环境 reward
- `entropy`：策略熵，可用于观察探索程度
- `info`：调试信息

## 7. greedy = False 是什么意思

代码位置：

```text
Ucloud/MVR-Cache/rl-key-segment-selection/KeySegmentPolicy.py
```

代码：

```python
greedy = bool(select_best or phase != "train" or kwargs.get("decode_type") == "greedy")
```

训练时：

```text
phase == "train"
select_best == False
```

所以：

```python
greedy = False
```

这表示训练阶段不是永远选概率最大的分段，而是按照策略网络输出的概率分布采样。

在 `model.py` 的 `SegmentPointerPolicy.select()` 中：

```python
distribution = Categorical(logits=logits)
action = logits.argmax(-1) if greedy else distribution.sample()
```

因此：

- `greedy=False`：`distribution.sample()`，按概率采样，保留探索
- `greedy=True`：`logits.argmax(-1)`，直接选择概率最大的分段

为什么训练要采样？

因为 REINFORCE 是策略梯度方法，需要探索不同分段选择组合。如果训练时也固定选最大概率动作，模型很容易卡在初始策略，无法通过 reward 发现更好的关键词组合。

验证和测试时：

```text
phase != "train"
```

所以：

```python
greedy = True
```

这时候不再探索，而是稳定输出当前模型认为最好的选择。

## 8. REINFORCE 与 reward shaping

代码位置：

```text
Ucloud/MVR-Cache/rl-key-segment-selection/KeySegmentREINFORCE.py
```

核心类：

```python
class KeySegmentREINFORCE(REINFORCE):
```

它继承 RL4CO：

```python
from rl4co.models.rl import REINFORCE
```

### 8.1 校准器

校准器来自：

```text
Ucloud/MVR-Cache/rl-key-segment-selection/model.py
```

类：

```python
class SigmoidCalibrator(nn.Module):
```

在 `KeySegmentREINFORCE` 中初始化：

```python
self.calibrator = SigmoidCalibrator(threshold=0.5, gamma=10.0)
```

公式是：

```text
logit = gamma * (similarity - threshold)
```

然后用 BCE：

```text
BCE(logit, correct)
```

代码位置：

```python
def _shape_reward(self, td: TensorDict, policy_out: dict[str, Any], env=None):
```

核心代码：

```python
sim = policy_out["reward"].reshape(-1)
labels = td["correct"].float().reshape(-1).to(sim.device)
logits = self.calibrator(sim.detach())
bce_per = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
cal_reward = -bce_per.detach()
```

默认 reward 是：

```text
reward = -BCE
```

也就是：

- 正样本相似度高，BCE 小，reward 大
- 负样本相似度高，BCE 大，reward 小

### 8.2 reward mode

训练入口支持：

```bash
--reward-mode cal_only
--reward-mode signed_similarity
--reward-mode signed_similarity_plus_cal
```

代码：

```python
if self.reward_mode == "signed_similarity":
    shaped = signed_sim
elif self.reward_mode == "signed_similarity_plus_cal":
    shaped = signed_sim + self.alpha_cal_reward * cal_reward
else:
    shaped = cal_reward
```

默认是：

```bash
--reward-mode cal_only
```

也就是只用 `-BCE`。

在默认 `cal_only` 下，基础 reward \(R\) 的定义如下。设模型选中的分段集合为
\(S_A,S_B\)，拼接后的文本分别为 \(x_A^{S_A}\) 和 \(x_B^{S_B}\)，冻结的
embedding 模型为 \(E(\cdot)\)。首先计算相似度：

\[
s=\cos\left(E(x_A^{S_A}), E(x_B^{S_B})\right)
\]

校准器将相似度映射为二分类 logit：

\[
z=\gamma(s-t)
\]

其中 \(t\) 是可学习阈值，\(\gamma\) 是可学习斜率。给定标签
\(c\in\{0,1\}\)，基础 reward 是负 BCE：

\[
R=-\mathrm{BCEWithLogits}(z,c)
\]

加入长度惩罚 \(P_l\) 和虚词惩罚 \(P_g\) 后，最终传给 REINFORCE 的 reward 为：

\[
R'=R-P_l-P_g
\]

### 8.3 长度惩罚和虚词惩罚如何进入 reward

代码：

```python
if self.selection_length_penalty > 0.0 or self.generic_word_penalty > 0.0:
    length_penalty, generic_penalty = used_env.selection_regularizer(td, policy_out["actions"])
    shaped = shaped - self.selection_length_penalty * length_penalty.to(shaped.device)
    shaped = shaped - self.generic_word_penalty * generic_penalty.to(shaped.device)
```

对应参数：

```bash
--selection-length-penalty 0.01
--generic-word-penalty 0.02
```

## 9. 策略梯度更新

代码位置：

```text
Ucloud/MVR-Cache/rl-key-segment-selection/KeySegmentREINFORCE.py
```

函数：

```python
def calculate_loss(self, td, batch, policy_out: dict, reward=None, log_likelihood=None):
```

核心代码：

```python
shaped_reward, bce_loss = self._shape_reward(td, policy_out, env=self.env)
out = super().calculate_loss(
    td,
    batch,
    policy_out,
    reward=shaped_reward,
    log_likelihood=policy_out.get("log_likelihood", log_likelihood),
)
```

这里真正的 REINFORCE loss 是 RL4CO 的父类实现的。我们传入：

- `shaped_reward`
- `log_likelihood`
- `policy_out`

RL4CO 会根据策略梯度公式更新 policy。

直观上：

```text
如果某次采样的分段组合 reward 高，
就提高这组动作的概率。

如果 reward 低，
就降低这组动作的概率。
```

校准器本身也会通过 BCE 更新：

```python
out["loss"] = out.get("loss", torch.tensor(0.0, device=bce_loss.device)) + self.beta_cal_loss * bce_loss
```

也就是说总 loss 里包含：

```text
RL4CO REINFORCE loss + beta * BCE calibration loss
```

## 10. 训练入口

代码位置：

```text
Ucloud/MVR-Cache/rl-key-segment-selection/train_key_segment_selector_rl4co.py
```

### 10.1 构建 encoder

```python
encoder = FrozenSegmentEncoder(args.embedding_model, max_length=args.max_segment_length).to(device)
```

`FrozenSegmentEncoder` 在：

```text
Ucloud/MVR-Cache/rl-key-segment-selection/model.py
```

它会冻结 BGE，不更新 embedding 模型本身。

### 10.2 构建 env

```python
train_env = build_env(train_rows, encoder, device=device, seed=args.seed, max_k=args.max_k, shuffle=True)
val_env = build_env(val_rows, encoder, device=device, seed=args.seed + 1, max_k=args.max_k, shuffle=False)
test_env = build_env(test_rows, encoder, device=device, seed=args.seed + 2, max_k=args.max_k, shuffle=False)
```

训练集 shuffle，验证/测试不 shuffle。

### 10.3 构建 policy

```python
policy = KeySegmentRL4COPolicy(
    embedding_dim=encoder.embedding_dim,
    hidden_dim=args.hidden_dim,
    encoder_layers=args.encoder_layers,
    attention_heads=args.attention_heads,
)
```

### 10.4 构建 REINFORCE model

```python
model = KeySegmentREINFORCE(
    env=train_env,
    val_env=val_env,
    test_env=test_env,
    policy=policy,
    baseline="rollout",
    train_data_size=len(train_rows),
    val_data_size=len(val_rows),
    batch_size=args.batch_size,
    dataloader_num_workers=args.num_workers,
    optimizer_kwargs={"lr": args.lr, "weight_decay": args.weight_decay},
    reward_mode=args.reward_mode,
    alpha_cal_reward=args.alpha_cal_reward,
    beta_cal_loss=args.beta_cal_loss,
    selection_length_penalty=args.selection_length_penalty,
    generic_word_penalty=args.generic_word_penalty,
)
```

### 10.5 构建 trainer

```python
trainer = RL4COTrainer(
    max_epochs=args.epochs,
    accelerator="gpu" if device.type == "cuda" else "cpu",
    devices=1,
    logger=logger,
    callbacks=[checkpoint, early_stop, RichProgressBar()],
    num_sanity_val_steps=1,
)
```

然后训练：

```python
trainer.fit(model, val_dataloaders=val_loader)
```

测试：

```python
trainer.test(model, dataloaders=test_loader)
```

## 11. 输出文件

训练输出目录由：

```bash
--output-dir
```

指定。

主要输出：

```text
last.ckpt
epoch=...ckpt
tensorboard/
selected_segments_rl4co.jsonl
```

其中：

```text
selected_segments_rl4co.jsonl
```

保存部分测试样本的选择结果。

示例字段：

```json
{
  "row_index": 0,
  "correct": 1.0,
  "selected_a": "退款",
  "selected_b": "申请退款",
  "segments_a": ["你好", "我要退款"],
  "segments_b": ["可以退吗"],
  "similarity": 0.82
}
```

## 12. 推荐训练命令

```bash
CUDA_VISIBLE_DEVICES=2 poetry run python \
  /home/zhengzishan/Semantic_Caching_MVR/rl-key-segment-selection/train_key_segment_selector_rl4co.py \
  --train-jsonl /data1/zhengzishan/semcache/ucloud/key_selector_pairs_v9_no_prefix/train.jsonl \
  --validation-jsonl /data1/zhengzishan/semcache/ucloud/key_selector_pairs_v9_no_prefix/validation.jsonl \
  --test-jsonl /data1/zhengzishan/semcache/ucloud/key_selector_pairs_v9_no_prefix/test.jsonl \
  --embedding-model /data2/zhengzishan/models/bge-base-zh-v1.5 \
  --output-dir /data2/zhengzishan/models/ucloud-key-selector-v9-no-prefix-k5-rl4co \
  --device cuda \
  --max-k 5 \
  --epochs 10 \
  --batch-size 16 \
  --lr 1e-5 \
  --patience 5 \
  --seed 42 \
  --selection-length-penalty 0.01 \
  --generic-word-penalty 0.02
```

## 13. TensorBoard

默认 TensorBoard 日志位置：

```text
{output-dir}/tensorboard
```

启动：

```bash
tensorboard \
  --logdir /data2/zhengzishan/models/ucloud-key-selector-v9-no-prefix-k5-rl4co/tensorboard \
  --port 6006 \
  --bind_all
```

本地转发：

```powershell
ssh -L 6006:127.0.0.1:6006 zhengzishan@服务器IP
```

浏览器打开：

```text
http://127.0.0.1:6006
```

## 14. 代码文件总览与模块对应关系

本节总结 `rl-key-segment-selection` 目录中各个文件的作用，以及它们和原始 MVR-cache 分割训练代码的对应关系。

### 14.1 整体流程

关键词选择训练的完整流程是：

```text
原始 UCloud CSV
  -> segment_prompts.py 按词/短句切分 prompt
  -> split_segmented_pairs.py 根据 ID_Set 构造正负样本对
  -> data.py 读取 train/validation/test JSONL
  -> KeySegmentGenerator.py 把样本编码成 TensorDict
  -> KeySegmentEnv.py 定义 RL4CO 环境、reward 和惩罚项
  -> KeySegmentPolicy.py 调用 pointer network 选择关键词
  -> KeySegmentREINFORCE.py 用 REINFORCE + BCE reward 训练
  -> train_key_segment_selector_rl4co.py 组装并启动训练
```

模型训练的目标是：从每个 prompt 的候选分段中选择少量关键词，使得同一 ID_Set 的样本在“选词后拼接再 embedding”的空间中更相似，不同 ID_Set 的样本更不相似。

### 14.2 与原 MVR-cache 分割训练的对应关系

原始 MVR-cache 训练代码位于：

```text
Ucloud/MVR-Cache/rl-training-algorithm
```

关键词选择版本与原始分割版本的对应关系如下：

| 关键词选择代码 | 原 MVR-cache 代码 | 对应作用 |
|---|---|---|
| `KeySegmentGenerator.py` | `MaxSimGenerator.py` | 生成 RL4CO 使用的 `TensorDict` batch |
| `KeySegmentEnv.py` | `MaxSimEnv.py` | 定义环境、reset、dataset、action/reward spec 和 reward |
| `KeySegmentPolicy.py` | `AdaptedPointerNetworkPolicy.py` | pointer policy，对离散位置进行选择 |
| `SegmentPointerPolicy` in `model.py` | `AdaptedPointerNetworkPolicy` 的 decoder 部分 | 每一步从候选位置中选择一个动作 |
| `KeySegmentREINFORCE.py` | `RL4COTrainer.py` 中的 `ResumeFriendlyREINFORCE` | REINFORCE loss、reward shaping、calibrator、日志 |
| `train_key_segment_selector_rl4co.py` | `RL4COTrainer.py` 的 main 训练流程 | 组装 env、policy、model、trainer、checkpoint |

二者的核心区别是：

```text
原 MVR-cache：从 token positions 中选择分割边界。
关键词选择版：从已经切好的候选 words/segments 中选择关键分段。
```

因此，原始分割模型的 action 是 token boundary index；关键词选择模型的 action 是 segment index，外加一个 STOP 动作。

### 14.3 数据准备文件

#### `segment_prompts.py`

作用：把原始 prompt 切成候选分段。

常用方式是按词切分：

```bash
--granularity word
--word-tokenizer jieba
--no-section-prefix
```

其中 `--no-section-prefix` 会去掉如下前缀：

```text
[对话历史]:
[当前问题]:
客户:
客服:
```

这样可以避免模型把这些格式化前缀当作关键词。

主要函数：

- `_word_split`：用 jieba 对文本分词。
- `_split_long`：对过长片段继续拆分。
- `_merge_short`：把过短片段合并。
- `segment_prompt`：完成一个 prompt 的完整切分流程。
- `process_csv`：处理 CSV 输入并写出带 segments 列的新 CSV。
- `process_jsonl`：处理 JSONL 输入。

#### `split_segmented_pairs.py`

作用：把分词后的 CSV 转成训练用正负样本对。

正样本：

```text
两个样本来自同一个 ID_Set，correct = 1
```

负样本：

```text
两个样本来自不同 ID_Set，correct = 0
```

主要函数：

- `read_rows`：读取分词后的 CSV。
- `make_pairs`：根据 ID_Set 构造正负样本对。
- `write_jsonl`：写出 `train.jsonl`、`validation.jsonl`、`test.jsonl`。

#### `data.py`

作用：读取 JSONL 样本并转成 Python 对象。

核心数据结构：

```python
@dataclass
class SegmentPair:
    segments_a: list[str]
    segments_b: list[str]
    correct: float
```

其中：

- `segments_a`：第一个 prompt 的候选分段。
- `segments_b`：第二个 prompt 的候选分段。
- `correct`：这对样本是否匹配，1 表示正样本，0 表示负样本。

主要函数：

- `_segments`：把 JSON 字段解析成 `list[str]`。
- `load_jsonl`：读取 JSONL 并返回 `list[SegmentPair]`。
- `SegmentPairDataset` 和 `collate_segment_pairs`：主要用于旧版手写训练循环。

#### `key_segment_utils.py`

作用：放通用工具。

主要内容：

- `GENERIC_WORDS`：虚词/礼貌词集合，例如“的”“了”“你好”“谢谢”“麻烦”等。
- `set_seed`：设置 Python、NumPy、PyTorch 随机种子。
- `clean_segment`：清洗单个分段。
- `clean_rows`：清洗所有训练样本。

`GENERIC_WORDS` 会被 `KeySegmentEnv.selection_regularizer` 使用，用于虚词惩罚。

### 14.4 模型文件 `model.py`

`model.py` 定义了底层神经网络模块。

#### `FrozenSegmentEncoder`

作用：加载冻结的 BGE 模型，将词、短句或拼接后的文本编码成 embedding。

关键点：

```python
self.model.requires_grad_(False)
self.model.eval()
```

因此 BGE 不参与训练。训练时只更新 pointer policy 和 calibrator。

主要方法：

- `encode_nested`：用于选择之前，对每个候选分段分别编码，输出 `[batch, max_segments, hidden]` 和 mask。
- `encode_flat`：用于选择之后，对拼接后的文本整体编码，输出 `[batch, hidden]`。

使用位置：

```text
encode_nested -> KeySegmentGenerator.from_indices
encode_flat   -> KeySegmentEnv._get_reward
```

#### `SegmentPointerPolicy`

作用：真正的关键词选择模型。

它对应原 `AdaptedPointerNetworkPolicy` 中选择分割点的 pointer decoder，只是动作空间从 token positions 变成了 segment indices。

核心模块：

- `project`：把 BGE embedding 投影到 hidden dimension。
- `contextualizer`：Transformer encoder，让每个候选分段获得上下文信息。
- `query`：GRUCell decoder，逐步产生查询状态。
- `key` 和 `pointer_query`：计算每个候选分段的 pointer score。
- `stop`：STOP 动作，用于变长选择。

核心方法：

```python
select(embeddings, valid_mask, max_k, greedy)
```

每一步从：

```text
未选择的候选 segment + STOP
```

中选择一个动作。训练时采样，验证/测试时 greedy。

STOP 约束：

```text
第一步不能 STOP，避免全不选。
剩余可选 segment 大于 1 时才允许 STOP，避免全选。
```

#### `Selection`

`Selection` 是 pointer network 的输出结构：

- `indices`：选择的 segment index。
- `selected`：选中 segment 的 embedding。
- `selected_mask`：哪些位置是真实选择，哪些是 padding。
- `log_likelihood`：动作序列的 log probability，用于 REINFORCE。
- `entropy`：策略分布熵，用于观察探索程度。

#### `SigmoidCalibrator`

作用：把 cosine similarity 映射成二分类 logit。

公式：

```text
z = gamma * (s - threshold)
```

其中：

- `s`：选词后拼接文本的 cosine similarity。
- `threshold`：可学习阈值。
- `gamma`：可学习缩放系数。

代码中训练的是：

```python
self.threshold
self.log_gamma
```

`log_gamma.exp()` 保证 `gamma > 0`。

### 14.5 `KeySegmentGenerator.py`

`KeySegmentGenerator` 负责把 `SegmentPair` 转成 RL4CO 训练需要的 `TensorDict`。

主要方法：

#### `__init__`

保存：

- `rows`：样本列表。
- `encoder`：冻结 BGE encoder。
- `device`：训练设备。
- `seed`：随机种子。
- `shuffle`：是否打乱训练顺序。

#### `_next_indices`

训练时按顺序或随机顺序取下一批样本 index。

#### `from_indices`

核心函数。输入一批 index，输出：

```python
TensorDict({
    "segment_embeddings_a": emb_a,
    "segment_mask_a": mask_a,
    "segment_embeddings_b": emb_b,
    "segment_mask_b": mask_b,
    "correct": correct,
    "row_indices": row_indices,
})
```

其中：

- `segment_embeddings_a/b`：候选分段 embedding。
- `segment_mask_a/b`：候选分段 mask，区分真实分段和 padding。
- `correct`：正负样本标签。
- `row_indices`：原始样本 index，用于回溯。

#### `_generate`

RL4CO Generator 标准接口。内部调用 `_next_indices` 和 `from_indices`。

### 14.6 `KeySegmentEnv.py`

`KeySegmentEnv` 是 RL4CO 环境，对应原来的 `MaxSimEnv`。

主要职责：

- 提供 dataset。
- 实现 `_reset`。
- 定义 observation/action/reward spec。
- 根据 action 计算 reward。
- 计算长度惩罚和虚词惩罚。

#### `dataset`

返回内部 `_KeySegmentDataset`。

由于每条样本候选分段数量不同，`__getitem__` 只返回 index，真正的 batch 构造放到 `collate_fn`：

```python
indices = [int(x) for x in batch]
td = self.env.generator.from_indices(indices)
```

这样可以在一个 batch 内统一 padding，避免不同样本 segment 数不一致导致 `TensorDict.cat` 失败。

`add_key` 用于 RL4CO rollout baseline，它允许 baseline 给 dataset 追加额外字段。

#### `_reset`

按 TorchRL 要求返回新的 TensorDict：

```python
td_out = td.empty()
td_out.update(td)
```

这样避免原地返回输入 TensorDict 导致的 outplace 错误。

#### `_step`

当前任务是 one-shot action，也就是 policy 一次性选完关键词，所以 `_step` 只返回 done 和空 reward。真实 reward 在 `_get_reward` 中计算。

#### `_make_spec`

定义 RL4CO/TorchRL 的：

- `observation_spec`
- `action_spec`
- `reward_spec`
- `done_spec`

其中 action shape 是：

```text
2 * action_steps
```

前半部分对应 prompt A 的选择，后半部分对应 prompt B 的选择。

#### `_selected_indices`

从 action tensor 中解析某一边选中的 segment index，并过滤 `-1` padding。

#### `selected_text`

根据 action index 取出实际选中的 segment，并按原始顺序拼接成文本。

#### `_get_reward`

核心 reward 计算：

```text
根据 action 取出选中的关键词
-> 拼接成文本
-> 用 BGE encode_flat 整体编码
-> 计算 cosine similarity
```

这实现的是“先拼接再 embedding”的方案，而不是 MaxSim。

#### `selection_regularizer`

计算两个惩罚：

- `length_penalty`：选得越多，惩罚越大。
- `generic_penalty`：选中虚词/礼貌词越多，惩罚越大。

它们分别对应训练参数：

```bash
--selection-length-penalty
--generic-word-penalty
```

### 14.7 `KeySegmentPolicy.py`

`KeySegmentRL4COPolicy` 是 RL4CO policy adapter。

它内部调用 `model.py` 中的 `SegmentPointerPolicy`，但把输出整理成 RL4CO 需要的格式。

#### `__init__`

创建：

```python
self.selector = SegmentPointerPolicy(...)
```

#### `_pad_selection`

把变长选择结果 padding 成固定长度 action。

例如：

```text
[2, 5] -> [2, 5, -1, -1, -1]
```

其中 `-1` 表示没有选择。

#### `forward`

训练时由 RL4CO 调用。

流程：

```text
判断 greedy/sampling
-> 对 A 调 selector.select
-> 对 B 调 selector.select
-> padding 并拼接 actions
-> 调 env.get_reward 计算 raw similarity
-> 返回 actions、log_likelihood、reward、entropy
```

返回格式：

```python
{
    "actions": actions,
    "log_likelihood": log_likelihood,
    "reward": reward,
    "entropy": entropy,
    "info": info,
}
```

其中 `log_likelihood` 是 REINFORCE 更新 policy 的关键。

### 14.8 `KeySegmentREINFORCE.py`

`KeySegmentREINFORCE` 是训练算法核心，对应原 `RL4COTrainer.py` 中的 `ResumeFriendlyREINFORCE`。

它继承：

```python
rl4co.models.rl.REINFORCE
```

#### `__init__`

读取训练参数：

- `reward_mode`
- `alpha_cal_reward`
- `beta_cal_loss`
- `selection_length_penalty`
- `generic_word_penalty`

同时创建：

```python
self.calibrator = SigmoidCalibrator(...)
```

#### `setup`

同步训练设备，避免 CPU/CUDA 不一致：

```python
env.to(device)
env.encoder.to(device)
env.generator.device = device
env.compute_device = device
```

#### `_phase_env`

根据 phase 选择环境：

```text
train -> train_env
val   -> val_env
test  -> test_env
```

#### `_shape_reward`

核心 reward shaping。

输入是 policy 输出的 raw similarity：

```python
sim = policy_out["reward"]
```

再用 calibrator 计算：

```python
logits = gamma * (sim - threshold)
```

然后计算 BCE：

```python
bce = BCEWithLogits(logits, correct)
```

基础 reward：

```text
R = -BCE
```

如果启用惩罚项，则：

```text
R' = R - P_length - P_generic
```

其中：

- `P_length`：长度惩罚。
- `P_generic`：虚词惩罚。

#### `shared_step`

Lightning/RL4CO 每个 train/val/test step 都会调用它。

训练阶段调用 `calculate_loss`；验证/测试阶段只计算 shaped reward 和日志。

#### `calculate_loss`

训练 loss 由两部分组成：

```text
L = L_RL + beta * L_BCE
```

其中：

- `L_RL`：RL4CO 父类计算的 REINFORCE loss，用于更新 pointer policy。
- `L_BCE`：校准器 BCE loss，用于更新 threshold 和 gamma。

### 14.9 `train_key_segment_selector_rl4co.py`

这是新版 RL4CO 训练入口。

#### `build_env`

创建：

```text
KeySegmentGenerator
KeySegmentEnv
```

并移动到指定 device。

#### `dump_selected_examples`

训练结束后，用 greedy 方式在测试集上选词，并保存部分样例到：

```text
selected_segments_rl4co.jsonl
```

用于检查模型到底选了哪些关键词。

#### `parse_args`

解析训练参数，例如：

```bash
--train-jsonl
--validation-jsonl
--test-jsonl
--embedding-model
--output-dir
--max-k
--selection-length-penalty
--generic-word-penalty
```

#### `main`

完整训练流程：

```text
读取 train/validation/test JSONL
-> 加载 FrozenSegmentEncoder
-> 构造 train/val/test env
-> 创建 KeySegmentRL4COPolicy
-> 创建 KeySegmentREINFORCE
-> 创建 TensorBoardLogger
-> 创建 ModelCheckpoint
-> 创建 EarlyStopping
-> 调 RL4COTrainer.fit
-> 训练结束后 trainer.test
-> dump_selected_examples
```

### 14.10 旧版训练入口 `train_key_segment_selector.py`

这是旧版手写 REINFORCE 训练循环，不依赖 RL4CO。

它与新版目标一致，但训练循环自己写：

```text
encode batch
-> policy sampling
-> 拼接选中 segment
-> cosine similarity
-> BCE reward
-> REINFORCE loss
-> validation
-> save checkpoint
```

现在主要推荐使用：

```text
train_key_segment_selector_rl4co.py
```

因为它更接近原 MVR-cache 的 RL4CO 训练框架。

### 14.11 一次训练 step 的数据流

以一个样本对为例：

```json
{
  "segments_a": ["你好", "服务器", "区域", "选错", "退款"],
  "segments_b": ["退费", "重新", "下单"],
  "correct": 1
}
```

训练时数据流是：

```text
KeySegmentGenerator.from_indices
  -> encode_nested 编码所有候选 segment
  -> TensorDict(segment_embeddings_a/b, mask_a/b, correct)

KeySegmentPolicy.forward
  -> SegmentPointerPolicy.select 对 A/B 分别选关键词
  -> 得到 actions 和 log_likelihood

KeySegmentEnv._get_reward
  -> 根据 actions 取出关键词
  -> 拼接关键词
  -> encode_flat 整体编码
  -> cosine similarity

KeySegmentREINFORCE._shape_reward
  -> calibrator(similarity)
  -> BCEWithLogits
  -> reward = -BCE - penalties

KeySegmentREINFORCE.calculate_loss
  -> RL4CO REINFORCE loss
  -> + beta * BCE loss
  -> 更新 policy 和 calibrator
```

### 14.12 关键设计总结

1. BGE encoder 是冻结的，只负责提供 embedding。
2. Pointer policy 是可训练的，负责选择关键词。
3. 选词是离散动作，因此 policy 用 REINFORCE 更新。
4. Calibrator 是连续参数，因此 threshold 和 gamma 用 BCE 梯度更新。
5. Reward 默认是 `-BCE`，越接近 0 越好。
6. 长度惩罚防止模型选太多词。
7. 虚词惩罚防止模型选择“你好”“的”“了”等无关词。
8. reward 计算方式是“选中词拼接后整体 embedding，再 cosine”。
9. 新模型对应原 MVR-cache 的“分割点选择器”，只是动作从 token boundary 变成了 segment index。
