# 关键词/分段选择器训练过程

## 1. 训练目标

输入一对已分段文本 `segments_a`、`segments_b`。模型分别选择若干分段，按原顺序拼接，再对两侧拼接文本计算整体 embedding cosine，判断样本是否相似。

## 2. 数据

每行 JSONL 至少包含：

```json
{"segments_a":["退款","无法使用"],"segments_b":["申请退款"],"correct":1}
```

`correct=1` 为正样本，`correct=0` 为负样本。使用 ID_Set 构造时，相同 ID_Set 通常为 1，不同 ID_Set 为 0。

## 3. 冻结 BGE

`FrozenSegmentEncoder` 加载 BGE，并冻结其参数，只将每个分段编码成归一化向量。不同样本的分段数量用 mask 补齐。

## 4. Pointer Network

`SegmentPointerPolicy` 使用线性投影层、Transformer Encoder、GRUCell 和 pointer attention。每一步为候选分段计算概率，也可以选择 STOP 提前结束。已选择分段会被移除，因此不会重复选择。

```text
分段向量 -> Transformer 上下文 -> GRU 状态 -> pointer 分数 -> 选择分段或 STOP
```

`--max-k 5` 表示最多选 5 个分段；`--max-k 0` 表示不设固定上限，但仍不能选全部分段。

## 5. 拼接和相似度

选中的分段恢复原始顺序后拼接，不添加 `[当前问题]`、`[对话历史]` 前缀：

```text
["退款", "无法使用"] -> "退款\n无法使用"
```

拼接文本重新经过冻结 BGE 编码，计算整体 cosine：

\[
s(a,b)=e_a^Te_b
\]

当前选择器使用的是拼接后的整体 cosine，不是 MaxSim。

## 6. 校准器和 reward

校准器计算：

\[
z=exp(\gamma)(s-t)
\]

其中 (t) 是可学习阈值，\(\gamma\) 是可学习缩放系数。然后：

\[
L_{BCE}=BCEWithLogits(z,y),\qquad R=-L_{BCE}
\]

所以 reward 可以为负数，越接近 0 越好。

## 7. REINFORCE

每个 batch 同时进行随机采样选择和 greedy 选择。greedy 结果作为 baseline：

\[
A=R_{sampled}-R_{greedy}
\]

策略梯度损失为：

\[
L_{RL}=-A\log\pi(a|x)
\]

最终损失为：

\[
L=L_{RL}+\lambda_{BCE}L_{BCE}
\]

## 8. 可选惩罚

```bash
--selection-length-penalty 0.01 \
--generic-word-penalty 0.02
```

长度惩罚：

\[
P_l=\lambda_l k/n
\]

虚词/礼貌词惩罚：

\[
P_g=\lambda_g m/k
\]

其中基础 reward \(R\) 来自校准后的匹配损失。设模型选中的分段集合为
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
\(c\in\{0,1\}\)，基础 reward 定义为负 BCE：

\[
R=-\mathrm{BCEWithLogits}(z,c)
\]

因此最终 reward 为：

\[
R'=R-P_l-P_g
\]

无关词包括“的、地、得、了、吗、呢、啊、呀、哦、嗯、您好、你好、谢谢、辛苦、稍等”等。退款、微信、客户经理、服务器、流量包属于业务实体，不应惩罚。

## 9. 训练和验证

训练集使用 `shuffle=True`，验证集和测试集使用 `shuffle=False`。BGE 不更新，只有 pointer policy 和 calibrator 更新。每个 epoch 后用 greedy selection 评估 validation reward、BCE 和 accuracy。

连续 `patience` 个 epoch 没有提升时早停。

输出文件：

```text
best_validation_reward.ckpt
lowest_train_loss.ckpt
last.ckpt
metrics.jsonl
selected_segments.jsonl
tensorboard/
```

最终测试默认加载 `best_validation_reward.ckpt`。

## 10. TensorBoard

日志默认在 `output-dir/tensorboard`，主要记录：`train/loss`、`validation/reward`、`validation/bce`、`validation/accuracy`、`calibrator/threshold`、`calibrator/gamma`。

## 11. 推荐命令

```bash
CUDA_VISIBLE_DEVICES=2 poetry run python /home/zhengzishan/Semantic_Caching_MVR/rl-key-segment-selection/train_key_segment_selector.py \
  --train-jsonl /data1/zhengzishan/semcache/ucloud/key_selector_pairs_v9_no_prefix/train.jsonl \
  --validation-jsonl /data1/zhengzishan/semcache/ucloud/key_selector_pairs_v9_no_prefix/validation.jsonl \
  --test-jsonl /data1/zhengzishan/semcache/ucloud/key_selector_pairs_v9_no_prefix/test.jsonl \
  --embedding-model /data2/zhengzishan/models/bge-base-zh-v1.5 \
  --output-dir /data2/zhengzishan/models/ucloud-key-selector-v9-no-prefix-k5-penalty \
  --device cuda --max-k 5 --epochs 10 --batch-size 16 --lr 1e-5 --patience 5 --seed 42 \
  --selection-length-penalty 0.01 --generic-word-penalty 0.02
```
