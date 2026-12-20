from __future__ import annotations

import torch
import torch.nn as nn

from model import SegmentPointerPolicy, StartEndSegmentPointerPolicy


class KeySegmentRL4COPolicy(nn.Module):
    """Policy adapter that exposes SegmentPointerPolicy through RL4CO's forward contract."""

    def __init__(
        self,
        embedding_dim: int,
        *,
        hidden_dim: int = 256,
        encoder_layers: int = 2,
        attention_heads: int = 4,
        selector_mode: str = "keywords",
        min_span_length: int = 1,
        allow_overlapping_spans: bool = False,
        selector_architecture: str = "native_transformer",
        selector_backbone_model: str | None = None,
        train_selector_backbone: bool = False,
        selector_backbone_gradient_checkpointing: bool = False,
        selector_backbone_lora_rank: int = 0,
        selector_backbone_lora_alpha: float = 16.0,
        selector_backbone_lora_dropout: float = 0.05,
        selector_backbone_lora_targets: tuple[str, ...] = (
            "q_proj", "k_proj", "v_proj", "o_proj"
        ),
    ):
        super().__init__()
        selector_mode = str(selector_mode).strip().lower()
        if selector_mode not in {"keywords", "start_end"}:
            raise ValueError(f"Unsupported selector_mode: {selector_mode}")
        selector_cls = (
            StartEndSegmentPointerPolicy
            if selector_mode == "start_end"
            else SegmentPointerPolicy
        )
        self.selector_mode = selector_mode
        self.selector = selector_cls(#初始化选择policy
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            layers=encoder_layers,
            heads=attention_heads,
            architecture=selector_architecture,
            backbone_model=selector_backbone_model,
            train_backbone=train_selector_backbone,
            backbone_gradient_checkpointing=selector_backbone_gradient_checkpointing,
            backbone_lora_rank=selector_backbone_lora_rank,
            backbone_lora_alpha=selector_backbone_lora_alpha,
            backbone_lora_dropout=selector_backbone_lora_dropout,
            backbone_lora_targets=selector_backbone_lora_targets,
            **(
                {
                    "min_span_length": min_span_length,
                    "allow_overlapping_spans": allow_overlapping_spans,
                }
                if selector_mode == "start_end"
                else {}
            ),
        )

    @staticmethod
    def _pad_selection(indices: torch.Tensor, mask: torch.Tensor, steps: int) -> torch.Tensor:
        out = indices.new_full((indices.shape[0], steps), -1)
        usable = min(steps, indices.shape[1])
        fill = indices.new_full((indices.shape[0], usable), -1)
        out[:, :usable] = torch.where(mask[:, :usable], indices[:, :usable], fill)
        return out

    def forward(self, td, env=None, phase: str = "train", select_best: bool = False, **kwargs):
        if env is None:
            raise RuntimeError("KeySegmentRL4COPolicy requires env in forward(..., env=env)")
        greedy = bool(select_best or phase != "train" or kwargs.get("decode_type") == "greedy")
        max_k = None if int(env.max_k) <= 0 else int(env.max_k)
        min_k = max(1, int(getattr(env, "min_k", 1)))
        distinct = {}
        if getattr(env, "distinct_words", False):
            rows = env._batch_rows(td)
            for side in ("a", "b"):
                mask = td[f"segment_mask_{side}"]
                padded = []
                for row in rows:
                    groups = {}
                    ids = [
                        groups.setdefault(text.strip().casefold(), len(groups))
                        for text in getattr(row, f"segments_{side}")
                    ]
                    padded.append(ids + [-1] * (mask.shape[1] - len(ids)))
                distinct[side] = {
                    "distinct_group_ids": torch.tensor(padded, device=mask.device)
                }
        sel_a = self.selector.select(
            td["segment_embeddings_a"], td["segment_mask_a"],
            max_k=max_k, greedy=greedy, min_k=min_k,
            required_mask=td.get("question_segment_mask_a"),
            require_one_from_mask=bool(getattr(env, "require_question_keyword", False)),
            **distinct.get("a", {}),
        )
        sel_b = self.selector.select(
            td["segment_embeddings_b"], td["segment_mask_b"],
            max_k=max_k, greedy=greedy, min_k=min_k,
            required_mask=td.get("question_segment_mask_b"),
            require_one_from_mask=bool(getattr(env, "require_question_keyword", False)),
            **distinct.get("b", {}),
        )
        steps = int(env.action_steps)
        act_a = self._pad_selection(sel_a.indices, sel_a.selected_mask, steps)
        act_b = self._pad_selection(sel_b.indices, sel_b.selected_mask, steps)
        actions = torch.cat([act_a, act_b], dim=1)
        reward = env.get_reward(td, actions)
        log_likelihood = sel_a.log_likelihood + sel_b.log_likelihood
        entropy = sel_a.entropy + sel_b.entropy
        info = {
            "entropy": entropy.detach().mean(),
            "selected_count": (actions >= 0).float().sum(dim=1).detach().mean(),
        }
        if self.selector_mode == "start_end":
            info["selected_span_count"] = (
                sel_a.span_mask.float().sum(dim=1)
                + sel_b.span_mask.float().sum(dim=1)
            ).detach().mean()
        return {
            "actions": actions,
            "log_likelihood": log_likelihood,
            "reward": reward,
            "entropy": entropy,
            "info": info,
        }
