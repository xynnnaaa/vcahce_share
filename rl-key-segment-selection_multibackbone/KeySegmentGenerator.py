from __future__ import annotations

import numpy as np
import torch
from tensordict.tensordict import TensorDict

from rl4co.envs.common.utils import Generator

from data import DynamicPromptPairSampler, PromptSample, SegmentPair
from key_segment_utils import api_question_keyword_indices, question_segment_flags
from model import FrozenSegmentEncoder


class KeySegmentGenerator(Generator):
    """RL4CO Generator for already segmented prompt pairs."""

    def __init__(
        self,
        rows: list[SegmentPair],
        encoder: FrozenSegmentEncoder,
        *,
        device: torch.device,
        seed: int = 42,
        shuffle: bool = True,
        append_api_question_keywords: bool = False,
        dynamic_prompt_sampling: bool = False,
        prompt_catalog: list[PromptSample] | None = None,
    ):
        super().__init__()
        self.rows = rows
        self.encoder = encoder
        self.device = device
        self.seed = int(seed)
        self.shuffle = bool(shuffle)
        self.append_api_question_keywords = bool(append_api_question_keywords)
        self.dynamic_prompt_sampler = (
            DynamicPromptPairSampler(
                rows, seed=self.seed, prompt_catalog=prompt_catalog
            )
            if dynamic_prompt_sampling else None
        )
        self.active_dynamic_rows: list[SegmentPair] | None = None
        self._rng = np.random.default_rng(self.seed)
        self._order = np.arange(len(self.rows))
        if self.shuffle:
            self._rng.shuffle(self._order)
        self._cursor = 0

    def __len__(self) -> int:
        return len(self.rows)

    def _next_indices(self, batch_size: int) -> list[int]:
        out: list[int] = []
        for _ in range(int(batch_size)):
            if self._cursor >= len(self._order):
                self._cursor = 0
                if self.shuffle:
                    self._rng.shuffle(self._order)
            out.append(int(self._order[self._cursor]))
            self._cursor += 1
        return out

    def from_indices(self, indices: list[int]) -> TensorDict:
        rows = [self.rows[int(i)] for i in indices]
        return self.from_rows(rows, indices)

    def from_anchor_indices(self, indices: list[int]) -> TensorDict:
        if self.dynamic_prompt_sampler is None:
            return self.from_indices(indices)
        rows = self.dynamic_prompt_sampler.sample(indices)
        # Dynamic rows do not have stable source-row positions. With the
        # required single-process DataLoader, the environment reads this exact
        # active batch when computing text rewards and regularizers.
        self.active_dynamic_rows = rows
        return self.from_rows(rows, list(range(len(rows))))

    def from_rows(
        self,
        rows: list[SegmentPair],
        indices: list[int],
    ) -> TensorDict:
        segments_a = [r.segments_a for r in rows]
        segments_b = [r.segments_b for r in rows]
        emb_a, mask_a = self.encoder.encode_nested(segments_a, self.device)
        emb_b, mask_b = self.encoder.encode_nested(segments_b, self.device)
        question_mask_a = torch.zeros_like(mask_a)
        question_mask_b = torch.zeros_like(mask_b)
        for batch_index, row in enumerate(rows):
            flags_a = question_segment_flags(
                row.segments_a, str((row.metadata or {}).get("prompt_a", ""))
            )
            flags_b = question_segment_flags(
                row.segments_b, str((row.metadata or {}).get("prompt_b", ""))
            )
            if flags_a:
                question_mask_a[batch_index, : len(flags_a)] = torch.tensor(
                    flags_a, dtype=torch.bool, device=self.device
                )
            if flags_b:
                question_mask_b[batch_index, : len(flags_b)] = torch.tensor(
                    flags_b, dtype=torch.bool, device=self.device
                )
            if self.append_api_question_keywords:
                for side, segments, base_mask, question_mask, flags in (
                    ("a", row.segments_a, mask_a, question_mask_a, flags_a),
                    ("b", row.segments_b, mask_b, question_mask_b, flags_b),
                ):
                    has_api = bool(api_question_keyword_indices(row, side, segments))
                    prompt = str((row.metadata or {}).get(f"prompt_{side}", ""))
                    if has_api and "[对话历史]" in prompt and flags:
                        history_mask = base_mask[batch_index] & ~question_mask[batch_index]
                        # If stopword filtering left no history candidate,
                        # fall back to the ordinary full candidate mask.
                        if bool(history_mask.any()):
                            base_mask[batch_index] = history_mask
        correct = torch.tensor([r.correct for r in rows], dtype=torch.float32, device=self.device)
        row_indices = torch.tensor(indices, dtype=torch.long, device=self.device)
        return TensorDict(
            {
                "segment_embeddings_a": emb_a,
                "segment_mask_a": mask_a,
                "segment_embeddings_b": emb_b,
                "segment_mask_b": mask_b,
                "question_segment_mask_a": question_mask_a & mask_a,
                "question_segment_mask_b": question_mask_b & mask_b,
                "correct": correct,
                "row_indices": row_indices,
            },
            batch_size=[len(rows)],
            device=self.device,
        )

    def _generate(self, batch_size, **kwargs) -> TensorDict:
        if isinstance(batch_size, (list, tuple, torch.Size)):
            bs = int(batch_size[0])
        else:
            bs = int(batch_size)
        return self.from_indices(self._next_indices(bs))
