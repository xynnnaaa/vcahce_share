from __future__ import annotations

import torch
from tensordict.tensordict import TensorDict
from torch.utils.data import Dataset
from torchrl.data import (
    BoundedTensorSpec,
    CompositeSpec,
    DiscreteTensorSpec,
    UnboundedContinuousTensorSpec,
)

from rl4co.envs.common.base import RL4COEnvBase

from data import SegmentPair
from KeySegmentGenerator import KeySegmentGenerator
from key_segment_utils import GENERIC_WORDS
from key_segment_utils import api_question_keyword_indices
from model import FrozenSegmentEncoder


class KeySegmentEnv(RL4COEnvBase):
    """RL4CO environment for selecting keyword/short-segment subsets."""

    name = "key_segment_selection"

    def __init__(
        self,
        generator: KeySegmentGenerator,
        *,
        encoder: FrozenSegmentEncoder,
        max_k: int = 0,
        min_k: int = 1,
        similarity_mode: str = "concatenated_cosine",
        require_question_keyword: bool = False,
        append_api_question_keywords: bool = False,
        selected_text_separator: str = "\n",
        selector_mode: str = "keywords",
        device: torch.device | str = "cpu",
    ):
        super().__init__(check_solution=False, device=device)
        self.generator = generator
        self.encoder = encoder
        self.max_k = int(max_k)
        self.min_k = max(1, int(min_k))
        self.similarity_mode = str(similarity_mode)
        if self.similarity_mode not in {"concatenated_cosine", "maxsim"}:
            raise ValueError(f"Unsupported similarity_mode: {self.similarity_mode}")
        self.require_question_keyword = bool(require_question_keyword)
        self.append_api_question_keywords = bool(append_api_question_keywords)
        self.selected_text_separator = str(selected_text_separator)
        self.selector_mode = str(selector_mode).strip().lower()
        if self.selector_mode not in {"keywords", "start_end"}:
            raise ValueError(f"Unsupported selector_mode: {self.selector_mode}")
        self.compute_device = torch.device(device)
        self.action_steps = self._infer_action_steps()
        self._make_spec()

    def _infer_action_steps(self) -> int:
        max_segments = 1
        rows = (
            self.generator.rows
            if self.selector_mode == "start_end"
            else self.generator.rows[: min(len(self.generator.rows), 4096)]
        )
        for row in rows:
            max_segments = max(max_segments, len(row.segments_a), len(row.segments_b))
        if self.generator.dynamic_prompt_sampler is not None:
            for sample in self.generator.dynamic_prompt_sampler.prompts.values():
                max_segments = max(max_segments, len(sample.segments))
        # Span decoding expands every selected interval into the covered word
        # indices before reward computation, so its action tensor must have
        # room for every lexical candidate even when max_k limits span count.
        if self.selector_mode == "start_end":
            return max(1, max_segments)
        if self.max_k and self.max_k > 0:
            normal_steps = min(self.max_k, max_segments)
            supplemental = int(
                self.require_question_keyword and normal_steps < max_segments
            )
            return max(1, normal_steps + supplemental)
        return max(1, max_segments)

    def dataset(self, size: int | None = None, phase: str = "train", **kwargs):
        dynamic_training = (
            phase == "train" and self.generator.dynamic_prompt_sampler is not None
        )
        available_size = (
            len(self.generator.dynamic_prompt_sampler)
            if dynamic_training else len(self.generator)
        )
        if size is None:
            batch_size = kwargs.get("batch_size", None)
            if isinstance(batch_size, (list, tuple, torch.Size)):
                size = int(batch_size[0])
            elif isinstance(batch_size, int):
                size = int(batch_size)
            else:
                size = available_size
        size = int(size)
        if not dynamic_training:
            size = min(size, available_size)

        class _KeySegmentDataset(Dataset):
            def __init__(self, env: KeySegmentEnv, size: int, dynamic: bool, extra: dict | None = None):
                self.env = env
                self.size = int(size)
                self.dynamic = bool(dynamic)
                self._extra = dict(extra or {})

            def __len__(self):
                return self.size

            def __getitem__(self, idx):
                return int(idx)

            def collate_fn(self, batch):
                indices = [int(x) for x in batch]
                td = (
                    self.env.generator.from_anchor_indices(indices)
                    if self.dynamic else self.env.generator.from_indices(indices)
                )
                if self._extra:
                    for key, value in self._extra.items():
                        if torch.is_tensor(value):
                            selected = value[indices]
                            if self.dynamic:
                                pair_count = int(td.batch_size[0])
                                anchor_count = len(indices)
                                if anchor_count <= 0 or pair_count % anchor_count != 0:
                                    raise RuntimeError(
                                        "Dynamic sampling produced an incompatible batch: "
                                        f"anchors={anchor_count}, pairs={pair_count}"
                                    )
                                pairs_per_anchor = pair_count // anchor_count
                                selected = selected.repeat_interleave(
                                    pairs_per_anchor, dim=0
                                )
                            td[str(key)] = selected.to(td.device)
                        else:
                            td[str(key)] = value
                return td

            def add_key(self, key: str, value: torch.Tensor):
                """RL4CO rollout-baseline compatibility."""
                return _KeySegmentDataset(
                    self.env,
                    self.size,
                    self.dynamic,
                    extra={**self._extra, str(key): value},
                )

        return _KeySegmentDataset(self, size, dynamic_training)

    def _batch_rows(self, td: TensorDict) -> list[SegmentPair]:
        rows = self.generator.active_dynamic_rows
        if rows is not None:
            return list(rows)
        return [
            self.generator.rows[int(i)]
            for i in td["row_indices"].detach().cpu().tolist()
        ]

    def _reset(self, td: TensorDict | None = None, batch_size=None) -> TensorDict:
        if td is None:
            if batch_size is None:
                batch_size = [1]
            base_td = self.generator(batch_size=batch_size)
            td_out = base_td.empty()
            td_out.update(base_td)
        else:
            td_moved = td.to(self.compute_device)
            td_out = td_moved.empty()
            td_out.update(td_moved)
        return td_out

    def _step(self, td: TensorDict):
        batch = int(td.batch_size[0])
        done = torch.ones(batch, 1, dtype=torch.bool, device=self.compute_device)
        reward = torch.zeros(batch, 1, dtype=torch.float32, device=self.compute_device)
        return td, reward, done

    def _make_spec(self) -> None:
        if self.generator.rows:
            sample = self.generator.from_indices([0])
        elif self.generator.dynamic_prompt_sampler is not None:
            # Catalog-only dynamic training intentionally has no fixed
            # SegmentPair rows. Build one representative pair solely for
            # TorchRL observation-spec inference.
            sampled_rows = self.generator.dynamic_prompt_sampler.sample([0])
            sample = self.generator.from_rows([sampled_rows[0]], [0])
        else:
            raise ValueError(
                "KeySegmentEnv requires fixed rows or a dynamic prompt sampler"
            )
        obs_spec = CompositeSpec(
            {
                key: UnboundedContinuousTensorSpec(
                    shape=value.shape,
                    dtype=value.dtype,
                    device=self.compute_device,
                )
                for key, value in sample.items()
                if isinstance(value, torch.Tensor)
            }
        )
        self.observation_spec = obs_spec
        self.action_spec = BoundedTensorSpec(
            low=-1,
            high=max(1, self.action_steps + 1),
            shape=(2 * self.action_steps,),
            dtype=torch.long,
            device=self.compute_device,
        )
        self.reward_spec = UnboundedContinuousTensorSpec(shape=(1,), device=self.compute_device)
        self.done_spec = DiscreteTensorSpec(n=2, shape=(1,), dtype=torch.bool, device=self.compute_device)

    def _selected_indices(self, action_row: torch.Tensor, side: str) -> list[int]:
        if side == "a":
            raw = action_row[: self.action_steps]
        else:
            raw = action_row[self.action_steps : 2 * self.action_steps]
        vals = [int(x) for x in raw.detach().cpu().tolist() if int(x) >= 0]
        return sorted(set(vals))

    def _combined_selected_indices(
        self, row: SegmentPair, action_row: torch.Tensor, side: str
    ) -> list[int]:
        segments = row.segments_a if side == "a" else row.segments_b
        indices = self._selected_indices(action_row, side)
        if self.append_api_question_keywords:
            indices.extend(api_question_keyword_indices(row, side, segments))
        return sorted(set(indices))

    def selected_text(self, row: SegmentPair, action_row: torch.Tensor, side: str) -> str:
        segments = row.segments_a if side == "a" else row.segments_b
        idxs = [
            i for i in self._combined_selected_indices(row, action_row, side)
            if i < len(segments)
        ]
        if not idxs:
            idxs = [0]
        return self.selected_text_separator.join(segments[i] for i in idxs)

    def get_reward(self, td: TensorDict, actions: torch.Tensor) -> torch.Tensor:
        return self._get_reward(td, actions)

    def _get_reward(self, td: TensorDict, actions: torch.Tensor) -> torch.Tensor:
        if self.similarity_mode == "maxsim":
            return self._maxsim_reward(td, actions)
        rows = self._batch_rows(td)
        texts_a = [self.selected_text(row, actions[i], "a") for i, row in enumerate(rows)]
        texts_b = [self.selected_text(row, actions[i], "b") for i, row in enumerate(rows)]
        emb_a = self.encoder.encode_flat(texts_a, self.compute_device)
        emb_b = self.encoder.encode_flat(texts_b, self.compute_device)
        return (emb_a * emb_b).sum(dim=-1)

    def _maxsim_reward(self, td: TensorDict, actions: torch.Tensor, summaries=None) -> torch.Tensor:
        """Symmetric MaxSim over the individually selected segment vectors."""
        from keyword_maxsim import torch_maxsim
        extra = None
        if summaries is not None:
            extra = self.encoder.encode_flat(summaries, self.compute_device).chunk(2)
        if self.append_api_question_keywords:
            rows = self._batch_rows(td)
            scores = []
            for batch_index, row in enumerate(rows):
                indices_a = self._combined_selected_indices(
                    row, actions[batch_index], "a"
                )
                indices_b = self._combined_selected_indices(
                    row, actions[batch_index], "b"
                )
                if not indices_a:
                    indices_a = [0]
                if not indices_b:
                    indices_b = [0]
                selected_a = td["segment_embeddings_a"][batch_index, indices_a]
                selected_b = td["segment_embeddings_b"][batch_index, indices_b]
                if extra is not None:
                    for side, vec in enumerate(extra):
                        if summaries[side * len(rows) + batch_index].strip():
                            if side == 0:
                                selected_a = torch.cat([selected_a, vec[batch_index:batch_index+1]])
                            else:
                                selected_b = torch.cat([selected_b, vec[batch_index:batch_index+1]])
                pairwise = selected_a @ selected_b.transpose(0, 1)
                scores.append(
                    0.5 * (
                        pairwise.max(dim=1).values.mean()
                        + pairwise.max(dim=0).values.mean()
                    )
                )
            return torch.stack(scores)
        steps = int(self.action_steps)
        action_a = actions[:, :steps]
        action_b = actions[:, steps:2 * steps]
        valid_a = action_a >= 0
        valid_b = action_b >= 0
        index_a = action_a.clamp_min(0)
        index_b = action_b.clamp_min(0)
        emb_a_all = td["segment_embeddings_a"]
        emb_b_all = td["segment_embeddings_b"]
        dim = int(emb_a_all.shape[-1])
        selected_a = emb_a_all.gather(
            1, index_a.unsqueeze(-1).expand(-1, -1, dim)
        )
        selected_b = emb_b_all.gather(
            1, index_b.unsqueeze(-1).expand(-1, -1, dim)
        )
        if extra is not None:
            nonempty = actions.new_tensor([bool(t.strip()) for t in summaries], dtype=torch.bool)
            ma, mb = nonempty.chunk(2)
            selected_a = torch.cat([selected_a, extra[0][:, None]], 1)
            selected_b = torch.cat([selected_b, extra[1][:, None]], 1)
            valid_a = torch.cat([valid_a, ma[:, None]], 1)
            valid_b = torch.cat([valid_b, mb[:, None]], 1)
        return torch_maxsim(selected_a, selected_b, valid_a, valid_b)

    def selection_regularizer(self, td: TensorDict, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        length_penalty = (actions >= 0).float().sum(dim=1) / max(1.0, float(actions.shape[1]))
        rows = self._batch_rows(td)
        generic_scores = torch.zeros(actions.shape[0], dtype=torch.float32, device=actions.device)
        for bi, row in enumerate(rows):
            bad = 0
            total = 0
            for side in ("a", "b"):
                segments = row.segments_a if side == "a" else row.segments_b
                for idx in self._selected_indices(actions[bi], side):
                    if idx >= len(segments):
                        continue
                    total += 1
                    token = segments[idx].strip()
                    if token in GENERIC_WORDS:
                        bad += 1
            generic_scores[bi] = float(bad) / max(1, total)
        return length_penalty, generic_scores
