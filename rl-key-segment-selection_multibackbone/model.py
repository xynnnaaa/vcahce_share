from __future__ import annotations

from dataclasses import dataclass
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from transformers import AutoModel, AutoTokenizer


class LoRALinear(nn.Module):
    def __init__(
        self,
        base: nn.Linear,
        rank: int,
        alpha: float,
        dropout: float,
    ):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.lora_A = nn.Linear(base.in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, base.out_features, bias=False)
        self.lora_dropout = nn.Dropout(dropout)
        self.scaling = float(alpha) / float(rank)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=5 ** 0.5)
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        update = self.lora_B(self.lora_A(self.lora_dropout(inputs)))
        return self.base(inputs) + update * self.scaling


def inject_lora(
    model: nn.Module,
    *,
    rank: int,
    alpha: float,
    dropout: float,
    target_modules: tuple[str, ...],
) -> int:
    replacements: list[tuple[nn.Module, str, nn.Linear]] = []
    targets = set(target_modules)
    for module_name, module in model.named_modules():
        for child_name, child in module.named_children():
            full_name = f"{module_name}.{child_name}" if module_name else child_name
            if isinstance(child, nn.Linear) and (
                child_name in targets or full_name in targets
            ):
                replacements.append((module, child_name, child))
    for parent, child_name, child in replacements:
        setattr(
            parent,
            child_name,
            LoRALinear(child, rank, alpha, dropout),
        )
    return len(replacements)


class FrozenSegmentEncoder(nn.Module):
    """Frozen BGE encoder. Each already-cut segment becomes one normalized vector."""

    def __init__(self, model_name_or_path: str, max_length: int = 128):
        super().__init__()
        local = __import__("os").path.isdir(model_name_or_path)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, local_files_only=local)
        self.model = AutoModel.from_pretrained(model_name_or_path, local_files_only=local)
        self.max_length = max_length
        self.embedding_dim = int(self.model.config.hidden_size)
        self.model.requires_grad_(False)
        self.model.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.model.eval()
        return self

    @torch.no_grad()
    def encode_flat(self, texts: list[str], device: torch.device) -> torch.Tensor:#把一批字符串编码成向量 已经选完关键词之后，计算最终相似度
        model_device = next(self.model.parameters()).device
        tokens = self.tokenizer(
            texts, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt"
        ).to(model_device)
        output = self.model(**tokens).last_hidden_state
        mask = tokens["attention_mask"].unsqueeze(-1).to(output.dtype)
        pooled = (output * mask).sum(1) / mask.sum(1).clamp_min(1.0)
        return F.normalize(pooled.float(), dim=-1)

    def encode_nested(
        self, nested: list[list[str]], device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:#编码嵌套分段 每条样本 segment 数不同，所以要 padding。把所有候选词都编码出来，给 pointer network 选择。
        batch = len(nested)
        max_segments = max(len(x) for x in nested)
        model_device = next(self.model.parameters()).device
        flat = [segment for row in nested for segment in row]
        if os.environ.get("KEY_SELECTOR_LONG_CANDIDATES") == "1":
            flat_embeddings = torch.cat([
                self.encode_flat(flat[start:start + 256], model_device)
                for start in range(0, len(flat), 256)
            ])
        else:
            flat_embeddings = self.encode_flat(flat, model_device)
        embeddings = flat_embeddings.new_zeros(batch, max_segments, self.embedding_dim)
        mask = torch.zeros(batch, max_segments, dtype=torch.bool, device=model_device)
        cursor = 0
        for i, row in enumerate(nested):
            count = len(row)
            embeddings[i, :count] = flat_embeddings[cursor : cursor + count]
            mask[i, :count] = True
            cursor += count
        return embeddings, mask


@dataclass
class Selection:
    indices: torch.Tensor
    selected: torch.Tensor
    selected_mask: torch.Tensor
    log_likelihood: torch.Tensor #这次选择路径的 log 概率，用于 REINFORCE
    entropy: torch.Tensor
    span_starts: torch.Tensor | None = None
    span_ends: torch.Tensor | None = None
    span_mask: torch.Tensor | None = None
# pointer network 选择结果 indices为选中的下标

#关键词选择
class SegmentPointerPolicy(nn.Module):
    """Shared pointer policy that selects k segment indices without replacement."""

    def __init__(
        self,
        embedding_dim: int,
        hidden_dim: int = 256,
        layers: int = 2,
        heads: int = 4,
        *,
        architecture: str = "native_transformer",
        backbone_model: str | None = None,
        train_backbone: bool = False,
        backbone_gradient_checkpointing: bool = False,
        backbone_lora_rank: int = 0,
        backbone_lora_alpha: float = 16.0,
        backbone_lora_dropout: float = 0.05,
        backbone_lora_targets: tuple[str, ...] = (
            "q_proj", "k_proj", "v_proj", "o_proj"
        ),
    ):
        super().__init__()
        self.architecture = str(architecture).strip().lower()
        self.train_backbone = bool(train_backbone)
        self.backbone_lora_rank = int(backbone_lora_rank)
        self.backbone_lora_enabled = self.backbone_lora_rank > 0
        if self.train_backbone and self.backbone_lora_enabled:
            raise ValueError("Full backbone fine-tuning and LoRA are mutually exclusive")
        if self.architecture == "native_transformer":
            self.project = nn.Linear(embedding_dim, hidden_dim)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim, nhead=heads, dim_feedforward=hidden_dim * 4,
                dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
            )
            self.contextualizer = nn.TransformerEncoder(
                encoder_layer, num_layers=layers
            )
            self.backbone_output = nn.Identity()
        elif self.architecture == "hf_transformer":
            if not backbone_model:
                raise ValueError(
                    "backbone_model is required for architecture='hf_transformer'"
                )
            local = __import__("os").path.isdir(backbone_model)
            self.contextualizer = AutoModel.from_pretrained(
                backbone_model, local_files_only=local
            )
            backbone_hidden = int(self.contextualizer.config.hidden_size)
            self.project = nn.Linear(embedding_dim, backbone_hidden)
            self.backbone_output = (
                nn.Identity()
                if backbone_hidden == hidden_dim
                else nn.Linear(backbone_hidden, hidden_dim)
            )
            self.contextualizer.requires_grad_(self.train_backbone)
            if self.backbone_lora_enabled:
                replaced = inject_lora(
                    self.contextualizer,
                    rank=self.backbone_lora_rank,
                    alpha=float(backbone_lora_alpha),
                    dropout=float(backbone_lora_dropout),
                    target_modules=tuple(backbone_lora_targets),
                )
                if replaced == 0:
                    raise ValueError(
                        "No Hugging Face backbone modules matched the LoRA targets: "
                        + ", ".join(backbone_lora_targets)
                    )
            if backbone_gradient_checkpointing and (
                self.train_backbone or self.backbone_lora_enabled
            ):
                enable = getattr(
                    self.contextualizer, "gradient_checkpointing_enable", None
                )
                if enable is not None:
                    enable()
        else:
            raise ValueError(f"Unsupported selector architecture: {architecture}")
        self.query = nn.GRUCell(embedding_dim, hidden_dim)
        self.start = nn.Parameter(torch.zeros(1, embedding_dim))
        self.key = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.pointer_query = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.stop = nn.Linear(hidden_dim, 1)
        self.scale = hidden_dim ** -0.5

    def train(self, mode: bool = True):
        super().train(mode)
        if self.architecture == "hf_transformer" and not self.train_backbone:
            self.contextualizer.eval()
            if self.backbone_lora_enabled:
                for module in self.contextualizer.modules():
                    if isinstance(module, LoRALinear):
                        module.lora_dropout.train(mode)
        return self

    def _contextualize(
        self, embeddings: torch.Tensor, valid_mask: torch.Tensor
    ) -> torch.Tensor:
        projected = self.project(embeddings)
        if not torch.isfinite(projected).all():
            raise FloatingPointError("Non-finite values detected after selector input projection")
        if self.architecture == "native_transformer":
            if os.environ.get("KEY_SELECTOR_LONG_CANDIDATES") == "1":
                from torch.utils.checkpoint import checkpoint

                # Use SDPA without an expanded padding mask. The fused
                # Transformer eval path may materialize the full score matrix.
                fastpath = torch.backends.mha.get_fastpath_enabled()
                torch.backends.mha.set_fastpath_enabled(False)
                try:
                    contextualized_rows = []
                    for row, mask in zip(projected, valid_mask):
                        positions = mask.nonzero(as_tuple=True)[0]
                        selected = row.index_select(0, positions).unsqueeze(0)
                        if self.training and torch.is_grad_enabled():
                            encoded = checkpoint(self.contextualizer, selected, use_reentrant=False)
                        else:
                            encoded = self.contextualizer(selected)
                        contextualized_rows.append(torch.zeros_like(row).index_copy(0, positions, encoded[0]))
                    contextualized = torch.stack(contextualized_rows)
                finally:
                    torch.backends.mha.set_fastpath_enabled(fastpath)
            else:
                contextualized = self.contextualizer(
                    projected, src_key_padding_mask=~valid_mask
                )
        else:
            output = self.contextualizer(
                inputs_embeds=projected,
                attention_mask=valid_mask.long(),
                use_cache=False,
                return_dict=True,
            ).last_hidden_state
            contextualized = self.backbone_output(output)
        if not torch.isfinite(contextualized).all():
            raise FloatingPointError(
                "Non-finite values detected in selector contextualizer output"
            )
        return contextualized

    def select(
        self, embeddings: torch.Tensor, valid_mask: torch.Tensor, max_k: int | None,
        greedy: bool, min_k: int = 1,
        required_mask: torch.Tensor | None = None,
        require_one_from_mask: bool = False,
        distinct_group_ids: torch.Tensor | None = None,
    ) -> Selection:
        batch, count, dim = embeddings.shape
        encoded = self._contextualize(embeddings, valid_mask)
        available = valid_mask.clone()
        state = encoded.masked_fill(~valid_mask.unsqueeze(-1), 0).sum(1)
        state = state / valid_mask.sum(1, keepdim=True).clamp_min(1)
        decoder_input = self.start.expand(batch, -1)
        chosen, logps, entropies = [], [], []
        # A fixed-size tensor is needed for batching, but the actual number of
        # selected segments is variable. Permit selecting every available
        # candidate so min_k=2 also works for a two-token prompt.
        base_max_steps = min(max_k if max_k is not None and max_k > 0 else count, count)
        base_max_steps = max(1, base_max_steps)
        # The question constraint gets one supplemental action slot. It is
        # usable only when the normal max-k selections contain no question
        # segment; otherwise the policy is forced to STOP at the normal limit.
        allow_supplemental_step = bool(
            require_one_from_mask
            and max_k is not None
            and max_k > 0
            and base_max_steps < count
        )
        max_steps = min(
            base_max_steps + int(allow_supplemental_step), count
        )
        min_steps = max(1, min(int(min_k), max_steps))
        required_steps = valid_mask.sum(-1).clamp(min=1, max=min_steps)
        if required_mask is None:
            required_mask = torch.zeros_like(valid_mask)
        else:
            required_mask = required_mask.to(device=valid_mask.device, dtype=torch.bool) & valid_mask
        has_required_candidate = required_mask.any(-1) & bool(require_one_from_mask)
        selected_required = torch.zeros(batch, dtype=torch.bool, device=embeddings.device)
        selected_valid = torch.zeros(batch, max_steps, dtype=torch.bool, device=embeddings.device)#[batch, max_steps]
        for step in range(max_steps):
            state = self.query(decoder_input, state)#decoder input为上轮选中 segment 的 embedding。  state为当前解码器状态
            segment_logits = (self.key(encoded) * self.pointer_query(state).unsqueeze(1)).sum(-1) * self.scale
            stop_logit = self.stop(state).squeeze(-1)#判断当前是否应该停止选择
            # Append STOP as the final categorical action.
            logits = torch.cat([segment_logits, stop_logit[:, None]], dim=1)#
            logits[:, :count] = logits[:, :count].masked_fill(~available, torch.finfo(logits.dtype).min)#mask已经选过的
            # Before decoding step ``step``, exactly ``step`` segments have
            # already been selected. STOP is unavailable until min_k choices.
            # Samples in one padded batch may contain fewer than min_k valid
            # candidates. For them, STOP becomes legal after all valid words
            # have been selected, preventing an all-masked distribution.
            can_stop = (step >= required_steps) & (
                ~has_required_candidate | selected_required
            )
            if distinct_group_ids is not None:
                can_stop |= ~available.any(dim=1)
            supplemental_step = allow_supplemental_step and step >= base_max_steps
            # At the optional max-k+1 step, samples still missing a question
            # word may choose only a question candidate. Every other sample is
            # forced to STOP so it cannot exceed the ordinary max-k limit.
            must_choose_required = has_required_candidate & ~selected_required & (
                supplemental_step
                or (not allow_supplemental_step and step == max_steps - 1)
            )
            if must_choose_required.any():
                logits[must_choose_required, :count] = logits[
                    must_choose_required, :count
                ].masked_fill(
                    ~required_mask[must_choose_required],
                    torch.finfo(logits.dtype).min,
                )
            if supplemental_step:
                force_stop = ~must_choose_required
                if force_stop.any():
                    logits[force_stop, :count] = torch.finfo(logits.dtype).min
                can_stop = ~must_choose_required
            logits[:, count] = logits[:, count].masked_fill(~can_stop, torch.finfo(logits.dtype).min)
            if not torch.isfinite(logits).all():
                invalid = ~torch.isfinite(logits)
                raise FloatingPointError(
                    "Non-finite pointer logits detected: "
                    f"step={step}, nan={int(torch.isnan(logits).sum().item())}, "
                    f"posinf={int(torch.isposinf(logits).sum().item())}, "
                    f"neginf={int(torch.isneginf(logits).sum().item())}, "
                    f"rows={invalid.any(dim=1).nonzero().flatten().tolist()}"
                )
            distribution = Categorical(logits=logits)
            action = logits.argmax(-1) if greedy else distribution.sample()
            active = available.any(-1) & (selected_valid[:, :step].sum(-1) == step)
            is_stop = action == count
            choose_segment = active & ~is_stop
            index = torch.where(choose_segment, action.clamp_max(count - 1), torch.zeros_like(action))
            chosen_required = required_mask.gather(1, index[:, None]).squeeze(1)
            selected_required = selected_required | (choose_segment & chosen_required)
            chosen.append(index)
            logps.append(torch.where(active, distribution.log_prob(action), torch.zeros_like(logits[:, 0])))
            entropies.append(torch.where(active, distribution.entropy(), torch.zeros_like(logits[:, 0])))
            decoder_input = embeddings.gather(1, index[:, None, None].expand(-1, 1, dim)).squeeze(1)
            old_available = available.gather(1, index[:, None]).squeeze(1)
            available.scatter_(1, index[:, None], torch.where(choose_segment, torch.zeros_like(old_available), old_available)[:, None])
            if distinct_group_ids is not None:
                chosen_group = distinct_group_ids.gather(1, index[:, None])
                available &= ~(choose_segment[:, None] & (distinct_group_ids == chosen_group))
            selected_valid[:, step] = choose_segment
        indices = torch.stack(chosen, 1)
        selected = embeddings.gather(1, indices.unsqueeze(-1).expand(-1, -1, dim))
        selected_mask = selected_valid
        return Selection(
            indices=indices,
            selected=selected,
            selected_mask=selected_mask,
            log_likelihood=torch.stack(logps, 1).sum(1),
            entropy=torch.stack(entropies, 1).sum(1),
        )


class StartEndSegmentPointerPolicy(SegmentPointerPolicy):
    """Select one or more contiguous ``[start, end)`` lexical spans.

    The contextual encoder is shared with :class:`SegmentPointerPolicy`, but
    decoding uses separate pointer heads.  The start head also owns STOP;
    the end head is conditioned on the chosen start.  ``Selection.indices``
    exposes the union of words covered by the spans so the existing semantic
    cache rewards can be reused without treating a span code as a word index.
    """

    def __init__(
        self,
        *args,
        min_span_length: int = 1,
        allow_overlapping_spans: bool = False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if int(min_span_length) < 1:
            raise ValueError("min_span_length must be >= 1")
        hidden_dim = int(self.pointer_query.out_features)
        embedding_dim = int(self.query.input_size)
        self.min_span_length = int(min_span_length)
        self.allow_overlapping_spans = bool(allow_overlapping_spans)
        self.end_key = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.end_pointer_query = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.end_query = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Tanh(),
        )
        self.next_span_input = nn.Sequential(
            nn.Linear(embedding_dim * 2, embedding_dim),
            nn.Tanh(),
        )

    @staticmethod
    def _categorical_choice(logits: torch.Tensor, greedy: bool):
        distribution = Categorical(logits=logits)
        action = logits.argmax(dim=-1) if greedy else distribution.sample()
        return action, distribution.log_prob(action), distribution.entropy()

    def select(
        self,
        embeddings: torch.Tensor,
        valid_mask: torch.Tensor,
        max_k: int | None,
        greedy: bool,
        min_k: int = 1,
        required_mask: torch.Tensor | None = None,
        require_one_from_mask: bool = False,
    ) -> Selection:
        if require_one_from_mask:
            raise ValueError(
                "require_question_keyword is not supported by start_end spans"
            )
        del required_mask
        batch, count, dim = embeddings.shape
        encoded = self._contextualize(embeddings, valid_mask)
        state = encoded.masked_fill(~valid_mask.unsqueeze(-1), 0).sum(1)
        state = state / valid_mask.sum(1, keepdim=True).clamp_min(1)
        decoder_input = self.start.expand(batch, -1)
        lengths = valid_mask.sum(dim=1).long()
        max_spans = int(max_k) if max_k is not None and int(max_k) > 0 else count
        max_spans = max(1, min(max_spans, count))
        min_spans = max(0, min(int(min_k), max_spans))
        positions = torch.arange(count, device=embeddings.device).unsqueeze(0)
        rows = torch.arange(batch, device=embeddings.device)
        last_end = torch.zeros(batch, dtype=torch.long, device=embeddings.device)
        last_start = torch.full(
            (batch,), -1, dtype=torch.long, device=embeddings.device
        )
        finished = torch.zeros(batch, dtype=torch.bool, device=embeddings.device)
        selected_words = torch.zeros_like(valid_mask)
        starts: list[torch.Tensor] = []
        ends: list[torch.Tensor] = []
        span_masks: list[torch.Tensor] = []
        logps: list[torch.Tensor] = []
        entropies: list[torch.Tensor] = []
        mask_value = torch.finfo(encoded.dtype).min

        # One extra step represents a forced STOP after max_spans intervals.
        for step in range(max_spans + 1):
            active = ~finished
            state = self.query(decoder_input, state)
            lower = last_start + 1 if self.allow_overlapping_spans else last_end
            needed = max(1, min_spans - step)
            if self.allow_overlapping_spans:
                start_upper = lengths - self.min_span_length - (needed - 1)
            else:
                start_upper = lengths - needed * self.min_span_length
            start_mask = (
                valid_mask
                & (positions >= lower[:, None])
                & (positions <= start_upper[:, None])
                & active[:, None]
            )
            if step >= max_spans:
                start_mask.zero_()
            can_stop = (step >= min_spans) | ~start_mask.any(dim=1)
            start_logits = (
                self.key(encoded) * self.pointer_query(state).unsqueeze(1)
            ).sum(-1) * self.scale
            start_logits = start_logits.masked_fill(~start_mask, mask_value)
            stop_logits = self.stop(state).squeeze(-1)
            stop_logits = stop_logits.masked_fill(~can_stop, mask_value)
            start_with_stop = torch.cat(
                [start_logits, stop_logits.unsqueeze(1)], dim=1
            )
            start, start_logp, start_entropy = self._categorical_choice(
                start_with_stop, greedy
            )
            selected = active & (start != count)
            safe_start = start.clamp_max(count - 1)
            start_embedding = embeddings[rows, safe_start]

            conditional_query = self.end_query(
                torch.cat([state, encoded[rows, safe_start]], dim=-1)
            )
            remaining = max(0, min_spans - step - 1)
            end_upper = (
                lengths
                if self.allow_overlapping_spans
                else lengths - remaining * self.min_span_length
            )
            end_mask = (
                valid_mask
                & (positions >= (safe_start + self.min_span_length - 1)[:, None])
                & (positions < end_upper[:, None])
                & selected[:, None]
            )
            # Inactive/STOP rows need one harmless legal category so that the
            # batched Categorical remains defined; its log probability is zeroed.
            end_mask[~selected, 0] = True
            end_logits = (
                self.end_key(encoded)
                * self.end_pointer_query(conditional_query).unsqueeze(1)
            ).sum(-1) * self.scale
            end_logits = end_logits.masked_fill(~end_mask, mask_value)
            end, end_logp, end_entropy = self._categorical_choice(
                end_logits, greedy
            )
            end_exclusive = end + 1

            start_logp = torch.where(active, start_logp, 0.0)
            end_logp = torch.where(selected, end_logp, 0.0)
            start_entropy = torch.where(active, start_entropy, 0.0)
            end_entropy = torch.where(selected, end_entropy, 0.0)
            starts.append(torch.where(selected, safe_start, -1))
            ends.append(torch.where(selected, end_exclusive, -1))
            span_masks.append(selected)
            logps.append(start_logp + end_logp)
            entropies.append(start_entropy + end_entropy)

            covered = (
                (positions >= safe_start[:, None])
                & (positions < end_exclusive[:, None])
                & selected[:, None]
            )
            selected_words |= covered
            last_start = torch.where(selected, safe_start, last_start)
            last_end = torch.where(selected, end_exclusive, last_end)
            finished |= ~selected
            end_embedding = embeddings[rows, end]
            decoder_input = self.next_span_input(
                torch.cat([start_embedding, end_embedding], dim=-1)
            )
            if bool(finished.all()):
                break

        span_starts = torch.stack(starts, dim=1)
        span_ends = torch.stack(ends, dim=1)
        span_mask = torch.stack(span_masks, dim=1)
        indices = positions.expand(batch, -1)
        # Keep the same tensor contract as keyword selection.  Padding happens
        # later in the RL4CO adapter, and masked indices are never consumed.
        selected = embeddings
        return Selection(
            indices=indices,
            selected=selected,
            selected_mask=selected_words,
            log_likelihood=torch.stack(logps, dim=1).sum(dim=1),
            entropy=torch.stack(entropies, dim=1).sum(dim=1),
            span_starts=span_starts,
            span_ends=span_ends,
            span_mask=span_mask,
        )


def symmetric_maxsim(a: Selection, b: Selection) -> torch.Tensor:
    similarity = torch.bmm(a.selected, b.selected.transpose(1, 2))
    valid = a.selected_mask.unsqueeze(2) & b.selected_mask.unsqueeze(1)
    similarity = similarity.masked_fill(~valid, torch.finfo(similarity.dtype).min)
    row = similarity.max(2).values.masked_fill(~a.selected_mask, 0)
    col = similarity.max(1).values.masked_fill(~b.selected_mask, 0)
    row_score = row.sum(1) / a.selected_mask.sum(1).clamp_min(1)
    col_score = col.sum(1) / b.selected_mask.sum(1).clamp_min(1)
    return 0.5 * (row_score + col_score)


class SigmoidCalibrator(nn.Module):
    def __init__(self, threshold: float = 0.5, gamma: float = 10.0):
        super().__init__()
        self.threshold = nn.Parameter(torch.tensor(float(threshold)))
        self.log_gamma = nn.Parameter(torch.tensor(float(gamma)).log())

    def forward(self, similarity: torch.Tensor) -> torch.Tensor:
        return self.log_gamma.exp() * (similarity - self.threshold)
