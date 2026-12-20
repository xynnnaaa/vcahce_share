"""Short-summary policy and cache-key construction shared by training and inference."""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, GenerationConfig

DEFAULT_SUMMARY_MODEL = "sshleifer/distilbart-cnn-12-6"


def combine_key(selected_text: str, summary: str) -> str:
    return " ".join(part for part in (selected_text.strip(), summary.strip()) if part)


class SummaryPolicy(nn.Module):
    def __init__(self, model_name: str, max_new_tokens: int, *, pretrained: bool = True):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if pretrained:
            self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        else:
            from transformers import AutoConfig

            self.model = AutoModelForSeq2SeqLM.from_config(
                AutoConfig.from_pretrained(model_name)
            )
        self.max_input_tokens = int(self.model.config.max_position_embeddings)
        self.max_new_tokens = max_new_tokens

    def forward(
        self, prompts: list[str], *, sample: bool
    ) -> tuple[list[str], torch.Tensor | None]:
        summaries, logp, _ = self.rollout(prompts, sample=sample)
        return summaries, logp

    def rollout(self, prompts: list[str], *, sample: bool, reference=None, generation_model=None):
        # Use the same dropout-free distribution for sampling and scoring.
        # eval() controls dropout and preserves the gradient on the scoring pass.
        model = self.model if generation_model is None else generation_model
        model.eval()
        inputs = self.tokenizer(
            prompts, padding=True, truncation=True,
            max_length=self.max_input_tokens, return_tensors="pt",
        ).to(model.device)
        config = model.config
        generation = GenerationConfig(
            decoder_start_token_id=config.decoder_start_token_id,
            eos_token_id=config.eos_token_id,
            pad_token_id=config.pad_token_id,
            max_new_tokens=self.max_new_tokens,
            do_sample=sample,
            **({"top_k": 0} if sample else {}),
        )
        with torch.no_grad():
            sequences = model.generate(
                **inputs, generation_config=generation, use_model_defaults=False
            )
        tokens = sequences[:, 1:]
        summaries = self.tokenizer.batch_decode(tokens, skip_special_tokens=True)
        if not sample or not torch.is_grad_enabled():
            return summaries, None, None

        logits = model(
            **inputs, decoder_input_ids=sequences[:, :-1], use_cache=False
        ).logits
        log_probs = logits.float().log_softmax(-1)
        token_logp = log_probs.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
        # Include the first EOS. Later positions contain batch padding.
        eos = tokens.eq(config.eos_token_id)
        valid = (eos.long().cumsum(dim=1) - eos.long()).eq(0)
        kl = None
        if reference is not None:
            with torch.no_grad():
                reference.eval()
                reference_log_probs = reference(
                    **inputs, decoder_input_ids=sequences[:, :-1], use_cache=False
                ).logits.float().log_softmax(-1)
            token_kl = F.kl_div(
                reference_log_probs, log_probs, reduction="none", log_target=True
            ).sum(dim=-1)
            kl = token_kl.masked_fill(~valid, 0.0).sum() / valid.sum().clamp_min(1)
        return summaries, token_logp.masked_fill(~valid, 0.0).sum(dim=1), kl
