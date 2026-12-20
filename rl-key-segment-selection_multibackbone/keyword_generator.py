"""Causal language model that generates short, grounded keyword lists."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from key_segment_utils import ALL_KEY_SEGMENT_STOPWORDS, CURRENT_QUESTION_RE


@dataclass(frozen=True)
class Generation:
    keywords: list[str]
    error: str | None = None


def normalize(text: str) -> str:
    return " ".join(text.split()).casefold()


def parse_keywords(
    text: str, prompt: str, min_k: int, max_k: int,
    require_question: bool, remove_stopwords: bool,
) -> Generation:
    try:
        values = json.loads(text)
    except (ValueError, RecursionError):
        return Generation([], "invalid_json")
    if not isinstance(values, list) or not all(isinstance(x, str) and x.strip() for x in values):
        return Generation([], "invalid_list")
    unique = {}
    for value in values:
        unique.setdefault(normalize(value), value.strip())
    keywords = list(unique.values())
    if not min_k <= len(keywords) <= max_k:
        return Generation([], "keyword_count")
    normalized_prompt = normalize(prompt)
    if any(normalize(x) not in normalized_prompt for x in keywords):
        return Generation([], "ungrounded")
    if remove_stopwords and any(normalize(x) in STOPWORDS for x in keywords):
        return Generation([], "stopword")
    question = normalize(CURRENT_QUESTION_RE.split(prompt)[-1])
    if require_question and not any(normalize(x) in question for x in keywords):
        return Generation([], "missing_current_question")
    return Generation(keywords)


STOPWORDS = {normalize(x) for x in ALL_KEY_SEGMENT_STOPWORDS}


class KeywordGenerator:
    def __init__(
        self, model_path: str, device: torch.device, *, min_k: int = 1,
        max_k: int = 2, max_input_tokens: int = 2048, max_new_tokens: int = 48,
        require_question: bool = False, remove_stopwords: bool = False,
        checkpoint: Path | None = None, lora_rank: int = 0, lora_injector=None,
    ):
        if not 1 <= min_k <= max_k or min(max_input_tokens, max_new_tokens) < 1:
            raise ValueError("Invalid keyword or token budget")
        self.device = device
        self.min_k, self.max_k = min_k, max_k
        self.require_question, self.remove_stopwords = require_question, remove_stopwords
        self.max_input_tokens, self.max_new_tokens = max_input_tokens, max_new_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.tokenizer.padding_side = self.tokenizer.truncation_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, local_files_only=True,
            torch_dtype=torch.bfloat16 if self.use_bf16 else torch.float32,
        ).requires_grad_(False)
        # The adapter file contains only tensors and its LoRA rank.
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True) if checkpoint else None
        self.lora_rank = int(saved["lora_rank"]) if saved else lora_rank
        if self.lora_rank:
            if lora_injector is None:
                raise ValueError("LoRA generation requires the repository LoRA injector")
            if not lora_injector(
                self.model, rank=self.lora_rank, alpha=2 * self.lora_rank,
                dropout=0.0, target_modules=("q_proj", "v_proj"),
            ):
                raise ValueError("No q_proj or v_proj layers found for LoRA")
        if saved:
            params = {k: v for k, v in self.model.named_parameters() if v.requires_grad}
            if params.keys() != saved["adapter"].keys():
                raise ValueError("Generator checkpoint does not match this model")
            with torch.no_grad():
                for key, param in params.items():
                    param.copy_(saved["adapter"][key])
        self.model.to(device).eval()
        self.eos = self.model.generation_config.eos_token_id or self.tokenizer.eos_token_id
        if self.eos is None:
            raise ValueError("Generator needs an EOS token")

    def render(self, prompt: str) -> str:
        instruction = (
            f"Extract {self.min_k} to {self.max_k} distinct keywords or short phrases "
            "that distinguish this request from similar requests. Copy phrases from the input. "
            "Keep products, actions, and conditions that determine the answer. "
        )
        if self.require_question:
            instruction += "At least one phrase must occur in the current question. "
        instruction += "Return only a JSON array of strings."
        content = f"Request:\n{prompt}\n\n{instruction}"
        if self.tokenizer.chat_template:
            return self.tokenizer.apply_chat_template(
                [{"role": "user", "content": content}], tokenize=False,
                add_generation_prompt=True, enable_thinking=False,
            )
        return content + "\nKeywords:"

    def generate(self, prompts: list[str], *, sample: bool, rollouts: int = 1):
        tokens = self.tokenizer(
            [self.render(p) for p in prompts], padding=True, truncation=True,
            max_length=self.max_input_tokens, add_special_tokens=False, return_tensors="pt",
        ).to(self.device)
        width = tokens.input_ids.shape[1]
        with torch.no_grad(), torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.use_bf16):
            sequences = self.model.generate(
                **tokens,
                generation_config=GenerationConfig(
                    max_new_tokens=self.max_new_tokens, do_sample=sample,
                    num_return_sequences=rollouts, top_k=0 if sample else 50,
                    top_p=1.0,
                    pad_token_id=self.tokenizer.pad_token_id, eos_token_id=self.eos,
                ),
            )
        outputs = sequences[:, width:]
        decoded = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
        parsed = [
            parse_keywords(text, prompt, self.min_k, self.max_k,
                           self.require_question, self.remove_stopwords)
            for text, prompt in zip(decoded, (p for p in prompts for _ in range(rollouts)))
        ]
        if not sample:
            return parsed, None
        eos = self.eos if isinstance(self.eos, list) else [self.eos]
        finished = torch.isin(outputs, outputs.new_tensor(eos))
        generated_mask = (finished.long().cumsum(1) - finished.long()) == 0
        attention = torch.cat(
            [tokens.attention_mask.repeat_interleave(rollouts, 0), generated_mask.long()], dim=1
        )
        positions = (attention.cumsum(1) - 1).clamp_min(0)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.use_bf16):
            logits = self.model(
                input_ids=sequences, attention_mask=attention, position_ids=positions,
                use_cache=False, logits_to_keep=outputs.shape[1] + 1,
            ).logits[:, :-1].float()
        logp = -F.cross_entropy(logits.transpose(1, 2), outputs, reduction="none")
        return parsed, (logp * generated_mask).sum(1)
