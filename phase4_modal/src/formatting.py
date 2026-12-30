
"""Gemma 4 multi-turn formatting and exact assistant-only loss masking.

Works directly from the 48K tokenizer's apply_chat_template (enable_thinking=False)
without relying on Jinja {% generation %} tags.
Masks EVERY token to -100 except each model turn's reply tokens through its closing <turn|> token.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


def get_turn_markers(tokenizer) -> tuple[list[int], int]:
    """Return (model_header_token_ids, end_turn_token_id) for Gemma 4."""
    model_header = tokenizer.encode("<|turn>model\n", add_special_tokens=False)
    end_turn_id = tokenizer.convert_tokens_to_ids("<turn|>")
    if not model_header or end_turn_id is None or end_turn_id == tokenizer.unk_token_id:
        raise ValueError(f"Could not resolve Gemma 4 turn markers: header={model_header}, end={end_turn_id}")
    return model_header, int(end_turn_id)


def tokenize_and_mask(tokenizer, messages: list[dict[str, str]], max_seq_len: int = 1024) -> dict[str, list[int]]:
    """Tokenize a multi-turn conversation and mask all non-assistant tokens to -100."""
    enc = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    input_ids: list[int] = list(enc["input_ids"] if isinstance(enc, dict) or hasattr(enc, "keys") else enc)

    # Guard against double-BOS
    if len(input_ids) >= 2 and input_ids[0] == tokenizer.bos_token_id and input_ids[1] == tokenizer.bos_token_id:
        input_ids = input_ids[1:]

    if len(input_ids) > max_seq_len:
        input_ids = input_ids[:max_seq_len]

    model_header, end_turn_id = get_turn_markers(tokenizer)
    hlen = len(model_header)

    labels = [-100] * len(input_ids)
    i = 0
    n = len(input_ids)
    while i <= n - hlen:
        if input_ids[i : i + hlen] == model_header:
            j = i + hlen
            while j < n:
                labels[j] = input_ids[j]
                if input_ids[j] == end_turn_id:
                    j += 1
                    break
                j += 1
            i = j
        else:
            i += 1

    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
    }


@dataclass
class DataCollatorForMaskedSFT:
    """Dynamic-padding collator preserving -100 label masking."""

    pad_token_id: int

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        import torch

        max_len = max(len(f["input_ids"]) for f in features)
        batch_ids, batch_mask, batch_labels = [], [], []
        for f in features:
            pad = max_len - len(f["input_ids"])
            batch_ids.append(f["input_ids"] + [self.pad_token_id] * pad)
            batch_mask.append(f["attention_mask"] + [0] * pad)
            batch_labels.append(f["labels"] + [-100] * pad)
        return {
            "input_ids": torch.tensor(batch_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }
