"""Local CPU test: proves multi-turn assistant-only loss masking on real noisy Hausa data."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "phase4_modal" / "src"))

from formatting import tokenize_and_mask  # noqa: E402

TOK_DIR = ROOT / "config" / "tokenizer_48k"
TRAIN_PATH = ROOT / "data" / "08_final" / "train.jsonl"


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained(str(TOK_DIR))


def test_noisy_multiturn_masking_exact(tokenizer):
    """Find a real noisy multi-turn Hausa conversation and prove ONLY assistant turns are unmasked."""
    sample = None
    with open(TRAIN_PATH, encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            m = obj["meta"]
            if m["noisy_user"] and m["interaction_type"] == "multi_turn" and m["language_track"] == "hausa":
                sample = obj
                break
    assert sample is not None, "Expected at least one noisy multi-turn Hausa example in train.jsonl"

    feat = tokenize_and_mask(tokenizer, sample["messages"], max_seq_len=1024)
    ids, labels = feat["input_ids"], feat["labels"]

    # 1. Single BOS, BOS is masked
    assert ids[0] == tokenizer.bos_token_id
    assert ids[1] != tokenizer.bos_token_id
    assert labels[0] == -100

    # 2. Decode all unmasked spans and compare with assistant messages
    unmasked_ids = [t for t, l in zip(ids, labels) if l != -100]
    masked_ids = [t for t, l in zip(ids, labels) if l == -100]
    assert len(unmasked_ids) > 0 and len(masked_ids) > 0

    unmasked_text = tokenizer.decode(unmasked_ids, skip_special_tokens=False)
    masked_text = tokenizer.decode(masked_ids, skip_special_tokens=False)

    # Every system and user message must be 100% masked (never in unmasked_text)
    for msg in sample["messages"]:
        snippet = msg["content"][:40]
        if msg["role"] in ("system", "user"):
            assert snippet not in unmasked_text, f"LEAK: {msg['role']} text appeared in unmasked labels!"
            assert snippet in masked_text
        else:
            assert snippet in unmasked_text, f"MISSING: assistant turn missing from unmasked labels!"

    # Every assistant turn must include its closing <turn|> token in labels
    n_asst = sum(1 for msg in sample["messages"] if msg["role"] == "assistant")
    end_turn_id = tokenizer.convert_tokens_to_ids("<turn|>")
    assert unmasked_ids.count(end_turn_id) == n_asst


def test_all_train_examples_have_supervised_tokens(tokenizer):
    """Spot-check first 100 training examples: every single one has unmasked assistant tokens and fits <= 1024."""
    with open(TRAIN_PATH, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= 100:
                break
            obj = json.loads(line)
            feat = tokenize_and_mask(tokenizer, obj["messages"], max_seq_len=1024)
            assert len(feat["input_ids"]) <= 1024
            assert any(l != -100 for l in feat["labels"])
            assert feat["labels"][0] == -100

