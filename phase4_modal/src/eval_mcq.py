"""Phase 6b: Exact apples-to-apples AfriMMLU-hau (500) & Belebele-hau (900) accuracy audit."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoTokenizer, Gemma4ForCausalLM

LETTERS = ["A", "B", "C", "D"]


def load_afrimmlu() -> list[dict]:
    ds = load_dataset("masakhane/afrimmlu", "hau", split="test")
    items = []
    for idx, row in enumerate(ds):
        raw_c = row["choices"]
        choices = ast.literal_eval(raw_c) if isinstance(raw_c, str) else list(raw_c)
        items.append({
            "id": f"afrimmlu_hau_{idx:04d}",
            "passage": "",
            "question": str(row["question"]).strip(),
            "choices": [str(c).strip() for c in choices],
            "answer_letter": str(row["answer"]).strip().upper(),
        })
    return items


def load_belebele() -> list[dict]:
    try:
        ds = load_dataset("facebook/belebele", "hau_Latn", split="test")
    except Exception:  # noqa: BLE001
        ds = load_dataset("facebook/belebele", split="hau_Latn")
    num_map = {"1": "A", "2": "B", "3": "C", "4": "D"}
    items = []
    for idx, row in enumerate(ds):
        items.append({
            "id": f"belebele_hau_{idx:04d}",
            "passage": str(row["flores_passage"]).strip(),
            "question": str(row["question"]).strip(),
            "choices": [str(row[f"mc_answer{i}"]).strip() for i in range(1, 5)],
            "answer_letter": num_map[str(row["correct_answer_num"]).strip()],
        })
    return items


def format_mcq_prompt(item: dict) -> str:
    opts = "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(item["choices"][:4]))
    passage_block = f"Labari:\n{item['passage']}\n\n" if item["passage"] else ""
    return (
        f"{passage_block}"
        f"Tambaya: {item['question']}\n\n"
        f"{opts}\n\n"
        f"Zaɓi harafin amsa madaidaiciya kawai (A, B, C, ko D). Amsa:"
    )


def score_mcq(model, tok, items: list[dict], name: str) -> dict:
    letter_ids = []
    for ch in LETTERS:
        ids = tok.encode(ch, add_special_tokens=False)
        assert len(ids) == 1, f"Choice token '{ch}' split unexpectedly: {ids}"
        letter_ids.append(ids[0])

    correct = 0
    with torch.inference_mode():
        for i, item in enumerate(items, 1):
            chat = [{"role": "user", "content": format_mcq_prompt(item)}]
            enc = tok.apply_chat_template(
                chat,
                add_generation_prompt=True,
                tokenize=True,
                enable_thinking=False,
                return_dict=True,
                return_tensors="pt",
            ).to(model.device)
            logits = model(**enc).logits[0, -1, letter_ids]
            pred = LETTERS[int(torch.argmax(logits).item())]
            correct += int(pred == item["answer_letter"])
            if i % 200 == 0 or i == len(items):
                print(f"  [{name}] {i}/{len(items)} -> running acc={100*correct/i:.2f}%")
    return {"n": len(items), "correct": correct, "accuracy_pct": round(100.0 * correct / max(1, len(items)), 2)}


def run_mcq_eval(model_path: str, out_dir: str, hf_token: str) -> dict:
    print(f"Loading model from {model_path} ...")
    tok = AutoTokenizer.from_pretrained(model_path, token=hf_token)
    model = Gemma4ForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        token=hf_token,
    ).eval()

    afr_items = load_afrimmlu()
    bel_items = load_belebele()
    print(f"Loaded AfriMMLU-hau={len(afr_items)}, Belebele-hau={len(bel_items)}")

    afr = score_mcq(model, tok, afr_items, "AfriMMLU-hau")
    bel = score_mcq(model, tok, bel_items, "Belebele-hau")

    res = {
        "model_path": model_path,
        "afrimmlu_hau": afr,
        "belebele_hau": bel,
        "baselines": {
            "untrimmed_262k": {"afrimmlu_hau": 39.20, "belebele_hau": 52.33},
            "trimmed_48k_base": {"afrimmlu_hau": 40.00, "belebele_hau": 52.78},
        },
    }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "mcq_results.json").write_text(json.dumps(res, indent=2))
    print("\n=== FINAL ACCURACY COMPARISON ===")
    print(f"  Untrimmed 262K Base : AfriMMLU-hau = 39.20% | Belebele-hau = 52.33%")
    print(f"  Trimmed 48K Base    : AfriMMLU-hau = 40.00% | Belebele-hau = 52.78%")
    print(f"  Fine-Tuned 48K SFT  : AfriMMLU-hau = {afr['accuracy_pct']:.2f}% ({afr['correct']}/{afr['n']}) | Belebele-hau = {bel['accuracy_pct']:.2f}% ({bel['correct']}/{bel['n']})")
    return res

