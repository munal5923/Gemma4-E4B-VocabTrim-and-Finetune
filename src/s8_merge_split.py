"""Stage 8: Merge clinical + general data, verify Gemma 4 chat template, grouped 95/5 split, spot-check CSV ($0).

Usage:
  python src/s8_merge_split.py

Inputs:
  data/07_qa/kept_clinical.jsonl
  data/06_general/general_hausa.jsonl          (optional, included if present)
  data/06_general/english_replay_e4b.jsonl     (optional, from Colab notebook)
  config/tokenizer_48k/                        (optional; verifies apply_chat_template + max_seq_len)

Outputs:
  data/08_final/train.jsonl
  data/08_final/val.jsonl
  data/08_final/clinician_spotcheck_150.csv
  data/08_final/dataset_card.md
"""
from __future__ import annotations

import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from common import CONFIG, DATA, pipeline_config, prompts, read_jsonl, write_jsonl

OUT_DIR = DATA / "08_final"
TOK_DIR = CONFIG / "tokenizer_48k"


def load_tokenizer():
    if not TOK_DIR.exists() or not any(TOK_DIR.iterdir()):
        return None
    try:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(str(TOK_DIR))
    except Exception as e:  # noqa: BLE001
        print(f"WARNING: Could not load tokenizer from {TOK_DIR}: {e}")
        return None


def to_sft_record(row: dict, sys_prompt: str, domain: str) -> dict:
    messages = [{"role": "system", "content": sys_prompt}] + [
        {"role": t["role"], "content": t["content"]} for t in row["turns"]
    ]
    return {
        "messages": messages,
        "meta": {
            "conv_id": row.get("conv_id", ""),
            "section_id": row.get("section_id", row.get("conv_id", "")),
            "domain": domain,
            "book": row.get("book", ""),
            "bucket": row.get("bucket", domain),
            "language_track": row.get("language_track", "hausa"),
            "interaction_type": row.get("interaction_type", "single_turn"),
            "clinical_task": row.get("clinical_task", "general"),
            "followup_pattern": row.get("followup_pattern", "none"),
            "red_flag_case": bool(row.get("red_flag_case", False)),
            "noisy_user": bool(row.get("noisy_user", False)),
        },
    }


def grouped_split(records: list[dict], val_share: float, seed: int = 42) -> tuple[list[dict], list[dict]]:
    """Split train/val strictly grouped by section_id, stratified by bucket."""
    rng = random.Random(seed)
    by_bucket_sec: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        by_bucket_sec[r["meta"]["bucket"]][r["meta"]["section_id"]].append(r)

    train, val = [], []
    for bucket, sec_map in sorted(by_bucket_sec.items()):
        secs = list(sec_map.items())
        rng.shuffle(secs)
        total_b = sum(len(v) for _, v in secs)
        target_val = max(1, int(round(total_b * val_share))) if total_b >= 10 else 0
        val_count = 0
        for _, recs in secs:
            if val_count < target_val:
                val.extend(recs)
                val_count += len(recs)
            else:
                train.extend(recs)
    rng.shuffle(train)
    rng.shuffle(val)
    # Hard assertion: zero section_id overlap
    train_secs = {r["meta"]["section_id"] for r in train}
    val_secs = {r["meta"]["section_id"] for r in val}
    assert not (train_secs & val_secs), "BUG: section_id leaked across train and val!"
    return train, val


def export_spotcheck(records: list[dict], path: Path, n: int = 150, seed: int = 42) -> None:
    rng = random.Random(seed)
    clinical = [r for r in records if r["meta"]["domain"] == "clinical"]
    buckets = {
        "red_flag": [r for r in clinical if r["meta"]["red_flag_case"]],
        "hausa_multi": [r for r in clinical if r["meta"]["language_track"] == "hausa" and r["meta"]["interaction_type"] == "multi_turn" and not r["meta"]["red_flag_case"]],
        "hausa_single": [r for r in clinical if r["meta"]["language_track"] == "hausa" and r["meta"]["interaction_type"] == "single_turn" and not r["meta"]["red_flag_case"]],
        "noisy_or_cs": [r for r in clinical if r["meta"]["noisy_user"] or r["meta"]["language_track"] == "code_switched"],
        "english": [r for r in clinical if r["meta"]["language_track"] == "english"],
    }
    picked, seen = [], set()
    per = max(1, n // len(buckets))
    for name, pool in buckets.items():
        rng.shuffle(pool)
        for r in pool:
            cid = r["meta"]["conv_id"]
            if cid not in seen:
                picked.append((name, r))
                seen.add(cid)
            if sum(1 for k, _ in picked if k == name) >= per:
                break
    # Fill remainder from any clinical
    rest = [r for r in clinical if r["meta"]["conv_id"] not in seen]
    rng.shuffle(rest)
    for r in rest[: max(0, n - len(picked))]:
        picked.append(("extra", r))

    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["stratum", "conv_id", "book", "language_track", "interaction_type", "followup_pattern",
                    "red_flag", "noisy_user", "conversation", "clinician_ok_yes_no", "hausa_ok_1to5", "notes"])
        for stratum, r in picked:
            m = r["meta"]
            conv_txt = "\n\n".join(f"[{msg['role'].upper()}] {msg['content']}" for msg in r["messages"] if msg["role"] != "system")
            w.writerow([stratum, m["conv_id"], m["book"], m["language_track"], m["interaction_type"],
                        m["followup_pattern"], m["red_flag_case"], m["noisy_user"], conv_txt, "", "", ""])


def main() -> None:
    cfg = pipeline_config()["split"]
    p = prompts()
    clin_path = DATA / "07_qa" / "kept_clinical.jsonl"
    if not clin_path.exists():
        raise SystemExit(f"Missing {clin_path}. Run s7_qa_filter.py first.")

    records: list[dict] = []
    for r in read_jsonl(clin_path):
        records.append(to_sft_record(r, p["clinical_system"], "clinical"))

    gen_ha = DATA / "06_general" / "general_hausa.jsonl"
    if gen_ha.exists():
        for r in read_jsonl(gen_ha):
            records.append(to_sft_record(r, p["general_system"], "general_hausa"))

    gen_en = DATA / "06_general" / "english_replay_e4b.jsonl"
    if gen_en.exists():
        for r in read_jsonl(gen_en):
            records.append(to_sft_record(r, p["general_system"], "general_english"))

    # Tokenizer length & template verification
    tok = load_tokenizer()
    max_len = cfg["max_seq_len"]
    kept_recs, over_len = [], 0
    max_seen = 0
    for r in records:
        if tok is not None:
            enc = tok.apply_chat_template(r["messages"], tokenize=True, add_generation_prompt=False, enable_thinking=False)
            ids = enc["input_ids"] if isinstance(enc, dict) or hasattr(enc, "keys") else enc
            n_tok = len(ids)
        else:
            n_tok = int(sum(len(m["content"]) for m in r["messages"]) / 3.0) + 32
        max_seen = max(max_seen, n_tok)
        if n_tok > max_len:
            over_len += 1
            continue
        kept_recs.append(r)

    train, val = grouped_split(kept_recs, cfg["val_share"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Training files contain clean {"messages": [...]} + metadata
    write_jsonl(OUT_DIR / "train.jsonl", train)
    write_jsonl(OUT_DIR / "val.jsonl", val)
    export_spotcheck(kept_recs, OUT_DIR / "clinician_spotcheck_150.csv")

    domains = Counter(r["meta"]["domain"] for r in kept_recs)
    langs = Counter(r["meta"]["language_track"] for r in kept_recs)
    asst_turns = sum(sum(1 for m in r["messages"] if m["role"] == "assistant") for r in kept_recs)

    card = [
        "# Phase 2b Final SFT Dataset Card",
        "",
        f"- **Total conversations:** {len(kept_recs)} ({asst_turns} supervised assistant turns)",
        f"- **Train / Val split (grouped by `section_id`, zero overlap):** {len(train)} / {len(val)}",
        f"- **Dropped for > {max_len} tokens:** {over_len} (max seen: {max_seen} tokens)",
        f"- **Tokenizer verified:** {'YES (`config/tokenizer_48k`)' if tok else 'NO (estimated length; copy 48K tokenizer into `config/tokenizer_48k/` and re-run Stage 8)'}",
        f"- **Domains:** {dict(domains)}",
        f"- **Language tracks:** {dict(langs)}",
        "",
        "## License & Attribution",
        "- Derived from WHO clinical guidelines (CC BY-NC-SA 3.0 IGO): non-commercial, share-alike.",
        "- Intended as an offline clinical reference & Hausa patient-counseling assistant for trained CHEWs/JCHEWs (human-in-the-loop).",
    ]
    (OUT_DIR / "dataset_card.md").write_text("\n".join(card) + "\n", encoding="utf-8")
    print("\n".join(card))
    print(f"\nOutputs in {OUT_DIR}")


if __name__ == "__main__":
    main()

