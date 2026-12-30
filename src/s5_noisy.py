"""Stage 5: Noisy mobile-typing augmentation on 38% of Hausa & code-switched USER turns ($0).

STRICT INVARIANT: Assistant turns are NEVER modified (verified byte-for-byte).
All digits/ages/dosages in user turns are preserved unchanged.

Usage:
  python src/s5_noisy.py
  python src/s5_noisy.py --share 0.38 --seed 42

Input:  data/04_batch/parsed_conversations.jsonl
Output: data/05_noisy/augmented_conversations.jsonl
"""
from __future__ import annotations

import argparse
import copy
import random
import re

from common import DATA, pipeline_config, read_jsonl, write_jsonl

IN_PATH = DATA / "04_batch" / "parsed_conversations.jsonl"
OUT_PATH = DATA / "05_noisy" / "augmented_conversations.jsonl"

HOOK_MAP = str.maketrans("ɓɗƙƴƁƊƘƳ", "bdkyBDKY")

SPOKEN_MERGES = [
    (r"\bme ye\b", "meye"),
    (r"\bMe ye\b", "Meye"),
    (r"\bna yi\b", "nayi"),
    (r"\bNa yi\b", "Nayi"),
    (r"\bzan yi\b", "zanyi"),
    (r"\bZan yi\b", "Zanyi"),
    (r"\bza mu\b", "zamu"),
    (r"\bZa mu\b", "Zamu"),
    (r"\bza su\b", "zasu"),
    (r"\bza ta\b", "zata"),
    (r"\bza ka\b", "zaka"),
    (r"\bza ki\b", "zaki"),
    (r"\bya ke\b", "yake"),
    (r"\bta ke\b", "take"),
    (r"\bsu ke\b", "suke"),
    (r"\bme ya sa\b", "meyasa"),
    (r"\bMe ya sa\b", "Meyasa"),
    (r"\bin yi\b", "inyi"),
    (r"\bmu yi\b", "muyi"),
    (r"\bba ya\b", "baya"),
    (r"\bba ta\b", "bata"),
    (r"\bba za\b", "baza"),
    (r"\bna ke\b", "nake"),
    (r"\bka ke\b", "kake"),
]

CLINIC_SHORTHAND = [
    (r"\bblood pressure\b", "BP"),
    (r"\btemperature\b", "temp"),
    (r"\bpregnant\b", "preg"),
    (r"\bhospital\b", "hosp"),
    (r"\bprimary health care\b", "PHC"),
    (r"\bcibiyar lafiya\b", "PHC"),
    (r"\bwatanni\b", "wata"),
    (r"\bshekara\b", "shek"),
]


def noisify_user_text(text: str, rng: random.Random) -> str:
    """Apply realistic Northern Nigerian mobile-typing shortcuts while preserving all numbers."""
    orig_nums = re.findall(r"\d+(?:\.\d+)?", text)
    out = text

    # 1. Drop hooked consonants (most common mobile keyboard habit)
    if rng.random() < 0.85:
        out = out.translate(HOOK_MAP)

    # 2. Merge common spoken Hausa word pairs
    for pat, repl in SPOKEN_MERGES:
        if rng.random() < 0.70:
            out = re.sub(pat, repl, out)

    # 3. Occasional clinic shorthand
    for pat, repl in CLINIC_SHORTHAND:
        if rng.random() < 0.30:
            out = re.sub(pat, repl, out, flags=re.I)

    # 4. Drop trailing question mark or internal commas occasionally
    if rng.random() < 0.45 and out.endswith("?"):
        out = out[:-1]
    if rng.random() < 0.35:
        out = out.replace(",", "")

    # 5. Lowercase first letter occasionally
    if rng.random() < 0.40 and out and out[0].isupper() and not out[:2].isupper():
        out = out[0].lower() + out[1:]

    out = re.sub(r"\s{2,}", " ", out).strip()
    # Safety check: never corrupt numbers/ages/doses
    if re.findall(r"\d+(?:\.\d+)?", out) != orig_nums or not out:
        return text
    return out


def augment_dataset(rows: list[dict], share: float, seed: int = 42) -> tuple[list[dict], int]:
    rng = random.Random(seed)
    out_rows = []
    n_noisy = 0
    for r in rows:
        nr = copy.deepcopy(r)
        nr["noisy_user"] = False
        if nr.get("language_track") in ("hausa", "code_switched") and rng.random() < share:
            user_idxs = [i for i, t in enumerate(nr["turns"]) if t["role"] == "user"]
            # Modify Turn 1, Turn 2, or both
            targets = user_idxs if (len(user_idxs) == 1 or rng.random() < 0.5) else [rng.choice(user_idxs)]
            changed = False
            for idx in targets:
                before = nr["turns"][idx]["content"]
                after = noisify_user_text(before, rng)
                if after != before:
                    nr["turns"][idx]["content"] = after
                    changed = True
            if changed:
                nr["noisy_user"] = True
                n_noisy += 1

        # Hard invariant check: every assistant turn is byte-identical
        for orig_t, new_t in zip(r["turns"], nr["turns"]):
            if orig_t["role"] == "assistant":
                assert orig_t["content"] == new_t["content"], "BUG: assistant turn modified!"
        out_rows.append(nr)
    return out_rows, n_noisy


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", type=float, default=pipeline_config()["noise"]["share_of_hausa_and_cs"])
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if not IN_PATH.exists():
        raise SystemExit(f"Input not found: {IN_PATH}. Run s4_run_batches.py --download first.")
    rows = list(read_jsonl(IN_PATH))
    aug, n_noisy = augment_dataset(rows, share=args.share, seed=args.seed)
    write_jsonl(OUT_PATH, aug)

    ha_cs = sum(1 for r in aug if r.get("language_track") in ("hausa", "code_switched"))
    pct = 100 * n_noisy / max(1, ha_cs)
    print(f"Augmented {n_noisy}/{ha_cs} Hausa/code-switched conversations ({pct:.1f}%). Assistant turns 100% untouched.")
    print(f"Output: {OUT_PATH}")


if __name__ == "__main__":
    main()

