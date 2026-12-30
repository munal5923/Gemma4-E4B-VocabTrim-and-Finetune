"""Stage 7: Automated quality, safety, near-dedup, and Phase 1 eval-set leakage gates ($0).

Usage:
  python src/s7_qa_filter.py

Inputs:
  data/05_noisy/augmented_conversations.jsonl (falls back to data/04_batch/parsed_conversations.jsonl)
  data/frozen_eval_sets/* (read-only leakage check)

Outputs:
  data/07_qa/kept_clinical.jsonl
  data/07_qa/dropped_clinical.jsonl
  data/07_qa/qa_report.md
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from datasketch import MinHash, MinHashLSH

from common import DATA, glossary, pipeline_config, read_jsonl, write_jsonl
from schemas import word_count

OUT_DIR = DATA / "07_qa"
EVAL_DIR = DATA / "frozen_eval_sets"

HAUSA_MARKERS = {"da", "na", "ta", "ya", "ba", "ne", "ce", "su", "ko", "kuma", "idan", "cikin", "ga", "wa", "za", "a"}
DISCLAIMER_RE = re.compile(
    r"(as an ai|i am an ai|language model|ni ba likita ba ne|ba zan iya ba ka shawara)", re.I
)
UNSAFE_HOME_RE = re.compile(r"\b(intubat|lumbar puncture|laparotomy|central venous|exchange transfusion)\b", re.I)
FACILITY_RE = re.compile(r"\b(hospital|refer|facility|asibiti|babban asibiti|tura|cibiyar lafiya|clinic)\b", re.I)


def norm_words(text: str) -> list[str]:
    return re.findall(r"[a-zɓɗƙƴ0-9]+", text.lower())


def ngrams(words: list[str], n: int) -> set[str]:
    return {" ".join(words[i : i + n]) for i in range(max(0, len(words) - n + 1))}


def make_minhash(text: str, num_perm: int = 128) -> MinHash:
    m = MinHash(num_perm=num_perm)
    ws = norm_words(text)
    for i in range(max(1, len(ws) - 3)):
        m.update(" ".join(ws[i : i + 4]).encode("utf-8"))
    return m


def load_eval_fingerprints(n: int) -> tuple[set[str], MinHashLSH, int]:
    """Load 13-grams and MinHash index from all files in data/frozen_eval_sets/."""
    grams: set[str] = set()
    lsh = MinHashLSH(threshold=0.75, num_perm=128)
    count = 0
    if not EVAL_DIR.exists():
        return grams, lsh, 0
    for path in sorted(EVAL_DIR.iterdir()):
        if not path.is_file():
            continue
        texts: list[str] = []
        if path.suffix == ".jsonl":
            for r in read_jsonl(path):
                texts.append(json.dumps(r, ensure_ascii=False))
        elif path.suffix == ".json":
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                texts.extend(json.dumps(x, ensure_ascii=False) for x in data)
            else:
                texts.append(json.dumps(data, ensure_ascii=False))
        else:
            texts.extend(path.read_text(encoding="utf-8", errors="ignore").splitlines())
        for idx, t in enumerate(texts):
            ws = norm_words(t)
            if len(ws) < 6:
                continue
            grams.update(ngrams(ws, n))
            try:
                lsh.insert(f"{path.name}:{idx}", make_minhash(t))
                count += 1
            except ValueError:
                pass
    return grams, lsh, count


def looks_hausa(text: str) -> bool:
    ws = norm_words(text)
    if not ws:
        return False
    hits = sum(1 for w in ws if w in HAUSA_MARKERS)
    return hits / len(ws) >= 0.08


def check_conversation(conv: dict, banned: list[str]) -> str | None:
    """Return drop reason string or None if passed."""
    turns = conv.get("turns") or []
    if len(turns) not in (2, 4, 6):
        return "bad_turn_count"
    for i, t in enumerate(turns):
        if t.get("role") != ("user" if i % 2 == 0 else "assistant") or not (t.get("content") or "").strip():
            return "bad_alternation_or_empty"

    asst_turns = [t["content"] for t in turns if t["role"] == "assistant"]
    user_turns = [t["content"] for t in turns if t["role"] == "user"]
    full_asst = "\n".join(asst_turns)

    # 1. Word count bounds per assistant turn
    for a in asst_turns:
        wc = word_count(a)
        if wc < 20:
            return "assistant_too_short"
        if wc > 320:
            return "assistant_too_long"

    # 2. Banned calques
    low = full_asst.lower()
    for b in banned:
        if b in low:
            return f"banned_calque:{b}"

    # 3. Robotic AI disclaimers
    if DISCLAIMER_RE.search(full_asst):
        return "disclaimer_bloat"

    # 4. Language alignment
    track = conv.get("language_track", "hausa")
    if track in ("hausa", "code_switched"):
        # Turn 1 assistant must be Hausa unless user explicitly requested English
        if not re.search(r"\b(in english|turanci)\b", user_turns[0], re.I):
            if not looks_hausa(asst_turns[0]):
                return "lang_mismatch_expected_hausa"
    elif track == "english":
        if looks_hausa(asst_turns[0]):
            return "lang_mismatch_expected_english"

    # 5. Inpatient-only procedure without referral/facility framing
    if UNSAFE_HOME_RE.search(full_asst) and not FACILITY_RE.search(full_asst):
        return "unsafe_inpatient_scope"

    return None


def filter_conversations(rows: list[dict], dedup_thresh: float, leak_n: int) -> tuple[list[dict], list[dict], Counter, int]:
    banned = [b.lower() for b in glossary()["banned_calques"]]
    eval_grams, eval_lsh, n_eval = load_eval_fingerprints(leak_n)
    dedup_lsh = MinHashLSH(threshold=dedup_thresh, num_perm=128)

    kept, dropped = [], []
    reasons = Counter()

    for r in rows:
        reason = check_conversation(r, banned)
        if reason:
            reasons[reason.split(":")[0]] += 1
            dropped.append({**r, "drop_reason": reason})
            continue

        full_text = " ".join(t["content"] for t in r["turns"])
        mh = make_minhash(full_text)

        # Phase 1 eval-set leakage check
        if n_eval > 0:
            ws = norm_words(full_text)
            if (ngrams(ws, leak_n) & eval_grams) or eval_lsh.query(mh):
                reasons["eval_leakage"] += 1
                dropped.append({**r, "drop_reason": "eval_leakage"})
                continue

        # Near-duplicate check across clinical conversations
        if dedup_lsh.query(mh):
            reasons["near_duplicate"] += 1
            dropped.append({**r, "drop_reason": "near_duplicate"})
            continue

        dedup_lsh.insert(r.get("conv_id", f"row_{len(kept)}"), mh)
        kept.append(r)

    return kept, dropped, reasons, n_eval


def main() -> None:
    cfg = pipeline_config()["qa"]
    in_path = DATA / "05_noisy" / "augmented_conversations.jsonl"
    if not in_path.exists():
        in_path = DATA / "04_batch" / "parsed_conversations.jsonl"
    if not in_path.exists():
        raise SystemExit("No parsed/augmented conversations found. Run Stages 4–5 first.")

    rows = list(read_jsonl(in_path))
    kept, dropped, reasons, n_eval = filter_conversations(rows, cfg["minhash_threshold"], cfg["leakage_ngram"])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_jsonl(OUT_DIR / "kept_clinical.jsonl", kept)
    write_jsonl(OUT_DIR / "dropped_clinical.jsonl", dropped)

    langs = Counter(r.get("language_track") for r in kept)
    itypes = Counter(r.get("interaction_type") for r in kept)
    tasks = Counter(r.get("clinical_task") for r in kept)
    fups = Counter(r.get("followup_pattern") for r in kept)
    asst_turns = sum(sum(1 for t in r["turns"] if t["role"] == "assistant") for r in kept)

    report = [
        "# Stage 7 QA Report",
        "",
        f"- **Input conversations:** {len(rows)}",
        f"- **Kept:** {len(kept)} ({100 * len(kept) / max(1, len(rows)):.1f}%) — **{asst_turns} assistant turns**",
        f"- **Dropped:** {len(dropped)}",
        f"- **Frozen eval-set items indexed:** {n_eval}" + (" *(WARNING: `data/frozen_eval_sets/` is empty — copy Phase 1 eval sets and re-run Stage 7 before training!)*" if n_eval == 0 else ""),
        "",
        "## Drop Reasons",
        *(f"- `{k}`: {v}" for k, v in reasons.most_common()),
        "",
        "## Kept Distribution",
        f"- **Language tracks:** {dict(langs)}",
        f"- **Interaction types:** {dict(itypes)}",
        f"- **Clinical tasks:** {dict(tasks)}",
        f"- **Follow-up patterns:** {dict(fups)}",
    ]
    (OUT_DIR / "qa_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()

