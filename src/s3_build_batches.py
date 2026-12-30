"""Stage 4a: Build Gemini Batch API JSONL files + pre-flight cost gate ($0).

Usage:
  python src/s3_build_batches.py --pass 1            # all selected chunks
  python src/s3_build_batches.py --pass 2            # usable chunks from Pass 1 (new scenarios)
  python src/s3_build_batches.py --pass 3            # top densest usable chunks from Pass 1+2
  python src/s3_build_batches.py --retry-failed      # rebuild only failed keys from data/04_batch/failed_keys.jsonl

Outputs:
  data/04_batch/requests/pass<N>_<model>_<lvl>.jsonl
  data/04_batch/requests/pass<N>_manifest.json
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from common import DATA, build_teacher_prompt, language_hint, pipeline_config, read_jsonl
from cost import CallEstimate, ledger, measured_tokens
from schemas import gemini_response_schema

REQ_DIR = DATA / "04_batch" / "requests"
PARSED = DATA / "04_batch" / "parsed_conversations.jsonl"
FAILED = DATA / "04_batch" / "failed_keys.jsonl"


def make_batch_line(key: str, prompt: str, thinking_level: str, schema: dict) -> dict:
    return {
        "key": key,
        "request": {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "responseMimeType": "application/json",
                "responseJsonSchema": schema,
                "thinkingConfig": {"thinkingLevel": thinking_level},
                "temperature": 1.0,
                "maxOutputTokens": 16000,
            },
        },
    }


def conservative_estimate(model: str, thinking_level: str, n_calls: int, avg_prompt_chars: float) -> float:
    """Estimate batch cost using measured bake-off tokens, floored conservatively for non-skipped chunks."""
    mc = measured_tokens().get(f"{model}|{thinking_level}", {})
    est_in = max(mc.get("input", 4000), int(avg_prompt_chars / 3.2))
    # Bake-off LOW avg output (626) included skipped chunks; floor at 1300 for active chunks.
    est_out = max(mc.get("output", 1400), 1300 if thinking_level == "LOW" else 1700)
    est_think = max(mc.get("thinking", 800), 800 if thinking_level == "LOW" else 4000)
    per_call = CallEstimate(model, thinking_level, est_in, est_out, est_think).cost(batch=True)
    return per_call * n_calls


def load_already_covered() -> tuple[set[str], dict[str, list[str]]]:
    """Return (usable_chunk_ids, chunk_id -> list of short user-turn summaries from prior passes)."""
    usable: set[str] = set()
    covered: dict[str, list[str]] = defaultdict(list)
    if not PARSED.exists():
        return usable, covered
    for row in read_jsonl(PARSED):
        cid = row["chunk_id"]
        usable.add(cid)
        u0 = row["turns"][0]["content"].strip().replace("\n", " ")[:110]
        covered[cid].append(f"[{row['language_track']}/{row['clinical_task']}] {u0}")
    return usable, covered


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pass", dest="pass_num", type=int, choices=[1, 2, 3, 4], default=None)
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--max-chunks", type=int, default=None, help="optional cap on number of chunks")
    ap.add_argument("--override-cap", action="store_true", help="ignore $19 hard stop (not recommended)")
    args = ap.parse_args()

    if not args.pass_num and not args.retry_failed:
        raise SystemExit("Specify --pass {1,2,3} or --retry-failed")

    cfg = pipeline_config()
    chunks = [c for c in read_jsonl(DATA / "02_chunks" / "chunks.jsonl") if c.get("selected")]
    by_id = {c["chunk_id"]: c for c in chunks}
    schema = gemini_response_schema()
    REQ_DIR.mkdir(parents=True, exist_ok=True)

    if args.retry_failed:
        if not FAILED.exists():
            raise SystemExit(f"No failed keys file at {FAILED}")
        failed_rows = list(read_jsonl(FAILED))
        if not failed_rows:
            print("No failed keys to retry.")
            return
        usable, covered = load_already_covered()
        model = cfg["models"]["tier2"]["model"]
        lvl = cfg["models"]["tier2"]["thinking_level"]
        label = "retry_failed"
        items_to_build = []
        for idx, fr in enumerate(failed_rows):
            cid = fr["chunk_id"]
            if cid not in by_id:
                continue
            pnum = fr.get("pass_num", 1)
            key = f"{cid}__p{pnum}_retry"
            cov = covered.get(cid) if pnum > 1 else None
            items_to_build.append((key, by_id[cid], language_hint(idx + pnum), cov))
    else:
        pnum = args.pass_num
        usable, covered = load_already_covered()
        if pnum == 1:
            mcfg = cfg["models"]["tier2"]
            selected = chunks
        elif pnum == 2:
            if not usable:
                raise SystemExit(f"Pass 2 requires completed Pass 1 output at {PARSED}")
            mcfg = cfg["models"]["second_pass"]
            selected = [c for c in chunks if c["chunk_id"] in usable]
            cap_n = cfg.get("plan_option_1", {}).get("pass2_chunks")
            if cap_n and len(selected) > cap_n:
                selected = sorted(selected, key=lambda c: -c["density"])[:cap_n]
        elif pnum == 3:
            if not usable:
                raise SystemExit(f"Pass 3 requires completed Pass 1+2 output at {PARSED}")
            mcfg = cfg["models"]["second_pass"]
            cap_n = cfg.get("plan_option_1", {}).get("pass3_dense_chunks", 350)
            selected = sorted((c for c in chunks if c["chunk_id"] in usable), key=lambda c: -c["density"])[:cap_n]
        else:
            # Pass 4: prioritize usable chunks that have fewest generated conversations so far (e.g. NCD/PEN, Malaria,
            # and the ~172 usable chunks not in Pass 3), then densest remaining chunks.
            if not usable:
                raise SystemExit(f"Pass 4 requires completed Pass 1–3 output at {PARSED}")
            mcfg = cfg["models"]["second_pass"]
            selected = sorted(
                (c for c in chunks if c["chunk_id"] in usable),
                key=lambda c: (len(covered.get(c["chunk_id"], [])), -c["density"]),
            )
            cap_n = cfg.get("plan_option_1", {}).get("pass4_chunks", 300)
            selected = selected[:cap_n]

        if args.max_chunks:
            selected = selected[: args.max_chunks]
        model, lvl = mcfg["model"], mcfg["thinking_level"]
        label = f"pass{pnum}_{model}_{lvl}"
        items_to_build = []
        for idx, c in enumerate(selected):
            key = f"{c['chunk_id']}__p{pnum}"
            # Shift language hint index per pass so Pass 2/3 explore different language tracks
            hint = language_hint(idx + (pnum - 1) * 2)
            cov = covered.get(c["chunk_id"]) if pnum > 1 else None
            items_to_build.append((key, c, hint, cov))

    if not items_to_build:
        raise SystemExit("0 chunks selected to build.")

    lines = []
    prompt_chars = 0
    for key, chunk, hint, cov in items_to_build:
        prompt = build_teacher_prompt(chunk, hint, already_covered=cov)
        prompt_chars += len(prompt)
        lines.append(make_batch_line(key, prompt, lvl, schema))

    avg_chars = prompt_chars / len(lines)
    proj = conservative_estimate(model, lvl, len(lines), avg_chars)
    spent_so_far = ledger()["total_usd"]
    hard_stop = cfg["budget"]["generation_hard_stop_usd"]
    projected_total = spent_so_far + proj

    print(f"\n=== BATCH PRE-FLIGHT: {label} ===")
    print(f"  Model / thinking : {model} / {lvl}")
    print(f"  Requests         : {len(lines)}")
    print(f"  Avg prompt chars : {avg_chars:.0f}")
    print(f"  Projected cost   : ${proj:.2f} (Batch 50% off, conservative non-skip floor)")
    print(f"  Spent so far     : ${spent_so_far:.2f}")
    print(f"  Projected total  : ${projected_total:.2f} / ${hard_stop:.2f} hard stop")

    if projected_total > hard_stop and not args.override_cap:
        raise SystemExit(
            f"BLOCKED: Projected cumulative spend ${projected_total:.2f} exceeds hard stop ${hard_stop:.2f}. "
            "Reduce --max-chunks or adjust pipeline_config.yaml."
        )

    out_path = REQ_DIR / f"{label}.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for ln in lines:
            f.write(json.dumps(ln, ensure_ascii=False) + "\n")

    manifest = {
        "label": label,
        "model": model,
        "thinking_level": lvl,
        "pass_num": args.pass_num or 0,
        "n_requests": len(lines),
        "projected_usd": round(proj, 3),
        "jsonl_path": str(out_path),
    }
    (REQ_DIR / f"{label}_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\nWrote {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")
    print(f"To submit: python src/s4_run_batches.py --submit {out_path} --confirm-submit")


if __name__ == "__main__":
    main()

