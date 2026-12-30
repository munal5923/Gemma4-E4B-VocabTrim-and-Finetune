"""Stage 3: 15-chunk teacher bake-off (synchronous, standard pricing, ~$0.50).

Usage:
  .venv/bin/python src/s2_bakeoff.py --smoke          # ~$0.01 connectivity/schema check, no PDFs needed
  .venv/bin/python src/s2_bakeoff.py --dry-run        # pick 15 chunks + show projected cost, no calls
  .venv/bin/python src/s2_bakeoff.py --run            # real bake-off

Outputs (data/03_bakeoff/):
  selected_chunks.jsonl, raw/<model>__<chunk_id>.json, bakeoff_review.csv (utf-8-sig),
  measured_costs.json (avg tokens per model|thinking -> feeds cost.py), summary.md
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from collections import defaultdict
from pathlib import Path

from google import genai
from google.genai import types
from tenacity import retry, stop_after_attempt, wait_exponential

from common import DATA, api_key, build_teacher_prompt, language_hint, pipeline_config, prompts, read_jsonl
from cost import actual_cost, estimate_call, record_spend
from schemas import gemini_response_schema, parse_extraction, word_count

OUT = DATA / "03_bakeoff"
HARD_CAP_USD = 2.00  # bake-off must never exceed this (projection is deliberately pessimistic)

# (book_slug prefix, tier, count) -> 5 tier1 + 8 tier2, spread across books
PICK_PLAN = [
    ("hospital_care", "tier1", 1), ("hospital_care", "tier2", 1),
    ("integrated_management", "tier1", 1), ("integrated_management", "tier2", 1),
    ("who_recommendations_on_maternal", "tier1", 1), ("who_recommendations_on_maternal", "tier2", 1),
    ("who_guidelines_for_malaria", "tier1", 2), ("who_guidelines_for_malaria", "tier2", 2),
    ("noncommunicable", "tier2", 1), ("guidelines_for_primary", "tier2", 1),
]


def make_config(thinking_level: str) -> types.GenerateContentConfig:
    return types.GenerateContentConfig(
        system_instruction=None,
        response_mime_type="application/json",
        response_json_schema=gemini_response_schema(),
        thinking_config=types.ThinkingConfig(thinking_level=thinking_level),
        temperature=1.0,
        max_output_tokens=16000,
    )


@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=4, max=60))
def call(client: genai.Client, model: str, prompt: str, thinking_level: str):
    return client.models.generate_content(model=model, contents=prompt, config=make_config(thinking_level))


def usage_dict(resp) -> dict:
    u = resp.usage_metadata
    return {
        "prompt_token_count": u.prompt_token_count or 0,
        "candidates_token_count": u.candidates_token_count or 0,
        "thoughts_token_count": getattr(u, "thoughts_token_count", 0) or 0,
    }


def pick_chunks(n: int = 15) -> list[dict]:
    chunks = list(read_jsonl(DATA / "02_chunks" / "chunks.jsonl"))
    sel = [c for c in chunks if c.get("selected")]
    unsel = [c for c in chunks if not c.get("selected")]
    rng = random.Random(42)
    picked: list[dict] = []
    for prefix, tier, k in PICK_PLAN:
        pool = [c for c in sel if c["book_slug"].startswith(prefix) and c["tier"] == tier
                and c not in picked and c["density"] >= 5]
        if len(pool) < k:  # fall back to any tier from that book
            pool = [c for c in sel if c["book_slug"].startswith(prefix) and c not in picked]
        picked += rng.sample(pool, min(k, len(pool)))
    # 2 weak controls from two different books (lowest density) to test skipping
    weak, books_used = [], set()
    for c in sorted(unsel or sel, key=lambda c: c["density"]):
        if c not in picked and c["book_slug"] not in books_used:
            weak.append(dict(c, bakeoff_role="weak_control"))
            books_used.add(c["book_slug"])
        if len(weak) == 2:
            break
    return (picked + weak)[:n]


def smoke(client: genai.Client) -> None:
    chunk = {
        "book": "Smoke test", "section_title": "ORS", "page_range": "1",
        "text": "Plan A: Treat diarrhoea at home. Give extra fluid (ORS after each loose stool), give zinc "
                "for 10-14 days, continue feeding, and advise the mother when to return immediately: child "
                "not able to drink or breastfeed, becomes sicker, develops fever, or blood in stool.",
    }
    prompt = build_teacher_prompt(chunk, language_hint(0))
    for model in pipeline_config()["models"]["bakeoff"]:
        t = time.time()
        try:
            resp = call(client, model, prompt, "LOW")
            u = usage_dict(resp)
            res, errs = parse_extraction(resp.text)
            cost = actual_cost(model, u, batch=False)
            record_spend(f"smoke:{model}", cost, "smoke")
            print(f"{model:20s} ok {time.time()-t:5.1f}s usage={u} cost=${cost:.4f} "
                  f"items={len(res.items) if res else 'PARSE_FAIL'} errs={errs[:2]}")
            if res and res.items:
                print("   sample:", res.items[0].turns[-1].content[:300].replace("\n", " | "))
        except Exception as e:  # noqa: BLE001
            print(f"{model:20s} FAILED: {str(e)[:300]}")


def run(client: genai.Client, chunks: list[dict], dry: bool) -> None:
    models = pipeline_config()["models"]["bakeoff"]
    jobs = []
    for i, c in enumerate(chunks):
        level = "MEDIUM" if c["tier"] == "tier1" else "LOW"
        for m in models:
            jobs.append((c, m, level, language_hint(i)))
    proj = sum(estimate_call(m, lvl).cost(batch=False) for _, m, lvl, _ in jobs)
    print(f"{len(chunks)} chunks x {len(models)} models = {len(jobs)} calls; projected ${proj:.2f}")
    if dry:
        for c in chunks:
            print(f"  {c['chunk_id']:50s} {c['bucket']:16s} {c['tier']} dens={c['density']} "
                  f"{c.get('bakeoff_role','')}")
        return
    if proj > HARD_CAP_USD:
        raise SystemExit(f"Projected ${proj:.2f} exceeds bake-off cap ${HARD_CAP_USD}")

    (OUT / "raw").mkdir(parents=True, exist_ok=True)
    rows, spent = [], 0.0
    agg = defaultdict(lambda: defaultdict(list))
    for c, m, lvl, hint in jobs:
        raw_path = OUT / "raw" / f"{m}__{c['chunk_id']}.json"
        if raw_path.exists():
            rec = json.loads(raw_path.read_text())
        else:
            prompt = build_teacher_prompt(c, hint)
            t = time.time()
            try:
                resp = call(client, m, prompt, lvl)
                rec = {"text": resp.text, "usage": usage_dict(resp), "latency": round(time.time() - t, 1)}
            except Exception as e:  # noqa: BLE001
                rec = {"text": None, "error": str(e)[:500], "usage": {}, "latency": None}
            raw_path.write_text(json.dumps(rec, ensure_ascii=False))
            if rec["usage"]:
                cost = actual_cost(m, rec["usage"], batch=False)
                spent += cost
                record_spend(f"bakeoff:{m}:{c['chunk_id']}", cost, "bakeoff")
            if spent > HARD_CAP_USD:
                print("Bake-off cap reached; stopping.")
                break
        u = rec.get("usage", {})
        if u:
            key = f"{m}|{lvl}"
            agg[key]["input"].append(u["prompt_token_count"])
            agg[key]["output"].append(u["candidates_token_count"])
            agg[key]["thinking"].append(u["thoughts_token_count"])
        res, errs = (parse_extraction(rec["text"]) if rec.get("text") else (None, [rec.get("error", "")]))
        n_items = len(res.items) if res else 0
        if res and res.items:
            for j, it in enumerate(res.items):
                rows.append({
                    "chunk_id": c["chunk_id"], "book": c["book"], "tier": c["tier"],
                    "role": c.get("bakeoff_role", ""), "model": m, "thinking": lvl,
                    "n_items": n_items, "item": j, "language_track": it.language_track,
                    "interaction_type": it.interaction_type, "clinical_task": it.clinical_task,
                    "followup_pattern": it.followup_pattern, "red_flag": it.red_flag_case,
                    "glossed": ", ".join(it.inline_glossed_terms),
                    "assistant_words": " / ".join(str(word_count(a)) for a in it.assistant_turns()),
                    "conversation": "\n\n".join(f"[{t.role.upper()}] {t.content}" for t in it.turns),
                    "errors": "; ".join(errs), "excerpt": c["text"][:1500],
                    "score_hausa_1to5": "", "score_clinical_1to5": "", "score_followup_1to5": "", "notes": "",
                })
        else:
            rows.append({
                "chunk_id": c["chunk_id"], "book": c["book"], "tier": c["tier"],
                "role": c.get("bakeoff_role", ""), "model": m, "thinking": lvl, "n_items": 0,
                "conversation": f"SKIPPED: {res.skip_reason if res else 'PARSE/CALL FAIL'}",
                "errors": "; ".join(errs), "excerpt": c["text"][:1500],
            })

    fields = ["chunk_id", "book", "tier", "role", "model", "thinking", "n_items", "item", "language_track",
              "interaction_type", "clinical_task", "followup_pattern", "red_flag", "glossed",
              "assistant_words", "conversation", "errors", "score_hausa_1to5", "score_clinical_1to5",
              "score_followup_1to5", "notes", "excerpt"]
    with open(OUT / "bakeoff_review.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    measured = {k: {kk: int(sum(v) / len(v)) for kk, v in d.items()} for k, d in agg.items()}
    (OUT / "measured_costs.json").write_text(json.dumps(measured, indent=2))
    print(f"Spent ${spent:.3f}. Review: {OUT/'bakeoff_review.csv'}")
    print("Measured avg tokens:", json.dumps(measured, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--smoke", action="store_true")
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--run", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    client = genai.Client(api_key=api_key())
    if args.smoke:
        smoke(client)
        return
    sel_path = OUT / "selected_chunks.jsonl"
    if sel_path.exists():
        chunks = list(read_jsonl(sel_path))
    else:
        chunks = pick_chunks()
        from common import write_jsonl
        write_jsonl(sel_path, chunks)
    run(client, chunks, dry=args.dry_run)


if __name__ == "__main__":
    main()

