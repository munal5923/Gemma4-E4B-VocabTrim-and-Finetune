"""Stage 6: Generate ~1,000 general non-health Hausa conversations via Batch API (Hydrogen LOW, ~$1.50).

Usage:
  python src/s6_general_hausa.py --build --target 1000
  python src/s6_general_hausa.py --submit --confirm-submit
  python src/s6_general_hausa.py --status
  python src/s6_general_hausa.py --download

Output:
  data/06_general/general_hausa.jsonl
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from google import genai
from google.genai import types

from common import DATA, api_key, pipeline_config, prompts, read_jsonl, write_jsonl
from cost import CallEstimate, actual_cost, ledger, record_spend

OUT_DIR = DATA / "06_general"
REQ_PATH = OUT_DIR / "general_hausa_requests.jsonl"
STATE_PATH = OUT_DIR / "job_state.json"
RAW_PATH = OUT_DIR / "general_hausa_raw_out.jsonl"
PARSED_PATH = OUT_DIR / "general_hausa.jsonl"


def general_schema() -> dict:
    return {
        "type": "object",
        "properties": {
            "conversations": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "topic": {"type": "string"},
                        "interaction_type": {"type": "string", "enum": ["single_turn", "multi_turn"]},
                        "turns": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "role": {"type": "string", "enum": ["user", "assistant"]},
                                    "content": {"type": "string"},
                                },
                                "required": ["role", "content"],
                            },
                        },
                    },
                    "required": ["topic", "interaction_type", "turns"],
                },
            }
        },
        "required": ["conversations"],
    }


def build(target: int, per_req: int) -> None:
    cfg = pipeline_config()
    mcfg = cfg["models"]["general_hausa"]
    model, lvl = mcfg["model"], mcfg["thinking_level"]
    topics = prompts()["general_topic_families"]
    tmpl = prompts()["general_hausa"]
    schema = general_schema()

    n_reqs = max(1, (target + per_req - 1) // per_req)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lines = []
    for i in range(n_reqs):
        topic = topics[i % len(topics)]
        p = tmpl.format(n=per_req, topic_family=topic) + f"\n(Batch seed #{i + 1}: make every scenario fresh and distinct.)"
        lines.append({
            "key": f"gen_ha_{i:04d}",
            "request": {
                "contents": [{"role": "user", "parts": [{"text": p}]}],
                "generationConfig": {
                    "responseMimeType": "application/json",
                    "responseJsonSchema": schema,
                    "thinkingConfig": {"thinkingLevel": lvl},
                    "temperature": 1.0,
                    "maxOutputTokens": 16000,
                },
            },
        })

    with open(REQ_PATH, "w", encoding="utf-8") as f:
        for ln in lines:
            f.write(json.dumps(ln, ensure_ascii=False) + "\n")

    # Estimate: ~300 input + ~2500 output + ~600 thinking per 10-conversation batch
    est = CallEstimate(model, lvl, 300, 250 * per_req, 600).cost(batch=True) * n_reqs
    spent = ledger()["total_usd"]
    total_cap = cfg["budget"]["total_usd"]
    print(f"Built {n_reqs} requests ({n_reqs * per_req} target convs) on {model}/{lvl}.")
    print(f"Projected Batch cost: ~${est:.2f} | Spent so far: ${spent:.2f} | Budget cap: ${total_cap:.2f}")
    if spent + est > total_cap:
        raise SystemExit(f"BLOCKED: Would exceed total budget ${total_cap:.2f}.")
    print(f"To submit: python src/s6_general_hausa.py --submit --confirm-submit")


def submit(client: genai.Client, confirm: bool) -> None:
    if not REQ_PATH.exists():
        raise SystemExit("Run --build first.")
    if STATE_PATH.exists():
        st = json.loads(STATE_PATH.read_text())
        if st.get("state") not in ("JOB_STATE_FAILED", "JOB_STATE_CANCELLED"):
            raise SystemExit(f"Job already exists: {st['name']} ({st.get('state')})")
    if not confirm:
        print("Re-run with --submit --confirm-submit to launch the paid Batch job.")
        return
    mcfg = pipeline_config()["models"]["general_hausa"]
    uploaded = client.files.upload(
        file=str(REQ_PATH),
        config=types.UploadFileConfig(display_name="general_hausa", mime_type="jsonl"),
    )
    job = client.batches.create(model=mcfg["model"], src=uploaded.name, config={"display_name": "general_hausa"})
    st = {"name": job.name, "model": mcfg["model"], "state": str(job.state), "downloaded": False, "created_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    STATE_PATH.write_text(json.dumps(st, indent=2))
    print(f"Submitted {job.name} ({job.state})")


def status(client: genai.Client) -> dict:
    if not STATE_PATH.exists():
        raise SystemExit("No general_hausa batch job yet.")
    st = json.loads(STATE_PATH.read_text())
    job = client.batches.get(name=st["name"])
    st["state"] = getattr(job.state, "name", str(job.state))
    STATE_PATH.write_text(json.dumps(st, indent=2))
    print(f"general_hausa | {st['state']} | downloaded={st['downloaded']}")
    return st


def download(client: genai.Client) -> None:
    st = status(client)
    if st["state"] not in ("JOB_STATE_SUCCEEDED", "JOB_STATE_PARTIALLY_SUCCEEDED"):
        print("Not finished yet.")
        return
    if not st["downloaded"]:
        job = client.batches.get(name=st["name"])
        raw = client.files.download(file=job.dest.file_name)
        RAW_PATH.write_bytes(raw)
        usd = 0.0
        for ln in raw.decode("utf-8").splitlines():
            if ln.strip():
                u = (json.loads(ln).get("response") or {}).get("usageMetadata") or {}
                if u:
                    usd += actual_cost(st["model"], u, batch=True)
        record_spend("batch:general_hausa", usd, "batch")
        st["downloaded"] = True
        st["actual_usd"] = round(usd, 4)
        STATE_PATH.write_text(json.dumps(st, indent=2))
        print(f"Downloaded {RAW_PATH.name} | Actual cost: ${usd:.3f}")

    kept = []
    for obj in read_jsonl(RAW_PATH):
        cands = (obj.get("response") or {}).get("candidates") or []
        if not cands:
            continue
        parts = (cands[0].get("content") or {}).get("parts") or []
        txt = "".join(p.get("text", "") for p in parts if "text" in p and not p.get("thought"))
        try:
            data = json.loads(txt)
        except Exception:  # noqa: BLE001
            continue
        for i, c in enumerate(data.get("conversations", [])):
            turns = c.get("turns") or []
            if len(turns) not in (2, 4, 6):
                continue
            if any(t.get("role") != ("user" if j % 2 == 0 else "assistant") or not (t.get("content") or "").strip()
                   for j, t in enumerate(turns)):
                continue
            kept.append({
                "conv_id": f"{obj.get('key', 'g')}__i{i}",
                "section_id": f"gen_ha__{obj.get('key', 'g')}",
                "domain": "general_hausa",
                "language_track": "hausa",
                "interaction_type": "single_turn" if len(turns) == 2 else "multi_turn",
                "clinical_task": "general",
                "followup_pattern": "none",
                "red_flag_case": False,
                "turns": [{"role": t["role"], "content": t["content"].strip()} for t in turns],
            })
    write_jsonl(PARSED_PATH, kept)
    print(f"Parsed {len(kept)} valid general Hausa conversations -> {PARSED_PATH}")


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--build", action="store_true")
    g.add_argument("--submit", action="store_true")
    g.add_argument("--status", action="store_true")
    g.add_argument("--download", action="store_true")
    ap.add_argument("--target", type=int, default=1000)
    ap.add_argument("--per-req", type=int, default=10)
    ap.add_argument("--confirm-submit", action="store_true")
    args = ap.parse_args()
    if args.build:
        build(args.target, args.per_req)
        return
    client = genai.Client(api_key=api_key())
    if args.submit:
        submit(client, args.confirm_submit)
    elif args.status:
        status(client)
    elif args.download:
        download(client)


if __name__ == "__main__":
    main()

