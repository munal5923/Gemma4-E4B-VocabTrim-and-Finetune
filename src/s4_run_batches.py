"""Stage 4b: Submit, poll, download, and parse Gemini Batch API jobs (resumable).

Usage:
  python src/s4_run_batches.py --submit data/04_batch/requests/pass1_...jsonl --confirm-submit
  python src/s4_run_batches.py --status
  python src/s4_run_batches.py --poll --interval 60
  python src/s4_run_batches.py --download
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from google import genai
from google.genai import types

from common import DATA, api_key, read_jsonl, write_jsonl
from cost import actual_cost, record_spend
from schemas import parse_extraction

BATCH_DIR = DATA / "04_batch"
STATE_PATH = BATCH_DIR / "job_state.json"
RAW_DIR = BATCH_DIR / "raw"
PARSED_PATH = BATCH_DIR / "parsed_conversations.jsonl"
FAILED_PATH = BATCH_DIR / "failed_keys.jsonl"

DONE_STATES = {"JOB_STATE_SUCCEEDED", "JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED", "JOB_STATE_PARTIALLY_SUCCEEDED"}


def load_state() -> dict:
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text())
    return {"jobs": []}


def save_state(st: dict) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(st, indent=2))


def submit(client: genai.Client, jsonl_path: Path, confirm: bool) -> None:
    if not jsonl_path.exists():
        raise SystemExit(f"File not found: {jsonl_path}")
    manifest_path = jsonl_path.with_name(jsonl_path.stem + "_manifest.json")
    if not manifest_path.exists():
        raise SystemExit(f"Manifest not found: {manifest_path}. Build via s3_build_batches.py first.")
    manifest = json.loads(manifest_path.read_text())

    st = load_state()
    for j in st["jobs"]:
        if j["label"] == manifest["label"] and j.get("state") not in ("JOB_STATE_FAILED", "JOB_STATE_CANCELLED"):
            raise SystemExit(f"Job '{manifest['label']}' already exists ({j['name']}, state={j.get('state')}).")

    if not confirm:
        print(f"DRY CHECK: Would submit {manifest['label']} ({manifest['n_requests']} reqs, ~${manifest['projected_usd']:.2f}).")
        print("Re-run with --confirm-submit to upload and create the paid Batch job.")
        return

    print(f"Uploading {jsonl_path.name} ({manifest['n_requests']} requests)...")
    uploaded = client.files.upload(
        file=str(jsonl_path),
        config=types.UploadFileConfig(display_name=manifest["label"], mime_type="jsonl"),
    )
    print(f"Uploaded: {uploaded.name}. Creating batch job on {manifest['model']}...")
    job = client.batches.create(
        model=manifest["model"],
        src=uploaded.name,
        config={"display_name": manifest["label"]},
    )
    rec = {
        "label": manifest["label"],
        "name": job.name,
        "model": manifest["model"],
        "thinking_level": manifest["thinking_level"],
        "pass_num": manifest.get("pass_num", 1),
        "n_requests": manifest["n_requests"],
        "uploaded_file": uploaded.name,
        "state": str(job.state),
        "downloaded": False,
        "output_file": None,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    st["jobs"].append(rec)
    save_state(st)
    print(f"Submitted! Job name: {job.name} | State: {job.state}")
    print("Check progress anytime: python src/s4_run_batches.py --status")


def refresh_status(client: genai.Client) -> tuple[dict, bool]:
    st = load_state()
    if not st["jobs"]:
        print("No batch jobs recorded yet.")
        return st, True
    all_done = True
    for j in st["jobs"]:
        job = client.batches.get(name=j["name"])
        j["state"] = getattr(job.state, "name", str(job.state))
        stats = getattr(job, "completion_stats", None)
        stats_s = ""
        if stats:
            s_ok = getattr(stats, "successful_count", None)
            s_fail = getattr(stats, "failed_count", None)
            stats_s = f" ok={s_ok} fail={s_fail}"
        if j["state"] not in DONE_STATES:
            all_done = False
        print(f"  {j['label']:34s} | {j['state']:24s} | downloaded={j['downloaded']}{stats_s}")
    save_state(st)
    return st, all_done


def parse_chunk_key(key: str) -> tuple[str, int]:
    if "__p" in key:
        cid, rest = key.rsplit("__p", 1)
        digits = "".join(ch for ch in rest if ch.isdigit())
        return cid, int(digits) if digits else 1
    return key, 1


def download_and_parse(client: genai.Client) -> None:
    st, _ = refresh_status(client)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    chunks_by_id = {c["chunk_id"]: c for c in read_jsonl(DATA / "02_chunks" / "chunks.jsonl")}

    for j in st["jobs"]:
        if j["downloaded"]:
            continue
        if j["state"] not in ("JOB_STATE_SUCCEEDED", "JOB_STATE_PARTIALLY_SUCCEEDED"):
            continue
        job = client.batches.get(name=j["name"])
        dest = getattr(job, "dest", None)
        fname = getattr(dest, "file_name", None) if dest else None
        if not fname:
            print(f"WARNING: No output file for {j['label']} (state={j['state']})")
            continue
        print(f"Downloading {j['label']} from {fname}...")
        raw_bytes = client.files.download(file=fname)
        out_path = RAW_DIR / f"{j['label']}_out.jsonl"
        out_path.write_bytes(raw_bytes)
        j["output_file"] = str(out_path)
        j["downloaded"] = True

        # Tally actual batch spend for this job
        job_usd = 0.0
        for line in raw_bytes.decode("utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            usage = (obj.get("response") or {}).get("usageMetadata") or {}
            if usage:
                job_usd += actual_cost(j["model"], usage, batch=True)
        record_spend(f"batch:{j['label']}", job_usd, "batch")
        j["actual_usd"] = round(job_usd, 4)
        print(f"  Saved {out_path.name} | Actual Batch cost: ${job_usd:.3f}")
    save_state(st)

    # Rebuild unified parsed_conversations.jsonl + failed_keys.jsonl across all downloaded jobs
    parsed_rows = []
    failed_rows = []
    stats = Counter()
    for j in st["jobs"]:
        if not j.get("output_file") or not Path(j["output_file"]).exists():
            continue
        for obj in read_jsonl(Path(j["output_file"])):
            key = obj.get("key", "")
            cid, pnum = parse_chunk_key(key)
            chunk = chunks_by_id.get(cid, {})
            if obj.get("error"):
                stats["api_error"] += 1
                failed_rows.append({"key": key, "chunk_id": cid, "pass_num": pnum, "reason": str(obj["error"])[:300]})
                continue
            resp = obj.get("response") or {}
            cands = resp.get("candidates") or []
            text = ""
            if cands:
                parts = (cands[0].get("content") or {}).get("parts") or []
                text = "".join(p.get("text", "") for p in parts if "text" in p and not p.get("thought"))
            if not text.strip():
                stats["empty_response"] += 1
                failed_rows.append({"key": key, "chunk_id": cid, "pass_num": pnum, "reason": "empty_response"})
                continue
            res, errs = parse_extraction(text)
            if res is None:
                stats["parse_fail"] += 1
                failed_rows.append({"key": key, "chunk_id": cid, "pass_num": pnum, "reason": "; ".join(errs)[:300]})
                continue
            if not res.chunk_usable:
                stats["skipped_by_teacher"] += 1
                continue
            stats["usable_responses"] += 1
            for idx, it in enumerate(res.items):
                row = it.model_dump()
                row.update({
                    "conv_id": f"{key}__i{idx}",
                    "chunk_id": cid,
                    "section_id": chunk.get("section_id", cid),
                    "book": chunk.get("book", ""),
                    "bucket": chunk.get("bucket", ""),
                    "page_range": chunk.get("page_range", ""),
                    "pass_num": pnum,
                    "source_model": j["model"],
                })
                parsed_rows.append(row)

    write_jsonl(PARSED_PATH, parsed_rows)
    write_jsonl(FAILED_PATH, failed_rows)
    asst_turns = sum(sum(1 for t in r["turns"] if t["role"] == "assistant") for r in parsed_rows)
    print(f"\n=== PARSE SUMMARY ===")
    print(f"  Responses  : {dict(stats)}")
    print(f"  Conversations: {len(parsed_rows)} ({asst_turns} assistant turns)")
    print(f"  Failed keys  : {len(failed_rows)} -> {FAILED_PATH}")
    print(f"  Parsed output: {PARSED_PATH}")


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--submit", type=Path)
    g.add_argument("--status", action="store_true")
    g.add_argument("--poll", action="store_true")
    g.add_argument("--download", action="store_true")
    ap.add_argument("--confirm-submit", action="store_true")
    ap.add_argument("--interval", type=int, default=60)
    args = ap.parse_args()

    client = genai.Client(api_key=api_key())
    if args.submit:
        submit(client, args.submit, confirm=args.confirm_submit)
    elif args.status:
        refresh_status(client)
    elif args.poll:
        while True:
            _, done = refresh_status(client)
            if done:
                print("All jobs finished! Run --download next.")
                break
            time.sleep(args.interval)
    elif args.download:
        download_and_parse(client)


if __name__ == "__main__":
    main()

