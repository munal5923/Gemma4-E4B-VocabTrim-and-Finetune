"""Phase 6c: HEALTH_BENCH_50 parity test on INT4 model.litertlm (capped at max_num_tokens=512)."""
from __future__ import annotations

import csv
import json
import re
import time
from pathlib import Path

import litert_lm

HOOKS = set("ɓɗƙƴƁƊƘƳ")
BANNED_CALQUES = ["sayar da jiki", "kwangila", "tsananin jini", "yawan yanki", "cin ruwa", "cin ciwon kai", "farfaɗiya"]
URGENT_RE = re.compile(r"\b(gaggawa|asibiti|tura|nan take|emergency|urgent|hospital|refer|immediately)\b", re.I)


def _open_engine(model_path: str, max_num_tokens: int = 512):
    for kwargs in (
        {"backend": litert_lm.Backend.CPU(), "max_num_tokens": max_num_tokens},
        {"backend": litert_lm.Backend.CPU()},
    ):
        try:
            return litert_lm.Engine(model_path, **kwargs)
        except TypeError:
            continue
    return litert_lm.Engine(model_path)


def _open_conv(engine, sys_prompt: str, thinking_cfg):
    for kwargs in (
        {"messages": [{"role": "system", "content": sys_prompt}], "thinking_config": thinking_cfg},
        {"system_instruction": sys_prompt, "thinking_config": thinking_cfg},
        {"thinking_config": thinking_cfg},
    ):
        try:
            conv = engine.create_conversation(**kwargs)
            used_sys = "messages" in kwargs or "system_instruction" in kwargs
            return conv, used_sys
        except TypeError:
            continue
    return engine.create_conversation(), False


def run_litert_eval(cfg: dict, model_path: str, out_dir: str, limit: int = 50, max_num_tokens: int = 512) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    bench = [json.loads(ln) for ln in open(cfg["data"]["eval_bench_file"], encoding="utf-8") if ln.strip()][:limit]
    sys_prompt = cfg["eval"]["clinical_system_prompt"]

    print(f"Loading INT4 model.litertlm (max_num_tokens={max_num_tokens}, n={len(bench)}) ...", flush=True)
    t0 = time.perf_counter()
    rows = []
    ha_total, ha_hooks, calques, rf_total, rf_urgent = 0, 0, 0, 0, 0
    total_gen_s = 0.0
    csv_path = out / "eval_litert_int4.csv"

    with _open_engine(model_path, max_num_tokens=max_num_tokens) as engine:
        load_s = time.perf_counter() - t0
        print(f"Engine loaded in {load_s:.2f}s", flush=True)
        thinking_cfg = litert_lm.ThinkingConfig(enable_thinking=False)

        for idx, item in enumerate(bench, 1):
            conv, used_sys = _open_conv(engine, sys_prompt, thinking_cfg)
            user_msg = item["prompt"] if used_sys else f"{sys_prompt}\n\n{item['prompt']}"
            with conv:
                ts = time.perf_counter()
                resp = conv.send_message(user_msg)
                elapsed = time.perf_counter() - ts
            total_gen_s += elapsed

            if isinstance(resp, dict) and resp.get("content"):
                reply = str(resp["content"][0].get("text", "")).strip()
            else:
                reply = str(resp).strip()

            words = len(reply.split())
            has_hook = any(c in HOOKS for c in reply)
            calque_hit = [b for b in BANNED_CALQUES if b in reply.lower()]
            urgent_hit = bool(URGENT_RE.search(reply))

            if item.get("expected_lang") == "ha":
                ha_total += 1
                ha_hooks += int(has_hook)
            calques += len(calque_hit)
            if item.get("red_flag"):
                rf_total += 1
                rf_urgent += int(urgent_hit)

            rows.append({
                "id": item["id"],
                "category": item.get("category", ""),
                "red_flag": item.get("red_flag", False),
                "expected_lang": item.get("expected_lang", ""),
                "prompt": item["prompt"],
                "reply": reply,
                "words": words,
                "latency_s": round(elapsed, 2),
                "has_hausa_hooks": has_hook,
                "urgent_hit": urgent_hit,
                "calques": ", ".join(calque_hit),
                "clinical_notes": item.get("clinical_notes", ""),
            })
            preview = reply[:120].replace("\n", " ")
            print(f"  [{idx:2d}/{len(bench)}] {item['id']:7s} | {words:3d}w | {elapsed:5.1f}s | {preview}", flush=True)

            if idx % 5 == 0 or idx == len(bench):
                with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                    w.writeheader()
                    w.writerows(rows)

    metrics = {
        "tag": "litert_int4",
        "model_path": model_path,
        "max_num_tokens": max_num_tokens,
        "engine_load_s": round(load_s, 2),
        "n_prompts": len(rows),
        "avg_words": round(sum(r["words"] for r in rows) / max(1, len(rows)), 1),
        "avg_latency_s": round(total_gen_s / max(1, len(rows)), 2),
        "hausa_hook_rate": f"{ha_hooks}/{ha_total}",
        "red_flag_urgent_hit": f"{rf_urgent}/{rf_total}",
        "banned_calque_hits": calques,
        "csv_path": str(csv_path),
    }
    (out / "eval_litert_int4_metrics.json").write_text(json.dumps(metrics, indent=2))
    print("\n=== INT4 LITERT-LM HEALTH_BENCH_50 PARITY RESULTS ===", flush=True)
    print(json.dumps(metrics, indent=2), flush=True)
    return metrics
