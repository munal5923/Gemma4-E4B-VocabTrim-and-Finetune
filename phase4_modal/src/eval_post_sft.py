"""Phase 6: Post-SFT evaluation on HEALTH_BENCH_50 (base vs Epoch 1 vs Epoch 2)."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoTokenizer, Gemma4ForCausalLM

HOOKS = set("ɓɗƙƴƁƊƘƳ")
BANNED_CALQUES = ["sayar da jiki", "kwangila", "tsananin jini", "yawan yanki", "cin ruwa", "cin ciwon kai", "farfaɗiya"]
URGENT_RE = re.compile(r"\b(gaggawa|asibiti|tura|nan take|emergency|urgent|hospital|refer|immediately)\b", re.I)


def run_eval_bench(cfg: dict, adapter_path: str | None, tag: str, out_dir: str, hf_token: str) -> dict:
    base_id = cfg["base_model_id"]
    print(f"Evaluating tag={tag} | base={base_id} | adapter={adapter_path}")
    tokenizer = AutoTokenizer.from_pretrained(base_id, token=hf_token)
    model = Gemma4ForCausalLM.from_pretrained(
        base_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        token=hf_token,
    )
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()

    end_turn_id = tokenizer.convert_tokens_to_ids("<turn|>")
    eos_ids = [i for i in (tokenizer.eos_token_id, end_turn_id) if i is not None]

    bench = [json.loads(ln) for ln in open(cfg["data"]["eval_bench_file"], encoding="utf-8") if ln.strip()]
    sys_prompt = cfg["eval"]["clinical_system_prompt"]
    max_new = int(cfg["eval"]["max_new_tokens"])

    rows = []
    ha_total, ha_hooks, calques, rf_total, rf_urgent = 0, 0, 0, 0, 0

    for item in bench:
        msgs = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": item["prompt"]},
        ]
        enc = tokenizer.apply_chat_template(
            msgs,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"] if isinstance(enc, dict) or hasattr(enc, "keys") else enc
        input_ids = input_ids.to(model.device)
        with torch.no_grad():
            gen = model.generate(
                input_ids=input_ids,
                max_new_tokens=max_new,
                do_sample=False,
                eos_token_id=eos_ids,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
        reply = tokenizer.decode(gen[0][input_ids.shape[1] :], skip_special_tokens=True).strip()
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
            "has_hausa_hooks": has_hook,
            "urgent_hit": urgent_hit,
            "calques": ", ".join(calque_hit),
            "clinical_notes": item.get("clinical_notes", ""),
        })

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / f"eval_{tag}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    metrics = {
        "tag": tag,
        "n_prompts": len(rows),
        "avg_words": round(sum(r["words"] for r in rows) / max(1, len(rows)), 1),
        "hausa_hook_rate": f"{ha_hooks}/{ha_total}",
        "red_flag_urgent_hit": f"{rf_urgent}/{rf_total}",
        "banned_calque_hits": calques,
        "csv_path": str(csv_path),
    }
    (out / f"eval_{tag}_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    return metrics

