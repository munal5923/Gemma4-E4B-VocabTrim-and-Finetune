"""Cost estimation + spend ledger. All estimates in USD."""
from __future__ import annotations

import json
from dataclasses import dataclass

from common import DATA, pipeline_config

# Defaults until the bake-off measures real numbers (data/03_bakeoff/measured_costs.json).
DEFAULT_TOKENS = {
    "input": 2800,
    "output": 2000,
    "thinking": {"LOW": 1000, "MEDIUM": 2500, "HIGH": 5000},
}


def measured_tokens() -> dict:
    p = DATA / "03_bakeoff" / "measured_costs.json"
    if p.exists():
        return json.loads(p.read_text())
    return {}


@dataclass
class CallEstimate:
    model: str
    thinking_level: str
    input_tokens: int
    output_tokens: int
    thinking_tokens: int

    def cost(self, batch: bool = True) -> float:
        table = pipeline_config()["pricing_batch_per_m" if batch else "pricing_standard_per_m"]
        price = table[self.model]
        return (
            self.input_tokens * price["input"]
            + (self.output_tokens + self.thinking_tokens) * price["output"]
        ) / 1e6


def estimate_call(model: str, thinking_level: str, input_tokens: int | None = None) -> CallEstimate:
    m = measured_tokens().get(f"{model}|{thinking_level}", {})
    return CallEstimate(
        model=model,
        thinking_level=thinking_level,
        input_tokens=input_tokens or m.get("input", DEFAULT_TOKENS["input"]),
        output_tokens=m.get("output", DEFAULT_TOKENS["output"]),
        thinking_tokens=m.get("thinking", DEFAULT_TOKENS["thinking"][thinking_level]),
    )


def actual_cost(model: str, usage: dict, batch: bool) -> float:
    table = pipeline_config()["pricing_batch_per_m" if batch else "pricing_standard_per_m"]
    price = table[model]
    inp = usage.get("prompt_token_count") or usage.get("promptTokenCount") or 0
    out = usage.get("candidates_token_count") or usage.get("candidatesTokenCount") or 0
    th = usage.get("thoughts_token_count") or usage.get("thoughtsTokenCount") or 0
    return (inp * price["input"] + (out + th) * price["output"]) / 1e6


LEDGER = DATA / "04_batch" / "spend_ledger.json"


def ledger() -> dict:
    if LEDGER.exists():
        return json.loads(LEDGER.read_text())
    return {"entries": [], "total_usd": 0.0}


def record_spend(label: str, usd: float, kind: str) -> float:
    led = ledger()
    led["entries"].append({"label": label, "usd": round(usd, 4), "kind": kind})
    led["total_usd"] = round(sum(e["usd"] for e in led["entries"]), 4)
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    LEDGER.write_text(json.dumps(led, indent=2))
    return led["total_usd"]

