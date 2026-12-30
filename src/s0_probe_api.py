"""Stage 0: $0 API probe. Lists available models and counts tokens (count_tokens is free).

Usage: .venv/bin/python src/s0_probe_api.py
"""
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from google import genai

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

CANDIDATES = ["gemini-4-neon", "gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.5-flash-lite"]
HAUSA_SAMPLE = (
    "Waɗannan alamomi ne na gaggawa na pre-eclampsia (hawan jini mai haɗari a lokacin ciki "
    "wanda ke iya jawo jijjiga). A tura ta asibitin gaggawa nan take."
)
ENGLISH_SAMPLE = (
    "These are emergency signs of pre-eclampsia (dangerous high blood pressure in pregnancy "
    "that can cause convulsions). Refer her to emergency care immediately."
)


def main() -> int:
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        print("GEMINI_API_KEY missing in .env")
        return 1
    client = genai.Client(api_key=key)

    report: dict = {"models": [], "candidates": {}, "token_ratio": {}}
    for m in client.models.list():
        report["models"].append(
            {
                "name": m.name,
                "display_name": getattr(m, "display_name", None),
                "input_token_limit": getattr(m, "input_token_limit", None),
                "output_token_limit": getattr(m, "output_token_limit", None),
                "thinking": getattr(m, "thinking", None),
                "actions": getattr(m, "supported_actions", None),
            }
        )
    names = {m["name"].removeprefix("models/") for m in report["models"]}
    for c in CANDIDATES:
        report["candidates"][c] = c in names
        if c in names:
            try:
                ha = client.models.count_tokens(model=c, contents=HAUSA_SAMPLE).total_tokens
                en = client.models.count_tokens(model=c, contents=ENGLISH_SAMPLE).total_tokens
                report["token_ratio"][c] = {"hausa": ha, "english": en, "ratio": round(ha / en, 2)}
            except Exception as e:  # noqa: BLE001
                report["token_ratio"][c] = {"error": str(e)[:300]}

    out = ROOT / "data" / "probe_report.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str))
    print(json.dumps({k: report[k] for k in ("candidates", "token_ratio")}, indent=2))
    print("\nGemini models available:")
    for m in report["models"]:
        if "gemini" in m["name"] or "gemma" in m["name"]:
            print(f"  {m['name']:45s} in={m['input_token_limit']} out={m['output_token_limit']}")
    print(f"\nFull report: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

