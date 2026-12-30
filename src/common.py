"""Shared helpers: paths, config loading, prompt building, jsonl IO."""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Iterator

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config"
DATA = ROOT / "data"
load_dotenv(ROOT / ".env")


@lru_cache
def pipeline_config() -> dict:
    return yaml.safe_load((CONFIG / "pipeline_config.yaml").read_text())


@lru_cache
def prompts() -> dict:
    return yaml.safe_load((CONFIG / "system_prompts.yaml").read_text())


@lru_cache
def glossary() -> dict:
    return json.loads((CONFIG / "hausa_clinical_glossary.json").read_text())


@lru_cache
def few_shots() -> list[dict]:
    return json.loads((CONFIG / "few_shot_examples.json").read_text())


def read_jsonl(path: Path) -> Iterator[dict]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def api_key(free: bool = False) -> str:
    k = os.environ.get("GEMINI_FREE_API_KEY" if free else "GEMINI_API_KEY", "").strip()
    if not k:
        raise SystemExit(f"{'GEMINI_FREE_API_KEY' if free else 'GEMINI_API_KEY'} missing in .env")
    return k


def language_hint(chunk_index: int) -> str:
    hints = prompts()["language_hints"]
    return hints[chunk_index % len(hints)]


def build_teacher_prompt(chunk: dict, hint: str, already_covered: list[str] | None = None) -> str:
    g = glossary()
    shots = few_shots()
    # Keep prompt compact: 2 conversation examples + the skip example.
    few = json.dumps([shots[0], shots[2], shots[3]], ensure_ascii=False)
    p = prompts()["teacher"].format(
        target_language_hint=hint,
        approved_terms=json.dumps(g["approved_everyday_terms"], ensure_ascii=False),
        gloss_examples=json.dumps(g["inline_glossing_examples"], ensure_ascii=False),
        banned_calques=", ".join(g["banned_calques"]),
        few_shot=few,
        source_book=chunk["book"],
        section_title=chunk.get("section_title", ""),
        page_range=chunk.get("page_range", ""),
        chunk_text=chunk["text"],
    )
    if already_covered:
        p += "\n\n" + prompts()["second_pass_hint"].format(already_covered="; ".join(already_covered))
    return p

