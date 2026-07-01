#!/usr/bin/env python3
"""Rewrite the instruction languages in ``data/exercises.json``.

Goal: keep **English**, drop **Italian** (``it``) and **Turkish** (``tr``), and
add **Spanish** (``es``). Two independent steps per exercise:

1. **Restructure** — ``instructions`` and ``instruction_steps`` are reduced to
   the ``en`` (and any existing ``es``) keys; ``it``/``tr`` are removed. This is
   deterministic and needs no API key.
2. **Translate** — Spanish is generated from the English text with Claude, for
   every exercise that has English but no Spanish yet. Resumable: entries that
   already carry a non-empty ``es`` are skipped, and the file is saved after
   each batch, so an interrupted run continues cleanly.

Usage
-----
Drop it/tr only (no API key needed)::

    python scripts/translate_es.py --restructure-only

Full Spanish backfill (needs ``ANTHROPIC_API_KEY``)::

    python scripts/translate_es.py

Cost-bounded / sample run (translate at most N exercises)::

    python scripts/translate_es.py --limit 25

The file is written back in place atomically (temp file + ``os.replace``).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

# Cheap, fast, more than good enough for short exercise instructions.
MODEL = "claude-haiku-4-5-20251001"
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "exercises.json"
SOURCE_LANG = "en"
TARGET_LANG = "es"
KEEP_LANGS = (SOURCE_LANG, TARGET_LANG)
BATCH_SIZE = 10  # exercises per API request
MAX_TOKENS = 8192


def load() -> list[dict]:
    with DATA_PATH.open(encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, list):
        sys.exit(f"expected a JSON array in {DATA_PATH}, got {type(data).__name__}")
    return data


def save(data: list[dict]) -> None:
    """Atomic in-place write so an interrupted run never truncates the file."""
    tmp = DATA_PATH.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)
    os.replace(tmp, DATA_PATH)


def restructure(ex: dict) -> None:
    """Reduce the instruction language maps to English + any existing Spanish."""
    for key in ("instructions", "instruction_steps"):
        block = ex.get(key)
        if isinstance(block, dict):
            ex[key] = {k: v for k, v in block.items() if k in KEEP_LANGS}


def needs_es(ex: dict) -> bool:
    instr = ex.get("instructions") or {}
    steps = ex.get("instruction_steps") or {}
    has_en = bool(instr.get(SOURCE_LANG) or steps.get(SOURCE_LANG))
    has_es = bool(instr.get(TARGET_LANG) or steps.get(TARGET_LANG))
    return has_en and not has_es


_JSON_RE = re.compile(r"\[.*\]|\{.*\}", re.DOTALL)


def _extract_json(text: str):
    """Pull the JSON payload out of a model reply (tolerant of stray prose)."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = _JSON_RE.search(text)
        if not m:
            raise
        return json.loads(m.group(0))


def translate_batch(client, batch: list[dict]) -> dict[str, dict]:
    """Return ``{id: {"instructions": str, "steps": [str, ...]}}`` for a batch."""
    items = [
        {
            "id": ex["id"],
            "name": ex.get("name", ""),
            "instructions": (ex.get("instructions") or {}).get(SOURCE_LANG, ""),
            "steps": (ex.get("instruction_steps") or {}).get(SOURCE_LANG, []),
        }
        for ex in batch
    ]
    prompt = (
        "You are a professional translator specialising in fitness and strength "
        "training. Translate the following exercise instructions from English to "
        "natural, idiomatic European Spanish (Spain). Keep the anatomical and "
        "gym terminology accurate and use the imperative voice a coach would use. "
        "Translate each step separately and preserve the number and order of "
        "steps exactly.\n\n"
        "Return ONLY a JSON array. Each element must be "
        '{"id": <same id>, "instructions": "<Spanish paragraph>", '
        '"steps": ["<Spanish step>", ...]}. No prose, no markdown, no code '
        "fences.\n\n"
        f"INPUT:\n{json.dumps(items, ensure_ascii=False)}"
    )
    resp = client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        messages=[{"role": "user", "content": prompt}],
    )
    text = "".join(b.text for b in resp.content if b.type == "text").strip()
    parsed = _extract_json(text)
    out: dict[str, dict] = {}
    for row in parsed:
        rid = str(row.get("id", "")).strip()
        if rid:
            out[rid] = {
                "instructions": row.get("instructions", ""),
                "steps": row.get("steps", []),
            }
    return out


def apply_translation(ex: dict, tr: dict) -> None:
    instr = ex.setdefault("instructions", {})
    steps = ex.setdefault("instruction_steps", {})
    if not isinstance(instr, dict) or not isinstance(steps, dict):
        return
    if tr.get("instructions"):
        instr[TARGET_LANG] = tr["instructions"]
    if tr.get("steps"):
        steps[TARGET_LANG] = tr["steps"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--restructure-only",
        action="store_true",
        help="Only drop it/tr (keep en/es). No API calls.",
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Translate at most this many exercises (for sampling / cost caps).",
    )
    args = ap.parse_args()

    data = load()

    # Step 1 — always: reduce to en (+ existing es), dropping it/tr.
    for ex in data:
        restructure(ex)

    if args.restructure_only:
        save(data)
        print(f"restructured {len(data)} exercises (dropped it/tr); no translation")
        return

    # Step 2 — translate the exercises still missing Spanish.
    pending = [ex for ex in data if needs_es(ex)]
    if args.limit is not None:
        pending = pending[: args.limit]
    if not pending:
        save(data)
        print("nothing to translate — every exercise already has Spanish")
        return

    try:
        import anthropic
    except ImportError:
        sys.exit("anthropic package required for translation: pip install anthropic")
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("ANTHROPIC_API_KEY not set")

    client = anthropic.Anthropic()
    done = 0
    for start in range(0, len(pending), BATCH_SIZE):
        batch = pending[start : start + BATCH_SIZE]
        try:
            translations = translate_batch(client, batch)
        except Exception as exc:  # keep going; save progress so far
            print(f"batch at {start} failed: {exc}; saving progress and stopping")
            save(data)
            sys.exit(1)
        for ex in batch:
            tr = translations.get(str(ex["id"]))
            if tr:
                apply_translation(ex, tr)
                done += 1
        save(data)  # checkpoint after every batch (resumable)
        print(f"translated {done}/{len(pending)} ...")

    print(f"done: added Spanish to {done} exercises")


if __name__ == "__main__":
    main()
