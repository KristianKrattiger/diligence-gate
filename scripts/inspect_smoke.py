"""Inspect Stage 1 smoke outputs and list available Gemini judge models."""

from __future__ import annotations

import glob
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

print("=== AVAILABLE GEMINI MODELS (generateContent) ===")
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY", ""))
for m in client.models.list():
    name = getattr(m, "name", "")
    methods = getattr(m, "supported_actions", None) or getattr(m, "supported_generation_methods", None) or []
    if "gemini" in name.lower():
        print(f"  {name} | actions={methods}")

print("\n=== TASK 20 CACHE CHECK ===")
for p in sorted(glob.glob(str(ROOT / "data/cache/glm_base/task_020_*.json"))):
    with Path(p).open(encoding="utf-8") as fh:
        d = json.load(fh)
    print(f"  {Path(p).name} | finish={d.get('finish_reason')} | usage={d.get('usage')} | raw_len={len(d.get('raw_content') or '')}")

print("\n=== TASK 1 GATE DENIALS ===")
with (ROOT / "data/runs/stage1_dev/glm_base_gate.json").open(encoding="utf-8") as fh:
    rep = json.load(fh)[0]["gate_report"]
print("  denial_code_counts:", rep["denial_code_counts"])
for v in rep["verdicts"]:
    if not v["arith_aware_admitted"]:
        print(f"  DENIED {v['claim_id']} ({v['kind']}): codes={v['denial_codes']} new_terms={v['arith_aware_new_terms']} deriv={v['derivation_detail']}")
        print(f"    text: {v['text'][:180]}")
        for a in v["anchors"]:
            if a["status"] != "EXACT":
                print(f"    anchor[{a['status']}]: {a['quote'][:140]}")
