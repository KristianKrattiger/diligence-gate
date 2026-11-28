"""Audit Stage 1 dev pilot outputs against G-API, G-Cal, G-Signal, token usage, and denial breakdown."""

from __future__ import annotations

import collections
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = ROOT / "data" / "runs" / "stage1_dev"


def inspect_arm(arm: str) -> None:
    gate_rows = json.loads((RUN_DIR / f"{arm}_gate.json").read_text(encoding="utf-8"))
    graded_rows = json.loads((RUN_DIR / f"{arm}_graded.json").read_text(encoding="utf-8"))

    ok_rows = [r for r in gate_rows if not r.get("parse_error") and not r.get("api_error")]
    err_rows = [r for r in gate_rows if r.get("parse_error") or r.get("api_error")]

    denials: collections.Counter[str] = collections.Counter()
    anchor_statuses: collections.Counter[str] = collections.Counter()
    total_claims = 0
    strict_ok = 0
    arith_ok = 0
    abstain_cnt = 0
    lp_present = 0
    comp_tokens: list[int] = []
    reason_tokens: list[int] = []
    latencies: list[int] = []
    denied_samples: list[dict] = []

    for r in ok_rows:
        rep = r["gate_report"]
        total_claims += rep["total_claims"]
        strict_ok += rep["strict_admitted_count"]
        arith_ok += rep["arith_aware_admitted_count"]
        abstain_cnt += int(rep["abstained"])
        lp_present += int(bool(r.get("logprobs_present")))
        if r.get("elapsed_ms"):
            latencies.append(int(r["elapsed_ms"]))
        u = r.get("usage") or {}
        if u.get("completion_tokens"):
            comp_tokens.append(int(u["completion_tokens"]))
        det = u.get("completion_tokens_details") or {}
        if det.get("reasoning_tokens"):
            reason_tokens.append(int(det["reasoning_tokens"]))

        for k, v in rep["denial_code_counts"].items():
            denials[k] += v
        for v in rep["verdicts"]:
            for a in v["anchors"]:
                anchor_statuses[a["status"]] += 1
            if not v["arith_aware_admitted"] and len(denied_samples) < 12:
                denied_samples.append(
                    {
                        "task": r["dataset_id"],
                        "claim_id": v["claim_id"],
                        "kind": v["kind"],
                        "codes": v["denial_codes"],
                        "new_terms": v["arith_aware_new_terms"],
                        "deriv": v["derivation_detail"],
                        "text": v["text"][:150],
                        "bad_anchors": [
                            {"status": a["status"], "quote": a["quote"][:110]}
                            for a in v["anchors"]
                            if a["status"] != "EXACT"
                        ],
                    }
                )

    print(f"\n================ {arm.upper()} ================")
    print(f"Parsed OK: {len(ok_rows)}/{len(gate_rows)} ({len(ok_rows)/max(len(gate_rows),1):.1%}) | Errors: {len(err_rows)}")
    for er in err_rows:
        print(f"  ERR task {er['dataset_id']}: {er.get('parse_error') or er.get('api_error')}")
    print(f"Logprobs present: {lp_present}/{len(ok_rows)}")
    if comp_tokens:
        print(
            f"Tokens/task: mean_completion={sum(comp_tokens)/len(comp_tokens):.0f} "
            f"(mean_reasoning={sum(reason_tokens)/max(len(reason_tokens),1):.0f}) | "
            f"mean_ms={sum(latencies)/max(len(latencies),1):.0f}"
        )
    print(
        f"Claims: total={total_claims} | strict={strict_ok}/{total_claims} ({strict_ok/max(total_claims,1):.1%}) | "
        f"arith={arith_ok}/{total_claims} ({arith_ok/max(total_claims,1):.1%}) | abstained={abstain_cnt}/{len(ok_rows)}"
    )
    print("Denial code counts:", dict(denials))
    print("Anchor statuses:", dict(anchor_statuses))

    # Section rubric breakdown (raw vs gated)
    for sec in ("factual-accuracy", "analytical-reasoning", "risk-awareness"):
        raw_s = [g["raw_summary"]["section_scores"].get(sec, 0.0) for g in graded_rows]
        gat_s = [g["gated_summary"]["section_scores"].get(sec, 0.0) for g in graded_rows]
        gat_noabs = [g["gated_summary"]["section_scores"].get(sec, 0.0) for g in graded_rows if not g["abstained"]]
        print(
            f"  Section {sec:<22}: raw={sum(raw_s)/max(len(raw_s),1):.3f} | "
            f"gated_all={sum(gat_s)/max(len(gat_s),1):.3f} | "
            f"gated_nonabstain={sum(gat_noabs)/max(len(gat_noabs),1):.3f} (n={len(gat_noabs)})"
        )

    print("Sample denied claims (first 12):")
    for s in denied_samples:
        print(f"  [T{s['task']:>3} {s['claim_id']} {s['kind']}] codes={s['codes']} terms={s['new_terms']} deriv={s['deriv']}")
        print(f"    text: {s['text']}")
        for ba in s["bad_anchors"]:
            print(f"    anchor[{ba['status']}]: {ba['quote']}")


def inspect_ultramarine_parse_errors() -> None:
    print("\n================ ULTRAMARINE PARSE ERROR DETAILS ================")
    for tid in (87, 94):
        files = sorted((ROOT / "data/cache/ultramarine").glob(f"task_{tid:03d}_*.json"))
        for p in files:
            d = json.loads(p.read_text(encoding="utf-8"))
            raw = d.get("raw_content") or ""
            print(f"Task {tid} ({p.name}): finish={d.get('finish_reason')} err={d.get('parse_error')}")
            # Show snippet around error char if present
            import re

            m = re.search(r"char (\d+)", str(d.get("parse_error")))
            if m:
                pos = int(m.group(1))
                print("  Context around error:", repr(raw[max(0, pos - 120) : pos + 120]))


if __name__ == "__main__":
    inspect_arm("glm_base")
    inspect_arm("ultramarine")
    inspect_ultramarine_parse_errors()
