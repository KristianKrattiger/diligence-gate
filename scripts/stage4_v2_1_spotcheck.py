"""20-task seeded Gemini spot-check comparing Raw vs Gate v2.0 (concat) vs Gate v2.1 (redact) on spent test.jsonl."""

from __future__ import annotations

import json
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv

from diligence_gate.cli import load_tasks
from diligence_gate.judge import GeminiRubricJudge

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


def main() -> None:
    tasks_by_id = {t.dataset_id: t for t in load_tasks(ROOT / "data" / "splits" / "test.jsonl")}
    v20_dir = ROOT / "data" / "runs" / "stage4_gate_v2_replay"
    v21_dir = ROOT / "data" / "runs" / "stage4_gate_v2_1_redact"

    v21_gate: dict[str, dict[int, dict]] = {}
    v20_graded: dict[str, dict[int, dict]] = {}
    for arm in ("glm_base", "ultramarine"):
        rows = json.loads((v21_dir / f"{arm}_gate.json").read_text(encoding="utf-8"))
        v21_gate[arm] = {
            int(r["dataset_id"]): r
            for r in rows
            if not r.get("parse_error") and not r.get("api_error")
        }
        grows = json.loads((v20_dir / f"{arm}_graded.json").read_text(encoding="utf-8"))
        v20_graded[arm] = {int(r["dataset_id"]): r for r in grows}

    common_ids = sorted(set(v21_gate["glm_base"]) & set(v21_gate["ultramarine"]))
    rng = random.Random(42)
    sample_ids = sorted(rng.sample(common_ids, 20))
    print(f"Seeded 20-task spot-check IDs (seed=42): {sample_ids}", flush=True)

    judge = GeminiRubricJudge(cache_dir=ROOT / "data" / "cache", model_id="gemini-3.8-flash")

    jobs = [(arm, tid) for arm in ("glm_base", "ultramarine") for tid in sample_ids]
    results: dict[tuple[str, int], dict] = {}

    def _grade(arm: str, tid: int) -> tuple[tuple[str, int], dict]:
        t = tasks_by_id[tid]
        row = v21_gate[arm][tid]
        ans = row["gate_report"]["gated_answer"]
        g = judge.grade(tid, f"{arm}_v21_redact", t.query, ans, t.rubric)
        print(
            f"[{arm:>11} | task {tid:>3}] raw={v20_graded[arm][tid]['raw_summary']['normalized_score']:.3f} "
            f"| v2.0={v20_graded[arm][tid]['gated_summary']['normalized_score']:.3f} "
            f"| v2.1={g['summary']['normalized_score']:.3f} (neg={g['summary']['active_error_count']})",
            flush=True,
        )
        return (arm, tid), g["summary"]

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_grade, arm, tid) for arm, tid in jobs]
        for fut in as_completed(futs):
            k, val = fut.result()
            results[k] = val

    summary: dict[str, dict] = {"sample_ids": sample_ids, "arms": {}}
    print("\n=== 20-TASK SPOT-CHECK SUMMARY (spent test.jsonl, seed=42) ===")
    for arm in ("glm_base", "ultramarine"):
        non_abs = [tid for tid in sample_ids if not v21_gate[arm][tid]["gate_report"]["abstained"]]
        raw_all = [v20_graded[arm][tid]["raw_summary"] for tid in sample_ids]
        v20_all = [v20_graded[arm][tid]["gated_summary"] for tid in sample_ids]
        v21_all = [results[(arm, tid)] for tid in sample_ids]

        raw_na = [v20_graded[arm][tid]["raw_summary"] for tid in non_abs]
        v20_na = [v20_graded[arm][tid]["gated_summary"] for tid in non_abs]
        v21_na = [results[(arm, tid)] for tid in non_abs]

        def _mean(xs: list[float]) -> float:
            return sum(xs) / len(xs) if xs else 0.0

        def _sec(items: list[dict], sec: str) -> float:
            return _mean([x["section_scores"].get(sec, 0.0) for x in items])

        raw_fact_na = _sec(raw_na, "factual-accuracy")
        v21_fact_na = _sec(v21_na, "factual-accuracy")
        v20_fact_na = _sec(v20_na, "factual-accuracy")
        g1b_v21 = v21_fact_na / raw_fact_na if raw_fact_na > 0 else 0.0
        g1b_v20 = v20_fact_na / raw_fact_na if raw_fact_na > 0 else 0.0

        arm_obj = {
            "n_tasks": len(sample_ids),
            "n_non_abstained": len(non_abs),
            "overall": {
                "raw": round(_mean([x["normalized_score"] for x in raw_all]), 4),
                "v2_0_concat": round(_mean([x["normalized_score"] for x in v20_all]), 4),
                "v2_1_redact": round(_mean([x["normalized_score"] for x in v21_all]), 4),
            },
            "factual_accuracy": {
                "raw": round(_sec(raw_all, "factual-accuracy"), 4),
                "v2_0_concat": round(_sec(v20_all, "factual-accuracy"), 4),
                "v2_1_redact": round(_sec(v21_all, "factual-accuracy"), 4),
                "g1b_non_abstained_ret_v2_0": round(g1b_v20, 4),
                "g1b_non_abstained_ret_v2_1": round(g1b_v21, 4),
            },
            "analytical_reasoning": {
                "raw": round(_sec(raw_all, "analytical-reasoning"), 4),
                "v2_0_concat": round(_sec(v20_all, "analytical-reasoning"), 4),
                "v2_1_redact": round(_sec(v21_all, "analytical-reasoning"), 4),
            },
            "risk_awareness": {
                "raw": round(_sec(raw_all, "risk-awareness"), 4),
                "v2_0_concat": round(_sec(v20_all, "risk-awareness"), 4),
                "v2_1_redact": round(_sec(v21_all, "risk-awareness"), 4),
            },
            "active_errors": {
                "raw": sum(x["active_error_count"] for x in raw_all),
                "v2_0_concat": sum(x["active_error_count"] for x in v20_all),
                "v2_1_redact": sum(x["active_error_count"] for x in v21_all),
            },
        }
        summary["arms"][arm] = arm_obj
        print(f"\n[{arm}] (non-abstained={len(non_abs)}/20):")
        print(f"  Overall   : raw={arm_obj['overall']['raw']:.4f} | v2.0={arm_obj['overall']['v2_0_concat']:.4f} | v2.1={arm_obj['overall']['v2_1_redact']:.4f}")
        print(f"  Factual   : raw={arm_obj['factual_accuracy']['raw']:.4f} | v2.0={arm_obj['factual_accuracy']['v2_0_concat']:.4f} (G1b={g1b_v20:.1%}) | v2.1={arm_obj['factual_accuracy']['v2_1_redact']:.4f} (G1b={g1b_v21:.1%})")
        print(f"  Analytical: raw={arm_obj['analytical_reasoning']['raw']:.4f} | v2.0={arm_obj['analytical_reasoning']['v2_0_concat']:.4f} | v2.1={arm_obj['analytical_reasoning']['v2_1_redact']:.4f}")
        print(f"  Risk      : raw={arm_obj['risk_awareness']['raw']:.4f} | v2.0={arm_obj['risk_awareness']['v2_0_concat']:.4f} | v2.1={arm_obj['risk_awareness']['v2_1_redact']:.4f}")
        print(f"  ActiveErr : raw={arm_obj['active_errors']['raw']} | v2.0={arm_obj['active_errors']['v2_0_concat']} | v2.1={arm_obj['active_errors']['v2_1_redact']}")

    # Paired deltas on the 20 tasks
    for label, key in [("raw", "raw"), ("v2.0_concat", "v2_0_concat"), ("v2.1_redact", "v2_1_redact")]:
        d_all = summary["arms"]["ultramarine"]["overall"][key] - summary["arms"]["glm_base"]["overall"][key]
        d_fact = summary["arms"]["ultramarine"]["factual_accuracy"][key] - summary["arms"]["glm_base"]["factual_accuracy"][key]
        print(f"Delta (B - A) [{label:>11}]: overall={d_all:+.4f}, factual={d_fact:+.4f}")

    out_path = v21_dir / "spotcheck_20.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
