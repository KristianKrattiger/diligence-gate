"""CLI for diligence-gate Stage 1 pilot and Stage 3 confirmatory A/B runs."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv

from .gate import DebertaNLIScorer, verify_response
from .judge import GeminiRubricJudge
from .proposer import CachedProposerClient, arm_from_env
from .schema import DiligenceTask, ModelProposalResponse, Rubric
from .sec_pin import SecEdgarPinner, load_task_chunks, retrieve_top_chunks
from .stats import (
    holm_bonferroni,
    paired_bootstrap_ci,
    paired_permutation_pvalue,
    wilson_ci,
)

ROOT = Path(__file__).resolve().parents[2]


def load_tasks(split_path: Path, limit: int | None = None) -> list[DiligenceTask]:
    tasks: list[DiligenceTask] = []
    for line in split_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        rub_obj = json.loads(raw["rubric"]) if isinstance(raw["rubric"], str) else raw["rubric"]
        tasks.append(
            DiligenceTask(
                dataset_id=int(raw["datasetId"]),
                query=raw["query"],
                rubric=Rubric.model_validate(rub_obj),
            )
        )
        if limit is not None and len(tasks) >= limit:
            break
    return tasks


def cmd_pin(args: argparse.Namespace) -> None:
    user_agent = os.getenv("SEC_USER_AGENT", "")
    tasks = load_tasks(Path(args.split), limit=args.limit)
    pinner = SecEdgarPinner(ROOT / "data" / "corpora", user_agent=user_agent)
    pinned_ok = 0
    try:
        for t in tasks:
            m = pinner.pin_task(t.dataset_id, t.query, max_docs=args.max_docs, force=args.force)
            status = f"OK ({len(m.docs)} docs, {m.chunk_count} chunks)" if m.docs else f"FAIL ({[f.reason for f in m.failures]})"
            if m.docs:
                pinned_ok += 1
            print(f"[task {t.dataset_id:>3}] {m.issuer_query:<30} CIK={m.cik or '-':<10} -> {status}")
    finally:
        pinner.close()
    lo, hi = wilson_ci(pinned_ok, len(tasks))
    print(f"\nPinned coverage: {pinned_ok}/{len(tasks)} ({pinned_ok/max(len(tasks),1):.1%}, Wilson 95% CI [{lo:.1%}, {hi:.1%}])")


def cmd_run(args: argparse.Namespace) -> None:
    tasks = load_tasks(Path(args.split), limit=args.limit)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    corpora_dir = ROOT / "data" / "corpora"
    cache_dir = ROOT / "data" / "cache"
    out_dir = ROOT / "data" / "runs" / args.run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    nli_scorer = None
    if not args.skip_nli:
        print("Loading frozen NLI model (cross-encoder/nli-deberta-v3-base) on CPU...")
        nli_scorer = DebertaNLIScorer()

    for arm_name in arms:
        cfg = arm_from_env(arm_name)
        client = CachedProposerClient(cfg, cache_dir=cache_dir)
        reports: list[dict] = []
        for t in tasks:
            all_chunks = load_task_chunks(corpora_dir, t.dataset_id)
            if not all_chunks:
                print(f"[{arm_name} | task {t.dataset_id:>3}] SKIP (no pinned chunks; run `pin` first)")
                continue
            selected = retrieve_top_chunks(t.query, all_chunks, top_k=args.top_k)
            rec = client.propose(t.dataset_id, t.query, selected, cache_only=args.cache_only)
            if rec["parse_error"] or not rec["parsed"]:
                print(f"[{arm_name} | task {t.dataset_id:>3}] PARSE_ERROR: {rec['parse_error']}")
                reports.append({"dataset_id": t.dataset_id, "arm": arm_name, "parse_error": rec["parse_error"]})
                continue

            proposal = ModelProposalResponse.model_validate(rec["parsed"])
            gate_rep = verify_response(
                dataset_id=t.dataset_id,
                model_arm=arm_name,
                response=proposal,
                chunks=selected,
                nli_scorer=nli_scorer,
                nli_tau=args.nli_tau,
                phi_abstain=args.phi,
            )
            print(
                f"[{arm_name} | task {t.dataset_id:>3}] claims={gate_rep.total_claims} "
                f"strict={gate_rep.strict_survival_rate:.0%} arith={gate_rep.arith_aware_survival_rate:.0%} "
                f"abstain={gate_rep.abstained} cache={rec['cache_hit']}"
            )
            reports.append(
                {
                    "dataset_id": t.dataset_id,
                    "arm": arm_name,
                    "raw_answer": proposal.answer,
                    "usage": rec.get("usage"),
                    "logprobs_present": rec.get("logprobs_present"),
                    "gate_report": gate_rep.model_dump(),
                }
            )
        (out_dir / f"{arm_name}_gate.json").write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")


def cmd_grade(args: argparse.Namespace) -> None:
    tasks_by_id = {t.dataset_id: t for t in load_tasks(Path(args.split))}
    run_dir = ROOT / "data" / "runs" / args.run_id
    judge = GeminiRubricJudge(cache_dir=ROOT / "data" / "cache", model_id=args.judge_model)

    for arm_name in [a.strip() for a in args.arms.split(",") if a.strip()]:
        gate_file = run_dir / f"{arm_name}_gate.json"
        if not gate_file.exists():
            print(f"Missing {gate_file}; run `diligence-gate run` first.")
            continue
        rows = json.loads(gate_file.read_text(encoding="utf-8"))
        graded: list[dict] = []
        for row in rows:
            if row.get("parse_error"):
                continue
            tid = row["dataset_id"]
            task = tasks_by_id[tid]
            raw_grade = judge.grade(
                tid, f"{arm_name}_raw", task.query, row["raw_answer"], task.rubric, cache_only=args.cache_only
            )
            gated_ans = row["gate_report"]["gated_answer"]
            gated_grade = judge.grade(
                tid, f"{arm_name}_gated", task.query, gated_ans, task.rubric, cache_only=args.cache_only
            )
            print(
                f"[{arm_name} | task {tid:>3}] raw_rubric={raw_grade['summary']['normalized_score']:.3f} "
                f"(neg={raw_grade['summary']['active_error_count']}) | "
                f"gated_rubric={gated_grade['summary']['normalized_score']:.3f} "
                f"(neg={gated_grade['summary']['active_error_count']})"
            )
            graded.append(
                {
                    "dataset_id": tid,
                    "arm": arm_name,
                    "raw_summary": raw_grade["summary"],
                    "gated_summary": gated_grade["summary"],
                    "gate_survival_arith": row["gate_report"]["arith_aware_survival_rate"],
                    "gate_survival_strict": row["gate_report"]["strict_survival_rate"],
                    "abstained": row["gate_report"]["abstained"],
                }
            )
        (run_dir / f"{arm_name}_graded.json").write_text(json.dumps(graded, indent=2) + "\n", encoding="utf-8")


def cmd_report(args: argparse.Namespace) -> None:
    run_dir = ROOT / "data" / "runs" / args.run_id
    base_file = run_dir / "glm_base_graded.json"
    rl_file = run_dir / "ultramarine_graded.json"
    if not (base_file.exists() and rl_file.exists()):
        raise FileNotFoundError(f"Expected both {base_file.name} and {rl_file.name} in {run_dir}")

    base = {r["dataset_id"]: r for r in json.loads(base_file.read_text(encoding="utf-8"))}
    rl = {r["dataset_id"]: r for r in json.loads(rl_file.read_text(encoding="utf-8"))}
    common_ids = sorted(set(base) & set(rl))
    if not common_ids:
        raise ValueError("No overlapping graded task IDs between glm_base and ultramarine.")

    rub_a = [base[i]["raw_summary"]["normalized_score"] for i in common_ids]
    rub_b = [rl[i]["raw_summary"]["normalized_score"] for i in common_ids]
    surv_a = [base[i]["gate_survival_arith"] for i in common_ids]
    surv_b = [rl[i]["gate_survival_arith"] for i in common_ids]
    err_a = [base[i]["raw_summary"]["active_error_count"] for i in common_ids]
    err_b = [rl[i]["raw_summary"]["active_error_count"] for i in common_ids]

    p_vals = {
        "H1_rubric_lift": paired_permutation_pvalue(rub_a, rub_b, two_sided=False),
        "H2_grounding_delta": paired_permutation_pvalue(surv_a, surv_b, two_sided=True),
        "H3_active_error_delta": paired_permutation_pvalue(err_a, err_b, two_sided=True),
    }
    report = {
        "run_id": args.run_id,
        "paired_tasks": len(common_ids),
        "H1_rubric_raw": paired_bootstrap_ci(rub_a, rub_b),
        "H2_gate_survival_arith": paired_bootstrap_ci(surv_a, surv_b),
        "H3_active_errors": paired_bootstrap_ci(err_a, err_b),
        "holm_bonferroni": holm_bonferroni(p_vals),
    }
    out = run_dir / "comparison_report.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


def main() -> None:
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(prog="diligence-gate")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pin = sub.add_parser("pin", help="Pin SEC EDGAR filings for a task split")
    p_pin.add_argument("--split", default=str(ROOT / "data" / "splits" / "dev.jsonl"))
    p_pin.add_argument("--max-docs", type=int, default=2)
    p_pin.add_argument("--limit", type=int, default=None)
    p_pin.add_argument("--force", action="store_true")
    p_pin.set_defaults(func=cmd_pin)

    p_run = sub.add_parser("run", help="Run model arms and deterministic grounding gate")
    p_run.add_argument("--split", default=str(ROOT / "data" / "splits" / "dev.jsonl"))
    p_run.add_argument("--arms", default="glm_base,ultramarine")
    p_run.add_argument("--run-id", default="stage1_dev")
    p_run.add_argument("--top-k", type=int, default=40)
    p_run.add_argument("--nli-tau", type=float, default=0.5)
    p_run.add_argument("--phi", type=float, default=0.5)
    p_run.add_argument("--limit", type=int, default=None)
    p_run.add_argument("--skip-nli", action="store_true")
    p_run.add_argument("--cache-only", action="store_true")
    p_run.set_defaults(func=cmd_run)

    p_grade = sub.add_parser("grade", help="Grade raw and gated answers with Gemini rubric judge")
    p_grade.add_argument("--split", default=str(ROOT / "data" / "splits" / "dev.jsonl"))
    p_grade.add_argument("--arms", default="glm_base,ultramarine")
    p_grade.add_argument("--run-id", default="stage1_dev")
    p_grade.add_argument("--judge-model", default=None)
    p_grade.add_argument("--cache-only", action="store_true")
    p_grade.set_defaults(func=cmd_grade)

    p_rep = sub.add_parser("report", help="Compute paired Base vs. RL statistics")
    p_rep.add_argument("--run-id", default="stage1_dev")
    p_rep.set_defaults(func=cmd_report)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
