"""CLI for diligence-gate Stage 1 pilot and Stage 3 confirmatory A/B runs."""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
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

        def _run_one(t: DiligenceTask, _client: CachedProposerClient = client, _arm: str = arm_name) -> tuple[int, dict | None]:
            all_chunks = load_task_chunks(corpora_dir, t.dataset_id)
            if not all_chunks:
                print(f"[{_arm} | task {t.dataset_id:>3}] SKIP (no pinned chunks; run `pin` first)", flush=True)
                return t.dataset_id, None
            selected = retrieve_top_chunks(t.query, all_chunks, top_k=args.top_k)
            try:
                rec = _client.propose(t.dataset_id, t.query, selected, cache_only=args.cache_only)
            except Exception as exc:  # noqa: BLE001
                print(f"[{_arm} | task {t.dataset_id:>3}] API_ERROR: {type(exc).__name__}: {exc}", flush=True)
                return t.dataset_id, {"dataset_id": t.dataset_id, "arm": _arm, "api_error": f"{type(exc).__name__}: {exc}"}

            if rec["parse_error"] or not rec["parsed"]:
                print(
                    f"[{_arm} | task {t.dataset_id:>3}] PARSE_ERROR (finish={rec.get('finish_reason')}): {rec['parse_error']}",
                    flush=True,
                )
                return t.dataset_id, {
                    "dataset_id": t.dataset_id,
                    "arm": _arm,
                    "finish_reason": rec.get("finish_reason"),
                    "usage": rec.get("usage"),
                    "parse_error": rec["parse_error"],
                }

            proposal = ModelProposalResponse.model_validate(rec["parsed"])
            manifest_path = corpora_dir / f"task_{t.dataset_id:03d}" / "manifest.json"
            issuer_aliases: set[str] = set()
            if manifest_path.exists():
                m_obj = json.loads(manifest_path.read_text(encoding="utf-8"))
                for field in ("issuer_query", "ticker"):
                    if m_obj.get(field):
                        issuer_aliases.add(str(m_obj[field]))
                for doc in m_obj.get("docs", []):
                    if doc.get("issuer"):
                        issuer_aliases.add(str(doc["issuer"]))

            gate_rep = verify_response(
                dataset_id=t.dataset_id,
                model_arm=_arm,
                response=proposal,
                chunks=selected,
                nli_scorer=nli_scorer,
                nli_tau=args.nli_tau,
                phi_abstain=args.phi,
                issuer_aliases=issuer_aliases,
            )
            print(
                f"[{_arm} | task {t.dataset_id:>3}] claims={gate_rep.total_claims:>2} "
                f"strict={gate_rep.strict_survival_rate:>4.0%} arith={gate_rep.arith_aware_survival_rate:>4.0%} "
                f"abstain={gate_rep.abstained} cache={rec['cache_hit']} ms={rec.get('elapsed_ms')}",
                flush=True,
            )
            return t.dataset_id, {
                "dataset_id": t.dataset_id,
                "arm": _arm,
                "raw_answer": proposal.answer,
                "usage": rec.get("usage"),
                "elapsed_ms": rec.get("elapsed_ms"),
                "logprobs_present": rec.get("logprobs_present"),
                "logprobs_summary": rec.get("logprobs_summary"),
                "gate_report": gate_rep.model_dump(),
            }

        results_map: dict[int, dict] = {}
        workers = max(1, int(args.concurrency))
        if workers == 1:
            for t in tasks:
                tid, item = _run_one(t)
                if item is not None:
                    results_map[tid] = item
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [pool.submit(_run_one, t) for t in tasks]
                for fut in as_completed(futs):
                    tid, item = fut.result()
                    if item is not None:
                        results_map[tid] = item

        reports = [results_map[t.dataset_id] for t in tasks if t.dataset_id in results_map]
        (out_dir / f"{arm_name}_gate.json").write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")


def cmd_grade(args: argparse.Namespace) -> None:
    tasks_by_id = {t.dataset_id: t for t in load_tasks(Path(args.split))}
    run_dir = ROOT / "data" / "runs" / args.run_id
    judge = GeminiRubricJudge(cache_dir=ROOT / "data" / "cache", model_id=args.judge_model)

    for arm_name in [a.strip() for a in args.arms.split(",") if a.strip()]:
        gate_file = run_dir / f"{arm_name}_gate.json"
        if not gate_file.exists():
            print(f"Missing {gate_file}; run `diligence-gate run` first.", flush=True)
            continue
        rows = json.loads(gate_file.read_text(encoding="utf-8"))
        valid_rows = [r for r in rows if not r.get("parse_error") and not r.get("api_error")]

        def _grade_one(row: dict, _arm: str = arm_name) -> tuple[int, dict | None]:
            tid = row["dataset_id"]
            task = tasks_by_id[tid]
            try:
                raw_grade = judge.grade(
                    tid, f"{_arm}_raw", task.query, row["raw_answer"], task.rubric, cache_only=args.cache_only
                )
                gated_ans = row["gate_report"]["gated_answer"]
                gated_grade = judge.grade(
                    tid, f"{_arm}_gated", task.query, gated_ans, task.rubric, cache_only=args.cache_only
                )
            except Exception as exc:  # noqa: BLE001
                print(f"[{_arm} | task {tid:>3}] JUDGE_ERROR: {type(exc).__name__}: {exc}", flush=True)
                return tid, None
            print(
                f"[{_arm} | task {tid:>3}] raw_rubric={raw_grade['summary']['normalized_score']:.3f} "
                f"(neg={raw_grade['summary']['active_error_count']}) | "
                f"gated_rubric={gated_grade['summary']['normalized_score']:.3f} "
                f"(neg={gated_grade['summary']['active_error_count']})",
                flush=True,
            )
            return tid, {
                "dataset_id": tid,
                "arm": _arm,
                "raw_summary": raw_grade["summary"],
                "gated_summary": gated_grade["summary"],
                "gate_survival_arith": row["gate_report"]["arith_aware_survival_rate"],
                "gate_survival_strict": row["gate_report"]["strict_survival_rate"],
                "abstained": row["gate_report"]["abstained"],
            }

        graded_map: dict[int, dict] = {}
        workers = max(1, int(args.concurrency))
        if workers == 1:
            for row in valid_rows:
                tid, item = _grade_one(row)
                if item is not None:
                    graded_map[tid] = item
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [pool.submit(_grade_one, row) for row in valid_rows]
                for fut in as_completed(futs):
                    tid, item = fut.result()
                    if item is not None:
                        graded_map[tid] = item

        graded = [graded_map[r["dataset_id"]] for r in valid_rows if r["dataset_id"] in graded_map]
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
    p_run.add_argument("--concurrency", type=int, default=3)
    p_run.add_argument("--skip-nli", action="store_true")
    p_run.add_argument("--cache-only", action="store_true")
    p_run.set_defaults(func=cmd_run)

    p_grade = sub.add_parser("grade", help="Grade raw and gated answers with Gemini rubric judge")
    p_grade.add_argument("--split", default=str(ROOT / "data" / "splits" / "dev.jsonl"))
    p_grade.add_argument("--arms", default="glm_base,ultramarine")
    p_grade.add_argument("--run-id", default="stage1_dev")
    p_grade.add_argument("--judge-model", default=None)
    p_grade.add_argument("--concurrency", type=int, default=3)
    p_grade.add_argument("--cache-only", action="store_true")
    p_grade.set_defaults(func=cmd_grade)

    p_rep = sub.add_parser("report", help="Compute paired Base vs. RL statistics")
    p_rep.add_argument("--run-id", default="stage1_dev")
    p_rep.set_defaults(func=cmd_report)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
