"""CLI for diligence-gate Stage 1 pilot and Stage 3 confirmatory A/B runs."""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

from dotenv import load_dotenv

from .gate import DebertaNLIScorer, verify_response
from .gate_v2 import verify_response_v2
from .judge import GeminiRubricJudge
from .proposer import CachedProposerClient, arm_from_env, assert_prereg_config
from .report import build_stage3_report, format_report_text
from .schema import DiligenceTask, ModelProposalResponse, Rubric
from .sec_pin import SecEdgarPinner, load_task_chunks, retrieve_top_chunks
from .stats import cohens_kappa, wilson_ci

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


def _git_head_sha() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or None
    except (OSError, subprocess.SubprocessError):
        return None


def cmd_run(args: argparse.Namespace) -> None:
    tasks = load_tasks(Path(args.split), limit=args.limit)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    corpora_dir = ROOT / "data" / "corpora"
    cache_dir = ROOT / "data" / "cache"
    out_dir = ROOT / "data" / "runs" / args.run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    arm_configs = [arm_from_env(arm_name) for arm_name in arms]
    is_stage3_default = ("test.jsonl" in str(args.split).lower()) or ("stage3" in args.run_id.lower())
    strict_prereg = bool(args.strict_prereg or (is_stage3_default and not args.allow_non_prereg))
    if strict_prereg:
        assert_prereg_config(
            arm_configs,
            top_k=args.top_k,
            phi_abstain=args.phi,
            skip_nli=args.skip_nli,
        )

    run_manifest = {
        "run_id": args.run_id,
        "created_utc": datetime.now(UTC).isoformat(),
        "git_head": _git_head_sha(),
        "split": str(args.split),
        "task_count": len(tasks),
        "strict_prereg_checked": strict_prereg,
        "top_k": args.top_k,
        "gate_version": args.gate_version,
        "phi_abstain": args.phi,
        "skip_nli": args.skip_nli,
        "nli_mode": args.nli_mode,
        "nli_tau": args.nli_tau,
        "cache_only": args.cache_only,
        "arms": [cfg.public_dict() for cfg in arm_configs],
    }
    (out_dir / "run_manifest.json").write_text(json.dumps(run_manifest, indent=2) + "\n", encoding="utf-8")

    nli_scorer = None
    if not args.skip_nli and args.nli_mode != "off":
        print("Loading frozen NLI model (cross-encoder/nli-deberta-v3-base, auto GPU/CPU)...")
        nli_scorer = DebertaNLIScorer(device="auto")

    for arm_name, cfg in zip(arms, arm_configs):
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
                return t.dataset_id, {
                    "dataset_id": t.dataset_id,
                    "arm": _arm,
                    "api_error": f"{type(exc).__name__}: {exc}",
                    "degraded_request": True,
                }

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
                    "degraded_request": bool(rec.get("degraded_request", False)),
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

            if args.gate_version == "v2":
                gate_rep = verify_response_v2(
                    dataset_id=t.dataset_id,
                    model_arm=_arm,
                    response=proposal,
                    chunks=selected,
                    nli_scorer=nli_scorer,
                    nli_mode="off" if args.skip_nli else args.nli_mode,
                    nli_tau=args.nli_tau,
                    phi_abstain=args.phi,
                    issuer_aliases=issuer_aliases,
                    query_text=t.query,
                    reconstruct_mode=args.reconstruct,
                )
            else:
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
                    tid,
                    f"{_arm}_raw",
                    task.query,
                    row["raw_answer"],
                    task.rubric,
                    cache_only=args.cache_only,
                    bypass_cache=args.bypass_cache,
                    cache_namespace=args.cache_namespace,
                )
                gated_ans = row["gate_report"]["gated_answer"]
                gated_grade = judge.grade(
                    tid,
                    f"{_arm}_gated",
                    task.query,
                    gated_ans,
                    task.rubric,
                    cache_only=args.cache_only,
                    bypass_cache=args.bypass_cache,
                    cache_namespace=args.cache_namespace,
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
                "raw_missing_criterion_ids": raw_grade.get("missing_criterion_ids", raw_grade["summary"].get("missing_criterion_ids", [])),
                "gated_missing_criterion_ids": gated_grade.get("missing_criterion_ids", gated_grade["summary"].get("missing_criterion_ids", [])),
                "raw_grades": raw_grade.get("grades", []),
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


def cmd_g2_regrade(args: argparse.Namespace) -> None:
    """Re-grade a seeded 20-task subset (40 raw answers) bypassing pass-1 judge cache (PREREG §4 G2)."""
    tasks_by_id = {t.dataset_id: t for t in load_tasks(Path(args.split))}
    run_dir = ROOT / "data" / "runs" / args.run_id
    judge = GeminiRubricJudge(cache_dir=ROOT / "data" / "cache", model_id=args.judge_model)

    gate_maps: dict[str, dict[int, dict]] = {}
    for arm in ("glm_base", "ultramarine"):
        gf = run_dir / f"{arm}_gate.json"
        rows = json.loads(gf.read_text(encoding="utf-8"))
        gate_maps[arm] = {
            int(r["dataset_id"]): r
            for r in rows
            if not r.get("parse_error") and not r.get("api_error") and not r.get("degraded_request")
        }

    common_ids = sorted(set(gate_maps["glm_base"]) & set(gate_maps["ultramarine"]))
    rng = random.Random(args.seed)
    sample_ids = sorted(rng.sample(common_ids, min(args.n_tasks, len(common_ids))))

    y_pass1: list[int] = []
    y_pass2: list[int] = []
    details: list[dict] = []

    for arm in ("glm_base", "ultramarine"):
        for tid in sample_ids:
            task = tasks_by_id[tid]
            ans = gate_maps[arm][tid]["raw_answer"]
            p1 = judge.grade(tid, f"{arm}_raw", task.query, ans, task.rubric, cache_only=True)
            p2 = judge.grade(
                tid,
                f"{arm}_raw",
                task.query,
                ans,
                task.rubric,
                bypass_cache=True,
                cache_namespace=args.cache_namespace,
            )
            g1_map = {g["criterion_id"]: g["status"] for g in p1["grades"]}
            g2_map = {g["criterion_id"]: g["status"] for g in p2["grades"]}
            shared_cids = sorted(set(g1_map) & set(g2_map))
            for cid in shared_cids:
                y_pass1.append(1 if g1_map[cid] == "MET" else 0)
                y_pass2.append(1 if g2_map[cid] == "MET" else 0)
            details.append(
                {
                    "dataset_id": tid,
                    "arm": arm,
                    "shared_criteria": len(shared_cids),
                    "pass1_score": p1["summary"]["normalized_score"],
                    "pass2_score": p2["summary"]["normalized_score"],
                    "pass2_missing_criterion_ids": p2.get("missing_criterion_ids", []),
                }
            )
            print(
                f"[G2 {arm} | task {tid:>3}] pass1={p1['summary']['normalized_score']:.3f} "
                f"pass2={p2['summary']['normalized_score']:.3f} shared={len(shared_cids)}",
                flush=True,
            )

    kappa = cohens_kappa(y_pass1, y_pass2)
    payload = {
        "run_id": args.run_id,
        "seed": args.seed,
        "cache_namespace": args.cache_namespace,
        "n_tasks": len(sample_ids),
        "n_answers": len(details),
        "n_criteria": len(y_pass1),
        "task_ids": sample_ids,
        "cohens_kappa": round(kappa, 4),
        "passes_g2_bar": kappa >= 0.80,
        "details": details,
    }
    out_path = run_dir / "g2_regrade.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nG2 judge stability Cohen's kappa = {kappa:.4f} (n_criteria={len(y_pass1)}) -> {out_path}")


def cmd_report(args: argparse.Namespace) -> None:
    run_dir = ROOT / "data" / "runs" / args.run_id
    base_graded_file = run_dir / "glm_base_graded.json"
    rl_graded_file = run_dir / "ultramarine_graded.json"
    if not (base_graded_file.exists() and rl_graded_file.exists()):
        raise FileNotFoundError(f"Expected both {base_graded_file.name} and {rl_graded_file.name} in {run_dir}")

    graded_by_arm = {
        "glm_base": json.loads(base_graded_file.read_text(encoding="utf-8")),
        "ultramarine": json.loads(rl_graded_file.read_text(encoding="utf-8")),
    }
    gate_by_arm: dict[str, list[dict]] = {}
    for arm in ("glm_base", "ultramarine"):
        gf = run_dir / f"{arm}_gate.json"
        gate_by_arm[arm] = json.loads(gf.read_text(encoding="utf-8")) if gf.exists() else []

    g2_path = Path(args.g2_regrade) if args.g2_regrade else (run_dir / "g2_regrade.json")
    g2_regrade = json.loads(g2_path.read_text(encoding="utf-8")) if g2_path.exists() else None

    audit_path = Path(args.manual_audit) if args.manual_audit else (run_dir / "manual_audit.json")
    manual_audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else None

    strict_floor = bool(args.strict_floor or args.run_id.lower().startswith("stage3"))
    report = build_stage3_report(
        run_id=args.run_id,
        gate_by_arm=gate_by_arm,
        graded_by_arm=graded_by_arm,
        g2_regrade=g2_regrade,
        manual_audit=manual_audit,
        min_paired_floor=args.min_paired_floor,
        strict_floor=strict_floor,
        n_resamples=args.n_resamples,
        seed=args.seed,
    )
    out_json = run_dir / "comparison_report.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    text_body = format_report_text(report)
    if args.out_text:
        out_txt = Path(args.out_text)
    elif args.run_id.lower().startswith("stage3"):
        out_txt = ROOT / "study" / "analysis" / "report.txt"
    else:
        out_txt = run_dir / "report.txt"
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text(text_body, encoding="utf-8")
    print(text_body)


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
    p_run.add_argument("--gate-version", choices=("v1", "v2"), default="v1")
    p_run.add_argument("--reconstruct", choices=("concat", "redact"), default="concat")
    p_run.add_argument("--nli-mode", choices=("off", "contradiction_only", "hybrid", "strict_all"), default="off")
    p_run.add_argument("--nli-tau", type=float, default=0.5)
    p_run.add_argument("--phi", type=float, default=0.5)
    p_run.add_argument("--limit", type=int, default=None)
    p_run.add_argument("--concurrency", type=int, default=3)
    p_run.add_argument("--skip-nli", action="store_true")
    p_run.add_argument("--cache-only", action="store_true")
    p_run.add_argument("--strict-prereg", action="store_true", help="Enforce PREREG.md §3 locked endpoints and sampling")
    p_run.add_argument("--allow-non-prereg", action="store_true", help="Bypass automatic strict PREREG check on test/stage3 runs")
    p_run.set_defaults(func=cmd_run)

    p_grade = sub.add_parser("grade", help="Grade raw and gated answers with Gemini rubric judge")
    p_grade.add_argument("--split", default=str(ROOT / "data" / "splits" / "dev.jsonl"))
    p_grade.add_argument("--arms", default="glm_base,ultramarine")
    p_grade.add_argument("--run-id", default="stage1_dev")
    p_grade.add_argument("--judge-model", default=None)
    p_grade.add_argument("--concurrency", type=int, default=3)
    p_grade.add_argument("--cache-only", action="store_true")
    p_grade.add_argument("--bypass-cache", action="store_true")
    p_grade.add_argument("--cache-namespace", default=None)
    p_grade.set_defaults(func=cmd_grade)

    p_g2 = sub.add_parser("g2-regrade", help="Run PREREG §4 G2 pass-2 judge re-grade on 20 seeded tasks")
    p_g2.add_argument("--split", default=str(ROOT / "data" / "splits" / "test.jsonl"))
    p_g2.add_argument("--run-id", default="stage3_confirmatory")
    p_g2.add_argument("--judge-model", default=None)
    p_g2.add_argument("--n-tasks", type=int, default=20)
    p_g2.add_argument("--seed", type=int, default=42)
    p_g2.add_argument("--cache-namespace", default="g2_pass2")
    p_g2.set_defaults(func=cmd_g2_regrade)

    p_rep = sub.add_parser("report", help="Compute PREREG.md §1/§4/§5/§7 paired Base vs. RL report")
    p_rep.add_argument("--run-id", default="stage1_dev")
    p_rep.add_argument("--g2-regrade", default=None, help="Path to g2_regrade.json (auto-discovered in run dir if omitted)")
    p_rep.add_argument("--manual-audit", default=None, help="Path to manual_audit.json (auto-discovered in run dir if omitted)")
    p_rep.add_argument("--out-text", default=None, help="Path for plain-text report (defaults to study/analysis/report.txt for stage3*)")
    p_rep.add_argument("--min-paired-floor", type=int, default=65)
    p_rep.add_argument("--strict-floor", action="store_true")
    p_rep.add_argument("--n-resamples", type=int, default=10_000)
    p_rep.add_argument("--seed", type=int, default=42)
    p_rep.set_defaults(func=cmd_report)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
