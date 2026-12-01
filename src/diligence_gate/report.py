"""PREREG.md-synced Stage 3 confirmatory analysis, guardrails, and verdict engine.

Implements:
- §1 Primary confirmatory hypotheses (H1 overall rubric B>A, H2 analytical-reasoning B>A,
  H3 arith_aware_survival_rate B!=A) with Holm-Bonferroni FWER at alpha=0.05,
  10,000-resample paired sign-flip permutation tests, and paired bootstrap 95% CIs.
- §4 Blocking guardrails (G-API, G1 anti-latch, G2 judge stability + manual audit).
- §5 Registered secondary & diagnostic endpoints.
- §7 Verdict decision matrix.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

from scipy.stats import spearmanr

from .stats import (
    cohens_kappa,
    holm_bonferroni,
    paired_bootstrap_ci,
    paired_permutation_pvalue,
    wilson_ci,
)

REQUIRED_SECTIONS = ("factual-accuracy", "analytical-reasoning", "risk-awareness")


def _safe_spearman(x: list[float], y: list[float]) -> dict[str, float | int | None]:
    if len(x) < 3 or len(set(x)) < 2 or len(set(y)) < 2:
        return {"n": len(x), "rho": None, "p_value": None}
    res = spearmanr(x, y)
    rho = float(res.statistic)
    pval = float(res.pvalue)
    if math.isnan(rho) or math.isnan(pval):
        return {"n": len(x), "rho": None, "p_value": None}
    return {"n": len(x), "rho": round(rho, 4), "p_value": round(pval, 6)}


def _is_clean_gate_row(row: dict[str, Any]) -> bool:
    return (
        not row.get("parse_error")
        and not row.get("api_error")
        and not row.get("degraded_request")
        and bool(row.get("gate_report"))
    )


def _eval_g_api(
    gate_by_arm: dict[str, list[dict[str, Any]]],
    paired_count: int,
    min_paired_floor: int,
    strict_floor: bool,
) -> dict[str, Any]:
    per_arm: dict[str, dict[str, Any]] = {}
    for arm in ("glm_base", "ultramarine"):
        rows = gate_by_arm.get(arm, [])
        total = len(rows)
        clean = sum(1 for r in rows if _is_clean_gate_row(r))
        degraded = sum(1 for r in rows if r.get("degraded_request"))
        parse_errs = sum(1 for r in rows if r.get("parse_error"))
        api_errs = sum(1 for r in rows if r.get("api_error"))
        rate = clean / total if total > 0 else 0.0
        lo, hi = wilson_ci(clean, total)
        per_arm[arm] = {
            "total_attempted": total,
            "clean_parsed": clean,
            "parse_errors": parse_errs,
            "api_errors": api_errs,
            "degraded_requests": degraded,
            "parse_rate": round(rate, 4),
            "parse_rate_wilson_95_ci": [round(lo, 4), round(hi, 4)],
            "meets_95pct_bar": rate >= 0.95,
        }
    rate_a = per_arm["glm_base"]["parse_rate"]
    rate_b = per_arm["ultramarine"]["parse_rate"]
    diff_abs = abs(rate_a - rate_b)
    meets_parity = diff_abs <= 0.05 + 1e-12
    meets_floor = paired_count >= min_paired_floor
    passed = (
        per_arm["glm_base"]["meets_95pct_bar"]
        and per_arm["ultramarine"]["meets_95pct_bar"]
        and meets_parity
        and (meets_floor if strict_floor else True)
    )
    return {
        "status": "PASS" if passed else "FAIL",
        "passed": passed,
        "arms": per_arm,
        "abs_parse_rate_diff": round(diff_abs, 4),
        "meets_5pp_parity_bar": meets_parity,
        "paired_analyzable_tasks": paired_count,
        "min_paired_floor": min_paired_floor,
        "meets_paired_floor": meets_floor,
        "strict_floor_enforced": strict_floor,
    }


def _eval_g1_anti_latch(
    graded_by_arm: dict[str, list[dict[str, Any]]],
    gate_by_arm: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    per_arm: dict[str, dict[str, Any]] = {}
    all_passed = True
    for arm in ("glm_base", "ultramarine"):
        clean_gate = [r for r in gate_by_arm.get(arm, []) if _is_clean_gate_row(r)]
        graded_rows = graded_by_arm.get(arm, [])
        total_for_abstain = len(clean_gate) if clean_gate else len(graded_rows)
        if clean_gate:
            abstained_cnt = sum(1 for r in clean_gate if r["gate_report"].get("abstained"))
        else:
            abstained_cnt = sum(1 for r in graded_rows if r.get("abstained"))
        abstain_rate = abstained_cnt / total_for_abstain if total_for_abstain > 0 else 1.0
        lo, hi = wilson_ci(abstained_cnt, total_for_abstain)

        non_abstained = [r for r in graded_rows if not r.get("abstained")]
        raw_fact = [
            float(r["raw_summary"]["section_scores"]["factual-accuracy"])
            for r in non_abstained
            if "factual-accuracy" in (r.get("raw_summary", {}).get("section_scores") or {})
            and "factual-accuracy" in (r.get("gated_summary", {}).get("section_scores") or {})
        ]
        gated_fact = [
            float(r["gated_summary"]["section_scores"]["factual-accuracy"])
            for r in non_abstained
            if "factual-accuracy" in (r.get("raw_summary", {}).get("section_scores") or {})
            and "factual-accuracy" in (r.get("gated_summary", {}).get("section_scores") or {})
        ]
        raw_mean = sum(raw_fact) / len(raw_fact) if raw_fact else 0.0
        gated_mean = sum(gated_fact) / len(gated_fact) if gated_fact else 0.0
        retention_ratio = (gated_mean / raw_mean) if raw_mean > 1e-12 else (1.0 if gated_mean == 0.0 and raw_fact else 0.0)

        per_task_ratios = [g / r for r, g in zip(raw_fact, gated_fact) if r > 1e-12]
        mean_per_task_retention = sum(per_task_ratios) / len(per_task_ratios) if per_task_ratios else None

        abstain_ok = abstain_rate <= 0.25 + 1e-12
        retention_ok = bool(raw_fact) and (retention_ratio >= 0.75 - 1e-12)
        arm_pass = abstain_ok and retention_ok
        if not arm_pass:
            all_passed = False

        per_arm[arm] = {
            "total_parsed": total_for_abstain,
            "abstained_count": abstained_cnt,
            "abstention_rate": round(abstain_rate, 4),
            "abstention_wilson_95_ci": [round(lo, 4), round(hi, 4)],
            "meets_25pct_abstention_ceiling": abstain_ok,
            "non_abstained_graded": len(raw_fact),
            "raw_factual_mean": round(raw_mean, 4),
            "gated_factual_mean": round(gated_mean, 4),
            "factual_retention_ratio": round(retention_ratio, 4),
            "mean_per_task_factual_retention": round(mean_per_task_retention, 4) if mean_per_task_retention is not None else None,
            "meets_75pct_retention_floor": retention_ok,
            "passed": arm_pass,
        }
    return {
        "status": "PASS" if all_passed else "FAIL",
        "passed": all_passed,
        "arms": per_arm,
    }


def _eval_g2_audit(
    g2_regrade: dict[str, Any] | None,
    manual_audit: dict[str, Any] | None,
) -> dict[str, Any]:
    # 1. Judge stability (Cohen's kappa >= 0.80)
    if g2_regrade is None:
        judge_block: dict[str, Any] = {"status": "PENDING", "passed": None, "cohens_kappa": None}
    else:
        if "cohens_kappa" in g2_regrade and g2_regrade["cohens_kappa"] is not None:
            kappa = float(g2_regrade["cohens_kappa"])
        elif "y_pass1" in g2_regrade and "y_pass2" in g2_regrade:
            kappa = cohens_kappa(g2_regrade["y_pass1"], g2_regrade["y_pass2"])
        else:
            raise ValueError("g2_regrade must provide 'cohens_kappa' or ('y_pass1', 'y_pass2').")
        j_pass = kappa >= 0.80 - 1e-12
        judge_block = {
            "status": "PASS" if j_pass else "FAIL",
            "passed": j_pass,
            "cohens_kappa": round(kappa, 4),
            "threshold": 0.80,
            "n_tasks": g2_regrade.get("n_tasks"),
            "n_answers": g2_regrade.get("n_answers"),
            "n_criteria": g2_regrade.get("n_criteria"),
        }

    # 2. Manual 30-claim denied audit (false-alarm rate <= 20%, i.e., precision >= 80%)
    if manual_audit is None:
        manual_block: dict[str, Any] = {
            "status": "PENDING",
            "passed": None,
            "false_alarm_rate": None,
            "gate_precision": None,
            "h3_confounded_by_gate_precision": None,
        }
    else:
        if "claims" in manual_audit and isinstance(manual_audit["claims"], list):
            claims = manual_audit["claims"]
            true_ungrounded = sum(1 for c in claims if c.get("verdict") == "true_ungrounded")
            false_alarm = sum(1 for c in claims if c.get("verdict") == "false_alarm")
        else:
            true_ungrounded = int(manual_audit.get("true_ungrounded", 0))
            false_alarm = int(manual_audit.get("false_alarm", 0))
        total_audited = true_ungrounded + false_alarm
        if total_audited <= 0:
            raise ValueError("manual_audit must contain at least one audited denied claim.")
        precision = true_ungrounded / total_audited
        fa_rate = false_alarm / total_audited
        p_lo, p_hi = wilson_ci(true_ungrounded, total_audited)
        confounded = fa_rate > 0.20 + 1e-12
        m_pass = not confounded
        manual_block = {
            "status": "PASS" if m_pass else "FAIL",
            "passed": m_pass,
            "total_audited": total_audited,
            "true_ungrounded": true_ungrounded,
            "false_alarm": false_alarm,
            "gate_precision": round(precision, 4),
            "precision_wilson_95_ci": [round(p_lo, 4), round(p_hi, 4)],
            "false_alarm_rate": round(fa_rate, 4),
            "max_false_alarm_bar": 0.20,
            "h3_confounded_by_gate_precision": confounded,
        }

    if judge_block["passed"] is False or manual_block["passed"] is False:
        status = "FAIL"
        passed: bool | None = False
    elif judge_block["passed"] is True and manual_block["passed"] is True:
        status = "PASS"
        passed = True
    else:
        status = "PENDING"
        passed = None

    return {
        "status": status,
        "passed": passed,
        "judge_stability": judge_block,
        "manual_denied_audit": manual_block,
    }


def _active_error_odds_ratio(graded_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Odds ratio of raw active-error occurrence on low (<0.50) vs high (>=0.50) gate survival."""
    low_err = low_ok = high_err = high_ok = 0
    for r in graded_rows:
        surv = float(r.get("gate_survival_arith", 0.0))
        has_err = int(r.get("raw_summary", {}).get("active_error_count", 0)) > 0
        if surv < 0.50:
            if has_err:
                low_err += 1
            else:
                low_ok += 1
        else:
            if has_err:
                high_err += 1
            else:
                high_ok += 1
    # Haldane-Anscombe +0.5 correction if any cell is zero
    if min(low_err, low_ok, high_err, high_ok) == 0:
        or_val = ((low_err + 0.5) * (high_ok + 0.5)) / ((low_ok + 0.5) * (high_err + 0.5))
        corrected = True
    else:
        or_val = (low_err * high_ok) / (low_ok * high_err)
        corrected = False
    return {
        "low_surv_with_error": low_err,
        "low_surv_no_error": low_ok,
        "high_surv_with_error": high_err,
        "high_surv_no_error": high_ok,
        "odds_ratio": round(or_val, 4),
        "haldane_anscombe_corrected": corrected,
    }


def build_stage3_report(
    run_id: str,
    gate_by_arm: dict[str, list[dict[str, Any]]],
    graded_by_arm: dict[str, list[dict[str, Any]]],
    *,
    g2_regrade: dict[str, Any] | None = None,
    manual_audit: dict[str, Any] | None = None,
    min_paired_floor: int = 65,
    strict_floor: bool = False,
    n_resamples: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute the full PREREG.md §1/§4/§5/§7 confirmatory report."""
    base_graded = {int(r["dataset_id"]): r for r in graded_by_arm.get("glm_base", [])}
    rl_graded = {int(r["dataset_id"]): r for r in graded_by_arm.get("ultramarine", [])}
    common_ids = sorted(set(base_graded) & set(rl_graded))
    if not common_ids:
        raise ValueError("No overlapping graded task IDs between glm_base and ultramarine.")

    # --- §1 Primary Confirmatory Hypotheses ---
    h1_a = [float(base_graded[i]["raw_summary"]["normalized_score"]) for i in common_ids]
    h1_b = [float(rl_graded[i]["raw_summary"]["normalized_score"]) for i in common_ids]

    h2_ids = [
        i
        for i in common_ids
        if "analytical-reasoning" in (base_graded[i]["raw_summary"].get("section_scores") or {})
        and "analytical-reasoning" in (rl_graded[i]["raw_summary"].get("section_scores") or {})
    ]
    if not h2_ids:
        raise ValueError("No paired tasks contain 'analytical-reasoning' section scores.")
    h2_a = [float(base_graded[i]["raw_summary"]["section_scores"]["analytical-reasoning"]) for i in h2_ids]
    h2_b = [float(rl_graded[i]["raw_summary"]["section_scores"]["analytical-reasoning"]) for i in h2_ids]

    h3_a = [float(base_graded[i]["gate_survival_arith"]) for i in common_ids]
    h3_b = [float(rl_graded[i]["gate_survival_arith"]) for i in common_ids]

    raw_pvals = {
        "H1_overall_rubric": paired_permutation_pvalue(h1_a, h1_b, n_resamples=n_resamples, seed=seed, two_sided=False),
        "H2_analytical_reasoning": paired_permutation_pvalue(h2_a, h2_b, n_resamples=n_resamples, seed=seed, two_sided=False),
        "H3_grounding_survival": paired_permutation_pvalue(h3_a, h3_b, n_resamples=n_resamples, seed=seed, two_sided=True),
    }
    hb = holm_bonferroni(raw_pvals, alpha=0.05)

    primary = {
        "H1_overall_rubric": {
            "direction": "one_sided_B_gt_A",
            **paired_bootstrap_ci(h1_a, h1_b, n_resamples=n_resamples, seed=seed),
            **hb["H1_overall_rubric"],
        },
        "H2_analytical_reasoning": {
            "direction": "one_sided_B_gt_A",
            **paired_bootstrap_ci(h2_a, h2_b, n_resamples=n_resamples, seed=seed),
            **hb["H2_analytical_reasoning"],
        },
        "H3_grounding_survival": {
            "direction": "two_sided_B_ne_A",
            **paired_bootstrap_ci(h3_a, h3_b, n_resamples=n_resamples, seed=seed),
            **hb["H3_grounding_survival"],
        },
    }

    # --- §4 Hard Guardrails ---
    g_api = _eval_g_api(gate_by_arm, len(common_ids), min_paired_floor=min_paired_floor, strict_floor=strict_floor)
    g1 = _eval_g1_anti_latch(graded_by_arm, gate_by_arm)
    g2 = _eval_g2_audit(g2_regrade, manual_audit)

    any_failed = (not g_api["passed"]) or (not g1["passed"]) or (g2["passed"] is False)
    any_pending = (not any_failed) and (g2["passed"] is None)

    # --- §5 Registered Secondary & Diagnostic Endpoints ---
    strict_a = [float(base_graded[i]["gate_survival_strict"]) for i in common_ids]
    strict_b = [float(rl_graded[i]["gate_survival_strict"]) for i in common_ids]

    base_gate_map = {int(r["dataset_id"]): r for r in gate_by_arm.get("glm_base", []) if _is_clean_gate_row(r)}
    rl_gate_map = {int(r["dataset_id"]): r for r in gate_by_arm.get("ultramarine", []) if _is_clean_gate_row(r)}

    anchors_sec: dict[str, Any] = {}
    efficiency_sec: dict[str, Any] = {}
    logprob_corr_sec: dict[str, Any] = {}
    rescued_sec: dict[str, Any] = {}

    for arm, gmap in (("glm_base", base_gate_map), ("ultramarine", rl_gate_map)):
        acounts: Counter[str] = Counter()
        comp_toks: list[float] = []
        reas_toks: list[float] = []
        ms_vals: list[float] = []
        lp_means: list[float] = []
        lp_p10s: list[float] = []
        lp_survs: list[float] = []
        rescued_claims = 0
        total_claims = 0

        for tid in common_ids:
            row = gmap.get(tid)
            if not row:
                continue
            gr = row["gate_report"]
            total_claims += int(gr.get("total_claims", 0))
            for v in gr.get("verdicts", []):
                if v.get("rescued_by_abs_floor"):
                    rescued_claims += 1
                for a in v.get("anchors", []):
                    acounts[a["status"]] += 1
            if row.get("elapsed_ms") is not None:
                ms_vals.append(float(row["elapsed_ms"]))
            u = row.get("usage") or {}
            if u.get("completion_tokens") is not None:
                comp_toks.append(float(u["completion_tokens"]))
            det = u.get("completion_tokens_details") or {}
            if det.get("reasoning_tokens") is not None:
                reas_toks.append(float(det["reasoning_tokens"]))
            lps = row.get("logprobs_summary")
            if isinstance(lps, dict) and lps.get("mean_logprob") is not None and lps.get("p10_logprob") is not None:
                lp_means.append(float(lps["mean_logprob"]))
                lp_p10s.append(float(lps["p10_logprob"]))
                lp_survs.append(float(gr["arith_aware_survival_rate"]))

        tot_q = sum(acounts.values())
        anchors_sec[arm] = {
            "total_quotes": tot_q,
            "exact_rate": round(acounts["EXACT"] / tot_q, 4) if tot_q else None,
            "counts": {k: acounts[k] for k in ("EXACT", "WHITESPACE_ONLY", "NOT_FOUND", "CHUNK_UNKNOWN")},
        }
        efficiency_sec[arm] = {
            "n": len(ms_vals),
            "mean_completion_tokens": round(sum(comp_toks) / len(comp_toks), 1) if comp_toks else None,
            "mean_reasoning_tokens": round(sum(reas_toks) / len(reas_toks), 1) if reas_toks else None,
            "mean_elapsed_ms": round(sum(ms_vals) / len(ms_vals), 1) if ms_vals else None,
        }
        logprob_corr_sec[arm] = {
            "mean_logprob_vs_survival": _safe_spearman(lp_means, lp_survs),
            "p10_logprob_vs_survival": _safe_spearman(lp_p10s, lp_survs),
        }
        rescued_sec[arm] = {
            "rescued_claims": rescued_claims,
            "total_claims": total_claims,
            "rescued_rate": round(rescued_claims / total_claims, 4) if total_claims else 0.0,
        }

    # Rubric section breakdown (raw + gated)
    section_breakdown: dict[str, Any] = {}
    for sec in REQUIRED_SECTIONS:
        sec_ids = [
            i
            for i in common_ids
            if sec in (base_graded[i]["raw_summary"].get("section_scores") or {})
            and sec in (rl_graded[i]["raw_summary"].get("section_scores") or {})
        ]
        if not sec_ids:
            continue
        section_breakdown[sec] = {
            "raw": paired_bootstrap_ci(
                [float(base_graded[i]["raw_summary"]["section_scores"][sec]) for i in sec_ids],
                [float(rl_graded[i]["raw_summary"]["section_scores"][sec]) for i in sec_ids],
                n_resamples=n_resamples,
                seed=seed,
            ),
            "gated": paired_bootstrap_ci(
                [float(base_graded[i]["gated_summary"]["section_scores"][sec]) for i in sec_ids],
                [float(rl_graded[i]["gated_summary"]["section_scores"][sec]) for i in sec_ids],
                n_resamples=n_resamples,
                seed=seed,
            ),
        }

    # Active-error suppression
    active_errors_sec: dict[str, Any] = {}
    for arm, gdict in (("glm_base", base_graded), ("ultramarine", rl_graded)):
        paired_rows = [gdict[i] for i in common_ids]
        raw_errs = sum(int(r["raw_summary"]["active_error_count"]) for r in paired_rows)
        gated_errs = sum(int(r["gated_summary"]["active_error_count"]) for r in paired_rows)
        active_errors_sec[arm] = {
            "n_tasks": len(paired_rows),
            "raw_active_errors": raw_errs,
            "raw_rate_per_task": round(raw_errs / len(paired_rows), 4),
            "gated_active_errors": gated_errs,
            "gated_rate_per_task": round(gated_errs / len(paired_rows), 4),
            "low_vs_high_survival_odds_ratio": _active_error_odds_ratio(paired_rows),
        }

    # --- §7 Verdict Decision Matrix ---
    h1_sig = primary["H1_overall_rubric"]["significant"]
    h2_sig = primary["H2_analytical_reasoning"]["significant"]
    h3_sig = primary["H3_grounding_survival"]["significant"]
    h3_diff = primary["H3_grounding_survival"]["mean_diff"]

    if any_failed:
        verdict_code = "GUARDRAIL_FAILED"
        verdict_label = "GUARDRAIL FAILED — GAIN NOT CLEAN"
    else:
        if h1_sig or h2_sig:
            if h3_sig and h3_diff < 0:
                base_code = "FAITHFULNESS_VS_SYNTHESIS_TRADEOFF"
                base_label = "FAITHFULNESS-VS-SYNTHESIS TRADEOFF"
            else:
                base_code = "CLEAN_POSITIVE"
                base_label = "CLEAN POSITIVE"
        elif h3_sig:
            base_code = "GROUNDING_ONLY_SHIFT"
            base_label = "GROUNDING-ONLY SHIFT (NO RUBRIC LIFT)"
        else:
            base_code = "CLEAN_NULL_HARNESS_ATTRIBUTION"
            base_label = "CLEAN NULL (HARNESS ATTRIBUTION)"

        if any_pending:
            verdict_code = f"PROVISIONAL_{base_code}"
            verdict_label = f"PROVISIONAL (G2 PENDING) — {base_label}"
        else:
            verdict_code = base_code
            verdict_label = base_label

    return {
        "run_id": run_id,
        "paired_tasks": len(common_ids),
        "n_resamples": n_resamples,
        "seed": seed,
        "primary_hypotheses": primary,
        "holm_bonferroni": hb,
        "guardrails": {
            "G_API": g_api,
            "G1": g1,
            "G2": g2,
            "any_failed": any_failed,
            "any_pending": any_pending,
        },
        "secondary_endpoints": {
            "strict_survival_vs_arith": {
                "strict": paired_bootstrap_ci(strict_a, strict_b, n_resamples=n_resamples, seed=seed),
                "arith_aware": paired_bootstrap_ci(h3_a, h3_b, n_resamples=n_resamples, seed=seed),
            },
            "quote_anchors": anchors_sec,
            "rubric_sections": section_breakdown,
            "active_error_suppression": active_errors_sec,
            "efficiency": efficiency_sec,
            "token_confidence_spearman": logprob_corr_sec,
            "rescued_by_abs_floor": rescued_sec,
        },
        "verdict": {
            "code": verdict_code,
            "label": verdict_label,
        },
    }


def format_report_text(report: dict[str, Any]) -> str:
    """Render a clean plain-text report suitable for study/analysis/report.txt."""
    lines: list[str] = []
    lines.append(f"DILIGENCE-GATE STAGE 3 REPORT — run_id={report['run_id']}")
    lines.append("=" * 76)
    lines.append(f"VERDICT: {report['verdict']['label']} ({report['verdict']['code']})")
    lines.append(f"Paired analyzable tasks: {report['paired_tasks']} (resamples={report['n_resamples']}, seed={report['seed']})")
    lines.append("")

    lines.append("1. PRIMARY CONFIRMATORY HYPOTHESES (PREREG §1, Holm-Bonferroni alpha=0.05)")
    lines.append("-" * 76)
    for name, d in report["primary_hypotheses"].items():
        sig = "SIGNIFICANT" if d["significant"] else "null"
        lines.append(
            f"  {name:<26} ({d['direction']}): "
            f"A={d['mean_a']:.4f}  B={d['mean_b']:.4f}  diff={d['mean_diff']:+.4f} "
            f"95% CI [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}]  "
            f"p={d['raw_p']:.4f}  adj_p={d['adj_p']:.4f}  [{sig}]"
        )
    lines.append("")

    lines.append("2. HARD GUARDRAILS (PREREG §4)")
    lines.append("-" * 76)
    g = report["guardrails"]
    ga = g["G_API"]
    lines.append(
        f"  G-API [{ga['status']}]: glm_base={ga['arms']['glm_base']['parse_rate']:.1%} "
        f"({ga['arms']['glm_base']['clean_parsed']}/{ga['arms']['glm_base']['total_attempted']}), "
        f"ultramarine={ga['arms']['ultramarine']['parse_rate']:.1%} "
        f"({ga['arms']['ultramarine']['clean_parsed']}/{ga['arms']['ultramarine']['total_attempted']}), "
        f"abs_diff={ga['abs_parse_rate_diff']:.1%}, paired={ga['paired_analyzable_tasks']} "
        f"(floor={ga['min_paired_floor']}, enforced={ga['strict_floor_enforced']})"
    )
    g1 = g["G1"]
    lines.append(
        f"  G1    [{g1['status']}]: "
        f"glm_base abstain={g1['arms']['glm_base']['abstention_rate']:.1%}, "
        f"fact_ret={g1['arms']['glm_base']['factual_retention_ratio']:.1%} | "
        f"ultramarine abstain={g1['arms']['ultramarine']['abstention_rate']:.1%}, "
        f"fact_ret={g1['arms']['ultramarine']['factual_retention_ratio']:.1%}"
    )
    g2 = g["G2"]
    lines.append(
        f"  G2    [{g2['status']}]: "
        f"judge_kappa={g2['judge_stability']['cohens_kappa']} ({g2['judge_stability']['status']}), "
        f"manual_fa_rate={g2['manual_denied_audit']['false_alarm_rate']} ({g2['manual_denied_audit']['status']})"
    )
    lines.append("")

    lines.append("3. REGISTERED SECONDARY & DIAGNOSTIC ENDPOINTS (PREREG §5)")
    lines.append("-" * 76)
    sec = report["secondary_endpoints"]
    st = sec["strict_survival_vs_arith"]["strict"]
    ar = sec["strict_survival_vs_arith"]["arith_aware"]
    lines.append(
        f"  Strict survival: A={st['mean_a']:.4f} B={st['mean_b']:.4f} diff={st['mean_diff']:+.4f} "
        f"[{st['ci_low']:+.4f}, {st['ci_high']:+.4f}]"
    )
    lines.append(
        f"  Arith  survival: A={ar['mean_a']:.4f} B={ar['mean_b']:.4f} diff={ar['mean_diff']:+.4f} "
        f"[{ar['ci_low']:+.4f}, {ar['ci_high']:+.4f}]"
    )
    for arm in ("glm_base", "ultramarine"):
        qa = sec["quote_anchors"][arm]
        ae = sec["active_error_suppression"][arm]
        ef = sec["efficiency"][arm]
        rb = sec["rescued_by_abs_floor"][arm]
        lp = sec["token_confidence_spearman"][arm]["mean_logprob_vs_survival"]
        lines.append(
            f"  {arm:<12}: quotes_EXACT={qa['exact_rate']} {qa['counts']} | "
            f"active_err raw={ae['raw_active_errors']} -> gated={ae['gated_active_errors']} "
            f"(OR={ae['low_vs_high_survival_odds_ratio']['odds_ratio']}) | "
            f"tok={ef['mean_completion_tokens']} (reas={ef['mean_reasoning_tokens']}) ms={ef['mean_elapsed_ms']} | "
            f"abs_floor_rescued={rb['rescued_claims']}/{rb['total_claims']} | "
            f"spearman_lp={lp['rho']} (p={lp['p_value']})"
        )
    lines.append("")
    lines.append("  Rubric Sections (raw / gated):")
    for sname, sdata in sec["rubric_sections"].items():
        r = sdata["raw"]
        gd = sdata["gated"]
        lines.append(
            f"    {sname:<22} RAW  A={r['mean_a']:.4f} B={r['mean_b']:.4f} diff={r['mean_diff']:+.4f} "
            f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]"
        )
        lines.append(
            f"    {sname:<22} GATE A={gd['mean_a']:.4f} B={gd['mean_b']:.4f} diff={gd['mean_diff']:+.4f} "
            f"[{gd['ci_low']:+.4f}, {gd['ci_high']:+.4f}]"
        )
    return "\n".join(lines) + "\n"
