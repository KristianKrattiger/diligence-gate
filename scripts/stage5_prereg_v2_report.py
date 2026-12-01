"""Confirmatory statistical report generator for PREREG_V2 (data/splits/reserve.jsonl, N=55).

Implements the exact registered protocol in study/PREREG_V2.md:
- Primary Holm-Bonferroni alpha=0.05 family:
    H1_v2: Overall raw rubric (one-sided B > A)
    H2_v2: Factual-accuracy attenuation DiD under Gate v2.1:
           (B_raw - A_raw) - (B_gated - A_gated) > 0 (one-sided > 0)
    H3_v2: Gate v2.1 arithmetic-aware survival deficit (one-sided B < A)
- Hard guardrails: G-API (N >= 45 paired, >=95%, <=5pp gap), G1 (abstain <=25%, fact ret >=75%),
  G2 (standalone G2a kappa >= 0.80, G2b manual FA <= 20%).
- Registered secondary & diagnostic endpoints (§5).
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from scipy.stats import fisher_exact, spearmanr

from diligence_gate.stats import (
    holm_bonferroni,
    paired_bootstrap_ci,
    paired_permutation_pvalue,
    wilson_ci,
)

ROOT = Path(__file__).resolve().parents[1]


def _one_sided_gt(arm_a: list[float], arm_b: list[float], *, n_resamples: int, seed: int) -> dict[str, Any]:
    ci = paired_bootstrap_ci(arm_a, arm_b, n_resamples=n_resamples, seed=seed)
    p = paired_permutation_pvalue(arm_a, arm_b, n_resamples=n_resamples, seed=seed, two_sided=False)
    return {**ci, "raw_p": p}


def _one_sided_lt(arm_a: list[float], arm_b: list[float], *, n_resamples: int, seed: int) -> dict[str, Any]:
    ci = paired_bootstrap_ci(arm_a, arm_b, n_resamples=n_resamples, seed=seed)
    # B < A is equivalent to A > B -> swap arguments for one-sided >
    p = paired_permutation_pvalue(arm_b, arm_a, n_resamples=n_resamples, seed=seed, two_sided=False)
    return {**ci, "raw_p": p}


def _sample_g2b_audit(run_dir: Path, seed: int = 42, per_arm: int = 15) -> Path:
    rng = random.Random(seed)
    sample: list[dict[str, Any]] = []
    for arm in ("glm_base", "ultramarine"):
        rows = json.loads((run_dir / f"{arm}_gate.json").read_text(encoding="utf-8"))
        denied_pool: list[dict[str, Any]] = []
        for r in rows:
            if r.get("parse_error") or r.get("api_error"):
                continue
            tid = int(r["dataset_id"])
            for v in r["gate_report"]["verdicts"]:
                if not v["arith_aware_admitted"]:
                    denied_pool.append(
                        {
                            "arm": arm,
                            "dataset_id": tid,
                            "claim_id": v["claim_id"],
                            "kind": v["kind"],
                            "text": v["text"],
                            "denial_codes": v["denial_codes"],
                            "arith_aware_new_terms": v["arith_aware_new_terms"],
                            "derivation_ok": v["derivation_ok"],
                            "derivation_detail": v["derivation_detail"],
                            "anchors": v["anchors"],
                        }
                    )
        chosen = rng.sample(denied_pool, min(per_arm, len(denied_pool)))
        for idx, item in enumerate(chosen, start=1):
            item["sample_id"] = f"{arm}_{idx:02d}"
            item["label"] = None
            item["reason"] = ""
            sample.append(item)
    out = run_dir / f"manual_audit_sample_30_seed{seed}.json"
    if not out.exists():
        out.write_text(json.dumps(sample, indent=2) + "\n", encoding="utf-8")
    return out


def build_prereg_v2_report(
    run_dir: Path,
    *,
    manual_audit_path: Path | None = None,
    n_resamples: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    gate_by_arm = {
        arm: json.loads((run_dir / f"{arm}_gate.json").read_text(encoding="utf-8"))
        for arm in ("glm_base", "ultramarine")
    }
    graded_by_arm = {
        arm: json.loads((run_dir / f"{arm}_graded.json").read_text(encoding="utf-8"))
        for arm in ("glm_base", "ultramarine")
    }
    g2_path = run_dir / "g2_regrade.json"
    g2_regrade = json.loads(g2_path.read_text(encoding="utf-8")) if g2_path.exists() else None
    audit_path = manual_audit_path or (run_dir / "manual_audit.json")
    manual_audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else None

    # Maps by dataset_id
    g_map = {
        arm: {
            int(r["dataset_id"]): r
            for r in rows
            if not r.get("parse_error") and not r.get("api_error") and not r.get("degraded_request")
        }
        for arm, rows in gate_by_arm.items()
    }
    gr_map = {arm: {int(r["dataset_id"]): r for r in rows} for arm, rows in graded_by_arm.items()}
    ids = sorted(set(gr_map["glm_base"]) & set(gr_map["ultramarine"]))

    # Primary hypotheses (PREREG_V2 §2)
    a_raw_all = [gr_map["glm_base"][i]["raw_summary"]["normalized_score"] for i in ids]
    b_raw_all = [gr_map["ultramarine"][i]["raw_summary"]["normalized_score"] for i in ids]
    h1 = _one_sided_gt(a_raw_all, b_raw_all, n_resamples=n_resamples, seed=seed)

    # H2_v2 DiD: (B_raw - A_raw) - (B_gated - A_gated) > 0
    # Equivalently: (B_raw - B_gated) > (A_raw - A_gated) -> drop_B > drop_A
    a_fact_drop = [
        gr_map["glm_base"][i]["raw_summary"]["section_scores"].get("factual-accuracy", 0.0)
        - gr_map["glm_base"][i]["gated_summary"]["section_scores"].get("factual-accuracy", 0.0)
        for i in ids
    ]
    b_fact_drop = [
        gr_map["ultramarine"][i]["raw_summary"]["section_scores"].get("factual-accuracy", 0.0)
        - gr_map["ultramarine"][i]["gated_summary"]["section_scores"].get("factual-accuracy", 0.0)
        for i in ids
    ]
    h2 = _one_sided_gt(a_fact_drop, b_fact_drop, n_resamples=n_resamples, seed=seed)

    a_surv = [g_map["glm_base"][i]["gate_report"]["arith_aware_survival_rate"] for i in ids]
    b_surv = [g_map["ultramarine"][i]["gate_report"]["arith_aware_survival_rate"] for i in ids]
    h3 = _one_sided_lt(a_surv, b_surv, n_resamples=n_resamples, seed=seed)

    holm = holm_bonferroni(
        {
            "H1_v2_overall_raw_rubric": h1["raw_p"],
            "H2_v2_factual_gating_did": h2["raw_p"],
            "H3_v2_gate_v2_1_survival": h3["raw_p"],
        },
        alpha=0.05,
    )
    primary = {
        "H1_v2_overall_raw_rubric": {
            "direction": "one_sided_B_gt_A",
            **h1,
            **holm["H1_v2_overall_raw_rubric"],
        },
        "H2_v2_factual_gating_did": {
            "direction": "one_sided_dropB_gt_dropA",
            **h2,
            **holm["H2_v2_factual_gating_did"],
        },
        "H3_v2_gate_v2_1_survival": {
            "direction": "one_sided_B_lt_A",
            **h3,
            **holm["H3_v2_gate_v2_1_survival"],
        },
    }

    # Guardrails (§4)
    g_api_arms: dict[str, Any] = {}
    for arm in ("glm_base", "ultramarine"):
        rows = gate_by_arm[arm]
        n_att = len(rows)
        n_clean = len(g_map[arm])
        rate = n_clean / n_att if n_att else 0.0
        lo, hi = wilson_ci(n_clean, n_att)
        g_api_arms[arm] = {
            "total_attempted": n_att,
            "clean_parsed": n_clean,
            "parse_rate": round(rate, 4),
            "wilson_95_ci": [round(lo, 4), round(hi, 4)],
            "meets_95pct_bar": rate >= 0.95,
        }
    abs_gap = abs(g_api_arms["glm_base"]["parse_rate"] - g_api_arms["ultramarine"]["parse_rate"])
    g_api_pass = (
        g_api_arms["glm_base"]["meets_95pct_bar"]
        and g_api_arms["ultramarine"]["meets_95pct_bar"]
        and abs_gap <= 0.05
        and len(ids) >= 45
    )

    g1_arms: dict[str, Any] = {}
    for arm in ("glm_base", "ultramarine"):
        rows = list(g_map[arm].values())
        n_p = len(rows)
        n_abs = sum(1 for r in rows if r["gate_report"]["abstained"])
        abs_rate = n_abs / n_p if n_p else 0.0
        non_abs_ids = [int(r["dataset_id"]) for r in rows if not r["gate_report"]["abstained"] and int(r["dataset_id"]) in gr_map[arm]]
        raw_f = sum(gr_map[arm][i]["raw_summary"]["section_scores"].get("factual-accuracy", 0.0) for i in non_abs_ids) / max(1, len(non_abs_ids))
        gat_f = sum(gr_map[arm][i]["gated_summary"]["section_scores"].get("factual-accuracy", 0.0) for i in non_abs_ids) / max(1, len(non_abs_ids))
        ret = gat_f / raw_f if raw_f > 0 else 0.0
        raw_o = sum(gr_map[arm][i]["raw_summary"]["normalized_score"] for i in non_abs_ids) / max(1, len(non_abs_ids))
        gat_o = sum(gr_map[arm][i]["gated_summary"]["normalized_score"] for i in non_abs_ids) / max(1, len(non_abs_ids))
        g1_arms[arm] = {
            "abstained_count": n_abs,
            "total_parsed": n_p,
            "abstention_rate": round(abs_rate, 4),
            "meets_25pct_ceiling": abs_rate <= 0.25,
            "non_abstained_graded": len(non_abs_ids),
            "raw_factual_mean": round(raw_f, 4),
            "gated_factual_mean": round(gat_f, 4),
            "factual_retention_ratio": round(ret, 4),
            "overall_retention_ratio": round(gat_o / raw_o, 4) if raw_o > 0 else 0.0,
            "meets_75pct_retention_floor": ret >= 0.75,
            "passed": (abs_rate <= 0.25) and (ret >= 0.75),
        }
    g1_pass = g1_arms["glm_base"]["passed"] and g1_arms["ultramarine"]["passed"]

    # G2
    if g2_regrade is not None:
        g2a_pass = bool(g2_regrade["cohens_kappa"] >= 0.80)
        g2a_obj = {
            "status": "PASS" if g2a_pass else "FAIL",
            "passed": g2a_pass,
            "cohens_kappa": g2_regrade["cohens_kappa"],
            "n_criteria": g2_regrade["n_criteria"],
            "n_answers": g2_regrade["n_answers"],
        }
    else:
        g2a_obj = {"status": "PENDING", "passed": None, "cohens_kappa": None}

    if manual_audit is not None:
        labels = [item.get("label") for item in manual_audit if item.get("label") in {"true_ungrounded", "false_alarm"}]
        n_aud = len(labels)
        n_fa = sum(1 for x in labels if x == "false_alarm")
        n_tu = n_aud - n_fa
        fa_rate = n_fa / n_aud if n_aud else 1.0
        prec = n_tu / n_aud if n_aud else 0.0
        plo, phi = wilson_ci(n_tu, n_aud)
        g2b_pass = fa_rate <= 0.20
        per_arm_audit = {}
        for arm in ("glm_base", "ultramarine"):
            al = [item.get("label") for item in manual_audit if item.get("arm") == arm and item.get("label") in {"true_ungrounded", "false_alarm"}]
            per_arm_audit[arm] = {
                "n": len(al),
                "true_ungrounded": sum(1 for x in al if x == "true_ungrounded"),
                "false_alarm": sum(1 for x in al if x == "false_alarm"),
            }
        g2b_obj = {
            "status": "PASS" if g2b_pass else "FAIL",
            "passed": g2b_pass,
            "n_audited": n_aud,
            "true_ungrounded": n_tu,
            "false_alarm": n_fa,
            "false_alarm_rate": round(fa_rate, 4),
            "precision": round(prec, 4),
            "precision_wilson_95_ci": [round(plo, 4), round(phi, 4)],
            "per_arm": per_arm_audit,
        }
    else:
        g2b_obj = {"status": "PENDING", "passed": None}

    g2_statuses = [g2a_obj["status"], g2b_obj["status"]]
    g2_status = "FAIL" if "FAIL" in g2_statuses else ("PENDING" if "PENDING" in g2_statuses else "PASS")

    # Secondary endpoints (§5)
    sections = {}
    for sec in ("factual-accuracy", "analytical-reasoning", "risk-awareness"):
        sections[sec] = {
            "raw": paired_bootstrap_ci(
                [gr_map["glm_base"][i]["raw_summary"]["section_scores"].get(sec, 0.0) for i in ids],
                [gr_map["ultramarine"][i]["raw_summary"]["section_scores"].get(sec, 0.0) for i in ids],
                n_resamples=n_resamples,
                seed=seed,
            ),
            "gated": paired_bootstrap_ci(
                [gr_map["glm_base"][i]["gated_summary"]["section_scores"].get(sec, 0.0) for i in ids],
                [gr_map["ultramarine"][i]["gated_summary"]["section_scores"].get(sec, 0.0) for i in ids],
                n_resamples=n_resamples,
                seed=seed,
            ),
        }
    overall_gated = paired_bootstrap_ci(
        [gr_map["glm_base"][i]["gated_summary"]["normalized_score"] for i in ids],
        [gr_map["ultramarine"][i]["gated_summary"]["normalized_score"] for i in ids],
        n_resamples=n_resamples,
        seed=seed,
    )
    strict_surv = paired_bootstrap_ci(
        [g_map["glm_base"][i]["gate_report"]["strict_survival_rate"] for i in ids],
        [g_map["ultramarine"][i]["gate_report"]["strict_survival_rate"] for i in ids],
        n_resamples=n_resamples,
        seed=seed,
    )

    # Pooled claim-level denial OR + diagnostics
    diag = {}
    den_counts_pair = {}
    for arm in ("glm_base", "ultramarine"):
        rows = [g_map[arm][i] for i in ids]
        tot_c = sum(r["gate_report"]["total_claims"] for r in rows)
        adm_c = sum(r["gate_report"]["arith_aware_admitted_count"] for r in rows)
        den_c = tot_c - adm_c
        den_counts_pair[arm] = (den_c, adm_c)
        anchors = Counter(a["status"] for r in rows for v in r["gate_report"]["verdicts"] for a in v["anchors"])
        codes = Counter(c for r in rows for v in r["gate_report"]["verdicts"] for c in v["denial_codes"])
        raw_neg = sum(gr_map[arm][i]["raw_summary"]["active_error_count"] for i in ids)
        gat_neg = sum(gr_map[arm][i]["gated_summary"]["active_error_count"] for i in ids)
        smug_n = sum((r["gate_report"].get("redaction_stats") or {}).get("smuggled_numbers_blocked", 0) for r in rows)
        smug_s = sum((r["gate_report"].get("redaction_stats") or {}).get("redacted_pass2_smuggled", 0) for r in rows)
        p1_s = sum((r["gate_report"].get("redaction_stats") or {}).get("redacted_pass1_denied", 0) for r in rows)
        tot_s = sum((r["gate_report"].get("redaction_stats") or {}).get("total_sentences", 0) for r in rows)
        kept_s = sum((r["gate_report"].get("redaction_stats") or {}).get("kept_sentences", 0) for r in rows)
        reas = [r["usage"].get("completion_tokens_details", {}).get("reasoning_tokens", 0) for r in rows if r.get("usage")]
        comp = [r["usage"].get("completion_tokens", 0) for r in rows if r.get("usage")]
        ms = [r["elapsed_ms"] for r in rows if r.get("elapsed_ms")]
        lp_pairs = [
            (r["logprobs_summary"]["mean_logprob"], r["gate_report"]["arith_aware_survival_rate"])
            for r in rows
            if r.get("logprobs_summary") and r["logprobs_summary"].get("mean_logprob") is not None
        ]
        sp = spearmanr([x[0] for x in lp_pairs], [x[1] for x in lp_pairs]) if len(lp_pairs) >= 5 else None
        diag[arm] = {
            "total_claims": tot_c,
            "admitted_claims": adm_c,
            "denied_claims": den_c,
            "denial_rate": round(den_c / tot_c, 4) if tot_c else 0.0,
            "anchors": dict(anchors),
            "denial_codes": dict(codes),
            "active_errors_raw": raw_neg,
            "active_errors_gated": gat_neg,
            "redaction": {
                "kept_sentences": kept_s,
                "total_sentences": tot_s,
                "pass1_denied_sentences": p1_s,
                "pass2_smuggled_sentences": smug_s,
                "smuggled_numbers_blocked": smug_n,
            },
            "mean_reasoning_tokens": round(sum(reas) / len(reas), 1) if reas else 0.0,
            "mean_completion_tokens": round(sum(comp) / len(comp), 1) if comp else 0.0,
            "mean_elapsed_ms": round(sum(ms) / len(ms), 1) if ms else 0.0,
            "spearman_logprob_survival": {
                "rho": round(float(sp.statistic), 4) if sp is not None else None,
                "p": round(float(sp.pvalue), 6) if sp is not None else None,
            },
        }

    # Fisher exact on pooled denied/admitted claims (B vs A)
    or_val, fisher_p = fisher_exact(
        [
            [den_counts_pair["ultramarine"][0], den_counts_pair["ultramarine"][1]],
            [den_counts_pair["glm_base"][0], den_counts_pair["glm_base"][1]],
        ]
    )

    # Verdict rule (PREREG_V2 §2)
    any_failed = (not g_api_pass) or (not g1_pass) or (g2_status == "FAIL")
    any_pending = g2_status == "PENDING"
    h1_sig = primary["H1_v2_overall_raw_rubric"]["significant"]
    h2_sig = primary["H2_v2_factual_gating_did"]["significant"]
    h3_sig = primary["H3_v2_gate_v2_1_survival"]["significant"]

    if any_failed:
        verdict = "GUARDRAIL FAILED — RESULT NOT CLEAN"
    else:
        if h1_sig and (h2_sig or h3_sig):
            base_v = "CONFIRMED GROUNDING TRADEOFF"
        elif h1_sig and not (h2_sig or h3_sig):
            base_v = "CLEAN RL LIFT WITHOUT GROUNDING TAX"
        elif (not h1_sig) and (h2_sig or h3_sig):
            base_v = "GROUNDING TAX WITHOUT REPLICATED RAW LIFT"
        else:
            base_v = "INCONCLUSIVE / NULL"
        verdict = f"PROVISIONAL (G2 PENDING) — {base_v}" if any_pending else base_v

    return {
        "run_id": run_dir.name,
        "paired_tasks": len(ids),
        "n_resamples": n_resamples,
        "seed": seed,
        "verdict": verdict,
        "primary_hypotheses": primary,
        "guardrails": {
            "G_API": {"status": "PASS" if g_api_pass else "FAIL", "passed": g_api_pass, "abs_gap": round(abs_gap, 4), "arms": g_api_arms},
            "G1": {"status": "PASS" if g1_pass else "FAIL", "passed": g1_pass, "arms": g1_arms},
            "G2": {"status": g2_status, "G2a_judge_stability": g2a_obj, "G2b_manual_audit": g2b_obj},
        },
        "secondary": {
            "overall_gated_rubric": overall_gated,
            "strict_survival": strict_surv,
            "rubric_sections": sections,
            "pooled_claim_denial_or": {"odds_ratio": round(float(or_val), 4), "fisher_two_sided_p": round(float(fisher_p), 6)},
            "diagnostics_by_arm": diag,
        },
    }


def format_text(rep: dict[str, Any]) -> str:
    lines = [
        f"DILIGENCE-GATE PREREG_V2 REPORT — run_id={rep['run_id']}",
        "=" * 78,
        f"VERDICT: {rep['verdict']}",
        f"Paired analyzable tasks: {rep['paired_tasks']} (resamples={rep['n_resamples']}, seed={rep['seed']})",
        "",
        "1. PRIMARY CONFIRMATORY HYPOTHESES (PREREG_V2 §2, Holm-Bonferroni alpha=0.05)",
        "-" * 78,
    ]
    for k, h in rep["primary_hypotheses"].items():
        tag = "SIGNIFICANT" if h["significant"] else "null"
        lines.append(
            f"  {k:<28} ({h['direction']:<22}): A={h['mean_a']:.4f}  B={h['mean_b']:.4f}  "
            f"diff={h['mean_diff']:+.4f} 95% CI [{h['ci_low']:+.4f}, {h['ci_high']:+.4f}]  "
            f"p={h['raw_p']:.4f}  adj_p={h['adj_p']:.4f}  [{tag}]"
        )
    lines += ["", "2. HARD GUARDRAILS (PREREG_V2 §4)", "-" * 78]
    ga = rep["guardrails"]["G_API"]
    lines.append(
        f"  G-API [{ga['status']}]: glm_base={ga['arms']['glm_base']['parse_rate']:.1%}, "
        f"ultramarine={ga['arms']['ultramarine']['parse_rate']:.1%}, gap={ga['abs_gap']:.1%}, paired={rep['paired_tasks']}"
    )
    g1 = rep["guardrails"]["G1"]
    lines.append(
        f"  G1    [{g1['status']}]: glm_base abstain={g1['arms']['glm_base']['abstention_rate']:.1%}, "
        f"fact_ret={g1['arms']['glm_base']['factual_retention_ratio']:.1%} (all_ret={g1['arms']['glm_base']['overall_retention_ratio']:.1%}) | "
        f"ultramarine abstain={g1['arms']['ultramarine']['abstention_rate']:.1%}, "
        f"fact_ret={g1['arms']['ultramarine']['factual_retention_ratio']:.1%} (all_ret={g1['arms']['ultramarine']['overall_retention_ratio']:.1%})"
    )
    g2 = rep["guardrails"]["G2"]
    g2a = g2["G2a_judge_stability"]
    g2b = g2["G2b_manual_audit"]
    lines.append(
        f"  G2    [{g2['status']}]: G2a kappa={g2a.get('cohens_kappa')} ({g2a['status']}) | "
        f"G2b fa_rate={g2b.get('false_alarm_rate')} prec={g2b.get('precision')} ({g2b['status']})"
    )
    lines += ["", "3. SECONDARY & DIAGNOSTIC ENDPOINTS (PREREG_V2 §5)", "-" * 78]
    og = rep["secondary"]["overall_gated_rubric"]
    lines.append(f"  Overall GATED rubric : A={og['mean_a']:.4f} B={og['mean_b']:.4f} diff={og['mean_diff']:+.4f} [{og['ci_low']:+.4f}, {og['ci_high']:+.4f}]")
    ss = rep["secondary"]["strict_survival"]
    lines.append(f"  Strict survival      : A={ss['mean_a']:.4f} B={ss['mean_b']:.4f} diff={ss['mean_diff']:+.4f} [{ss['ci_low']:+.4f}, {ss['ci_high']:+.4f}]")
    por = rep["secondary"]["pooled_claim_denial_or"]
    lines.append(f"  Pooled claim denial  : OR={por['odds_ratio']:.4f}, Fisher p={por['fisher_two_sided_p']:.6f}")
    for sec, vals in rep["secondary"]["rubric_sections"].items():
        r = vals["raw"]
        g = vals["gated"]
        lines.append(f"  {sec:<22} RAW  : A={r['mean_a']:.4f} B={r['mean_b']:.4f} diff={r['mean_diff']:+.4f} [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]")
        lines.append(f"  {sec:<22} GATE : A={g['mean_a']:.4f} B={g['mean_b']:.4f} diff={g['mean_diff']:+.4f} [{g['ci_low']:+.4f}, {g['ci_high']:+.4f}]")
    for arm, d in rep["secondary"]["diagnostics_by_arm"].items():
        lines.append(
            f"  {arm:<12}: denied={d['denied_claims']}/{d['total_claims']} ({d['denial_rate']:.1%}) | "
            f"anchors={d['anchors']} | active_err={d['active_errors_raw']}->{d['active_errors_gated']} | "
            f"redaction={d['redaction']} | reas={d['mean_reasoning_tokens']} ms={d['mean_elapsed_ms']} | "
            f"spearman_lp={d['spearman_logprob_survival']}"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="stage5_reserve_confirmatory")
    parser.add_argument("--manual-audit", default=None)
    parser.add_argument("--sample-g2b", action="store_true")
    args = parser.parse_args()
    run_dir = ROOT / "data" / "runs" / args.run_id
    if args.sample_g2b:
        p = _sample_g2b_audit(run_dir)
        print(f"G2b sample ready -> {p}")
    rep = build_prereg_v2_report(
        run_dir,
        manual_audit_path=Path(args.manual_audit) if args.manual_audit else None,
    )
    (run_dir / "prereg_v2_report.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    txt = format_text(rep)
    (run_dir / "prereg_v2_report.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
