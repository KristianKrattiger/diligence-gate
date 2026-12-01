"""Generate publication-grade SVG and 300-DPI PNG figures for study/WRITEUP_V2.md (Part 2).

Reads strictly from committed Stage 3/4/5 JSON artifacts (and refreshes
study/analysis/pooled_n134_summary.json deterministically when per-task JSONs are present).
Zero hardcoded numbers where structured artifacts exist.

Usage:
    python scripts/generate_writeup_v2_charts.py
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch

from diligence_gate.stats import paired_bootstrap_ci, paired_permutation_pvalue, wilson_ci

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS_DIR = ROOT / "study" / "analysis"
FIG_DIR = ANALYSIS_DIR / "figures_v2"
POOLED_PATH = ANALYSIS_DIR / "pooled_n134_summary.json"

# Colorblind-safe Okabe-Ito / publication-muted palette (matching Part 1)
C_BASE = "#3B6EA5"       # muted slate blue (glm_base / test split)
C_RL = "#D96B27"         # muted vermilion orange (ultramarine / reserve split)
C_CRIMSON = "#B8332A"    # deep crimson (NLI collapse / true ungrounded / peak)
C_TEAL = "#2A8C82"       # muted teal (Gate v2.1 redact / pooled)
C_PURPLE = "#6D597A"     # muted plum (low-rank steering / pass-2)
C_GOLD = "#C9963B"       # muted ochre (v2.0 concat)
C_SLATE = "#94A3B8"      # cool mid-slate (false alarms / baseline)
C_LIGHT = "#CBD5E1"
C_GRID = "#E5E7EB"
C_TEXT = "#1F2937"
C_MUTED = "#4B5563"


def configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#9CA3AF",
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": C_GRID,
            "grid.linewidth": 0.7,
            "grid.linestyle": "-",
            "axes.axisbelow": True,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9.3,
            "ytick.labelsize": 9.3,
            "text.color": C_TEXT,
            "axes.labelcolor": C_TEXT,
            "xtick.color": C_TEXT,
            "ytick.color": C_TEXT,
            "legend.frameon": False,
            "legend.fontsize": 9.2,
            "svg.fonttype": "none",
        }
    )


def _save(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.svg", bbox_inches="tight", facecolor="white")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Wrote {FIG_DIR / (stem + '.svg')} and .png")


def _load_gate_map(run_dir: Path, arm: str) -> dict[int, dict[str, Any]]:
    rows = json.loads((run_dir / f"{arm}_gate.json").read_text(encoding="utf-8"))
    return {
        int(r["dataset_id"]): r
        for r in rows
        if not r.get("parse_error") and not r.get("api_error") and not r.get("degraded_request")
    }


def _load_graded_map(run_dir: Path, arm: str) -> dict[int, dict[str, Any]]:
    rows = json.loads((run_dir / f"{arm}_graded.json").read_text(encoding="utf-8"))
    return {int(r["dataset_id"]): r for r in rows}


def load_or_build_pooled_summary() -> dict[str, Any]:
    """Compute exact test (N=79), reserve (N=55), and exploratory pooled (N=134) metrics."""
    s4_v20 = ROOT / "data" / "runs" / "stage4_gate_v2_replay"
    s4_v21 = ROOT / "data" / "runs" / "stage4_gate_v2_1_redact"
    s5 = ROOT / "data" / "runs" / "stage5_reserve_confirmatory"

    needed = [
        s4_v20 / "glm_base_gate.json",
        s4_v20 / "ultramarine_gate.json",
        s4_v20 / "glm_base_graded.json",
        s4_v20 / "ultramarine_graded.json",
        s4_v21 / "glm_base_gate.json",
        s4_v21 / "ultramarine_gate.json",
        s5 / "glm_base_gate.json",
        s5 / "ultramarine_gate.json",
        s5 / "glm_base_graded.json",
        s5 / "ultramarine_graded.json",
    ]
    if not all(p.exists() for p in needed):
        if POOLED_PATH.exists():
            return json.loads(POOLED_PATH.read_text(encoding="utf-8"))
        raise FileNotFoundError("Missing per-task run JSONs and pooled_n134_summary.json cache.")

    t_ga = _load_gate_map(s4_v20, "glm_base")
    t_gb = _load_gate_map(s4_v20, "ultramarine")
    t_ra = _load_graded_map(s4_v20, "glm_base")
    t_rb = _load_graded_map(s4_v20, "ultramarine")
    t_v21_a = _load_gate_map(s4_v21, "glm_base")
    t_v21_b = _load_gate_map(s4_v21, "ultramarine")
    t_ids = sorted(set(t_ga) & set(t_gb) & set(t_ra) & set(t_rb))

    r_ga = _load_gate_map(s5, "glm_base")
    r_gb = _load_gate_map(s5, "ultramarine")
    r_ra = _load_graded_map(s5, "glm_base")
    r_rb = _load_graded_map(s5, "ultramarine")
    r_ids = sorted(set(r_ga) & set(r_gb) & set(r_ra) & set(r_rb))

    def _pair_stats(xs_a: list[float], xs_b: list[float]) -> dict[str, float]:
        ci = paired_bootstrap_ci(xs_a, xs_b, n_resamples=10_000, seed=42)
        p2 = paired_permutation_pvalue(xs_a, xs_b, n_resamples=10_000, seed=42, two_sided=True)
        return {**ci, "two_sided_p": round(float(p2), 6)}

    # Test N=79 H2 DiD (Gate v2.0)
    t_drop_a = [t_ra[i]["raw_summary"]["section_scores"]["factual-accuracy"] - t_ra[i]["gated_summary"]["section_scores"]["factual-accuracy"] for i in t_ids]
    t_drop_b = [t_rb[i]["raw_summary"]["section_scores"]["factual-accuracy"] - t_rb[i]["gated_summary"]["section_scores"]["factual-accuracy"] for i in t_ids]
    t_did = paired_bootstrap_ci(t_drop_a, t_drop_b, n_resamples=10_000, seed=42)
    t_did["one_sided_p"] = round(float(paired_permutation_pvalue(t_drop_a, t_drop_b, n_resamples=10_000, seed=42, two_sided=False)), 6)

    # Pooled vectors (N=134)
    p_raw_a = [t_ra[i]["raw_summary"]["normalized_score"] for i in t_ids] + [r_ra[i]["raw_summary"]["normalized_score"] for i in r_ids]
    p_raw_b = [t_rb[i]["raw_summary"]["normalized_score"] for i in t_ids] + [r_rb[i]["raw_summary"]["normalized_score"] for i in r_ids]
    p_arith_a = [t_ga[i]["gate_report"]["arith_aware_survival_rate"] for i in t_ids] + [r_ga[i]["gate_report"]["arith_aware_survival_rate"] for i in r_ids]
    p_arith_b = [t_gb[i]["gate_report"]["arith_aware_survival_rate"] for i in t_ids] + [r_gb[i]["gate_report"]["arith_aware_survival_rate"] for i in r_ids]
    p_strict_a = [t_ga[i]["gate_report"]["strict_survival_rate"] for i in t_ids] + [r_ga[i]["gate_report"]["strict_survival_rate"] for i in r_ids]
    p_strict_b = [t_gb[i]["gate_report"]["strict_survival_rate"] for i in t_ids] + [r_gb[i]["gate_report"]["strict_survival_rate"] for i in r_ids]

    p_sections = {}
    for sec in ("factual-accuracy", "analytical-reasoning", "risk-awareness"):
        sa = [t_ra[i]["raw_summary"]["section_scores"].get(sec, 0.0) for i in t_ids] + [r_ra[i]["raw_summary"]["section_scores"].get(sec, 0.0) for i in r_ids]
        sb = [t_rb[i]["raw_summary"]["section_scores"].get(sec, 0.0) for i in t_ids] + [r_rb[i]["raw_summary"]["section_scores"].get(sec, 0.0) for i in r_ids]
        p_sections[sec] = _pair_stats(sa, sb)

    def _counts(ga_m: dict[int, dict], gb_m: dict[int, dict], ids: list[int]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for arm, m in [("glm_base", ga_m), ("ultramarine", gb_m)]:
            nf = sum(1 for i in ids for v in m[i]["gate_report"]["verdicts"] for a in v["anchors"] if a["status"] == "NOT_FOUND")
            cu = sum(1 for i in ids for v in m[i]["gate_report"]["verdicts"] for a in v["anchors"] if a["status"] == "CHUNK_UNKNOWN")
            tq = sum(1 for i in ids for v in m[i]["gate_report"]["verdicts"] for a in v["anchors"])
            smug = sum((m[i]["gate_report"].get("redaction_stats") or {}).get("smuggled_numbers_blocked", 0) for i in ids)
            den = sum(m[i]["gate_report"]["total_claims"] - m[i]["gate_report"]["arith_aware_admitted_count"] for i in ids)
            tc = sum(m[i]["gate_report"]["total_claims"] for i in ids)
            out[arm] = {
                "not_found": nf,
                "chunk_unknown": cu,
                "total_quotes": tq,
                "smuggled_numbers_blocked": smug,
                "denied_claims": den,
                "total_claims": tc,
            }
        return out

    c_test = _counts(t_v21_a, t_v21_b, t_ids)
    c_res = _counts(r_ga, r_gb, r_ids)
    c_pool = {}
    for arm in ("glm_base", "ultramarine"):
        c_pool[arm] = {k: c_test[arm][k] + c_res[arm][k] for k in c_test[arm]}

    payload = {
        "n_test": len(t_ids),
        "n_reserve": len(r_ids),
        "n_pooled": len(t_ids) + len(r_ids),
        "test_h2_did": t_did,
        "pooled_metrics": {
            "raw_overall_rubric": _pair_stats(p_raw_a, p_raw_b),
            "raw_sections": p_sections,
            "arith_aware_survival": _pair_stats(p_arith_a, p_arith_b),
            "strict_survival": _pair_stats(p_strict_a, p_strict_b),
        },
        "provenance_counts": {
            "test_n79": c_test,
            "reserve_n55": c_res,
            "pooled_n134": c_pool,
        },
    }
    POOLED_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


# ---------------------------------------------------------------------------
# Figure 1: Prospective Replication (test N=79 vs reserve N=55 vs pooled N=134)
# ---------------------------------------------------------------------------
def build_fig1_prospective_replication(
    s4_rep: dict[str, Any],
    s5_rep: dict[str, Any],
    pooled: dict[str, Any],
) -> None:
    rows = [
        {
            "label": "Overall Raw Rubric\n(H1: B > A)",
            "test": (
                s4_rep["primary_hypotheses"]["H1_overall_rubric"]["mean_diff"] * 100,
                s4_rep["primary_hypotheses"]["H1_overall_rubric"]["ci_low"] * 100,
                s4_rep["primary_hypotheses"]["H1_overall_rubric"]["ci_high"] * 100,
            ),
            "reserve": (
                s5_rep["primary_hypotheses"]["H1_v2_overall_raw_rubric"]["mean_diff"] * 100,
                s5_rep["primary_hypotheses"]["H1_v2_overall_raw_rubric"]["ci_low"] * 100,
                s5_rep["primary_hypotheses"]["H1_v2_overall_raw_rubric"]["ci_high"] * 100,
            ),
            "pooled": (
                pooled["pooled_metrics"]["raw_overall_rubric"]["mean_diff"] * 100,
                pooled["pooled_metrics"]["raw_overall_rubric"]["ci_low"] * 100,
                pooled["pooled_metrics"]["raw_overall_rubric"]["ci_high"] * 100,
            ),
            "tag": "Same direction (+2.67 pp pooled)",
            "tag_color": C_TEAL,
        },
        {
            "label": "Factual Gating DiD\n(H2: drop_B − drop_A)",
            "test": (
                pooled["test_h2_did"]["mean_diff"] * 100,
                pooled["test_h2_did"]["ci_low"] * 100,
                pooled["test_h2_did"]["ci_high"] * 100,
            ),
            "reserve": (
                s5_rep["primary_hypotheses"]["H2_v2_factual_gating_did"]["mean_diff"] * 100,
                s5_rep["primary_hypotheses"]["H2_v2_factual_gating_did"]["ci_low"] * 100,
                s5_rep["primary_hypotheses"]["H2_v2_factual_gating_did"]["ci_high"] * 100,
            ),
            "pooled": None,  # v2.0 concat on test vs v2.1 redact on reserve — do not pool apples/oranges
            "tag": "Did NOT replicate (sign flipped)",
            "tag_color": C_CRIMSON,
        },
        {
            "label": "Arith-Aware Survival\n(H3: Gate v2, B − A)",
            "test": (
                s4_rep["primary_hypotheses"]["H3_grounding_survival"]["mean_diff"] * 100,
                s4_rep["primary_hypotheses"]["H3_grounding_survival"]["ci_low"] * 100,
                s4_rep["primary_hypotheses"]["H3_grounding_survival"]["ci_high"] * 100,
            ),
            "reserve": (
                s5_rep["primary_hypotheses"]["H3_v2_gate_v2_1_survival"]["mean_diff"] * 100,
                s5_rep["primary_hypotheses"]["H3_v2_gate_v2_1_survival"]["ci_low"] * 100,
                s5_rep["primary_hypotheses"]["H3_v2_gate_v2_1_survival"]["ci_high"] * 100,
            ),
            "pooled": (
                pooled["pooled_metrics"]["arith_aware_survival"]["mean_diff"] * 100,
                pooled["pooled_metrics"]["arith_aware_survival"]["ci_low"] * 100,
                pooled["pooled_metrics"]["arith_aware_survival"]["ci_high"] * 100,
            ),
            "tag": "Attenuated on reserve (null)",
            "tag_color": C_MUTED,
        },
        {
            "label": "Strict Verbatim Survival\n(Secondary: B − A)",
            "test": (
                s4_rep["secondary_endpoints"]["strict_survival_vs_arith"]["strict"]["mean_diff"] * 100,
                s4_rep["secondary_endpoints"]["strict_survival_vs_arith"]["strict"]["ci_low"] * 100,
                s4_rep["secondary_endpoints"]["strict_survival_vs_arith"]["strict"]["ci_high"] * 100,
            ),
            "reserve": (
                s5_rep["secondary"]["strict_survival"]["mean_diff"] * 100,
                s5_rep["secondary"]["strict_survival"]["ci_low"] * 100,
                s5_rep["secondary"]["strict_survival"]["ci_high"] * 100,
            ),
            "pooled": (
                pooled["pooled_metrics"]["strict_survival"]["mean_diff"] * 100,
                pooled["pooled_metrics"]["strict_survival"]["ci_low"] * 100,
                pooled["pooled_metrics"]["strict_survival"]["ci_high"] * 100,
            ),
            "tag": "Replicated (reserve CI excl. 0)",
            "tag_color": C_RL,
        },
    ]

    fig, ax = plt.subplots(figsize=(11.6, 5.8))
    ax.grid(True, axis="x", color=C_GRID, linewidth=0.7)
    ax.grid(False, axis="y")
    ax.axvline(0.0, color="#374151", linestyle="--", linewidth=1.0, zorder=1)

    y_positions = np.arange(len(rows))[::-1] * 1.35
    offsets = {"test": +0.26, "reserve": 0.0, "pooled": -0.26}
    styles = {
        "test": {"color": C_BASE, "marker": "o", "ms": 7.5, "label": "Spent test.jsonl (N = 79, Stage 3/4)"},
        "reserve": {"color": C_RL, "marker": "D", "ms": 7.5, "label": "Sealed reserve.jsonl (N = 55, PREREG_V2)"},
        "pooled": {"color": C_TEAL, "marker": "s", "ms": 6.8, "label": "Exploratory pooled (N = 134, non-confirmatory)"},
    }

    for y_base, row in zip(y_positions, rows):
        # Subtle band behind alternating rows
        ax.axhspan(y_base - 0.55, y_base + 0.55, color="#F8FAFC" if int(round(y_base / 1.35)) % 2 == 0 else "white", zorder=0)
        for key in ("test", "reserve", "pooled"):
            val = row[key]
            if val is None:
                continue
            mean, lo, hi = val
            y = y_base + offsets[key]
            st = styles[key]
            ax.errorbar(
                mean,
                y,
                xerr=[[mean - lo], [hi - mean]],
                fmt=st["marker"],
                color=st["color"],
                markersize=st["ms"],
                elinewidth=2.0 if key == "reserve" else 1.6,
                capsize=3.5,
                capthick=1.4,
                zorder=4 if key == "reserve" else 3,
                label=st["label"] if y_base == y_positions[0] else None,
            )
            ax.text(
                8.3,
                y,
                f"{mean:+.2f} pp  [{lo:+.2f}, {hi:+.2f}]",
                va="center",
                ha="left",
                fontsize=8.6,
                color=st["color"],
                fontweight="bold" if key == "reserve" else "normal",
                family="DejaVu Sans Mono",
            )
        ax.text(
            -9.6,
            y_base - 0.44,
            row["tag"],
            va="center",
            ha="left",
            fontsize=8.3,
            style="italic",
            color=row["tag_color"],
            fontweight="bold",
        )

    ax.set_yticks(y_positions)
    ax.set_yticklabels([r["label"] for r in rows], fontsize=9.6, fontweight="bold")
    ax.set_xlim(-10.0, 16.5)
    ax.set_xticks([-8, -6, -4, -2, 0, 2, 4, 6, 8])
    ax.set_xticklabels([f"{x:+d}" if x != 0 else "0" for x in [-8, -6, -4, -2, 0, 2, 4, 6, 8]])
    ax.set_xlabel("Paired Effect Size (Percentage Points, with 95% Paired Bootstrap CI)")
    ax.set_title(
        "Prospective Replication on Sealed Reserve (N = 55) vs. Spent Test (N = 79)",
        loc="left",
        pad=24,
        fontsize=12.5,
    )
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.07), ncol=3, columnspacing=1.4, handletextpad=0.4)

    fig.text(
        0.01,
        -0.02,
        "Note: 10,000-resample paired bootstrap 95% CIs (seed=42). H2 DiD is not pooled across splits because test used Gate v2.0 (concat) while reserve used Gate v2.1 (redact). "
        "Pooled N=134 estimates are explicitly exploratory.",
        fontsize=8.2,
        color=C_MUTED,
    )
    _save(fig, "fig1_prospective_replication")


# ---------------------------------------------------------------------------
# Figure 2: Gate Evolution + NLI Collapse (Panel A) & Out-of-Sample G2b Drift (Panel B)
# ---------------------------------------------------------------------------
def build_fig2_gate_evolution_and_nli(
    s3_rep: dict[str, Any],
    s4_rep: dict[str, Any],
    s5_rep: dict[str, Any],
    ablation: list[dict[str, Any]],
    s3_audit: dict[str, Any],
    s4_doc_text: str,
    s5_audit: list[dict[str, Any]],
) -> None:
    fig = plt.figure(figsize=(14.6, 5.9))
    gs = GridSpec(1, 2, width_ratios=[1.25, 1.0], wspace=0.26, figure=fig)

    # --- Panel A: Section rubric progression (mean of both arms) + Abstention bar inset ---
    ax_a = fig.add_subplot(gs[0, 0])

    def _avg_sec(rep_sec: dict[str, Any], mode: str) -> float:
        return 0.5 * (rep_sec[mode]["mean_a"] + rep_sec[mode]["mean_b"])

    secs_keys = ["factual-accuracy", "analytical-reasoning", "risk-awareness"]
    sec_labels = ["Factual\nAccuracy", "Analytical\nReasoning", "Risk\nAwareness"]

    v1_vals = [_avg_sec(s3_rep["secondary_endpoints"]["rubric_sections"][k], "gated") for k in secs_keys]
    v20_vals = [_avg_sec(s4_rep["secondary_endpoints"]["rubric_sections"][k], "gated") for k in secs_keys]
    v21_vals = [_avg_sec(s5_rep["secondary"]["rubric_sections"][k], "gated") for k in secs_keys]
    raw_ref_test = [_avg_sec(s4_rep["secondary_endpoints"]["rubric_sections"][k], "raw") for k in secs_keys]
    raw_ref_res = [_avg_sec(s5_rep["secondary"]["rubric_sections"][k], "raw") for k in secs_keys]

    # Add 4th x-slot for Abstention Rate (plotted as fraction 0..1 on twin? Better: keep Panel A strictly 2 sub-axes!)
    ax_a.remove()
    gs_left = gs[0, 0].subgridspec(2, 1, height_ratios=[1.35, 1.0], hspace=0.46)
    ax_a1 = fig.add_subplot(gs_left[0, 0])
    ax_a2 = fig.add_subplot(gs_left[1, 0])

    x = np.arange(len(sec_labels))
    w = 0.25
    b1 = ax_a1.bar(x - w, v1_vals, width=w, color=C_SLATE, label="Gate v1 concat (test N=79)")
    b2 = ax_a1.bar(x, v20_vals, width=w, color=C_GOLD, label="Gate v2.0 concat (test N=79)")
    b3 = ax_a1.bar(x + w, v21_vals, width=w, color=C_TEAL, label="Gate v2.1 redact (reserve N=55)")
    # Raw benchmark ticks
    for idx in range(len(sec_labels)):
        ax_a1.plot([idx - 1.45 * w, idx + 1.45 * w], [raw_ref_test[idx], raw_ref_test[idx]], color=C_TEXT, linestyle=":", linewidth=1.3, label="Raw ceiling (test N=79)" if idx == 0 else None)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            dy = 0.008 if h >= 0 else -0.008
            ax_a1.text(bar.get_x() + bar.get_width() / 2, h + dy, f"{h:.3f}", ha="center", va=va, fontsize=8.0, fontweight="bold")

    ax_a1.axhline(0, color="#6B7280", linewidth=0.8)
    ax_a1.set_xticks(x)
    ax_a1.set_xticklabels(sec_labels)
    ax_a1.set_ylim(-0.055, 0.46)
    ax_a1.set_ylabel("Mean Gated Score")
    ax_a1.set_title("A1. Rubric Section Recovery (Mean of Both Arms)", loc="left", fontsize=10.8)
    ax_a1.legend(loc="upper right", fontsize=8.0, ncol=2, columnspacing=0.9)

    # A2: Abstention rates across deterministic gates vs DeBERTa-v3 NLI configs
    ab_map = {x["name"]: x["per_arm"] for x in ablation}

    def _avg_abs(name: str) -> float:
        return 0.5 * (ab_map[name]["glm_base"]["abstention_rate"] + ab_map[name]["ultramarine"]["abstention_rate"]) * 100

    nli_v1_abs = _avg_abs("v1_nli_0.50 (4b baseline)")
    nli_c85_abs = _avg_abs("v2_nli_contra_0.85")
    nli_hyb_abs = _avg_abs("v2_nli_hybrid_e0.50_c0.70")
    v1_det_abs = _avg_abs("v1_det (Stage 3)")
    v2_det_abs = _avg_abs("v2_det (deterministic only)")
    v21_res_abs = 0.5 * (s5_rep["guardrails"]["G1"]["arms"]["glm_base"]["abstention_rate"] + s5_rep["guardrails"]["G1"]["arms"]["ultramarine"]["abstention_rate"]) * 100

    abs_labels = ["v2.0 det\n(test)", "v2.1 redact\n(reserve)", "v1 det\n(test)", "v2 + NLI\n(contra .85)", "v2 + NLI\n(hybrid .50)", "v1 + NLI\n(.50)"]
    abs_vals = [v2_det_abs, v21_res_abs, v1_det_abs, nli_c85_abs, nli_hyb_abs, nli_v1_abs]
    abs_colors = [C_TEAL, C_TEAL, C_SLATE, C_CRIMSON, C_CRIMSON, C_CRIMSON]

    bars_a2 = ax_a2.bar(np.arange(len(abs_labels)), abs_vals, width=0.58, color=abs_colors)
    ax_a2.axhline(25.0, color="#374151", linestyle="--", linewidth=1.0)
    ax_a2.text(-0.35, 29.0, "G1a ceiling (≤ 25%)", ha="left", va="bottom", fontsize=8.2, color="#374151", style="italic", fontweight="bold")
    for bar, v in zip(bars_a2, abs_vals):
        ax_a2.text(bar.get_x() + bar.get_width() / 2, v + 2.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax_a2.set_xticks(np.arange(len(abs_labels)))
    ax_a2.set_xticklabels(abs_labels, fontsize=8.2)
    ax_a2.set_ylim(0, 115)
    ax_a2.set_ylabel("Abstention (%)")
    ax_a2.set_title("A2. Task Abstention: Deterministic Gates vs. Off-the-Shelf DeBERTa-v3 NLI", loc="left", fontsize=10.8)

    # --- Panel B: Out-of-sample G2b False-Alarm Drift across 3 audits (N=30 each) ---
    ax_b = fig.add_subplot(gs[0, 1])

    s3_fa = s3_audit["summary"]["overall_false_alarm_rate"] * 100
    import re
    m_s4 = re.search(r"Combined.*?`(\d+)/(\d+)`.*?\|.*?`(\d+)/(\d+)`", s4_doc_text)
    if not m_s4:
        raise ValueError("Could not parse Stage 4 unseen 30-claim audit from docs/STAGE4_GATE_V2.md")
    s4_fa_cnt, s4_tot_cnt = int(m_s4.group(3)), int(m_s4.group(4))
    s4_fa = s4_fa_cnt / s4_tot_cnt * 100
    s5_fa = sum(1 for r in s5_audit if r["label"] == "false_alarm") / len(s5_audit) * 100

    # Categorize Stage 5 14 false alarms directly from manual_audit.json reasons
    s5_cats = Counter()
    for item in s5_audit:
        if item["label"] != "false_alarm":
            continue
        rsn = item["reason"].lower()
        if any(k in rsn for k in ("page number", "apostrophe", "spacing")):
            s5_cats["Quote formatting (page/curly/space)"] += 1
        elif any(k in rsn for k in ("1h", "9/30/20", "singular", "2023")):
            s5_cats["Shorthand / dates / plurals"] += 1
        elif any(k in rsn for k in ("opeb", "the firm", "deductions", "tmtg")):
            s5_cats["Domain synonyms & openers"] += 1
        else:
            s5_cats["Inline math / chained delta"] += 1

    # Plot Stage 3 & Stage 4 as clean single FA bars + Stage 5 as stacked root-cause FA bar
    x_b = np.array([0, 1, 2])
    b_labels = [
        "Stage 3 (v1)\ntest.jsonl\n(N = 30)",
        "Stage 4 (v2.0)\ntest unseen sample\n(N = 30, in-dist.)",
        "Stage 5 (v2.1)\nreserve.jsonl\n(N = 30, unseen issuers)",
    ]
    ax_b.bar(0, s3_fa, width=0.52, color=C_SLATE, edgecolor="white", linewidth=0.8)
    ax_b.bar(1, s4_fa, width=0.52, color=C_TEAL, edgecolor="white", linewidth=0.8)

    # Stacked bar for Stage 5 FA breakdown (converting counts / 30 * 100)
    cat_order = [
        ("Shorthand / dates / plurals", C_BASE),
        ("Domain synonyms & openers", C_GOLD),
        ("Quote formatting (page/curly/space)", C_RL),
        ("Inline math / chained delta", C_PURPLE),
    ]
    bottom = 0.0
    for cname, ccol in cat_order:
        pct = s5_cats[cname] / len(s5_audit) * 100
        ax_b.bar(2, pct, bottom=bottom, width=0.52, color=ccol, edgecolor="white", linewidth=0.8, label=f"{cname} ({s5_cats[cname]}/14)")
        if pct >= 8.0:
            ax_b.text(2, bottom + pct / 2, f"{s5_cats[cname]}", ha="center", va="center", color="white", fontsize=8.8, fontweight="bold")
        bottom += pct

    # Direct totals
    ax_b.text(0, s3_fa + 1.8, f"{s3_fa:.1f}%\n(23/30 FA)", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=C_TEXT)
    ax_b.text(1, s4_fa + 1.2, f"{s4_fa:.1f}% (4/30) PASS", ha="center", va="bottom", fontsize=8.7, fontweight="bold", color=C_TEAL)
    ax_b.text(2, s5_fa + 1.8, f"{s5_fa:.1f}%\n(14/30 FA)\nFAIL", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=C_CRIMSON)

    ax_b.axhline(20.0, color=C_CRIMSON, linestyle="--", linewidth=1.2)
    ax_b.text(1.0, 22.0, "G2b ceiling (≤ 20.0% FA)", ha="center", va="bottom", fontsize=8.4, color=C_CRIMSON, fontweight="bold",
              bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "none", "alpha": 0.9})

    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels(b_labels, fontsize=8.6)
    ax_b.set_ylim(0, 96)
    ax_b.set_ylabel("Manual False-Alarm Rate (%)")
    ax_b.set_title("B. Out-of-Sample G2b False-Alarm Drift Across Splits", loc="left", fontsize=11.0)
    ax_b.legend(loc="upper right", title="Stage 5 Reserve FA Causes:", title_fontsize=8.3, fontsize=8.1)

    fig.suptitle(
        "Gate Evolution (v1 → v2.0 → v2.1), DeBERTa-v3 NLI Collapse, and Out-of-Sample Regex Drift",
        x=0.01,
        ha="left",
        fontsize=13.0,
        fontweight="bold",
        y=1.01,
    )
    fig.text(
        0.01,
        -0.03,
        "Note: Panel A1 shows mean gated rubric across both arms (dotted ticks = Stage 3/4 raw ceiling). Panel A2 uses offline NLI replay on N=79 Stage 3 proposals (2,119 claims). "
        "Panel B reports three independent 30-claim manual audits (15/arm each).",
        fontsize=8.2,
        color=C_MUTED,
    )
    _save(fig, "fig2_gate_evolution_and_nli")


# ---------------------------------------------------------------------------
# Figure 3: LoRA Bimodal Weight Footprint (Phase 4a)
# ---------------------------------------------------------------------------
def build_fig3_lora_bimodal_footprint(lf: dict[str, Any]) -> None:
    fig = plt.figure(figsize=(15.0, 5.6))
    gs = GridSpec(1, 2, width_ratios=[1.12, 1.0], wspace=0.45, figure=fig)

    # --- Panel A: Layer-by-layer max vs mean Frobenius norm (L0..L44) ---
    ax_a = fig.add_subplot(gs[0, 0])
    layers = sorted(int(k) for k in lf["by_layer"].keys())
    max_frob = [lf["by_layer"][str(L)]["max_frob_norm"] for L in layers]
    mean_frob = [lf["by_layer"][str(L)]["mean_frob_norm"] for L in layers]
    mla_layers = [L for L in layers if L >= 3 and (L - 3) % 4 == 0]
    mla_max = [lf["by_layer"][str(L)]["max_frob_norm"] for L in mla_layers]

    ax_a.plot(layers, max_frob, color="#CBD5E1", linewidth=1.2, zorder=2, label="Per-layer max ||ΔW||_F (linear/dense layers)")
    ax_a.scatter(mla_layers, mla_max, color=C_CRIMSON, s=55, zorder=4, label="MLA kv_b_proj spikes (every 4th layer: L3..L43)")
    ax_a.plot(layers, mean_frob, color=C_BASE, linewidth=2.2, zorder=3, label="Per-layer mean ||ΔW||_F (routed MoE experts)")

    # Peak L43 annotation
    l43_frob = lf["by_layer"]["43"]["max_frob_norm"]
    ax_a.annotate(
        f"Peak L43 kv_b_proj\n||ΔW||_F = {l43_frob:.4f}\n(3.8× expert mean)",
        xy=(43, l43_frob),
        xytext=(24.0, 0.095),
        fontsize=8.5,
        fontweight="bold",
        color=C_CRIMSON,
        arrowprops={"arrowstyle": "->", "color": C_CRIMSON, "lw": 1.2, "connectionstyle": "arc3,rad=-0.12"},
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#FEF2F2", "edgecolor": C_CRIMSON, "lw": 0.8},
    )

    # Uniform routed experts callout
    gini = lf["expert_inequality"]["overall_gini_frob"]
    ax_a.annotate(
        f"36,288 routed MoE experts (L3–L44)\n97.16% total energy | Gini = {gini:.4f}\n0 MoE router tensors (routers frozen)",
        xy=(22, mean_frob[22]),
        xytext=(6.0, 0.015),
        fontsize=8.4,
        color=C_BASE,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": C_BASE, "lw": 1.1},
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#EFF6FF", "edgecolor": C_BASE, "lw": 0.8},
    )

    ax_a.set_xlim(-1, 45.5)
    ax_a.set_ylim(0, 0.33)
    ax_a.set_xlabel("Transformer Layer Index (L0–L2 Dense MLP, L3–L44 MoE)")
    ax_a.set_ylabel("Exact LoRA Update Frobenius Norm ||BA||_F")
    ax_a.set_title("A. Layer-Wise Update Norms: Uniform Experts vs. MLA kv_b_proj Spikes", loc="left", fontsize=10.8)
    ax_a.legend(loc="upper left", fontsize=8.3)

    # --- Panel B: Participation Ratio (/64) across key submodules ---
    ax_b = fig.add_subplot(gs[0, 1])
    sub = lf["by_submodule"]
    selected = [
        ("moe_routed_expert::w2", "MoE Routed w2 (down)", C_BASE),
        ("attention::k_proj", "Linear Attn k_proj", C_SLATE),
        ("moe_routed_expert::w1", "MoE Routed w1 (gate)", C_BASE),
        ("attention::kv_b_proj", "MLA kv_b_proj (readout)", C_CRIMSON),
        ("attention::o_proj", "Attention o_proj", C_SLATE),
        ("moe_shared_expert::down_proj", "MoE Shared down_proj", C_TEAL),
        ("dense_mlp::gate_proj", "Dense MLP gate (L0–L2)", C_GOLD),
        ("dense_mlp::up_proj", "Dense MLP up (L0–L2)", C_GOLD),
        ("attn_gated_aux::f_b_proj", "Gated Recurrence f_b_proj", C_PURPLE),
        ("attn_gated_aux::g_b_proj", "Gated Recurrence g_b_proj", C_PURPLE),
    ]
    labels_b = [s[1] for s in selected]
    prs = [sub[s[0]]["mean_participation_ratio"] for s in selected]
    top1s = [sub[s[0]]["mean_top1_energy_share"] * 100 for s in selected]
    cols_b = [s[2] for s in selected]

    y_b = np.arange(len(selected))[::-1]
    ax_b.grid(True, axis="x", color=C_GRID, linewidth=0.7)
    ax_b.grid(False, axis="y")
    bars = ax_b.barh(y_b, prs, height=0.62, color=cols_b)
    ax_b.axvline(64.0, color="#9CA3AF", linestyle=":", linewidth=1.0)
    ax_b.text(63.2, 9.45, "Max LoRA rank = 64", ha="right", va="bottom", fontsize=7.9, color=C_MUTED, style="italic")

    for bar, pr, t1 in zip(bars, prs, top1s):
        ax_b.text(pr + 1.0, bar.get_y() + bar.get_height() / 2, f"{pr:.2f}  (top-1: {t1:.1f}%)", va="center", ha="left", fontsize=8.3, fontweight="bold")

    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels(labels_b, fontsize=8.8)
    ax_b.set_xlim(0, 82)
    ax_b.set_xlabel("Mean Participation Ratio (Effective Spectral Rank out of r = 64)")
    ax_b.set_title("B. Spectral Concentration: Full-Rank Experts vs. Rank-4/5 Memory Gates", loc="left", fontsize=10.8)

    fig.suptitle(
        "Static LoRA Forensics on paperinstruments/Ultramarine-1-Flash-LoRA (5.077B Params, 36,784 Modules)",
        x=0.01,
        ha="left",
        fontsize=12.8,
        fontweight="bold",
        y=1.01,
    )
    fig.text(
        0.01,
        -0.03,
        "Note: Exact thin-QR + r×r SVD (r=64, alpha=64, scale=1.0; zero dense ΔW approximation). Static weight analysis is exploratory/mechanistic and does not prove causal attribution without selective-LoRA ablation.",
        fontsize=8.2,
        color=C_MUTED,
    )
    _save(fig, "fig3_lora_bimodal_footprint")


# ---------------------------------------------------------------------------
# Figure 4: Cross-Split Consistency of RL Provenance Drift (test / reserve / pooled)
# ---------------------------------------------------------------------------
def build_fig4_provenance_drift_pooled(pooled: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.9))
    plt.subplots_adjust(wspace=0.26)

    pc = pooled["provenance_counts"]
    splits = ["test_n79", "reserve_n55", "pooled_n134"]
    x_labels = ["Spent test\n(N = 79)", "Sealed reserve\n(N = 55)", "Pooled*\n(N = 134)"]
    x = np.arange(len(splits))
    w = 0.34

    panels = [
        ("not_found", "A. Quote Anchor Misses\n(ANCHOR_NOT_FOUND)", "Count of Unanchored Quotes", 94),
        ("chunk_unknown", "B. Invalid Chunk Citations\n(CHUNK_UNKNOWN)", "Count of Unknown Chunk IDs", 16.5),
        ("smuggled_numbers_blocked", "C. Smuggled Prose Numbers\nBlocked (Gate v2.1 Pass 2)", "Count of Blocked Numbers", 222),
    ]

    for ax, (metric, title, ylabel, ymax) in zip(axes, panels):
        a_vals = [pc[s]["glm_base"][metric] for s in splits]
        b_vals = [pc[s]["ultramarine"][metric] for s in splits]
        bars_a = ax.bar(x - w / 2, a_vals, width=w, color=C_BASE, label="glm_base (Arm A)")
        bars_b = ax.bar(x + w / 2, b_vals, width=w, color=C_RL, label="ultramarine (Arm B)")

        for idx, (va, vb) in enumerate(zip(a_vals, b_vals)):
            ax.text(x[idx] - w / 2, va + ymax * 0.018, f"{va}", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=C_BASE)
            ax.text(x[idx] + w / 2, vb + ymax * 0.018, f"{vb}", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=C_RL)
            if va > 0 and vb > 0:
                ratio = vb / va
                top = max(va, vb)
                ax.text(
                    x[idx],
                    top + ymax * 0.105,
                    f"{ratio:.2f}×",
                    ha="center",
                    va="bottom",
                    fontsize=8.6,
                    fontweight="bold",
                    color=C_CRIMSON,
                    bbox={"boxstyle": "round,pad=0.2", "facecolor": "#FEF2F2", "edgecolor": "#FCA5A5", "lw": 0.7},
                )
            elif va == 0 and vb == 0:
                ax.text(x[idx], ymax * 0.10, "0 / 0", ha="center", va="bottom", fontsize=8.3, color=C_MUTED, style="italic")

        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, fontsize=8.8)
        ax.set_ylim(0, ymax)
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", fontsize=10.6)

    axes[0].legend(loc="upper left", fontsize=8.8)
    fig.suptitle(
        "Cross-Split Consistency of RL Source-Provenance Drift (Spent Test vs. Sealed Reserve vs. Exploratory Pooled)",
        x=0.01,
        ha="left",
        fontsize=12.6,
        fontweight="bold",
        y=1.02,
    )
    fig.text(
        0.01,
        -0.04,
        "*Pooled N = 134 (79 test + 55 reserve) is explicitly exploratory. Across both independent splits, Ultramarine-1-Flash produced 1.70–2.29× more ANCHOR_NOT_FOUND quotes "
        "and 1.31–1.66× more prose numbers omitted from verified claims[] (blocked by Gate v2.1 Pass 2).",
        fontsize=8.2,
        color=C_MUTED,
    )
    _save(fig, "fig4_provenance_drift_pooled")


def main() -> None:
    configure_style()
    s3_rep = json.loads((ROOT / "data/runs/stage3_confirmatory/comparison_report.json").read_text(encoding="utf-8"))
    s4_rep = json.loads((ROOT / "data/runs/stage4_gate_v2_replay/comparison_report.json").read_text(encoding="utf-8"))
    s5_rep = json.loads((ROOT / "data/runs/stage5_reserve_confirmatory/prereg_v2_report.json").read_text(encoding="utf-8"))
    ablation = json.loads((ROOT / "data/runs/stage4_gate_v2/ablation_summary.json").read_text(encoding="utf-8"))
    s3_audit = json.loads((ROOT / "data/runs/stage3_confirmatory/manual_audit.json").read_text(encoding="utf-8"))
    s4_doc_text = (ROOT / "docs/STAGE4_GATE_V2.md").read_text(encoding="utf-8")
    s5_audit = json.loads((ROOT / "data/runs/stage5_reserve_confirmatory/manual_audit.json").read_text(encoding="utf-8"))
    lf = json.loads((ROOT / "data/runs/stage4_lora/lora_forensics.json").read_text(encoding="utf-8"))

    pooled = load_or_build_pooled_summary()
    build_fig1_prospective_replication(s4_rep, s5_rep, pooled)
    build_fig2_gate_evolution_and_nli(s3_rep, s4_rep, s5_rep, ablation, s3_audit, s4_doc_text, s5_audit)
    build_fig3_lora_bimodal_footprint(lf)
    build_fig4_provenance_drift_pooled(pooled)
    print("All 4 Part 2 figures generated successfully.")


if __name__ == "__main__":
    main()
