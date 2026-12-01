"""Stage 4b + 4c Offline Replay Harness ($0 API cost).

Replays frozen Stage 3 proposals (from data/cache/ via CachedProposerClient cache_only=True)
through:
1. Phase 4b: Frozen cross-encoder/nli-deberta-v3-base on RTX 4070 (cached to JSON).
2. Phase 4c: Gate v1 vs Gate v2 ablations (deterministic, contradiction-only, hybrid NLI)
   with exact paired H3 stats, G1 abstention rates, 30-claim manual_audit.json replay,
   and fresh 40-claim denied sample export for G2b precision auditing.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from diligence_gate.cli import load_tasks
from diligence_gate.gate import DebertaNLIScorer, score_nli_support, verify_response
from diligence_gate.gate_v2 import NLIMode, verify_response_v2
from diligence_gate.proposer import CachedProposerClient, arm_from_env
from diligence_gate.schema import ModelProposalResponse, PinnedChunk
from diligence_gate.sec_pin import load_task_chunks, retrieve_top_chunks
from diligence_gate.stats import paired_bootstrap_ci, paired_permutation_pvalue, wilson_ci

ROOT = Path(__file__).resolve().parents[1]


class PrecomputedNLIScorer:
    """Replays precomputed (entailment, contradiction) per (arm, dataset_id, claim_id)."""

    def __init__(self, score_map: dict[str, dict[str, float]]):
        self._map = score_map
        self._current_key: str | None = None

    def set_claim(self, arm: str, dataset_id: int, claim_id: str) -> None:
        self._current_key = f"{arm}::{dataset_id}::{claim_id}"

    def scores(self, premise: str, hypothesis: str) -> dict[str, float]:
        rec = self._map.get(self._current_key or "", {"entailment": 0.0, "contradiction": 0.0})
        ent = rec["entailment"]
        con = rec["contradiction"]
        return {"entailment": ent, "contradiction": con, "neutral": max(0.0, 1.0 - ent - con)}


def load_stage3_proposals(
    split_path: Path,
    top_k: int = 40,
) -> dict[str, dict[int, dict[str, Any]]]:
    """Load all cached Stage 3 proposals + pinned chunks + issuer aliases offline ($0 API)."""
    tasks = load_tasks(split_path)
    corpora_dir = ROOT / "data" / "corpora"
    cache_dir = ROOT / "data" / "cache"

    out: dict[str, dict[int, dict[str, Any]]] = {"glm_base": {}, "ultramarine": {}}
    for arm in ("glm_base", "ultramarine"):
        cfg = arm_from_env(arm)
        client = CachedProposerClient(cfg, cache_dir=cache_dir)
        for t in tasks:
            all_chunks = load_task_chunks(corpora_dir, t.dataset_id)
            if not all_chunks:
                continue
            selected = retrieve_top_chunks(t.query, all_chunks, top_k=top_k)
            rec = client.propose(t.dataset_id, t.query, selected, cache_only=True)
            if rec.get("parse_error") or not rec.get("parsed"):
                continue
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

            out[arm][t.dataset_id] = {
                "task": t,
                "chunks": selected,
                "proposal": proposal,
                "issuer_aliases": issuer_aliases,
            }
    return out


def compute_or_load_nli_scores(
    proposals: dict[str, dict[int, dict[str, Any]]],
    cache_path: Path,
    *,
    force: bool = False,
    batch_size: int = 64,
) -> dict[str, dict[str, Any]]:
    """Compute DeBERTa-v3 NLI (max_entailment, max_contradiction) for every Stage 3 claim."""
    if cache_path.exists() and not force:
        print(f"Loaded precomputed NLI scores from {cache_path}", flush=True)
        return json.loads(cache_path.read_text(encoding="utf-8"))

    print("Loading cross-encoder/nli-deberta-v3-base (local cache, auto CUDA)...", flush=True)
    scorer = DebertaNLIScorer(device="auto", batch_size=batch_size, local_files_only=True)
    print(f"DeBERTa loaded on device={scorer.device} (bf16={scorer._use_bf16})", flush=True)

    scores: dict[str, dict[str, Any]] = {}
    t0 = time.monotonic()
    total_claims = sum(
        len(entry["proposal"].claims)
        for arm_map in proposals.values()
        for entry in arm_map.values()
    )
    done = 0

    for arm in ("glm_base", "ultramarine"):
        for tid, entry in sorted(proposals[arm].items()):
            chunks_by_id: dict[str, PinnedChunk] = {c.chunk_id: c for c in entry["chunks"]}
            for claim in entry["proposal"].claims:
                cited_chunks = [chunks_by_id[c.chunk_id] for c in claim.citations if c.chunk_id in chunks_by_id]
                quote_texts = [c.quote for c in claim.citations if c.quote.strip()]
                chunk_texts = [c.text for c in cited_chunks]
                key = f"{arm}::{tid}::{claim.claim_id}"

                if not cited_chunks:
                    scores[key] = {
                        "arm": arm,
                        "dataset_id": tid,
                        "claim_id": claim.claim_id,
                        "kind": claim.kind,
                        "quote_ent": 0.0,
                        "quote_con": 0.0,
                        "full_ent": 0.0,
                        "full_con": 0.0,
                    }
                else:
                    # 1. Quote-focused (v1 convention)
                    q_ev = quote_texts or chunk_texts
                    q_ent, q_con = score_nli_support(scorer, claim.text, q_ev)
                    # 2. Combined quotes + full cited chunks (v2 context-aware)
                    full_ev = list(dict.fromkeys(quote_texts + chunk_texts))
                    f_ent, f_con = score_nli_support(scorer, claim.text, full_ev)
                    scores[key] = {
                        "arm": arm,
                        "dataset_id": tid,
                        "claim_id": claim.claim_id,
                        "kind": claim.kind,
                        "quote_ent": round(q_ent, 5),
                        "quote_con": round(q_con, 5),
                        "full_ent": round(f_ent, 5),
                        "full_con": round(f_con, 5),
                    }
                done += 1
                if done % 250 == 0 or done == total_claims:
                    print(f"  NLI scored {done}/{total_claims} claims ({time.monotonic() - t0:.1f}s)", flush=True)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(scores)} claim NLI scores -> {cache_path} ({time.monotonic() - t0:.1f}s)", flush=True)
    return scores


def evaluate_config(
    name: str,
    proposals: dict[str, dict[int, dict[str, Any]]],
    nli_scores: dict[str, dict[str, Any]],
    manual_audit: dict[str, Any],
    *,
    version: str = "v2",
    nli_mode: NLIMode = "off",
    nli_tau: float = 0.50,
    nli_con_tau: float = 0.70,
    phi_abstain: float = 0.50,
) -> tuple[dict[str, Any], dict[str, dict[int, Any]]]:
    """Run a single gate configuration over all Stage 3 proposals and compute full metrics."""
    reports: dict[str, dict[int, Any]] = {"glm_base": {}, "ultramarine": {}}
    verdict_lookup: dict[tuple[str, int, str], Any] = {}

    for arm in ("glm_base", "ultramarine"):
        for tid, entry in sorted(proposals[arm].items()):
            # Build a lightweight per-task precomputed NLI shim
            if nli_mode == "off":
                rep = (
                    verify_response(
                        dataset_id=tid,
                        model_arm=arm,
                        response=entry["proposal"],
                        chunks=entry["chunks"],
                        nli_scorer=None,
                        phi_abstain=phi_abstain,
                        issuer_aliases=entry["issuer_aliases"],
                    )
                    if version == "v1"
                    else verify_response_v2(
                        dataset_id=tid,
                        model_arm=arm,
                        response=entry["proposal"],
                        chunks=entry["chunks"],
                        nli_scorer=None,
                        nli_mode="off",
                        phi_abstain=phi_abstain,
                        issuer_aliases=entry["issuer_aliases"],
                        query_text=entry["task"].query,
                    )
                )
            else:
                # Score claim-by-claim using exact cached DeBERTa scores (0.001s!)
                use_full = version == "v2"
                claim_map = {
                    c.text: {
                        "entailment": nli_scores[f"{arm}::{tid}::{c.claim_id}"]["full_ent" if use_full else "quote_ent"],
                        "contradiction": nli_scores[f"{arm}::{tid}::{c.claim_id}"]["full_con" if use_full else "quote_con"],
                    }
                    for c in entry["proposal"].claims
                }

                class _FastTaskNLI:
                    def scores(self, premise: str, hypothesis: str) -> dict[str, float]:
                        sc = claim_map.get(hypothesis, {"entailment": 0.0, "contradiction": 0.0})
                        return {
                            "entailment": sc["entailment"],
                            "contradiction": sc["contradiction"],
                            "neutral": max(0.0, 1.0 - sc["entailment"] - sc["contradiction"]),
                        }

                    def scores_batch(self, pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
                        return [self.scores(p, h) for p, h in pairs]

                shim = _FastTaskNLI()
                if version == "v1":
                    rep = verify_response(
                        dataset_id=tid,
                        model_arm=arm,
                        response=entry["proposal"],
                        chunks=entry["chunks"],
                        nli_scorer=shim,
                        nli_tau=nli_tau,
                        phi_abstain=phi_abstain,
                        issuer_aliases=entry["issuer_aliases"],
                    )
                else:
                    rep = verify_response_v2(
                        dataset_id=tid,
                        model_arm=arm,
                        response=entry["proposal"],
                        chunks=entry["chunks"],
                        nli_scorer=shim,
                        nli_mode=nli_mode,
                        nli_tau=nli_tau,
                        nli_contradiction_tau=nli_con_tau,
                        phi_abstain=phi_abstain,
                        issuer_aliases=entry["issuer_aliases"],
                        query_text=entry["task"].query,
                    )

            reports[arm][tid] = rep
            for v in rep.verdicts:
                verdict_lookup[(arm, tid, v.claim_id)] = v

    # Paired N=79 stats
    common_ids = sorted(set(reports["glm_base"]) & set(reports["ultramarine"]))
    a_surv = [reports["glm_base"][i].arith_aware_survival_rate for i in common_ids]
    b_surv = [reports["ultramarine"][i].arith_aware_survival_rate for i in common_ids]
    boot = paired_bootstrap_ci(a_surv, b_surv, n_resamples=10_000, seed=42)
    pval = paired_permutation_pvalue(a_surv, b_surv, n_resamples=10_000, seed=42, two_sided=True)

    per_arm_stats: dict[str, Any] = {}
    for arm in ("glm_base", "ultramarine"):
        reps = list(reports[arm].values())
        n_tasks = len(reps)
        abstained = sum(1 for r in reps if r.abstained)
        tot_claims = sum(r.total_claims for r in reps)
        adm_claims = sum(r.arith_aware_admitted_count for r in reps)
        codes = Counter()
        for r in reps:
            for k, v in r.denial_code_counts.items():
                codes[k] += v
        lo, hi = wilson_ci(abstained, n_tasks)
        per_arm_stats[arm] = {
            "n_tasks": n_tasks,
            "abstained": abstained,
            "abstention_rate": round(abstained / n_tasks, 4),
            "abstention_wilson_95": [round(lo, 4), round(hi, 4)],
            "total_claims": tot_claims,
            "admitted_claims": adm_claims,
            "claim_survival_rate": round(adm_claims / tot_claims, 4) if tot_claims else 0.0,
            "top_denial_codes": dict(codes.most_common(8)),
        }

    # Replay 30-claim Stage 3 manual_audit.json
    tu_still_denied = 0
    tu_leaked = []
    fa_rescued = 0
    fa_still_denied = []
    for item in manual_audit["claims"]:
        key = (item["arm"], int(item["dataset_id"]), item["claim_id"])
        v = verdict_lookup.get(key)
        admitted = bool(v and v.arith_aware_admitted)
        if item["verdict"] == "true_ungrounded":
            if not admitted:
                tu_still_denied += 1
            else:
                tu_leaked.append(item["audit_id"])
        else:
            if admitted:
                fa_rescued += 1
            else:
                fa_still_denied.append(
                    {
                        "audit_id": item["audit_id"],
                        "denial_codes": [c.value for c in v.denial_codes] if v else [],
                        "terms": v.arith_aware_new_terms if v else [],
                        "deriv_detail": v.derivation_detail if v else None,
                        "nli_ent": v.nli_entailment if v else None,
                        "nli_con": v.nli_contradiction if v else None,
                    }
                )

    summary = {
        "name": name,
        "version": version,
        "nli_mode": nli_mode,
        "nli_tau": nli_tau,
        "nli_con_tau": nli_con_tau,
        "paired_n": len(common_ids),
        "h3_paired": {
            "mean_a": round(boot["mean_a"], 4),
            "mean_b": round(boot["mean_b"], 4),
            "diff_b_minus_a": round(boot["mean_diff"], 4),
            "ci_95": [round(boot["ci_low"], 4), round(boot["ci_high"], 4)],
            "perm_p_two_sided": round(pval, 5),
        },
        "per_arm": per_arm_stats,
        "manual_audit_30_replay": {
            "true_ungrounded_caught": f"{tu_still_denied}/7",
            "true_ungrounded_leaked": tu_leaked,
            "false_alarms_rescued": f"{fa_rescued}/23",
            "false_alarms_remaining_count": len(fa_still_denied),
            "false_alarms_remaining": fa_still_denied,
        },
    }
    return summary, reports


def export_fresh_denied_sample(
    reports: dict[str, dict[int, Any]],
    proposals: dict[str, dict[int, dict[str, Any]]],
    out_path: Path,
    n_per_arm: int = 20,
    seed: int = 2026,
) -> None:
    """Export a seeded fresh sample of Gate v2 denied claims for manual G2b precision auditing."""
    rng = random.Random(seed)
    sample_rows: list[dict[str, Any]] = []

    for arm in ("glm_base", "ultramarine"):
        denied_pool: list[dict[str, Any]] = []
        for tid, rep in sorted(reports[arm].items()):
            entry = proposals[arm][tid]
            chunks_by_id = {c.chunk_id: c for c in entry["chunks"]}
            claims_by_id = {c.claim_id: c for c in entry["proposal"].claims}
            for v in rep.verdicts:
                if v.arith_aware_admitted:
                    continue
                cl = claims_by_id[v.claim_id]
                cited = []
                for a in v.anchors:
                    ch = chunks_by_id.get(a.chunk_id)
                    cited.append(
                        {
                            "chunk_id": a.chunk_id,
                            "quote": a.quote,
                            "anchor_status": a.status,
                            "chunk_text_preview": ch.text[:1200] if ch else "",
                        }
                    )
                denied_pool.append(
                    {
                        "arm": arm,
                        "dataset_id": tid,
                        "claim_id": v.claim_id,
                        "kind": v.kind,
                        "claim_text": v.text,
                        "denial_codes": [c.value for c in v.denial_codes],
                        "arith_aware_new_terms": v.arith_aware_new_terms,
                        "derivation_ok": v.derivation_ok,
                        "derivation_detail": v.derivation_detail,
                        "derivations": [d.model_dump() for d in cl.all_derivations],
                        "nli_entailment": v.nli_entailment,
                        "nli_contradiction": v.nli_contradiction,
                        "cited_evidence": cited,
                        "query": entry["task"].query[:400],
                    }
                )
        picked = rng.sample(denied_pool, min(n_per_arm, len(denied_pool)))
        picked.sort(key=lambda x: (x["dataset_id"], x["claim_id"]))
        for idx, row in enumerate(picked, start=1):
            row["audit_id"] = f"v2_{arm}_{idx:02d}"
            row["total_denied_in_arm"] = len(denied_pool)
            sample_rows.append(row)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"seed": seed, "n_per_arm": n_per_arm, "claims": sample_rows}, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {len(sample_rows)} fresh Gate v2 denied claims -> {out_path}", flush=True)


def main() -> None:
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description="Stage 4b + 4c DeBERTa NLI & Gate v2 offline replay")
    parser.add_argument("--split", default=str(ROOT / "data" / "splits" / "test.jsonl"))
    parser.add_argument("--out-dir", default=str(ROOT / "data" / "runs" / "stage4_gate_v2"))
    parser.add_argument("--force-nli", action="store_true")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    proposals = load_stage3_proposals(Path(args.split))
    print(
        f"Loaded cached Stage 3 proposals: glm_base={len(proposals['glm_base'])}, "
        f"ultramarine={len(proposals['ultramarine'])}",
        flush=True,
    )

    nli_cache = out_dir / "stage3_nli_scores.json"
    nli_scores = compute_or_load_nli_scores(proposals, nli_cache, force=args.force_nli, batch_size=args.batch_size)
    manual_audit = json.loads(
        (ROOT / "data" / "runs" / "stage3_confirmatory" / "manual_audit.json").read_text(encoding="utf-8")
    )

    # Diagnostic summary of raw DeBERTa scores on the 30 audited claims + by claim kind
    print("\n=== PHASE 4b: DeBERTa-v3 NLI DIAGNOSTIC ON 30-CLAIM AUDIT ===", flush=True)
    tu_ent, tu_con, fa_ent, fa_con = [], [], [], []
    for item in manual_audit["claims"]:
        sc = nli_scores[f"{item['arm']}::{item['dataset_id']}::{item['claim_id']}"]
        if item["verdict"] == "true_ungrounded":
            tu_ent.append(sc["full_ent"])
            tu_con.append(sc["full_con"])
        else:
            fa_ent.append(sc["full_ent"])
            fa_con.append(sc["full_con"])
    print(
        f"  true_ungrounded (n=7):  mean_ent={sum(tu_ent)/len(tu_ent):.3f}, mean_con={sum(tu_con)/len(tu_con):.3f}, "
        f"ent<0.5={sum(x < 0.5 for x in tu_ent)}/7, con>=0.7={sum(x >= 0.7 for x in tu_con)}/7",
        flush=True,
    )
    print(
        f"  false_alarm    (n=23):  mean_ent={sum(fa_ent)/len(fa_ent):.3f}, mean_con={sum(fa_con)/len(fa_con):.3f}, "
        f"ent<0.5={sum(x < 0.5 for x in fa_ent)}/23, con>=0.7={sum(x >= 0.7 for x in fa_con)}/23",
        flush=True,
    )

    configs: list[tuple[str, str, NLIMode, float, float]] = [
        ("v1_det (Stage 3)", "v1", "off", 0.50, 0.70),
        ("v1_nli_0.50 (4b baseline)", "v1", "strict_all", 0.50, 0.99),
        ("v2_det (deterministic only)", "v2", "off", 0.50, 0.70),
        ("v2_nli_contra_0.70", "v2", "contradiction_only", 0.50, 0.70),
        ("v2_nli_contra_0.85", "v2", "contradiction_only", 0.50, 0.85),
        ("v2_nli_hybrid_e0.30_c0.70", "v2", "hybrid", 0.30, 0.70),
        ("v2_nli_hybrid_e0.50_c0.70", "v2", "hybrid", 0.50, 0.70),
        ("v2_nli_strict_e0.50_c0.70", "v2", "strict_all", 0.50, 0.70),
    ]

    all_results: list[dict[str, Any]] = []
    saved_reports: dict[str, dict[str, dict[int, Any]]] = {}

    print("\n=== PHASE 4b/4c: GATE v1 vs v2 ABLATION TABLE (N=79 PAIRED) ===", flush=True)
    header = (
        f"{'Config':<28} | {'A_surv':>6} {'B_surv':>6} {'Diff':>7} {'p(2s)':>7} | "
        f"{'A_abs':>6} {'B_abs':>6} | {'TU':>4} {'FA_rem':>6}"
    )
    print(header, flush=True)
    print("-" * len(header), flush=True)

    for cname, ver, mode, tau_e, tau_c in configs:
        res, reps = evaluate_config(
            cname,
            proposals,
            nli_scores,
            manual_audit,
            version=ver,
            nli_mode=mode,
            nli_tau=tau_e,
            nli_con_tau=tau_c,
        )
        all_results.append(res)
        saved_reports[cname] = reps
        h3 = res["h3_paired"]
        pa = res["per_arm"]["glm_base"]
        pb = res["per_arm"]["ultramarine"]
        ma = res["manual_audit_30_replay"]
        print(
            f"{cname:<28} | {h3['mean_a']:>6.1%} {h3['mean_b']:>6.1%} {h3['diff_b_minus_a']:>+7.2%} {h3['perm_p_two_sided']:>7.4f} | "
            f"{pa['abstention_rate']:>6.1%} {pb['abstention_rate']:>6.1%} | "
            f"{ma['true_ungrounded_caught']:>4} {ma['false_alarms_remaining_count']:>3}/23",
            flush=True,
        )

    (out_dir / "ablation_summary.json").write_text(json.dumps(all_results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved ablation table -> {out_dir / 'ablation_summary.json'}", flush=True)

    # Export fresh 40-claim denied sample for v2_det and v2_nli_contra_0.70
    export_fresh_denied_sample(
        saved_reports["v2_det (deterministic only)"],
        proposals,
        out_dir / "fresh_denied_sample_v2_det.json",
    )
    export_fresh_denied_sample(
        saved_reports["v2_nli_contra_0.70"],
        proposals,
        out_dir / "fresh_denied_sample_v2_contra070.json",
    )


if __name__ == "__main__":
    main()
