"""Unit tests for deterministic gate, SEC chunker/retriever, rubric scorer, and stats."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import pytest
from openai import BadRequestError

from diligence_gate.gate import (
    anchor_quote,
    safe_eval_formula,
    ungrounded_terms,
    verify_derivation,
    verify_response,
)
from diligence_gate.judge import (
    CriterionGrade,
    GeminiRubricJudge,
    RubricGradeBatch,
    score_rubric_grades,
)
from diligence_gate.proposer import (
    ArmConfig,
    CachedProposerClient,
    assert_prereg_config,
    validate_prereg_config,
)
from diligence_gate.report import build_stage3_report, format_report_text
from diligence_gate.schema import (
    Citation,
    ClaimProposal,
    DenialCode,
    Derivation,
    ModelProposalResponse,
    PinnedChunk,
    Rubric,
    RubricCriterion,
    RubricSection,
)
from diligence_gate.sec_pin import (
    SecEdgarPinner,
    chunk_document,
    html_to_clean_text,
    retrieve_top_chunks,
)
from diligence_gate.stats import (
    cohens_kappa,
    holm_bonferroni,
    mcnemar_exact,
    paired_bootstrap_ci,
    wilson_ci,
)


class MockNLIScorer:
    def __init__(self, ent: float = 0.92, con: float = 0.02):
        self.ent = ent
        self.con = con

    def scores(self, premise: str, hypothesis: str) -> dict[str, float]:
        return {"entailment": self.ent, "contradiction": self.con, "neutral": max(0.0, 1.0 - self.ent - self.con)}


def _sample_chunk() -> PinnedChunk:
    text = (
        "Capital One Financial Corporation Q1 2021 Form 10-Q. "
        "Average interest-bearing deposits increased from $241.1 billion in Q1 2020 "
        "to $273.4 billion in Q1 2021. Average interest-bearing deposit rates declined "
        "from 1.21% in Q1 2020 to 0.39% in Q1 2021."
    )
    return PinnedChunk(
        chunk_id="cof_10q::c0000",
        doc_id="cof_10q",
        byte_start=0,
        byte_end=len(text.encode("utf-8")),
        char_start=0,
        char_end=len(text),
        text=text,
    )


def test_anchor_exact_whitespace_and_missing():
    chunk = _sample_chunk()
    by_id = {chunk.chunk_id: chunk}

    exact = anchor_quote("cof_10q::c0000", "from 1.21% in Q1 2020 to 0.39% in Q1 2021", by_id)
    assert exact.status == "EXACT"
    assert exact.byte_start is not None and exact.byte_end is not None

    ws = anchor_quote("cof_10q::c0000", "from  1.21%   in Q1 2020 to 0.39% in Q1 2021", by_id)
    assert ws.status == "WHITESPACE_ONLY"

    miss = anchor_quote("cof_10q::c0000", "from 1.25% in Q1 2020 to 0.39% in Q1 2021", by_id)
    assert miss.status == "NOT_FOUND"

    unk = anchor_quote("missing::c0001", "1.21%", by_id)
    assert unk.status == "CHUNK_UNKNOWN"


def test_derivation_and_arithmetic_aware_gate():
    chunk = _sample_chunk()
    resp = ModelProposalResponse(
        answer="Capital One deposit costs dropped 82 bps from 1.21% to 0.39%.",
        claims=[
            ClaimProposal(
                claim_id="c1",
                text="Interest-bearing deposit cost declined from 1.21% in Q1 2020 to 0.39% in Q1 2021.",
                kind="extracted",
                citations=[Citation(chunk_id="cof_10q::c0000", quote="from 1.21% in Q1 2020 to 0.39% in Q1 2021")],
            ),
            ClaimProposal(
                claim_id="c2",
                text="Deposit cost compressed by 82 basis points year-over-year.",
                kind="derived",
                citations=[Citation(chunk_id="cof_10q::c0000", quote="from 1.21% in Q1 2020 to 0.39% in Q1 2021")],
                derivation=Derivation(
                    formula="r2020 - r2021",
                    operands={"r2020": 1.21, "r2021": 0.39},
                    claimed_result=82.0,
                    unit="bps",
                ),
            ),
            ClaimProposal(
                claim_id="c3",
                text="Capital One issued $9.5 billion in subordinated notes.",
                kind="extracted",
                citations=[Citation(chunk_id="cof_10q::c0000", quote="issued $9.5 billion in subordinated notes")],
            ),
        ],
    )

    rep = verify_response(1, "ultramarine", resp, [chunk], nli_scorer=MockNLIScorer(0.95), phi_abstain=0.5)
    assert rep.total_claims == 3
    # c1 passes both strict and arith-aware; c2 fails strict ("82" not verbatim) but passes arith-aware; c3 fails both
    assert rep.strict_admitted_count == 1
    assert rep.arith_aware_admitted_count == 2
    assert rep.abstained is False
    assert DenialCode.ANCHOR_NOT_FOUND in rep.verdicts[2].denial_codes
    assert DenialCode.UNGROUNDED_TERM in rep.verdicts[2].denial_codes
    assert "9.5" in rep.verdicts[2].arith_aware_new_terms


def test_safe_eval_rejects_code_execution():
    assert abs(safe_eval_formula("(a - b) * 100", {"a": 1.21, "b": 0.39}) - 82.0) < 1e-6
    ok, _, detail = verify_derivation(
        Derivation(formula="__import__('os').system('echo hi')", operands={}, claimed_result=0.0),
        "1.21 0.39",
    )
    assert ok is False
    assert "formula_error" in detail


def test_html_chunking_and_bm25_retrieval():
    html = b"<html><body><table><tr><td>Deposit cost</td><td>1.21%</td><td>0.39%</td></tr></table><p>Other boilerplate text.</p></body></html>"
    text = html_to_clean_text(html)
    assert "Deposit cost | 1.21% | 0.39%" in text
    chunks = chunk_document("doc1", text * 30, target_chars=300, overlap_chars=50)
    assert len(chunks) > 1
    top = retrieve_top_chunks("interest-bearing deposit cost 1.21%", chunks, top_k=3)
    assert len(top) == 3


def test_rubric_scoring_with_negative_active_errors():
    rubric = Rubric(
        sections=[
            RubricSection(
                id="factual-accuracy",
                title="Factual Accuracy",
                criteria=[
                    RubricCriterion(id="p1", weight=10, requirement="States 1.21%"),
                    RubricCriterion(id="p2", weight=10, requirement="States 0.39%"),
                    RubricCriterion(id="n1", weight=-10, requirement="Misstates direction of deposit cost"),
                ],
            )
        ]
    )
    grades = [
        CriterionGrade(criterion_id="p1", status="MET", reason="Found 1.21%"),
        CriterionGrade(criterion_id="p2", status="UNMET", reason="Missing 0.39%"),
        CriterionGrade(criterion_id="n1", status="MET", reason="Claimed cost rose"),
    ]
    res = score_rubric_grades(rubric, grades)
    assert res["positive_score"] == 0.5
    assert res["normalized_score"] == 0.0  # (10 - 10) / 20
    assert res["active_error_count"] == 1
    assert res["active_errors_triggered"] == ["n1"]


def test_stats_utilities():
    lo, hi = wilson_ci(12, 15)
    assert 0.5 < lo < 0.8 < hi < 1.0
    boot = paired_bootstrap_ci([0.4, 0.5, 0.6, 0.5], [0.5, 0.6, 0.7, 0.6], n_resamples=1000)
    assert abs(boot["mean_diff"] - 0.1) < 1e-6
    assert mcnemar_exact(10, 1) < 0.02
    hb = holm_bonferroni({"H1": 0.01, "H2": 0.04, "H3": 0.20})
    assert hb["H1"]["significant"] is True
    assert hb["H3"]["significant"] is False
    assert cohens_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    assert ungrounded_terms("Deposit cost was 1.21%.", "Deposit cost was 1.21%.") == []


def test_stage1_calibrated_false_alarm_regressions():
    """Regression tests for false-alarm classes discovered during Stage 1 dev audit."""
    text = (
        "Average interest-bearing deposits were $241,115 million in the first quarter of 2020 "
        "and $273,358 million in the first quarter of 2021. Net cash provided by operating "
        "activities was $230.8 million for the nine months ended September 30, 2024 and "
        "$170.8 million for the nine months ended September 30, 2023. Capital expenditures "
        "were $343.4 million and $233.1 million, respectively."
    )
    chunk = PinnedChunk(
        chunk_id="test_10q::c0000",
        doc_id="test_10q",
        byte_start=0,
        byte_end=len(text.encode("utf-8")),
        char_start=0,
        char_end=len(text),
        text=text,
    )
    resp = ModelProposalResponse(
        answer="Deposits grew and FCF widened.",
        claims=[
            # Issuer alias + period shorthand (9M) must not false-alarm when 10-Q says "we" / "nine months"
            ClaimProposal(
                claim_id="c1",
                text="Valaris operating cash flow was $230.8 million in 9M 2024 vs. $170.8 million in 9M 2023.",
                kind="extracted",
                citations=[
                    Citation(
                        chunk_id="test_10q::c0000",
                        quote="was $230.8 million for the nine months ended September 30, 2024 and $170.8 million for the nine months ended September 30, 2023",
                    )
                ],
            ),
            # Percent unit scaling ("percent") + numerator delta ($32,243 million / $32.2 billion)
            ClaimProposal(
                claim_id="c2",
                text="Period-end and average deposits grew $32,243 million (~$32.2 billion, +13.4%) YoY.",
                kind="derived",
                citations=[
                    Citation(
                        chunk_id="test_10q::c0000",
                        quote="$241,115 million in the first quarter of 2020 and $273,358 million in the first quarter of 2021",
                    )
                ],
                derivations=[
                    Derivation(
                        formula="(a - b) / b",
                        operands={"a": 273358.0, "b": 241115.0},
                        claimed_result=13.37,
                        unit="percent",
                    )
                ],
            ),
            # Multi-derivation comparative claim (FCF 2024 & FCF 2023)
            ClaimProposal(
                claim_id="c3",
                text="Free cash flow was negative $112.6 million in 9M 2024 vs. negative $62.3 million in 9M 2023.",
                kind="derived",
                citations=[
                    Citation(
                        chunk_id="test_10q::c0000",
                        quote="$230.8 million for the nine months ended September 30, 2024 and $170.8 million for the nine months ended September 30, 2023. Capital expenditures were $343.4 million and $233.1 million, respectively.",
                    )
                ],
                derivations=[
                    Derivation(formula="ocf - capex", operands={"ocf": 230.8, "capex": 343.4}, claimed_result=-112.6, unit="USD millions"),
                    Derivation(formula="ocf - capex", operands={"ocf": 170.8, "capex": 233.1}, claimed_result=-62.3, unit="USD millions"),
                ],
            ),
        ],
        assumptions=["9M seasonality assumed consistent across periods."],
    )
    rep = verify_response(
        dataset_id=49,
        model_arm="ultramarine",
        response=resp,
        chunks=[chunk],
        nli_scorer=MockNLIScorer(0.95),
        issuer_aliases={"Valaris", "VAL"},
    )
    assert rep.arith_aware_admitted_count == 3
    assert rep.abstained is False
    # Unverified assumptions must NEVER be appended into gated_answer
    assert "Explicit Assumptions & Data Gaps:" not in rep.gated_answer
    assert "9M seasonality" not in rep.gated_answer


def test_proposer_no_silent_bad_request_fallback_and_retries(tmp_path: Path):
    """Ensure max_retries=3 is passed and BadRequestError fails hard without dropping params."""
    cfg = ArmConfig(
        arm_name="ultramarine",
        model_id="ultramarine-1-flash",
        base_url="https://api.paperinstruments.com/v1",
        api_key="test-key",
    )
    assert cfg.max_retries == 3

    req = httpx.Request("POST", "https://api.paperinstruments.com/v1/chat/completions")
    resp = httpx.Response(400, request=req)
    bad_err = BadRequestError("response_format unsupported", response=resp, body={"error": "bad"})

    fake_client = MagicMock()
    fake_client.chat.completions.create.side_effect = bad_err

    with patch("diligence_gate.proposer.OpenAI", return_value=fake_client) as mock_openai:
        client = CachedProposerClient(cfg, cache_dir=tmp_path)
        mock_openai.assert_called_once_with(
            base_url=cfg.base_url,
            api_key=cfg.api_key,
            max_retries=3,
        )
        with pytest.raises(BadRequestError):
            client.propose(1, "What was deposit cost?", [_sample_chunk()])
        # Must fail immediately on first call—never retry with stripped params
        assert fake_client.chat.completions.create.call_count == 1


def test_prereg_config_validation():
    glm_ok = ArmConfig(
        arm_name="glm_base",
        model_id="accounts/fireworks/models/glm-5p3-flash",
        base_url="https://api.fireworks.ai/inference/v1",
        api_key="k1",
    )
    rl_ok = ArmConfig(
        arm_name="ultramarine",
        model_id="ultramarine-1-flash",
        base_url="https://api.paperinstruments.com/v1",
        api_key="k2",
    )
    assert validate_prereg_config(glm_ok, top_k=40, phi_abstain=0.5, skip_nli=True) == []
    assert_prereg_config([glm_ok, rl_ok], top_k=40, phi_abstain=0.5, skip_nli=True)

    bad_cfg = ArmConfig(
        arm_name="glm_base",
        model_id="z-ai/glm-5.3-flash",
        base_url="https://openrouter.ai/api/v1",
        api_key="k1",
        max_tokens=8192,
        reasoning_effort="max",
    )
    errs = validate_prereg_config(bad_cfg, top_k=20, phi_abstain=0.5, skip_nli=False)
    assert len(errs) >= 5
    with pytest.raises(ValueError, match="PREREG.md §3 strict config check failed"):
        assert_prereg_config([bad_cfg], top_k=40, phi_abstain=0.5, skip_nli=True)


def test_gate_excludes_assumptions_and_rejects_empty_derived_and_tightens_floor():
    chunk = _sample_chunk()
    resp = ModelProposalResponse(
        answer="Deposit cost fell.",
        claims=[
            # Extracted valid claim
            ClaimProposal(
                claim_id="c1",
                text="Average interest-bearing deposit rates declined from 1.21% in Q1 2020 to 0.39% in Q1 2021.",
                kind="extracted",
                citations=[Citation(chunk_id="cof_10q::c0000", quote="Average interest-bearing deposit rates declined from 1.21% in Q1 2020 to 0.39% in Q1 2021.")],
            ),
            # Marked derived but NO derivations provided -> must fail strictly (derivation_ok=False)
            ClaimProposal(
                claim_id="c2",
                text="Average interest-bearing deposit rates declined from 1.21% in Q1 2020 to 0.39% in Q1 2021.",
                kind="derived",
                citations=[Citation(chunk_id="cof_10q::c0000", quote="Average interest-bearing deposit rates declined from 1.21% in Q1 2020 to 0.39% in Q1 2021.")],
                derivations=[],
            ),
            # Small-number derivation outside tightened 0.01 floor (0.39 / 1.21 = 0.3223 vs 0.37) -> FAIL
            ClaimProposal(
                claim_id="c3",
                text="Ratio of Q1 2021 to Q1 2020 rate was 0.37.",
                kind="derived",
                citations=[Citation(chunk_id="cof_10q::c0000", quote="from 1.21% in Q1 2020 to 0.39% in Q1 2021")],
                derivations=[
                    Derivation(formula="a / b", operands={"a": 0.39, "b": 1.21}, claimed_result=0.37, unit="ratio")
                ],
            ),
            # Small-number derivation outside 2% rel tol (0.0064) but inside 0.01 floor (diff 0.0077) -> PASS + flagged
            ClaimProposal(
                claim_id="c4",
                text="Ratio of Q1 2021 to Q1 2020 rate was 0.33.",
                kind="derived",
                citations=[Citation(chunk_id="cof_10q::c0000", quote="from 1.21% in Q1 2020 to 0.39% in Q1 2021")],
                derivations=[
                    Derivation(formula="a / b", operands={"a": 0.39, "b": 1.21}, claimed_result=0.33, unit="ratio")
                ],
            ),
        ],
        assumptions=["Fabricated $999 billion off-balance-sheet debt should never leak into gated_answer."],
    )
    rep = verify_response(1, "glm_base", resp, [chunk], nli_scorer=None, phi_abstain=0.5)
    assert rep.abstained is False
    assert "999 billion" not in rep.gated_answer
    assert "Explicit Assumptions" not in rep.gated_answer

    v_empty_deriv = rep.verdicts[1]
    assert v_empty_deriv.derivation_ok is False
    assert v_empty_deriv.derivation_detail == "missing_derivation"
    assert DenialCode.ARITHMETIC_MISMATCH in v_empty_deriv.denial_codes
    assert v_empty_deriv.arith_aware_admitted is False

    v_too_loose = rep.verdicts[2]
    assert v_too_loose.derivation_ok is False
    assert v_too_loose.arith_aware_admitted is False

    v_rescued = rep.verdicts[3]
    assert v_rescued.derivation_ok is True
    assert v_rescued.rescued_by_abs_floor is True
    assert "rescued_by_abs_floor" in (v_rescued.derivation_detail or "")
    assert v_rescued.arith_aware_admitted is True


def test_judge_bypass_cache_namespace_and_missing_criteria_retry(tmp_path: Path):
    rubric = Rubric(
        sections=[
            RubricSection(
                id="factual-accuracy",
                title="Factual Accuracy",
                criteria=[
                    RubricCriterion(id="p1", weight=10, requirement="States 1.21%"),
                    RubricCriterion(id="p2", weight=10, requirement="States 0.39%"),
                ],
            )
        ]
    )
    judge = GeminiRubricJudge(cache_dir=tmp_path, model_id="gemini-3.8-flash", api_key="fake")

    pass1_partial = RubricGradeBatch(grades=[CriterionGrade(criterion_id="p1", status="MET", reason="Found 1.21%")])
    pass1_retry = RubricGradeBatch(grades=[CriterionGrade(criterion_id="p2", status="MET", reason="Found 0.39%")])
    pass2_still_missing = RubricGradeBatch(grades=[CriterionGrade(criterion_id="p1", status="UNMET", reason="Pass 2")])
    pass2_retry_empty = RubricGradeBatch(grades=[])

    responses = [
        SimpleNamespace(text=pass1_partial.model_dump_json(), usage_metadata=None),
        SimpleNamespace(text=pass1_retry.model_dump_json(), usage_metadata=None),
        SimpleNamespace(text=pass2_still_missing.model_dump_json(), usage_metadata=None),
        SimpleNamespace(text=pass2_retry_empty.model_dump_json(), usage_metadata=None),
    ]
    fake_genai = MagicMock()
    fake_genai.models.generate_content.side_effect = responses
    judge._client = fake_genai

    # Pass 1: initial call omits p2 -> automatic single retry fills p2
    rec1 = judge.grade(1, "glm_base_raw", "Query", "Answer", rubric)
    assert rec1["retried_for_missing_criteria"] is True
    assert rec1["initial_missing_criterion_ids"] == ["p2"]
    assert rec1["missing_criterion_ids"] == []
    assert rec1["summary"]["normalized_score"] == 1.0
    assert rec1["summary"]["graded_criterion_count"] == 2

    # Pass 2 (G2): bypass_cache + cache_namespace="g2_pass2" does NOT overwrite pass-1 cache,
    # and still-missing criterion p2 is recorded explicitly rather than silently marked UNMET
    rec2 = judge.grade(1, "glm_base_raw", "Query", "Answer", rubric, bypass_cache=True, cache_namespace="g2_pass2")
    assert rec2["cache_hit"] is False
    assert rec2["cache_namespace"] == "g2_pass2"
    assert rec2["retried_for_missing_criteria"] is True
    assert rec2["missing_criterion_ids"] == ["p2"]
    assert rec2["summary"]["has_missing_criteria"] is True
    assert rec2["summary"]["missing_criterion_count"] == 1
    assert [g["criterion_id"] for g in rec2["grades"]] == ["p1"]

    # Confirm pass-1 cache is completely intact
    rec1_replay = judge.grade(1, "glm_base_raw", "Query", "Answer", rubric, cache_only=True)
    assert rec1_replay["cache_hit"] is True
    assert rec1_replay["summary"]["normalized_score"] == 1.0
    assert (tmp_path / "judge_gemini-3.8-flash" / "g2_pass2").exists()


def test_select_filings_prefers_latest_filing_date_on_tie():
    records = [
        {
            "form": "10-K",
            "filingDate": "2024-02-10",
            "reportDate": "2023-12-31",
            "accessionNumber": "0001-24-000001",
            "primaryDocument": "early.htm",
        },
        {
            "form": "10-K",
            "filingDate": "2024-08-25",
            "reportDate": "2023-12-31",
            "accessionNumber": "0001-24-000099",
            "primaryDocument": "late.htm",
        },
    ]
    chosen = SecEdgarPinner.select_filings("Assess FY2023 results.", records, max_docs=1)
    assert len(chosen) == 1
    assert chosen[0]["filingDate"] == "2024-08-25"
    assert chosen[0]["primaryDocument"] == "late.htm"


def _make_report_fixture(
    n: int = 20,
    *,
    rl_rubric_lift: float = 0.12,
    rl_anal_lift: float = 0.15,
    rl_surv_delta: float = 0.0,
    rl_abstain_count: int = 0,
    rl_parse_failures: int = 0,
    gated_factual_mult: float = 0.90,
):
    gate_by_arm: dict[str, list[dict]] = {"glm_base": [], "ultramarine": []}
    graded_by_arm: dict[str, list[dict]] = {"glm_base": [], "ultramarine": []}
    for i in range(1, n + 1):
        base_surv = 0.80 + (i % 3) * 0.03
        rl_surv = max(0.10, min(1.0, base_surv + rl_surv_delta))
        if i <= rl_abstain_count:
            rl_surv = 0.30
        base_abstain = base_surv < 0.50
        rl_abstain = rl_surv < 0.50

        base_raw = 0.40 + (i % 4) * 0.02
        rl_raw = base_raw + rl_rubric_lift
        base_anal = 0.30 + (i % 3) * 0.02
        rl_anal = base_anal + rl_anal_lift
        base_fact = 0.50
        rl_fact = 0.52

        gate_by_arm["glm_base"].append(
            {
                "dataset_id": i,
                "arm": "glm_base",
                "elapsed_ms": 30000,
                "usage": {"completion_tokens": 6000, "completion_tokens_details": {"reasoning_tokens": 2200}},
                "logprobs_summary": {"mean_logprob": -0.05 - i * 0.002, "p10_logprob": -0.15 - i * 0.002},
                "gate_report": {
                    "total_claims": 10,
                    "strict_survival_rate": base_surv - 0.10,
                    "arith_aware_survival_rate": base_surv,
                    "abstained": base_abstain,
                    "verdicts": [
                        {"rescued_by_abs_floor": (i == 1), "anchors": [{"status": "EXACT"}]}
                    ],
                },
            }
        )
        graded_by_arm["glm_base"].append(
            {
                "dataset_id": i,
                "arm": "glm_base",
                "raw_summary": {
                    "normalized_score": base_raw,
                    "active_error_count": 1 if i % 5 == 0 else 0,
                    "section_scores": {
                        "factual-accuracy": base_fact,
                        "analytical-reasoning": base_anal,
                        "risk-awareness": 0.30,
                    },
                },
                "gated_summary": {
                    "normalized_score": base_raw * 0.90,
                    "active_error_count": 0,
                    "section_scores": {
                        "factual-accuracy": base_fact * gated_factual_mult,
                        "analytical-reasoning": base_anal * 0.90,
                        "risk-awareness": 0.28,
                    },
                },
                "gate_survival_arith": base_surv,
                "gate_survival_strict": base_surv - 0.10,
                "abstained": base_abstain,
            }
        )

        if i <= rl_parse_failures:
            gate_by_arm["ultramarine"].append(
                {"dataset_id": i, "arm": "ultramarine", "parse_error": "JSONDecodeError", "degraded_request": False}
            )
            continue

        gate_by_arm["ultramarine"].append(
            {
                "dataset_id": i,
                "arm": "ultramarine",
                "elapsed_ms": 28000,
                "usage": {"completion_tokens": 5800, "completion_tokens_details": {"reasoning_tokens": 2000}},
                "logprobs_summary": {"mean_logprob": -0.04 - i * 0.002, "p10_logprob": -0.14 - i * 0.002},
                "gate_report": {
                    "total_claims": 10,
                    "strict_survival_rate": max(0.0, rl_surv - 0.10),
                    "arith_aware_survival_rate": rl_surv,
                    "abstained": rl_abstain,
                    "verdicts": [
                        {"rescued_by_abs_floor": False, "anchors": [{"status": "EXACT"}]}
                    ],
                },
            }
        )
        graded_by_arm["ultramarine"].append(
            {
                "dataset_id": i,
                "arm": "ultramarine",
                "raw_summary": {
                    "normalized_score": rl_raw,
                    "active_error_count": 0,
                    "section_scores": {
                        "factual-accuracy": rl_fact,
                        "analytical-reasoning": rl_anal,
                        "risk-awareness": 0.32,
                    },
                },
                "gated_summary": {
                    "normalized_score": rl_raw * 0.90,
                    "active_error_count": 0,
                    "section_scores": {
                        "factual-accuracy": rl_fact * gated_factual_mult,
                        "analytical-reasoning": rl_anal * 0.90,
                        "risk-awareness": 0.30,
                    },
                },
                "gate_survival_arith": rl_surv,
                "gate_survival_strict": max(0.0, rl_surv - 0.10),
                "abstained": rl_abstain,
            }
        )
    return gate_by_arm, graded_by_arm


def test_prereg_report_hypotheses_guardrails_and_verdicts():
    # 1. Clean Positive with all guardrails passing
    gate_by_arm, graded_by_arm = _make_report_fixture(n=20, rl_rubric_lift=0.12, rl_anal_lift=0.15, rl_surv_delta=0.02)
    rep = build_stage3_report(
        "stage3_test",
        gate_by_arm,
        graded_by_arm,
        g2_regrade={"cohens_kappa": 0.88, "n_tasks": 20, "n_answers": 40, "n_criteria": 700},
        manual_audit={"true_ungrounded": 27, "false_alarm": 3},
        n_resamples=1000,
    )
    assert rep["primary_hypotheses"]["H1_overall_rubric"]["significant"] is True
    assert rep["primary_hypotheses"]["H2_analytical_reasoning"]["significant"] is True
    assert rep["guardrails"]["G_API"]["passed"] is True
    assert rep["guardrails"]["G1"]["passed"] is True
    assert rep["guardrails"]["G2"]["passed"] is True
    assert rep["verdict"]["code"] == "CLEAN_POSITIVE"
    txt = format_report_text(rep)
    assert "H1_overall_rubric" in txt and "H2_analytical_reasoning" in txt and "H3_grounding_survival" in txt
    assert "CLEAN POSITIVE" in txt

    # 2. Faithfulness-vs-synthesis tradeoff (H1/H2 pass, H3 significantly negative)
    gate_t, graded_t = _make_report_fixture(n=20, rl_rubric_lift=0.12, rl_anal_lift=0.15, rl_surv_delta=-0.20)
    rep_t = build_stage3_report(
        "stage3_tradeoff",
        gate_t,
        graded_t,
        g2_regrade={"cohens_kappa": 0.86},
        manual_audit={"true_ungrounded": 26, "false_alarm": 4},
        n_resamples=1000,
    )
    assert rep_t["primary_hypotheses"]["H3_grounding_survival"]["significant"] is True
    assert rep_t["primary_hypotheses"]["H3_grounding_survival"]["mean_diff"] < 0
    assert rep_t["verdict"]["code"] == "FAITHFULNESS_VS_SYNTHESIS_TRADEOFF"

    # 3. Guardrail failures must stamp GUARDRAIL FAILED — GAIN NOT CLEAN
    # (a) G-API failure (2/20 = 10% parse failures -> 90% < 95% and 10pp > 5pp gap)
    gate_api, graded_api = _make_report_fixture(n=20, rl_parse_failures=2)
    rep_api = build_stage3_report("stage3_fail_api", gate_api, graded_api, n_resamples=500)
    assert rep_api["guardrails"]["G_API"]["passed"] is False
    assert rep_api["verdict"]["label"] == "GUARDRAIL FAILED — GAIN NOT CLEAN"

    # (b) G1 anti-latch failure (6/20 = 30% abstention > 25%)
    gate_g1, graded_g1 = _make_report_fixture(n=20, rl_abstain_count=6)
    rep_g1 = build_stage3_report("stage3_fail_g1", gate_g1, graded_g1, n_resamples=500)
    assert rep_g1["guardrails"]["G1"]["passed"] is False
    assert rep_g1["verdict"]["label"] == "GUARDRAIL FAILED — GAIN NOT CLEAN"

    # (c) G2 failure (manual audit false alarm 7/30 = 23.3% > 20%)
    rep_g2 = build_stage3_report(
        "stage3_fail_g2",
        gate_by_arm,
        graded_by_arm,
        g2_regrade={"cohens_kappa": 0.90},
        manual_audit={"true_ungrounded": 23, "false_alarm": 7},
        n_resamples=500,
    )
    assert rep_g2["guardrails"]["G2"]["passed"] is False
    assert rep_g2["guardrails"]["G2"]["manual_denied_audit"]["h3_confounded_by_gate_precision"] is True
    assert rep_g2["verdict"]["label"] == "GUARDRAIL FAILED — GAIN NOT CLEAN"

    # (d) Missing G2 stays PROVISIONAL (never falsely claims clean final pass)
    rep_pend = build_stage3_report("stage3_pending_g2", gate_by_arm, graded_by_arm, n_resamples=500)
    assert rep_pend["guardrails"]["G2"]["status"] == "PENDING"
    assert rep_pend["verdict"]["code"].startswith("PROVISIONAL_")
    assert json.loads(json.dumps(rep_pend))["paired_tasks"] == 20
