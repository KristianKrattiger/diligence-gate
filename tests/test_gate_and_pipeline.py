"""Unit tests for deterministic gate, SEC chunker/retriever, rubric scorer, and stats."""

from __future__ import annotations

from diligence_gate.gate import (
    anchor_quote,
    safe_eval_formula,
    ungrounded_terms,
    verify_derivation,
    verify_response,
)
from diligence_gate.judge import CriterionGrade, score_rubric_grades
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
    assert "Explicit Assumptions & Data Gaps:" in rep.gated_answer
