"""Unit and regression tests for Gate v2 (deterministic upgrades + hybrid NLI)."""

from __future__ import annotations

from diligence_gate.gate_v2 import ungrounded_terms_v2, verify_response_v2
from diligence_gate.schema import (
    Citation,
    ClaimProposal,
    DenialCode,
    Derivation,
    ModelProposalResponse,
    PinnedChunk,
)


class MockBatchNLI:
    def __init__(self, ent: float = 0.92, con: float = 0.02):
        self.ent = ent
        self.con = con

    def scores(self, premise: str, hypothesis: str) -> dict[str, float]:
        return {"entailment": self.ent, "contradiction": self.con, "neutral": max(0.0, 1.0 - self.ent - self.con)}

    def scores_batch(self, pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
        return [self.scores(p, h) for p, h in pairs]


def _chunk(cid: str, text: str) -> PinnedChunk:
    return PinnedChunk(
        chunk_id=cid,
        doc_id=cid.split("::")[0],
        byte_start=0,
        byte_end=len(text.encode("utf-8")),
        char_start=0,
        char_end=len(text),
        text=text,
    )


def test_gate_v2_fixes_stage3_false_alarm_classes():
    """Regression tests covering all 6 Stage 3 false-alarm root causes."""
    c_tax = _chunk(
        "knsa::c1",
        "(in thousands)\nTotal | $ | ( 16,652 ) | $ | 11,026\n"
        "Total current income tax benefit (provision) | ( 3,052 ) | ( 13,158 )\n"
        "Total deferred income tax benefit (provision) | 33,788 | 185,495\n"
        "Total benefit (provision) for income taxes | $ | 30,736 | $ | 172,337\n",
    )
    c_pbf = _chunk(
        "pbf::c1",
        "Nine Months Ended September 30, 2022 (in millions)\n"
        "Capital expenditures | 672.9 | 4.6 | 6.2 | — | 683.7\n"
        "Nine Months Ended September 30, 2021 (in millions)\n"
        "Capital expenditures | 216.4 | 6.9 | 3.9 | — | 227.2\n",
    )
    c_uvsp = _chunk(
        "uvsp::c1",
        "Commercial, Financial and Agricultural\n"
        "1. Pass | $ | 1,005,331\nTotal | $ | 1,050,004\n",
    )
    c_ixbrl = _chunk(
        "dva::c1",
        "As of March 31, 2025, the Company's interest rates were fixed and economically fixed on approximately\n"
        "56\n%\nand\n92\n% of its total debt, respectively. Authorized by the Board of Directors.",
    )
    c_chain = _chunk(
        "crbg::c1",
        "(in millions)\nDividends paid on common stock | (700) | (580)\n"
        "repurchased approximately $200 million.\n"
        "Pre-tax income (loss) attributable to Corebridge | $ | 242\n",
    )
    c_rowsum = _chunk(
        "txt::c1",
        "Total | $ | 3,607 | $ | 1,443 | $ | 458 | $ | 3,572\n",
    )

    resp = ModelProposalResponse(
        answer="Summary",
        claims=[
            # 1. Thousands -> millions scaling on extracted claim (glm_base_04)
            ClaimProposal(
                claim_id="c1",
                text="FY2022 total income tax benefit of $172.3 million comprised a $13.2 million current tax provision and a $185.5 million deferred tax benefit.",
                kind="extracted",
                citations=[
                    Citation(chunk_id="knsa::c1", quote="Total benefit (provision) for income taxes | $ | 30,736 | $ | 172,337"),
                    Citation(chunk_id="knsa::c1", quote="Total deferred income tax benefit (provision) | 33,788 | 185,495"),
                ],
            ),
            # 2. $672.9M negative lookbehind + 10-K label stripping (glm_base_10, glm_base_12)
            ClaimProposal(
                claim_id="c2",
                text="Per the 10-K, Refining CapEx rose to $672.9M for 9M 2022 from $216.4M for 9M 2021 with $0 eliminations.",
                kind="extracted",
                citations=[
                    Citation(chunk_id="pbf::c1", quote="Capital expenditures | 672.9 | 4.6 | 6.2 | — | 683.7"),
                    Citation(chunk_id="pbf::c1", quote="Capital expenditures | 216.4 | 6.9 | 3.9 | — | 227.2"),
                ],
            ),
            # 3. Dynamic initialism CFA -> Commercial, Financial and Agricultural (glm_base_01)
            ClaimProposal(
                claim_id="c3",
                text="Pass-rated percentage was 95.75% for CFA.",
                kind="derived",
                citations=[Citation(chunk_id="uvsp::c1", quote="1. Pass | $ | 1,005,331")],
                derivations=[
                    Derivation(formula="a / b * 100", operands={"a": 1005331.0, "b": 1050004.0}, claimed_result=95.75, unit="%")
                ],
            ),
            # 4. iXBRL whitespace-only anchor + hyphenated paraphrase Board-authorized (glm_base_11, glm_base_14)
            ClaimProposal(
                claim_id="c4",
                text="As of March 31, 2025, 56% of debt was fixed and 92% economically fixed under Board-authorized policies.",
                kind="extracted",
                citations=[
                    Citation(
                        chunk_id="dva::c1",
                        quote="As of March 31, 2025, the Company's interest rates were fixed and economically fixed on approximately 56 % and 92 % of its total debt, respectively.",
                    )
                ],
            ),
            # 5. Chained derivation: 700 + 200 = 900, then 900 - 242 = 658 (ultramarine_09)
            ClaimProposal(
                claim_id="c5",
                text="Capital returned ($700 million plus $200 million, totaling $900 million) exceeded pre-tax income of $242 million by $658 million.",
                kind="derived",
                citations=[Citation(chunk_id="crbg::c1", quote="Dividends paid on common stock | (700) | (580)")],
                derivations=[
                    Derivation(formula="a + b", operands={"a": 700.0, "b": 200.0}, claimed_result=900.0, unit="USD millions"),
                    Derivation(formula="a - b", operands={"a": 900.0, "b": 242.0}, claimed_result=658.0, unit="USD millions"),
                ],
            ),
            # 6. Cited table-row sum 3607 + 1443 + 458 + 3572 = 9080 (ultramarine_07)
            ClaimProposal(
                claim_id="c6",
                text="Level 2 assets represent 15.9% of total plan assets.",
                kind="derived",
                citations=[Citation(chunk_id="txt::c1", quote="Total | $ | 3,607 | $ | 1,443 | $ | 458 | $ | 3,572")],
                derivations=[
                    Derivation(formula="a / b * 100", operands={"a": 1443.0, "b": 9080.0}, claimed_result=15.89, unit="%")
                ],
            ),
        ],
    )

    rep = verify_response_v2(
        1,
        "glm_base",
        resp,
        [c_tax, c_pbf, c_uvsp, c_ixbrl, c_chain, c_rowsum],
        nli_scorer=None,
        nli_mode="off",
        issuer_aliases={"Refining"},
    )
    assert rep.arith_aware_admitted_count == 6, [(v.claim_id, v.denial_codes, v.arith_aware_new_terms, v.derivation_detail) for v in rep.verdicts]
    assert rep.abstained is False
    # Verify whitespace-only telemetry is still tracked accurately on c4
    assert rep.verdicts[3].anchors[0].status == "WHITESPACE_ONLY"
    assert rep.verdicts[3].anchor_exact_ok is False
    assert rep.verdicts[3].anchor_ws_ok is True


def test_gate_v2_still_blocks_true_ungrounded_claims():
    """Ensure Gate v2 strictly blocks missing cross-chunk operands, quote misses, and NLI contradictions."""
    c1 = _chunk(
        "cvi::c1",
        "Net cash provided by operating activities | 90 | 747 | 628",
    )
    resp = ModelProposalResponse(
        answer="Summary",
        claims=[
            # Missing cross-chunk operand 114.1625 (ultramarine_05) -> MUST DENY
            ClaimProposal(
                claim_id="u1",
                text="2020 operating cash flow of $90 million covered 0.79x the $114.2 million coupon burden.",
                kind="derived",
                citations=[Citation(chunk_id="cvi::c1", quote="Net cash provided by operating activities | 90 | 747 | 628")],
                derivations=[
                    Derivation(formula="a / b", operands={"a": 90.0, "b": 114.1625}, claimed_result=0.79, unit="x")
                ],
            ),
            # ANCHOR_NOT_FOUND quote hallucination (ultramarine_06/13) -> MUST DENY
            ClaimProposal(
                claim_id="u2",
                text="Operating cash flow was $90 million.",
                kind="extracted",
                citations=[Citation(chunk_id="cvi::c1", quote="Operating cash flow reached ninety million dollars.")],
            ),
            # Bogus constant-only derivation (no grounded financial operand) -> MUST DENY
            ClaimProposal(
                claim_id="u3",
                text="Multiple was 2.0x.",
                kind="derived",
                citations=[Citation(chunk_id="cvi::c1", quote="Net cash provided by operating activities | 90 | 747 | 628")],
                derivations=[
                    Derivation(formula="a * b", operands={"a": 1.0, "b": 2.0}, claimed_result=2.0, unit="x")
                ],
            ),
        ],
    )

    rep = verify_response_v2(1, "ultramarine", resp, [c1], nli_scorer=None, nli_mode="off")
    assert rep.arith_aware_admitted_count == 0
    assert DenialCode.ARITHMETIC_MISMATCH in rep.verdicts[0].denial_codes
    assert DenialCode.ANCHOR_NOT_FOUND in rep.verdicts[1].denial_codes
    assert DenialCode.ARITHMETIC_MISMATCH in rep.verdicts[2].denial_codes

    # Hybrid NLI: contradiction veto blocks contradicted derived claims, while low entailment does not
    c_valid = ClaimProposal(
        claim_id="d1",
        text="Cash flow fell by 657 from 747 to 90.",
        kind="derived",
        citations=[Citation(chunk_id="cvi::c1", quote="Net cash provided by operating activities | 90 | 747 | 628")],
        derivations=[Derivation(formula="a - b", operands={"a": 747.0, "b": 90.0}, claimed_result=657.0, unit="USD millions")],
    )
    rep_low_ent = verify_response_v2(
        1, "glm_base", ModelProposalResponse(answer="x", claims=[c_valid]), [c1],
        nli_scorer=MockBatchNLI(ent=0.10, con=0.05), nli_mode="hybrid", nli_tau=0.50, nli_contradiction_tau=0.70,
    )
    assert rep_low_ent.arith_aware_admitted_count == 1

    rep_contra = verify_response_v2(
        1, "glm_base", ModelProposalResponse(answer="x", claims=[c_valid]), [c1],
        nli_scorer=MockBatchNLI(ent=0.05, con=0.90), nli_mode="hybrid", nli_tau=0.50, nli_contradiction_tau=0.70,
    )
    assert rep_contra.arith_aware_admitted_count == 0
    assert DenialCode.NLI_CONTRADICTED in rep_contra.verdicts[0].denial_codes


def test_ungrounded_terms_v2_absence_claim_exempts_query_entities():
    missing = ungrounded_terms_v2(
        "Specific awards for Dr. Ballal and Ms. Smith are absent from the pinned excerpts and cannot be verified.",
        "The information required by Item 10 will be included in our definitive proxy statement.",
        query_text="Compare awards for Dr. Ballal and Ms. Smith in Item 10.",
    )
    assert missing == []


def test_gate_v2_blocks_zero_scaling_leak_and_ungrounded_formula_literals():
    """Regression for ultramarine_04: em-dash zero in chunk must NEVER match nonzero scaled operands."""
    chunk = _chunk(
        "cvi::c117",
        "As of December 31, 2020 — we had cash of $667 million, $365 million ABL, $20 million ABL.",
    )
    resp = ModelProposalResponse(
        answer="x",
        claims=[
            ClaimProposal(
                claim_id="d3",
                text="Total liquidity was $1,052 million, roughly 9.2x the annual coupon burden.",
                kind="derived",
                citations=[
                    Citation(
                        chunk_id="cvi::c117",
                        quote="As of December 31, 2020 — we had cash of $667 million, $365 million ABL, $20 million ABL.",
                    )
                ],
                derivations=[
                    Derivation(formula="667 + 365 + 20", operands={"a": 667.0, "b": 365.0, "c": 20.0}, claimed_result=1052.0),
                    Derivation(formula="1052 / 114.1625", operands={"a": 1052.0, "b": 114.1625}, claimed_result=9.21),
                ],
            ),
            # Sneaking ungrounded literal 114.1625 into formula while omitting it from operands
            ClaimProposal(
                claim_id="d4",
                text="Ratio was 9.21x.",
                kind="derived",
                citations=[
                    Citation(
                        chunk_id="cvi::c117",
                        quote="As of December 31, 2020 — we had cash of $667 million, $365 million ABL, $20 million ABL.",
                    )
                ],
                derivations=[
                    Derivation(formula="667 / 114.1625", operands={"a": 667.0}, claimed_result=5.84),
                ],
            ),
        ],
    )
    rep = verify_response_v2(40, "ultramarine", resp, [chunk], nli_scorer=None, nli_mode="off")
    assert rep.arith_aware_admitted_count == 0
    assert DenialCode.ARITHMETIC_MISMATCH in rep.verdicts[0].denial_codes
    assert DenialCode.ARITHMETIC_MISMATCH in rep.verdicts[1].denial_codes


def test_gate_v2_numeric_dates_word_numbers_and_plural_forms():
    ev = (
        "As of December 31, 2022, equity was $(45.1) million. "
        "Catastrophe losses added eight points to the combined ratio in the Q1 and Q2 Form 10-Q filings."
    )
    missing = ungrounded_terms_v2(
        "There was negative equity of $(45.1)M at 12/31/22, and the 10-Qs reported 8 points of catastrophe losses across FY2023-24.",
        ev,
    )
    assert missing == []


def test_gate_v2_filing_years_pct_rounding_and_active_formula_operands():
    c_dte = _chunk("sec_DTE_10-Q_2020-07-28_0::c0016", "Dividends paid | ( 269 ) | ( 247 )\nNet Income | $ | 277 | $ | 280")
    c_rl = _chunk("sec_RL_10-K_2021-05-20_1::c0157", "Other commitments | 13.7 | Total | 1,016.7")
    c_agl = _chunk("sec_AGL_10-K_2022-03-03_0::c0149", "Medical margin | 182,076 | 192,393\nMA members | 186,300 | 131,000")

    resp = ModelProposalResponse(
        answer="x",
        claims=[
            # 1. Filing year 2020 recovered from doc_id, without allowing fabricated $2.02M
            ClaimProposal(
                claim_id="y1",
                text="In H1 2020, dividends were $269 million on $277 million net income.",
                kind="extracted",
                citations=[Citation(chunk_id="sec_DTE_10-Q_2020-07-28_0::c0016", quote="Dividends paid | ( 269 ) | ( 247 )")],
            ),
            ClaimProposal(
                claim_id="y2_bad",
                text="In H1 2020, fabricated fee was $2.02 million.",
                kind="extracted",
                citations=[Citation(chunk_id="sec_DTE_10-Q_2020-07-28_0::c0016", quote="Dividends paid | ( 269 ) | ( 247 )")],
            ),
            # 2. 1-decimal half-ULP percentage rounding: 13.7 / 1016.7 * 100 = 1.3475 -> 1.3%
            ClaimProposal(
                claim_id="p1",
                text="Other commitments were 1.3% of total.",
                kind="derived",
                citations=[Citation(chunk_id="sec_RL_10-K_2021-05-20_1::c0157", quote="Other commitments | 13.7 | Total | 1,016.7")],
                derivations=[
                    Derivation(formula="13.7 / 1016.7 * 100", operands={"a": 13.7, "b": 1016.7}, claimed_result=1.3, unit="percent")
                ],
            ),
            # 3. Formula uses grounded literals while unused operand keys hold intermediate quotients
            ClaimProposal(
                claim_id="f1",
                text="Medical margin per MA member fell from $1,469 to $977 (a decline of $491).",
                kind="derived",
                citations=[Citation(chunk_id="sec_AGL_10-K_2022-03-03_0::c0149", quote="Medical margin | 182,076 | 192,393")],
                derivations=[
                    Derivation(
                        formula="192393/131000 - 182076/186300",
                        operands={"a": 1.4686, "b": 0.9773},
                        claimed_result=0.4914,
                        unit="thousands of dollars per MA member",
                    )
                ],
            ),
        ],
    )
    rep = verify_response_v2(1, "glm_base", resp, [c_dte, c_rl, c_agl], nli_scorer=None, nli_mode="off")
    assert rep.verdicts[0].arith_aware_admitted is True
    assert rep.verdicts[1].arith_aware_admitted is False
    assert "2.02" in rep.verdicts[1].arith_aware_new_terms
    assert rep.verdicts[2].arith_aware_admitted is True
    assert rep.verdicts[3].arith_aware_admitted is True



