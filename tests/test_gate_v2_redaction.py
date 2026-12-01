"""Unit tests for Gate v2.1 deterministic 2-pass in-place narrative redaction."""

from __future__ import annotations

from diligence_gate.gate_v2 import _split_narrative_sentences, verify_response_v2
from diligence_gate.schema import Citation, ClaimProposal, ModelProposalResponse, PinnedChunk


def _chunk(cid: str, text: str, doc_id: str = "TEST_10-K_2022-02-25") -> PinnedChunk:
    return PinnedChunk(
        chunk_id=cid,
        doc_id=doc_id,
        form="10-K",
        filing_date="2022-02-25",
        text=text,
        char_start=0,
        char_end=len(text),
        byte_start=0,
        byte_end=len(text.encode("utf-8")),
    )


def test_sentence_splitter_protects_abbreviations_and_decimals():
    line = "Acme Corp. reported U.S. revenue of $2.78 billion in Jan. 2022. Dilution risk: MATERIAL AND STRUCTURAL."
    sents = _split_narrative_sentences(line)
    assert len(sents) == 2
    assert sents[0].startswith("Acme Corp. reported U.S. revenue of $2.78 billion in Jan. 2022.")
    assert sents[1] == "Dilution risk: MATERIAL AND STRUCTURAL."


def test_redaction_preserves_synthesis_and_strips_denied_claim():
    ch = _chunk(
        "doc::c0001",
        "In 2021, Acme Corp. paid a $193 million settlement charge and held $4,773 million below fair value.",
    )
    prop = ModelProposalResponse(
        answer=(
            "OVERALL ASSESSMENT: The 2021 improvement is real but only partially durable.\n"
            "• Settlement impact: Acme paid a $193 million settlement charge to shrink obligations.\n"
            "• Asset smoothing: Market-related value of assets sits $4,773 million below fair value.\n"
            "• Unverified regulatory item: QARZIBA won NMPA priority review with $888 million in backlog."
        ),
        claims=[
            ClaimProposal(
                claim_id="c1",
                text="Acme paid a $193 million settlement charge in 2021.",
                kind="extracted",
                citations=[Citation(chunk_id="doc::c0001", quote="paid a $193 million settlement charge")],
            ),
            ClaimProposal(
                claim_id="c2",
                text="Market-related value of assets was $4,773 million below fair value.",
                kind="extracted",
                citations=[Citation(chunk_id="doc::c0001", quote="held $4,773 million below fair value")],
            ),
            ClaimProposal(
                claim_id="c3",
                text="QARZIBA won NMPA priority review with $888 million in backlog.",
                kind="extracted",
                citations=[Citation(chunk_id="doc::c0001", quote="paid a $193 million settlement charge")],
            ),
        ],
    )
    rep = verify_response_v2(
        dataset_id=1,
        model_arm="test",
        response=prop,
        chunks=[ch],
        nli_mode="off",
        issuer_aliases={"Acme", "Acme Corp."},
        reconstruct_mode="redact",
    )
    assert not rep.abstained
    assert rep.arith_aware_admitted_count == 2
    assert "OVERALL ASSESSMENT" in rep.gated_answer
    assert "only partially durable" in rep.gated_answer
    assert "$193 million" in rep.gated_answer
    assert "$4,773 million" in rep.gated_answer
    assert "QARZIBA" not in rep.gated_answer
    assert "888" not in rep.gated_answer
    assert rep.redaction_stats is not None
    assert rep.redaction_stats["redacted_pass1_denied"] >= 1


def test_anti_smuggling_blocks_unverified_prose_numbers_omitted_from_claims():
    """Critical anti-smuggling test: a hallucinated figure in answer NOT listed in claims[] must be stripped."""
    ch = _chunk(
        "doc::c0001",
        "Revenue increased to $500 million in 2021 while cash stood at $120 million.",
    )
    prop = ModelProposalResponse(
        answer=(
            "EXECUTIVE SUMMARY: Growth looks solid with prudent liquidity.\n"
            "Revenue reached $500 million in 2021 with $120 million in cash.\n"
            "Management also secretly holds $999.9 million in offshore derivatives."
        ),
        claims=[
            ClaimProposal(
                claim_id="c1",
                text="Revenue reached $500 million in 2021.",
                kind="extracted",
                citations=[Citation(chunk_id="doc::c0001", quote="Revenue increased to $500 million in 2021")],
            ),
            ClaimProposal(
                claim_id="c2",
                text="Cash stood at $120 million.",
                kind="extracted",
                citations=[Citation(chunk_id="doc::c0001", quote="cash stood at $120 million")],
            ),
        ],
    )
    rep = verify_response_v2(
        dataset_id=2,
        model_arm="test",
        response=prop,
        chunks=[ch],
        nli_mode="off",
        reconstruct_mode="redact",
    )
    assert not rep.abstained
    assert rep.arith_aware_admitted_count == 2
    assert "EXECUTIVE SUMMARY" in rep.gated_answer
    assert "$500 million" in rep.gated_answer
    assert "999.9" not in rep.gated_answer
    assert rep.redaction_stats is not None
    assert rep.redaction_stats["redacted_pass2_smuggled"] == 1
    assert rep.redaction_stats["smuggled_numbers_blocked"] >= 1


def test_concat_mode_remains_unchanged_and_default():
    ch = _chunk("doc::c0001", "Revenue was $500 million in 2021.")
    prop = ModelProposalResponse(
        answer="EXECUTIVE SUMMARY: Strong year. Revenue was $500 million in 2021.",
        claims=[
            ClaimProposal(
                claim_id="c1",
                text="Revenue was $500 million in 2021.",
                kind="extracted",
                citations=[Citation(chunk_id="doc::c0001", quote="Revenue was $500 million in 2021.")],
            )
        ],
    )
    rep_concat = verify_response_v2(dataset_id=3, model_arm="test", response=prop, chunks=[ch], nli_mode="off")
    assert rep_concat.gated_answer == "Revenue was $500 million in 2021."
    assert rep_concat.redaction_stats is None
