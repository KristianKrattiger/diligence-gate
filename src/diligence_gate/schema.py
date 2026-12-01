"""Data contracts for diligence-gate.

Separates probabilistic proposals from deterministic verification outcomes and
explicitly tracks pinned document hashes and missing sources.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class RubricCriterion(BaseModel):
    id: str
    weight: float
    requirement: str


class RubricSection(BaseModel):
    id: str
    title: str
    criteria: list[RubricCriterion]


class Rubric(BaseModel):
    sections: list[RubricSection]

    @property
    def all_criteria(self) -> list[tuple[str, RubricCriterion]]:
        return [(sec.id, cr) for sec in self.sections for cr in sec.criteria]

    @property
    def total_positive_weight(self) -> float:
        return sum(cr.weight for _, cr in self.all_criteria if cr.weight > 0)

    @property
    def negative_criteria(self) -> list[tuple[str, RubricCriterion]]:
        return [(sec_id, cr) for sec_id, cr in self.all_criteria if cr.weight < 0]


class DiligenceTask(BaseModel):
    dataset_id: int
    query: str
    rubric: Rubric


class SourceFailure(BaseModel):
    issuer: str
    reason: Literal["cik_not_found", "no_matching_filing", "http_error", "empty_text"]
    detail: str
    url: str | None = None


class PinnedDoc(BaseModel):
    doc_id: str
    cik: str
    issuer: str
    form: str
    filing_date: str
    report_date: str | None = None
    accession_number: str
    url: str
    fetched_at: str
    raw_sha256: str
    text_sha256: str
    text_chars: int
    local_text_path: str


class PinnedChunk(BaseModel):
    chunk_id: str
    doc_id: str
    byte_start: int
    byte_end: int
    char_start: int
    char_end: int
    text: str


class TaskCorpusManifest(BaseModel):
    dataset_id: int
    issuer_query: str
    cik: str | None = None
    ticker: str | None = None
    docs: list[PinnedDoc] = Field(default_factory=list)
    failures: list[SourceFailure] = Field(default_factory=list)
    chunk_count: int = 0
    chunks_sha256: str | None = None


class Citation(BaseModel):
    chunk_id: str
    quote: str


class Derivation(BaseModel):
    formula: str
    operands: dict[str, float] = Field(default_factory=dict)
    claimed_result: float
    unit: str | None = None


class ClaimProposal(BaseModel):
    claim_id: str
    text: str
    kind: Literal["extracted", "derived"] = "extracted"
    citations: list[Citation] = Field(default_factory=list)
    derivation: Derivation | None = None
    derivations: list[Derivation] = Field(default_factory=list)

    @property
    def all_derivations(self) -> list[Derivation]:
        items = list(self.derivations)
        if self.derivation is not None:
            items.insert(0, self.derivation)
        return items


class ModelProposalResponse(BaseModel):
    answer: str
    claims: list[ClaimProposal] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)


class DenialCode(str, Enum):
    ADMITTED = "ADMITTED"
    UNCITED = "UNCITED"
    CHUNK_UNKNOWN = "CHUNK_UNKNOWN"
    ANCHOR_NOT_FOUND = "ANCHOR_NOT_FOUND"
    ANCHOR_WHITESPACE_ONLY = "ANCHOR_WHITESPACE_ONLY"
    UNGROUNDED_TERM = "UNGROUNDED_TERM"
    ARITHMETIC_MISMATCH = "ARITHMETIC_MISMATCH"
    NLI_NOT_ENTAILED = "NLI_NOT_ENTAILED"
    NLI_CONTRADICTED = "NLI_CONTRADICTED"


class AnchorResult(BaseModel):
    chunk_id: str
    quote: str
    status: Literal["EXACT", "WHITESPACE_ONLY", "NOT_FOUND", "CHUNK_UNKNOWN"]
    char_start: int | None = None
    char_end: int | None = None
    byte_start: int | None = None
    byte_end: int | None = None


class ClaimVerdict(BaseModel):
    claim_id: str
    kind: Literal["extracted", "derived"]
    text: str
    anchors: list[AnchorResult] = Field(default_factory=list)
    anchor_exact_ok: bool
    anchor_ws_ok: bool
    strict_new_terms: list[str] = Field(default_factory=list)
    arith_aware_new_terms: list[str] = Field(default_factory=list)
    derivation_ok: bool | None = None
    derivation_computed: float | None = None
    derivation_detail: str | None = None
    rescued_by_abs_floor: bool = False
    nli_entailment: float | None = None
    nli_contradiction: float | None = None
    nli_ok: bool | None = None
    strict_admitted: bool
    arith_aware_admitted: bool
    denial_codes: list[DenialCode] = Field(default_factory=list)


class GateReport(BaseModel):
    dataset_id: int
    model_arm: str
    total_claims: int
    strict_admitted_count: int
    arith_aware_admitted_count: int
    strict_survival_rate: float
    arith_aware_survival_rate: float
    abstained: bool
    denial_code_counts: dict[str, int] = Field(default_factory=dict)
    verdicts: list[ClaimVerdict] = Field(default_factory=list)
    gated_answer: str
    redaction_stats: dict[str, Any] | None = None
