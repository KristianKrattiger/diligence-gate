"""Hybrid deterministic grounding gate:
1. Assay-style verbatim byte-offset quote anchor check.
2. SEAR v2 verbatim name & number check (strict + arithmetic-aware).
3. Latch-style safe deterministic arithmetic evaluator for derived financial metrics.
4. Optional frozen DeBERTa-v3 NLI entailment/contradiction verifier.
"""

from __future__ import annotations

import ast
import logging
import operator
import re
from collections import Counter
from typing import Protocol

from .schema import (
    AnchorResult,
    ClaimVerdict,
    DenialCode,
    Derivation,
    GateReport,
    ModelProposalResponse,
    PinnedChunk,
)

NUMBER_RE = re.compile(r"\d(?:[\d,.]*\d)?")
NAME_RE = re.compile(r"\b[A-Z][A-Za-z0-9&'\u2019.\-]*(?:\s+[A-Z][A-Za-z0-9&'\u2019.\-]*)*\b")
POSSESSIVE_RE = re.compile(r"['\u2019]s\b")
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

OPENERS = {
    "a", "an", "the", "this", "that", "these", "those", "in", "on", "at", "by", "for",
    "from", "with", "over", "under", "during", "between", "while", "however", "overall",
    "although", "despite", "given", "based", "additionally", "furthermore", "moreover",
    "notably", "specifically", "importantly", "consequently", "therefore", "thus", "yet",
    "total", "average", "net", "gross", "adjusted", "operating", "interest", "cash",
    "capital", "credit", "deposit", "deposits", "debt", "revenue", "margin", "margins",
    "share", "shares", "fiscal", "quarter", "year", "management", "company", "both",
    "first", "second", "third", "fourth", "higher", "lower", "strong", "weak", "modest",
    "sharp", "key", "primary", "structural", "material", "estimated", "reported",
    "period-end", "year-end", "quarter-end", "year-over-year", "quarter-over-quarter",
    "long-term", "short-term", "non-cash", "off-balance-sheet", "weighted-average",
    "interest-bearing", "non-interest-bearing", "pre-tax", "after-tax", "derived",
    "free", "financing", "investing", "consolidated", "annual", "quarterly",
}

# Common financial/domain acronyms & calendar terms that are structural vocabulary, not named entities.
FIN_VOCAB = {
    "gaap", "non-gaap", "sec", "edgar", "10-k", "10-q", "8-k", "20-f", "ebitda", "ebit",
    "nii", "nim", "eve", "cet1", "roa", "roe", "roce", "fcf", "ocf", "capex", "bps", "yoy",
    "qoq", "ytd", "fy", "q1", "q2", "q3", "q4", "h1", "h2", "usd", "us", "u.s.", "u.s",
    "rou", "vie", "rsu", "rsus", "p&l", "opex", "cogs", "gm", "asp", "arr", "mrr", "ltv",
    "eps", "pe", "ev", "ltm", "ntm", "cagr", "irr", "npv", "wacc", "dso", "dio", "dpo", "sga",
    "rd", "r&d", "sg&a", "lcr", "nsfr", "aoci", "cecl", "acl", "npl", "nco", "tce", "tbv",
    "fda", "bla", "nda", "ema", "phase", "svb", "reit", "spac",
    "january", "february", "march", "april", "may", "june", "july", "august", "september",
    "october", "november", "december", "jan", "feb", "mar", "apr", "jun", "jul", "aug",
    "sep", "sept", "oct", "nov", "dec", "level", "rule", "board", "cfo", "ceo", "coo", "cro",
    "million", "billion", "thousand", "percent",
}

# Period shorthand tokens (e.g., 9M, 3M, 6M, Q1-Q4, H1-H2, FY2024, YE2019) whose digits denote periods, not financial metrics.
PERIOD_SHORTHAND_RE = re.compile(r"\b(?:3M|6M|9M|12M|Q[1-4]|H[1-2]|FY\d{2,4}|YE\d{2,4})\b", re.IGNORECASE)


class NLIScorer(Protocol):
    def scores(self, premise: str, hypothesis: str) -> dict[str, float]:
        ...


class DebertaNLIScorer:
    """Lazy GPU/CPU batched wrapper around frozen cross-encoder/nli-deberta-v3-base."""

    def __init__(
        self,
        model_name: str = "cross-encoder/nli-deberta-v3-base",
        device: str = "auto",
        batch_size: int = 64,
        max_length: int = 512,
        local_files_only: bool | None = None,
    ):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        logging.getLogger("transformers.tokenization_utils_base").setLevel(logging.ERROR)
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self.batch_size = max(1, int(batch_size))
        self.max_length = int(max_length)
        self._use_bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()

        load_kwargs: dict[str, object] = {}
        if local_files_only is True:
            load_kwargs["local_files_only"] = True
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(model_name, **load_kwargs)
            self._model = AutoModelForSequenceClassification.from_pretrained(model_name, **load_kwargs)
        except OSError:
            if local_files_only is True:
                raise
            self._tokenizer = AutoTokenizer.from_pretrained(model_name)
            self._model = AutoModelForSequenceClassification.from_pretrained(model_name)

        self._model.to(self.device)
        self._model.eval()
        self._id2label = {int(k): str(v).lower() for k, v in self._model.config.id2label.items()}

    def scores_batch(self, pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
        import torch

        if not pairs:
            return []
        results: list[dict[str, float]] = []
        with torch.inference_mode():
            for i in range(0, len(pairs), self.batch_size):
                batch = pairs[i : i + self.batch_size]
                premises = [p for p, _ in batch]
                hyps = [h for _, h in batch]
                enc = self._tokenizer(
                    premises,
                    hyps,
                    padding=True,
                    truncation="only_first",
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                enc = {k: v.to(self.device) for k, v in enc.items()}
                if self._use_bf16:
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        logits = self._model(**enc).logits
                else:
                    logits = self._model(**enc).logits
                probs = torch.softmax(logits.float(), dim=-1).cpu().tolist()
                for row in probs:
                    results.append({self._id2label[idx]: float(val) for idx, val in enumerate(row)})
        return results

    def scores(self, premise: str, hypothesis: str) -> dict[str, float]:
        return self.scores_batch([(premise, hypothesis)])[0]


def anchor_quote(chunk_id: str, quote: str, chunks_by_id: dict[str, PinnedChunk]) -> AnchorResult:
    """Re-derive quote verbatim from pinned chunk text (Assay byte-offset discipline)."""
    chunk = chunks_by_id.get(chunk_id)
    if chunk is None:
        return AnchorResult(chunk_id=chunk_id, quote=quote, status="CHUNK_UNKNOWN")

    q = quote.strip()
    if not q:
        return AnchorResult(chunk_id=chunk_id, quote=quote, status="NOT_FOUND")

    pos = chunk.text.find(q)
    if pos != -1:
        b_rel_start = len(chunk.text[:pos].encode("utf-8"))
        b_rel_end = b_rel_start + len(q.encode("utf-8"))
        return AnchorResult(
            chunk_id=chunk_id,
            quote=quote,
            status="EXACT",
            char_start=chunk.char_start + pos,
            char_end=chunk.char_start + pos + len(q),
            byte_start=chunk.byte_start + b_rel_start,
            byte_end=chunk.byte_start + b_rel_end,
        )

    # Secondary check: exact match after collapsing whitespace only (logged separately, never silently EXACT)
    norm_q = re.sub(r"\s+", " ", q)
    norm_chunk = re.sub(r"\s+", " ", chunk.text)
    if norm_q in norm_chunk:
        return AnchorResult(chunk_id=chunk_id, quote=quote, status="WHITESPACE_ONLY")

    return AnchorResult(chunk_id=chunk_id, quote=quote, status="NOT_FOUND")


def corpus_names(texts: list[str]) -> set[str]:
    """Words capitalized mid-sentence across the pinned corpus (SEAR v2 convention)."""
    names: set[str] = set()
    for text in texts:
        for sent in SENT_SPLIT_RE.split(text):
            start = re.search(r"\w", sent)
            for m in NAME_RE.finditer(sent):
                if start and m.start() == start.start():
                    continue
                for w in POSSESSIVE_RE.sub("", m.group()).split():
                    names.add(w.lower())
    return names


def _normalize_number_variants(num_str: str) -> set[str]:
    """Return exact string + comma-stripped/trailing-zero variants for numeric matching."""
    raw = num_str.strip()
    clean = raw.replace(",", "")
    variants = {raw, clean}
    try:
        val = float(clean)
        if val.is_integer():
            variants.add(str(int(val)))
        else:
            variants.add(f"{val:g}")
    except ValueError:
        pass
    return variants


def ungrounded_terms(
    claim_text: str,
    evidence_text: str,
    known_names: set[str] = frozenset(),
    exempt_numbers: set[float] | None = None,
    exempt_terms: set[str] = frozenset(),
) -> list[str]:
    """Names and numbers in `claim_text` absent from `evidence_text` (SEAR v2 verify.py port)."""
    pool_lower = POSSESSIVE_RE.sub("", evidence_text).lower()
    exempt_lower = {t.lower().strip(".,;:") for t in exempt_terms if t}
    pool_numbers: set[str] = set()
    for m in NUMBER_RE.findall(evidence_text):
        pool_numbers.update(_normalize_number_variants(m))

    def seen_word(term: str) -> bool:
        tl = term.lower()
        if tl in exempt_lower:
            return True
        # Also exempt multi-word names whose parts are all issuer aliases / financial vocab
        parts = [p.strip(".,;:") for p in tl.split() if p.strip(".,;:")]
        if parts and all(p in exempt_lower or p in FIN_VOCAB or p in OPENERS for p in parts):
            return True
        return re.search(r"(?<!\w)" + re.escape(tl) + r"(?!\w)", pool_lower) is not None

    def number_is_exempt(num_str: str) -> bool:
        if not exempt_numbers:
            return False
        try:
            v = float(num_str.replace(",", ""))
        except ValueError:
            return False
        for ex in exempt_numbers:
            # Allow exact, sign-flipped, percent/bps (100x / 10000x), and million<->billion (1000x) scaling
            for scale in (1.0, 100.0, 10000.0, 0.001, 1000.0):
                target = abs(ex) * scale
                tol = max(0.02 * target, 0.01)
                if abs(abs(v) - target) <= tol:
                    return True
        return False

    missing: list[str] = []
    # Strip leading "Derived:" / "Extracted:" label if model prefixed claim text
    cleaned_claim = re.sub(r"^\s*(?:Derived|Extracted)\s*:\s*", "", claim_text, flags=re.IGNORECASE)
    for sent in SENT_SPLIT_RE.split(cleaned_claim):
        start = re.search(r"\w", sent)
        for m in NAME_RE.finditer(sent):
            for i, part in enumerate(POSSESSIVE_RE.split(m.group())):
                words = [w for w in part.split() if w]
                if not words:
                    continue
                if start and m.start() == start.start() and i == 0:
                    if len(words) == 1 and (
                        words[0].lower() in OPENERS or (known_names and words[0].lower() not in known_names)
                    ):
                        continue
                    while words and words[0].lower() in OPENERS:
                        words = words[1:]
                term = " ".join(words).strip(".,;:")
                if not term or len(term) <= 1:
                    continue
                if term.lower() in FIN_VOCAB or term.lower() in OPENERS:
                    continue
                if re.fullmatch(r"(?:FY|YE|Q[1-4]|H[1-2])\d{0,4}", term, re.IGNORECASE):
                    continue
                if not seen_word(term):
                    missing.append(term)

        # Strip period shorthand (9M, 3M, 6M, H2, Q1, FY2024, YE2019) before extracting numeric metrics
        sent_for_nums = PERIOD_SHORTHAND_RE.sub(" ", sent)
        for n in NUMBER_RE.findall(sent_for_nums):
            variants = _normalize_number_variants(n)
            if not (variants & pool_numbers) and not number_is_exempt(n):
                missing.append(n)

    return list(dict.fromkeys(missing))


_SAFE_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
_SAFE_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_SAFE_FUNCS = {"abs": abs, "round": round, "min": min, "max": max}


def safe_eval_formula(formula: str, operands: dict[str, float]) -> float:
    """Safely evaluate a pure arithmetic AST expression over named float operands."""
    tree = ast.parse(formula, mode="eval")

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id not in operands:
                raise ValueError(f"Unknown operand '{node.id}'")
            return float(operands[node.id])
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARY:
            return float(_SAFE_UNARY[type(node.op)](_eval(node.operand)))
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Div) and right == 0:
                raise ValueError("Division by zero")
            return float(_SAFE_BINOPS[type(node.op)](left, right))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS:
            fn = _SAFE_FUNCS[node.func.id]
            args = [_eval(a) for a in node.args]
            return float(fn(*args))
        raise ValueError(f"Disallowed expression node: {type(node).__name__}")

    return _eval(tree)


def verify_derivation(derivation: Derivation, evidence_text: str) -> tuple[bool, float | None, str]:
    """Deterministically check that derivation operands exist in evidence and formula matches claimed_result."""
    pool_numbers: set[float] = set()
    for m in NUMBER_RE.findall(evidence_text):
        try:
            pool_numbers.add(float(m.replace(",", "")))
        except ValueError:
            pass

    missing_ops: list[str] = []
    for name, val in derivation.operands.items():
        # Match raw value, absolute value, or unit-scaled (millions <-> billions: 1000x)
        candidates = {abs(val), abs(val) * 1000.0, abs(val) / 1000.0, abs(val) * 100.0}
        matched = any(
            any(abs(p - c) <= max(0.01 * c, 0.01) for c in candidates)
            for p in pool_numbers
        )
        if not matched:
            missing_ops.append(f"{name}={val}")

    try:
        computed = safe_eval_formula(derivation.formula, derivation.operands)
    except (SyntaxError, ValueError, TypeError, ZeroDivisionError, OverflowError) as exc:
        return False, None, f"formula_error: {exc}"

    claimed = derivation.claimed_result
    unit_low = (derivation.unit or "").lower()
    is_pct_or_bp = any(tok in unit_low for tok in ("%", "pct", "percent", "bp", "basis"))
    rel_tol = max(0.02 * abs(computed), 1e-9)
    rel_tol_100 = max(0.02 * abs(computed) * 100.0, 1e-9)
    tol = max(rel_tol, 0.01)
    tol_100 = max(rel_tol_100, 0.05)

    def _matches(t: float, t100: float) -> bool:
        return (
            abs(computed - claimed) <= t
            or abs(abs(computed) - abs(claimed)) <= t
            or (is_pct_or_bp and abs(abs(computed) * 100.0 - abs(claimed)) <= t100)
            or (abs(computed) <= 2.0 and abs(abs(computed) * 100.0 - abs(claimed)) <= t100)
        )

    matches_rel = _matches(rel_tol, rel_tol_100)
    value_matches = matches_rel or _matches(tol, tol_100)
    rescued_by_abs_floor = (not matches_rel) and value_matches

    if missing_ops:
        return False, computed, f"ungrounded_operands: {', '.join(missing_ops)}"
    if not value_matches:
        return False, computed, f"computed={computed:.6g} != claimed={claimed:.6g}"
    if rescued_by_abs_floor:
        return True, computed, "ok (rescued_by_abs_floor)"
    return True, computed, "ok"


def _nli_windows(text: str) -> list[str]:
    sents = [s.strip() for s in SENT_SPLIT_RE.split(text) if s.strip()]
    windows = [text]
    for k in (1, 2, 3):
        for i in range(max(0, len(sents) - k + 1)):
            windows.append(" ".join(sents[i : i + k]))
    return list(dict.fromkeys(windows))[:16]


def score_nli_support(
    scorer: NLIScorer,
    claim_text: str,
    evidence_texts: list[str],
) -> tuple[float, float]:
    """Return (max_entailment, max_contradiction) over cited evidence windows."""
    premises: list[str] = []
    for ev in evidence_texts:
        premises.extend(_nli_windows(ev))
    if len(evidence_texts) > 1:
        premises.append(" ".join(evidence_texts))
    premises = list(dict.fromkeys(premises))
    if not premises:
        return 0.0, 0.0

    batch_fn = getattr(scorer, "scores_batch", None)
    if callable(batch_fn):
        score_rows = batch_fn([(p, claim_text) for p in premises])
    else:
        score_rows = [scorer.scores(p, claim_text) for p in premises]

    best_ent = 0.0
    max_con = 0.0
    for sc in score_rows:
        ent = next((v for k, v in sc.items() if k.startswith("entail")), 0.0)
        con = next((v for k, v in sc.items() if k.startswith("contradict")), 0.0)
        best_ent = max(best_ent, ent)
        max_con = max(max_con, con)
    return best_ent, max_con


def verify_response(
    dataset_id: int,
    model_arm: str,
    response: ModelProposalResponse,
    chunks: list[PinnedChunk],
    nli_scorer: NLIScorer | None = None,
    nli_tau: float = 0.5,
    phi_abstain: float = 0.5,
    issuer_aliases: set[str] | None = None,
) -> GateReport:
    """Run the full deterministic verification gate on a structured model proposal."""
    chunks_by_id = {c.chunk_id: c for c in chunks}
    known_names = corpus_names([c.text for c in chunks])
    exempt_terms: set[str] = set()
    for alias in issuer_aliases or ():
        clean_alias = alias.strip()
        if clean_alias:
            exempt_terms.add(clean_alias)
            for tok in re.split(r"[\s/]+", clean_alias):
                tok_clean = tok.strip(".,;:()")
                if len(tok_clean) > 1:
                    exempt_terms.add(tok_clean)
    verdicts: list[ClaimVerdict] = []
    denial_counts: Counter[str] = Counter()

    for claim in response.claims:
        codes: list[DenialCode] = []
        anchors: list[AnchorResult] = []

        if not claim.citations:
            codes.append(DenialCode.UNCITED)
            anchors = []
            cited_chunks: list[PinnedChunk] = []
        else:
            cited_chunks = []
            for cite in claim.citations:
                ar = anchor_quote(cite.chunk_id, cite.quote, chunks_by_id)
                anchors.append(ar)
                if ar.status == "CHUNK_UNKNOWN":
                    codes.append(DenialCode.CHUNK_UNKNOWN)
                elif ar.status == "NOT_FOUND":
                    codes.append(DenialCode.ANCHOR_NOT_FOUND)
                elif ar.status == "WHITESPACE_ONLY":
                    codes.append(DenialCode.ANCHOR_WHITESPACE_ONLY)
                if cite.chunk_id in chunks_by_id:
                    cited_chunks.append(chunks_by_id[cite.chunk_id])

        anchor_exact_ok = bool(anchors) and all(a.status == "EXACT" for a in anchors)
        anchor_ws_ok = bool(anchors) and all(a.status in {"EXACT", "WHITESPACE_ONLY"} for a in anchors)

        evidence_text = "\n".join(c.text for c in cited_chunks)
        strict_missing = (
            ungrounded_terms(claim.text, evidence_text, known_names=known_names, exempt_terms=exempt_terms)
            if cited_chunks
            else ["<no_evidence>"]
        )

        deriv_ok: bool | None = None
        deriv_computed: float | None = None
        deriv_detail: str | None = None
        rescued_by_abs_floor = False
        exempt_nums: set[float] = set()
        derivs = claim.all_derivations
        if claim.kind == "derived":
            if not derivs:
                deriv_ok = False
                deriv_detail = "missing_derivation"
                codes.append(DenialCode.ARITHMETIC_MISMATCH)
            elif not cited_chunks:
                deriv_ok = False
                deriv_detail = "no_evidence"
                codes.append(DenialCode.ARITHMETIC_MISMATCH)
            else:
                all_ok = True
                details: list[str] = []
                for d_item in derivs:
                    ok_i, comp_i, det_i = verify_derivation(d_item, evidence_text)
                    details.append(det_i)
                    if "rescued_by_abs_floor" in det_i:
                        rescued_by_abs_floor = True
                    if ok_i and comp_i is not None:
                        deriv_computed = comp_i
                        exempt_nums.add(d_item.claimed_result)
                        exempt_nums.add(comp_i)
                        # Also exempt deterministic delta/sum/ratio/multiple/pct-change/months from the exact same verified operands
                        op_vals = list(d_item.operands.values())
                        if len(op_vals) == 2:
                            v0, v1 = op_vals
                            exempt_nums.add(abs(v0 - v1))
                            exempt_nums.add(abs(v0 + v1))
                            for num, den in ((v0 - v1, v1), (v1 - v0, v0)):
                                if abs(den) > 1e-12:
                                    exempt_nums.add(abs(num / den) * 100.0)
                            for num, den in ((v0, v1), (v1, v0)):
                                if abs(den) > 1e-12:
                                    exempt_nums.add(abs(num / den))
                        if d_item.unit and "year" in d_item.unit.lower():
                            exempt_nums.add(abs(comp_i) * 12.0)
                    else:
                        all_ok = False
                deriv_ok = all_ok
                deriv_detail = "; ".join(details)
                if not all_ok:
                    codes.append(DenialCode.ARITHMETIC_MISMATCH)

        arith_missing = (
            ungrounded_terms(
                claim.text,
                evidence_text,
                known_names=known_names,
                exempt_numbers=exempt_nums,
                exempt_terms=exempt_terms,
            )
            if cited_chunks
            else ["<no_evidence>"]
        )
        if arith_missing:
            codes.append(DenialCode.UNGROUNDED_TERM)

        nli_ent: float | None = None
        nli_con: float | None = None
        nli_ok: bool | None = None
        if nli_scorer is not None and cited_chunks:
            # Score against exact anchored quotes when available, else full cited chunks
            ev_texts = [a.quote for a in anchors if a.status in {"EXACT", "WHITESPACE_ONLY"}] or [c.text for c in cited_chunks]
            nli_ent, nli_con = score_nli_support(nli_scorer, claim.text, ev_texts)
            nli_ok = nli_ent >= nli_tau
            if not nli_ok:
                codes.append(DenialCode.NLI_NOT_ENTAILED)

        nli_pass = True if nli_ok is None else nli_ok
        strict_admitted = anchor_exact_ok and (len(strict_missing) == 0) and nli_pass
        arith_admitted = (
            anchor_exact_ok
            and (len(arith_missing) == 0)
            and (deriv_ok is not False)
            and nli_pass
        )

        unique_codes = list(dict.fromkeys(codes))
        if arith_admitted and not unique_codes:
            unique_codes = [DenialCode.ADMITTED]
        for code in unique_codes:
            denial_counts[code.value] += 1

        verdicts.append(
            ClaimVerdict(
                claim_id=claim.claim_id,
                kind=claim.kind,
                text=claim.text,
                anchors=anchors,
                anchor_exact_ok=anchor_exact_ok,
                anchor_ws_ok=anchor_ws_ok,
                strict_new_terms=strict_missing,
                arith_aware_new_terms=arith_missing,
                derivation_ok=deriv_ok,
                derivation_computed=deriv_computed,
                derivation_detail=deriv_detail,
                rescued_by_abs_floor=rescued_by_abs_floor,
                nli_entailment=nli_ent,
                nli_contradiction=nli_con,
                nli_ok=nli_ok,
                strict_admitted=strict_admitted,
                arith_aware_admitted=arith_admitted,
                denial_codes=unique_codes,
            )
        )

    total = len(verdicts)
    strict_cnt = sum(1 for v in verdicts if v.strict_admitted)
    arith_cnt = sum(1 for v in verdicts if v.arith_aware_admitted)
    strict_rate = strict_cnt / total if total else 0.0
    arith_rate = arith_cnt / total if total else 0.0
    abstained = (total == 0) or (arith_rate < phi_abstain)

    if abstained:
        gated_answer = (
            "ABSTAIN: Pinned SEC filings did not support enough verified claims "
            f"({arith_cnt}/{total} admitted, threshold {phi_abstain:.2f})."
        )
    else:
        admitted_lines = [v.text for v in verdicts if v.arith_aware_admitted]
        # Exclude unverified response.assumptions so ungrounded text cannot bypass the deterministic gate
        gated_answer = " ".join(admitted_lines)

    return GateReport(
        dataset_id=dataset_id,
        model_arm=model_arm,
        total_claims=total,
        strict_admitted_count=strict_cnt,
        arith_aware_admitted_count=arith_cnt,
        strict_survival_rate=round(strict_rate, 4),
        arith_aware_survival_rate=round(arith_rate, 4),
        abstained=abstained,
        denial_code_counts=dict(denial_counts),
        verdicts=verdicts,
        gated_answer=gated_answer,
    )
