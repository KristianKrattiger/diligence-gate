"""Gate v2: Calibrated deterministic grounding + hybrid DeBERTa-v3 NLI verification.

Designed from Stage 3's 30-claim G2 audit (23/30 false alarms, 7/30 true ungrounded)
while keeping Stage 3's v1 gate (gate.py) completely frozen and reproducible.

Key upgrades over v1:
1. Quote anchoring: logs EXACT vs WHITESPACE_ONLY separately, admits WHITESPACE_ONLY
   (iXBRL inline newline breaks) while hard-denying NOT_FOUND / CHUNK_UNKNOWN.
2. Regex bug fixes: negative lookbehind on PERIOD_SHORTHAND_RE (fixes `$672.9M` -> `672`),
   SEC form/section stripping (`10-K`, `10-Q`, `8-K`, `20-F`, `ASC`, `Item`, `Note`, `Level`),
   and table em-dash zero grounding (`—` -> 0).
3. Unit-aware precision-bounded numeric matching: matches thousands<->millions<->billions
   on extracted & derived claims using half-ULP displayed-decimal rounding tolerance.
4. Sequential derivation DAG: verified step outputs feed into downstream derivations,
   cited-quote row sums are recognized deterministically, structural calendar constants
   (2, 4, 12, 100, 365) are allowed when paired with grounded financial operands, and
   pairwise deltas/ratios across verified derivations in the same claim are exempted.
5. Clean entity/acronym/hyphen handling: dynamic initialism matching against cited chunks
   (`CFA` <-> `Commercial, Financial and Agricultural`), hyphenated compound decomposition
   (`COVID-downgraded`, `Board-authorized`), expanded financial vocab & sentence openers,
   and prompt-entity exemption for explicit data-gap/absence claims.
6. Hybrid DeBERTa-v3 NLI: supports `off`, `contradiction_only`, `hybrid` (entailment +
   non-contradiction on extracted claims; contradiction veto on AST-verified derived claims),
   and `strict_all`.
"""

from __future__ import annotations

import ast
import operator
import re
from collections import Counter
from typing import Any, Literal

from .gate import (
    FIN_VOCAB,
    NAME_RE,
    NUMBER_RE,
    NLIScorer,
    OPENERS,
    POSSESSIVE_RE,
    SENT_SPLIT_RE,
    anchor_quote,
    corpus_names,
    score_nli_support,
)
from .schema import (
    AnchorResult,
    ClaimVerdict,
    DenialCode,
    Derivation,
    GateReport,
    ModelProposalResponse,
    PinnedChunk,
)

NLIMode = Literal["off", "contradiction_only", "hybrid", "strict_all"]
ReconstructMode = Literal["concat", "redact"]

_ABBREV_PROTECT_RE = re.compile(
    r"\b(?:Inc|Corp|Ltd|Co|No|Nos|Fig|Figs|vs|approx|Jan|Feb|Mar|Apr|Aug|Sep|Sept|Oct|Nov|Dec|St|Dr|Mr|Ms|Sec|Art|Est|Ref|Vol|Rev|Sr|Jr|Mt|Ave|Blvd|U\.S|U\.K|L\.P|N\.A|e\.g|i\.e)\.",
    re.IGNORECASE,
)
_SENT_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"'•\-–—])")
_LEADING_LIST_MARKER_RE = re.compile(r"^\s*(?:[#>*•\-–—]+\s*|\(?\d+[.)]\s+|\([a-zA-Z]\)\s+)+")
_MARKDOWN_DECOR_RE = re.compile(r"[*_`]+")
_CONTENT_TOK_RE = re.compile(r"[a-zA-Z]{4,}")
_STOPWORDS_REDACT = {
    "that", "this", "with", "from", "have", "were", "been", "they", "their", "them",
    "there", "these", "those", "which", "while", "where", "when", "what", "will",
    "would", "could", "should", "about", "after", "before", "between", "through",
    "during", "under", "over", "into", "onto", "only", "also", "more", "most", "less",
    "such", "than", "then", "both", "each", "other", "some", "many", "very", "just",
    "because", "however", "therefore", "although", "though", "since", "still", "even",
    "within", "without", "across", "against", "among", "around", "being", "does",
    "did", "not", "and", "for", "the", "are", "was", "has", "had", "its", "per",
}

# Pure qualitative heading / risk-rating / analytical prose words that often appear
# capitalized or ALL-CAPS in narrative answers (never proper nouns or tickers).
REDACT_HEADING_VOCAB = {
    "executive", "summary", "overall", "assessment", "conclusion", "conclusions",
    "verdict", "bottom", "line", "key", "takeaways", "takeaway", "findings", "finding",
    "implications", "implication", "recommendation", "recommendations", "overview",
    "analysis", "analytical", "risk", "risks", "awareness", "dilution", "counterparty",
    "governance", "regulatory", "operational", "financial", "strategic", "commercial",
    "execution", "liquidity", "solvency", "credit", "market", "valuation", "margin",
    "margins", "growth", "durability", "durable", "sustainability", "sustainable",
    "quality", "earnings", "cash", "flow", "capital", "allocation", "leverage",
    "balance", "sheet", "guidance", "outlook", "caveats", "caveat", "limitations",
    "limitation", "gaps", "gap", "data", "missing", "unavailable", "absent", "absence",
    "material", "structural", "moderate", "elevated", "high", "low", "none", "minimal",
    "negligible", "critical", "severe", "significant", "substantial", "limited",
    "partial", "partially", "mixed", "neutral", "positive", "negative", "favorable",
    "unfavorable", "uncertain", "uncertainty", "headwind", "headwinds", "tailwind",
    "tailwinds", "driver", "drivers", "mechanism", "mechanisms", "impact", "impacts",
    "exposure", "exposures", "mitigant", "mitigants", "mitigating", "factors", "factor",
    "transactions", "transaction", "structure", "terms", "pricing", "timeline",
    "background", "context", "synthesis", "comparison", "comparative", "trend",
    "trends", "trajectory", "sensitivity", "scenario", "scenarios", "downside",
    "upside", "catalyst", "catalysts", "watchpoints", "watch", "items", "item",
    "section", "part", "point", "points", "note", "notes", "detail", "details",
    "evidence", "source", "sources", "filing", "filings", "disclosure", "disclosures",
    "short", "medium", "long", "near", "term", "bull", "bear", "base", "case",
    "primary", "secondary", "direct", "indirect", "net", "gross", "core", "adjusted",
    "reported", "recurring", "non-recurring", "one-time", "organic", "inorganic",
    "yes", "no", "true", "false", "likely", "unlikely", "plausible", "possible",
    "clear", "unclear", "ambiguous", "confirmed", "unconfirmed", "supported",
    "unsupported", "adequate", "inadequate", "strong", "weak", "solid", "fragile",
    "stable", "volatile", "improving", "deteriorating", "declining", "rising",
    "concentrated", "diversified", "aligned", "misaligned", "embedded", "ongoing",
    "temporary", "permanent", "cyclical", "secular", "acute", "chronic",
}


def _split_narrative_sentences(line: str) -> list[str]:
    """Split a single narrative line/bullet into sentences while protecting abbreviations."""
    if not line.strip():
        return []
    placeholders: dict[str, str] = {}

    def _mask(m: re.Match[str]) -> str:
        key = f"__ABBR{len(placeholders)}__"
        placeholders[key] = m.group(0)
        return key

    masked = _ABBREV_PROTECT_RE.sub(_mask, line)
    parts = [p.strip() for p in _SENT_BOUNDARY_RE.split(masked) if p.strip()]
    out: list[str] = []
    for p in parts:
        for k, v in placeholders.items():
            p = p.replace(k, v)
        out.append(p)
    return out


def _content_tokens(text: str) -> set[str]:
    return {t.lower() for t in _CONTENT_TOK_RE.findall(text) if t.lower() not in _STOPWORDS_REDACT}


def _normalize_prose_for_check(sentence: str) -> str:
    """Strip bullet markers and markdown decorators before provenance checking."""
    s = _LEADING_LIST_MARKER_RE.sub("", sentence)
    s = _MARKDOWN_DECOR_RE.sub("", s)
    # Remove mid-sentence list/section markers like "2) " or "(1) " only if followed by a word
    s = re.sub(r"(?:^|\s)\(?[1-9]\)\s+(?=[A-Za-z])", " ", s)
    return s.strip()


def _extract_non_numeric_query_terms(query_text: str) -> set[str]:
    """Extract non-numeric words/entities from the user query for Pass 2 prose exemption."""
    if not query_text:
        return set()
    terms: set[str] = set()
    for tok in re.findall(r"[A-Za-z][A-Za-z0-9&.\-]*", query_text):
        tl = tok.strip(".,;:()").lower()
        if len(tl) > 1 and not any(ch.isdigit() for ch in tl):
            terms.add(tl)
    return terms


def reconstruct_redacted_answer(
    raw_answer: str,
    verdicts: list[ClaimVerdict],
    *,
    admitted_evidence_text: str,
    known_names: set[str],
    admitted_exempt_nums: set[float],
    exempt_terms: set[str],
    query_text: str = "",
    admitted_ctx_years: set[float] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Gate v2.1 deterministic 2-pass in-place narrative redaction.

    Pass 1 suppresses sentences matching denied claims (ungrounded tokens or dominant lexical overlap).
    Pass 2 enforces strict admitted-only provenance on every surviving sentence so unverified
    numbers or entities cannot be smuggled into ``proposal.answer`` outside ``claims[]``.
    """
    admitted_verdicts = [v for v in verdicts if v.arith_aware_admitted]
    denied_verdicts = [v for v in verdicts if not v.arith_aware_admitted]

    # Collect numeric strings & lowercased text of the admitted-only evidence envelope
    # so Pass 1 does not collateral-redact unrelated admitted sentences over shared years/dates (e.g. "31", "2026").
    admitted_num_floats: set[float] = set()
    admitted_tok_sets: list[set[str]] = []
    for v in admitted_verdicts:
        admitted_num_floats.update(_extract_floats(v.text, include_words=False))
        admitted_tok_sets.append(_content_tokens(v.text))
    admitted_env_floats = set(_extract_floats(admitted_evidence_text, include_words=True)) | set(admitted_exempt_nums)
    admitted_env_lower = admitted_evidence_text.lower()

    def _is_in_admitted_env_num(val: float) -> bool:
        return any(
            abs(val - a) <= max(1e-6, 0.005 * max(abs(val), abs(a)))
            for a in admitted_env_floats
        )

    def _is_small_or_year(val: float) -> bool:
        return (val == int(val) and 0.0 <= abs(val) <= 31.0) or (1900.0 <= val <= 2099.0 and val == int(val))

    # Precompute fingerprints for each denied claim
    denied_fps: list[dict[str, Any]] = []
    for d in denied_verdicts:
        ungrounded_nums: list[float] = []
        ungrounded_words: list[str] = []
        for term in d.arith_aware_new_terms:
            if term == "<no_evidence>":
                continue
            nums = _extract_floats(term, include_words=False)
            if nums:
                # Only treat as a Pass 1a trigger if NOT grounded in the admitted-only envelope
                for x in nums:
                    if not _is_in_admitted_env_num(x):
                        ungrounded_nums.append(x)
            elif len(term.strip()) >= 3:
                tl = term.strip().lower()
                if re.search(r"(?<!\w)" + re.escape(tl) + r"(?!\w)", admitted_env_lower) is None:
                    ungrounded_words.append(tl)

        # Also capture distinctive financial numbers unique to this denied claim
        d_all_nums = _extract_floats(d.text, include_words=False)
        unique_d_nums = [
            x for x in d_all_nums
            if not _is_small_or_year(x)
            and not any(abs(x - a) <= max(1e-6, 0.005 * max(abs(x), abs(a))) for a in admitted_num_floats)
        ]
        denied_fps.append(
            {
                "ungrounded_nums": ungrounded_nums,
                "unique_d_nums": unique_d_nums,
                "ungrounded_words": ungrounded_words,
                "tokens": _content_tokens(d.text),
            }
        )

    prose_exempt_terms = set(exempt_terms) | REDACT_HEADING_VOCAB | _extract_non_numeric_query_terms(query_text)

    total_sentences = 0
    kept_sentences = 0
    redacted_pass1 = 0
    redacted_pass2 = 0
    smuggled_terms_blocked = 0
    smuggled_numbers_blocked = 0

    rebuilt_lines: list[str] = []
    for raw_line in raw_answer.splitlines():
        if not raw_line.strip():
            rebuilt_lines.append("")
            continue
        sents = _split_narrative_sentences(raw_line)
        kept_in_line: list[str] = []
        line_had_redaction = False
        for sent in sents:
            total_sentences += 1
            s_check = _normalize_prose_for_check(sent)
            s_lower = s_check.lower()
            s_toks = _content_tokens(s_check)
            s_nums = _extract_floats(s_check, include_words=False)

            # Pass 1: Denied-claim suppression
            hit_pass1 = False
            if denied_fps:
                best_adm_overlap = max((len(s_toks & at) for at in admitted_tok_sets), default=0)
                for fp in denied_fps:
                    d_toks = fp["tokens"]
                    overlap = len(s_toks & d_toks)
                    # 1a) Shares an explicitly ungrounded numeric token (absent from admitted envelope)
                    if fp["ungrounded_nums"] and s_nums:
                        matched_un = [
                            un for un in fp["ungrounded_nums"]
                            if any(abs(sn - un) <= max(1e-6, 0.005 * max(abs(sn), abs(un))) for sn in s_nums)
                        ]
                        if matched_un and (
                            any(not _is_small_or_year(u) for u in matched_un) or overlap >= 2
                        ):
                            hit_pass1 = True
                            break
                    # 1b) Shares a distinctive unique number from a denied claim + topic overlap
                    if fp["unique_d_nums"] and s_nums and overlap >= 2 and overlap >= best_adm_overlap:
                        if any(
                            abs(sn - un) <= max(1e-6, 0.005 * max(abs(sn), abs(un)))
                            for sn in s_nums
                            for un in fp["unique_d_nums"]
                        ):
                            hit_pass1 = True
                            break
                    # 1c) Shares an explicitly ungrounded named entity (absent from admitted envelope)
                    if fp["ungrounded_words"]:
                        if any(
                            re.search(r"(?<!\w)" + re.escape(uw) + r"(?!\w)", s_lower)
                            for uw in fp["ungrounded_words"]
                        ):
                            hit_pass1 = True
                            break
                    # 1d) Dominant lexical overlap with a denied claim (catches ANCHOR_NOT_FOUND / CHUNK_UNKNOWN)
                    denom = min(len(s_toks), len(d_toks))
                    if denom >= 4 and (overlap / denom) >= 0.55 and overlap > best_adm_overlap:
                        hit_pass1 = True
                        break

            if hit_pass1:
                redacted_pass1 += 1
                line_had_redaction = True
                continue

            # Pass 2: Anti-smuggling provenance guard against admitted-only evidence envelope
            if s_check:
                # Split on structural heading delimiters (: / —) so sub-clause openers
                # like "Counterparty risk: LOW" are evaluated cleanly without false entity flags.
                subclauses = [sc.strip() for sc in re.split(r"\s*(?::\s+|\s+—\s+)\s*", s_check) if sc.strip()]
                missing_all: list[str] = []
                for sc in subclauses or [s_check]:
                    m_sc = ungrounded_terms_v2(
                        sc,
                        admitted_evidence_text,
                        known_names=known_names,
                        exempt_numbers=admitted_exempt_nums,
                        exempt_terms=prose_exempt_terms,
                        query_text=query_text,
                        context_years=admitted_ctx_years,
                    )
                    missing_all.extend(m_sc)
                if missing_all:
                    redacted_pass2 += 1
                    smuggled_terms_blocked += len(set(missing_all))
                    smuggled_numbers_blocked += sum(
                        1 for t in set(missing_all) if NUMBER_RE.fullmatch(t.strip())
                    )
                    line_had_redaction = True
                    continue

            kept_sentences += 1
            kept_in_line.append(sent)

        if kept_in_line:
            rebuilt_lines.append(" ".join(kept_in_line))
        elif line_had_redaction:
            # Collapse fully redacted line cleanly without leaving dangling blank bullets
            continue

    # Collapse consecutive blank lines
    collapsed_lines: list[str] = []
    for ln in rebuilt_lines:
        if not ln and (not collapsed_lines or not collapsed_lines[-1]):
            continue
        collapsed_lines.append(ln)
    while collapsed_lines and not collapsed_lines[-1]:
        collapsed_lines.pop()

    redacted_text = "\n".join(collapsed_lines).strip()
    fallback_to_concat = False
    if not redacted_text and admitted_verdicts:
        redacted_text = " ".join(v.text for v in admitted_verdicts)
        fallback_to_concat = True

    stats = {
        "reconstruct_mode": "redact",
        "total_sentences": total_sentences,
        "kept_sentences": kept_sentences,
        "redacted_pass1_denied": redacted_pass1,
        "redacted_pass2_smuggled": redacted_pass2,
        "smuggled_terms_blocked": smuggled_terms_blocked,
        "smuggled_numbers_blocked": smuggled_numbers_blocked,
        "raw_chars": len(raw_answer),
        "redacted_chars": len(redacted_text),
        "char_retention_ratio": round(len(redacted_text) / len(raw_answer), 4) if raw_answer else 0.0,
        "fallback_to_concat": fallback_to_concat,
    }
    return redacted_text, stats

# Negative lookbehind prevents `$672.9M` from matching `9M` and leaving `672`!
PERIOD_SHORTHAND_V2_RE = re.compile(
    r"(?<![.\d])\b(?:3M|6M|9M|12M|Q[1-4]|H[1-2]|FY\d{2,4}(?:-\d{2,4})?\+?|YE\d{2,4})\b",
    re.IGNORECASE,
)

# Multi-token period phrases matched by NAME_RE (e.g., "Q1 FY2023", "FY2023-24", "FY2027+")
MULTI_PERIOD_RE = re.compile(
    r"^(?:(?:FY|YE|Q[1-4]|H[1-2]|3M|6M|9M|12M)\s*\d{0,4}(?:-\d{2,4})?\+?\s*)+$",
    re.IGNORECASE,
)

# Structural SEC/accounting/regulatory tokens whose embedded digits are labels, not financial figures
STRUCTURAL_NUM_LABEL_RE = re.compile(
    r"\b(?:"
    r"(?:Form\s+)?(?:10-[KQ]s?|8-Ks?|20-Fs?|40-Fs?|6-Ks?|S-[1348]|DEF\s*14A|13[DFG])(?:/A)?"
    r"|ASC\s+\d+(?:-\d+)*"
    r"|ASU\s+\d+(?:-\d+)*"
    r"|Item\s+\d+[A-Z]?"
    r"|Note\s+\d+[A-Z]?"
    r"|Level\s+[123]"
    r"|Tier\s+[12]"
    r"|Phase\s+[1-4][a-b]?"
    r"|Rule\s+\d+[a-z0-9]*-\d+"
    r"|Section\s+\d+[a-z]?"
    r"|COVID-19"
    r"|C&I|S&P\s*500"
    r"|100\s*(?:basis\s+points?|bps)"
    r")\b",
    re.IGNORECASE,
)

NUMERIC_DATE_RE = re.compile(r"\b(0?[1-9]|1[0-2])/(0?[1-9]|[12]\d|3[01])/(\d{2}|\d{4})\b")

MONTH_NAMES = {
    1: ("january", "jan"),
    2: ("february", "feb"),
    3: ("march", "mar"),
    4: ("april", "apr"),
    5: ("may",),
    6: ("june", "jun"),
    7: ("july", "jul"),
    8: ("august", "aug"),
    9: ("september", "sep", "sept"),
    10: ("october", "oct"),
    11: ("november", "nov"),
    12: ("december", "dec"),
}

WORD_NUMBERS = {
    "zero": 0.0,
    "one": 1.0,
    "two": 2.0,
    "three": 3.0,
    "four": 4.0,
    "five": 5.0,
    "six": 6.0,
    "seven": 7.0,
    "eight": 8.0,
    "nine": 9.0,
    "ten": 10.0,
    "eleven": 11.0,
    "twelve": 12.0,
    "thirteen": 13.0,
    "fourteen": 14.0,
    "fifteen": 15.0,
    "twenty": 20.0,
}
WORD_NUM_RE = re.compile(r"\b(" + "|".join(WORD_NUMBERS) + r")\b", re.IGNORECASE)

SCALE_CUE_RE = re.compile(
    r"(?:"
    r"\b(?:in\s+)?(?:thousands?|millions?|billions?)\b"
    r"|\$\s*\d[\d,.]*\s*[KMB]\b"
    r"|\b\d[\d,.]*\s*[KMB]\b"
    r")",
    re.IGNORECASE,
)

PCT_CUE_RE = re.compile(r"(?:%|\bpercent(?:age)?\b|\bpct\b|\bbps\b|\bbasis\s+points?\b|\bpp\b)", re.IGNORECASE)

ABSENCE_CLAIM_RE = re.compile(
    r"\b(?:"
    r"absent\s+from|not\s+(?:disclosed|provided|present|included|reported|available|found|shown|stated)"
    r"|cannot\s+be\s+(?:verified|determined|calculated|performed|compared|computed|assessed)"
    r"|contain(?:s)?\s+no\b|do(?:es)?\s+not\s+(?:contain|include|disclose|provide|report)"
    r"|no\s+(?:FY\d{2,4}|balance\s+sheet|debt|cash\s+flow|data|disclosure|information)"
    r"|data\s+gap|omitted\s+from|missing\s+from|unavailable\s+in"
    r")\b",
    re.IGNORECASE,
)

TABLE_ZERO_DASH_RE = re.compile(r"(?:[—–]|(?:\|\s*-\s*\|))")

STRUCTURAL_CONSTANTS = {1.0, 2.0, 3.0, 4.0, 6.0, 12.0, 52.0, 100.0, 360.0, 365.0, 1000.0, 10000.0}

OPENERS_V2 = OPENERS | {
    "unless", "if", "when", "where", "after", "before", "since", "until", "because", "as",
    "excluding", "including", "assuming", "reflecting", "compared", "relative", "following",
    "prior", "subsequent", "absent", "without", "per", "cost", "costs", "price", "prices",
    "rate", "rates", "yield", "yields", "balance", "balances", "loan", "loans", "asset",
    "assets", "liability", "liabilities", "equity", "income", "expense", "expenses", "loss",
    "losses", "gain", "gains", "tax", "taxes", "dividend", "dividends", "repurchase",
    "repurchases", "liquidity", "leverage", "coverage", "exposure", "sensitivity",
    "concentration", "growth", "decline", "increase", "decrease", "change", "changes",
    "impact", "effect", "risk", "risks", "note", "notes", "item", "section", "table",
    "figure", "metric", "ratio", "spread", "run-rate", "burn", "runway", "potential",
    "regulatory", "standalone", "parent", "subsidiary", "segment", "geographic",
    "international", "domestic", "commercial", "residential", "consumer", "industrial",
    "corporate", "retail", "wholesale", "core", "non-core", "recurring", "non-recurring",
    "one-time", "other", "remaining", "available", "committed", "uncommitted", "drawn",
    "undrawn", "outstanding", "maturing", "scheduled", "implied", "projected", "expected",
    "hypothetical", "pro-forma", "normalized", "disclosed", "stated", "cited", "pinned",
    "provided", "variable-rate", "fixed-rate", "credit-sensitive", "pass-rated", "near-term",
    "stress-case", "non-guarantor", "total", "combined", "aggregate", "cumulative",
    "incremental", "excess", "minimum", "maximum", "median", "mean", "weighted", "effective",
    "implied", "underlying", "reported", "unadjusted", "historical", "forward", "future",
    "current", "ending", "beginning", "opening", "closing", "quarterly", "semi-annual",
    "full-year", "nine-month", "six-month", "three-month", "twelve-month",
    "there", "here", "it", "its", "we", "our", "they", "their", "all", "any", "some",
    "most", "many", "few", "several", "each", "every", "either", "neither", "none",
    "no", "not", "only", "even", "still", "also", "just", "almost", "nearly",
    "approximately", "roughly", "about", "around", "within", "across", "among",
    "through", "throughout", "beyond", "above", "below", "one", "two", "three",
    "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
}

FIN_VOCAB_V2 = FIN_VOCAB | {
    "10-ks", "10-qs", "8-ks", "20-fs", "qs", "ks", "lcm",
    "dd&a", "d&a", "sbc", "md&a", "rpo", "pipe", "ppnr", "g&a", "p&c", "pp&e", "pbo",
    "nol", "nols", "dta", "dtas", "dtl", "dtls", "ecl", "tdr", "tdrs", "atm", "gse", "gses",
    "hq", "c&i", "cre", "rmbs", "cmbs", "crt", "msr", "msrs", "pud", "puds", "boe", "mmboe",
    "mboe", "ngl", "ngls", "neo", "neos", "abl", "rcf", "ddtl", "holdco", "opco", "form",
    "note", "item", "section", "table", "schedule", "asc", "asu", "fasb", "ifrs", "sox",
    "coso", "esg", "kpi", "kpis", "tam", "sam", "som", "roi", "roic", "ebt", "pat", "dps",
    "bvps", "nav", "ffo", "affo", "noi", "revpar", "adr", "arpu", "cac", "nrr", "grr", "gmv",
    "tpv", "aum", "aua", "tier", "rwa", "var", "alll", "npa", "npas", "reo", "oreo", "ptbv",
    "pbv", "peg", "om", "pm", "nm", "pp", "mom", "ttm", "moic", "tvpi", "dpi", "rvpi", "dcf",
    "lbo", "m&a", "ipo", "mlp", "bdc", "etf", "abs", "mbs", "clo", "cdo", "cds", "libor",
    "sofr", "fed", "fdic", "occ", "finra", "pcaob", "irs", "doj", "ftc", "epa", "cms", "hhs",
    "cdc", "who", "oecd", "imf", "eu", "uk", "usa", "u.k", "u.k.", "covid", "covid-19",
    "dr", "mr", "ms", "mrs", "llc", "llp", "inc", "corp", "ltd", "plc", "co", "lp", "na",
    "n.a", "vs", "vs.", "e.g", "i.e", "approx", "est", "tba", "tbas", "fx", "ir", "bps",
    "cfo", "ceo", "coo", "cro", "cio", "cto", "cmo", "vp", "evp", "svp", "gm", "md",
    "k", "m", "b", "mm", "bn", "mn", "x", "p",
}

HYPHEN_MODIFIERS = {
    "related", "based", "specific", "era", "modified", "modification", "modifications",
    "authorized", "guaranteed", "secured", "unsecured", "downgraded", "upgraded", "weighted",
    "adjusted", "backed", "linked", "driven", "denominated", "focused", "oriented", "level",
    "grade", "rated", "term", "vs", "only", "wide", "like", "style", "type", "free", "net",
    "gross", "non", "pre", "post", "ex", "pro", "re", "sub", "co", "multi", "cross", "inter",
    "intra", "self", "segment", "case", "year", "month", "quarter", "day", "period", "rate",
    "cost", "price", "value", "yield", "margin", "share", "debt", "loan", "loans", "asset",
    "assets", "cash", "flow", "tax", "risk", "credit", "loss", "gain", "income", "revenue",
    "expense", "capital", "equity", "stock", "bond", "note", "notes", "swap", "cap", "hedge",
    "hedged", "unhedged", "fixed", "floating", "variable", "funded", "unfunded", "insured",
    "uninsured", "senior", "junior", "subordinated", "convertible", "redeemable", "preferred",
    "common", "diluted", "basic", "shipment", "sensitive", "guarantor", "callable", "putable",
    "bearing", "earning", "performing", "accrual", "recourse", "dilutive", "cancellable",
}

GLUE_WORDS = {"and", "of", "for", "the", "in", "to", "on", "at", "by", "with", "a", "an", "&"}


def _decimal_places(num_str: str) -> int:
    clean = num_str.strip().replace(",", "")
    if "." not in clean:
        return 0
    return len(clean.split(".", 1)[1])


def _extract_floats(text: str, *, include_words: bool = False) -> list[float]:
    vals: list[float] = []
    for m in NUMBER_RE.findall(text):
        try:
            vals.append(float(m.replace(",", "")))
        except ValueError:
            pass
    if include_words:
        for wm in WORD_NUM_RE.findall(text):
            vals.append(WORD_NUMBERS[wm.lower()])
    return vals


def _strip_grounded_numeric_dates(sent: str, pool_lower: str) -> str:
    """Replace MM/DD/YY(YY) date tokens when the corresponding month + day + 4-digit year appear in evidence."""
    def _repl(match: re.Match[str]) -> str:
        mo = int(match.group(1))
        day = str(int(match.group(2)))
        yr_raw = match.group(3)
        yr4 = f"20{yr_raw}" if len(yr_raw) == 2 else yr_raw
        month_ok = any(re.search(r"\b" + mname + r"\b", pool_lower) for mname in MONTH_NAMES.get(mo, ()))
        day_ok = re.search(r"\b0?" + re.escape(day) + r"\b", pool_lower) is not None
        yr_ok = re.search(r"\b" + re.escape(yr4) + r"\b", pool_lower) is not None
        if month_ok and day_ok and yr_ok:
            return " "
        return match.group(0)

    return NUMERIC_DATE_RE.sub(_repl, sent)


def _cited_row_sums(anchors: list[AnchorResult]) -> set[float]:
    """Deterministically compute exact row sums for cited table-row quotes (2..10 numeric cells)."""
    sums: set[float] = set()
    for a in anchors:
        if a.status not in {"EXACT", "WHITESPACE_ONLY"}:
            continue
        # Only consider pipe-delimited table rows or short numeric series
        if "|" not in a.quote:
            continue
        nums = _extract_floats(a.quote)
        if 2 <= len(nums) <= 10:
            sums.add(sum(nums))
            # Also sum of positive/non-year numbers (skip 4-digit years 1990..2035 if header row)
            non_years = [x for x in nums if not (1990.0 <= x <= 2035.0 and x.is_integer())]
            if 2 <= len(non_years) <= 10:
                sums.add(sum(non_years))
    return sums


def _is_initialism_in_text(acronym: str, evidence_text: str) -> bool:
    """Check if an uppercase acronym (e.g. CFA, PFT, REC, A&E) matches an initialism in evidence_text."""
    letters = [ch.lower() for ch in acronym if ch.isalpha()]
    if not (2 <= len(letters) <= 6):
        return False
    # Tokenize evidence into lowercase words (splitting hyphens so Real Estate-Commercial -> real estate commercial)
    words = re.findall(r"[a-z]+", evidence_text.lower())
    n = len(words)
    k = len(letters)
    for i in range(n):
        if words[i][0] != letters[0]:
            continue
        # Try matching subsequent letters allowing up to 2 glue words between content words
        li = 1
        j = i + 1
        glue_skipped = 0
        while li < k and j < n and (j - i) <= k + 4:
            w = words[j]
            if w[0] == letters[li]:
                li += 1
                glue_skipped = 0
            elif w in GLUE_WORDS and glue_skipped < 2:
                glue_skipped += 1
            else:
                break
            j += 1
        if li == k:
            return True
    return False


def _number_matches_pool(
    num_str: str,
    pool_floats: set[float],
    *,
    allow_scale: bool,
    allow_pct: bool,
    exempt_numbers: set[float] | None = None,
) -> bool:
    """Precision-bounded, unit-aware numeric equivalence check."""
    try:
        v = float(num_str.replace(",", ""))
    except ValueError:
        return False

    av = abs(v)
    dec = _decimal_places(num_str)
    # Half-ULP rounding tolerance based on displayed precision (e.g., 18.7 -> 0.055)
    if dec > 0:
        half_ulp = 0.55 * (10.0 ** (-dec))
    else:
        # For integers: allow exact or rounded large integers (e.g., 172 vs 172.3), but never match 2 to 2.5
        half_ulp = min(0.55, max(0.015 * av, 0.01)) if av >= 10.0 else 0.01

    scales = [1.0]
    if allow_scale and av >= 0.01:
        scales.extend([1e-3, 1e3, 1e-6, 1e6])
    if allow_pct:
        scales.extend([100.0, 0.01, 10000.0])

    # Zero only matches zero (never let scaled nonzero numbers collide with 0.0 via abs tolerance)
    if av <= 1e-9:
        return any(abs(p) <= 1e-9 for p in pool_floats) or (
            bool(exempt_numbers) and any(abs(ex) <= 1e-9 for ex in exempt_numbers)
        )

    # Check against cited evidence numbers
    for p in pool_floats:
        ap = abs(p)
        if ap <= 1e-9:
            continue
        for s in scales:
            scaled = ap * s
            # Guard against shrinking a nonzero value into the tolerance noise floor
            if s != 1.0 and scaled < 0.01:
                continue
            tol = max(half_ulp, 1e-6 * max(av, scaled))
            if abs(av - scaled) <= tol:
                return True

    # Check against deterministically verified derived outputs (with 2% relative tol for multi-step rounding)
    if exempt_numbers:
        ex_scales = (1.0, 100.0, 10000.0, 0.001, 1000.0, 1e-6, 1e6)
        for ex in exempt_numbers:
            aex = abs(ex)
            if aex <= 1e-9:
                continue
            for s in ex_scales:
                target = aex * s
                if s != 1.0 and target < 0.01:
                    continue
                tol = max(0.02 * target, half_ulp, 0.01)
                if abs(av - target) <= tol:
                    return True

    return False


_SAFE_BINOPS_V2 = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
_SAFE_UNARY_V2 = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_SAFE_FUNCS_V2 = {"abs": abs, "round": round, "min": min, "max": max}


def _eval_formula_with_trace(
    formula: str, operands: dict[str, float]
) -> tuple[float, list[float], list[float], set[str]]:
    """Safely evaluate AST formula, returning (result, literal_constants, intermediate_binop_values, used_names)."""
    tree = ast.parse(formula, mode="eval")
    literals: list[float] = []
    intermediates: list[float] = []
    used_names: set[str] = set()

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            val = float(node.value)
            literals.append(val)
            return val
        if isinstance(node, ast.Name):
            if node.id not in operands:
                raise ValueError(f"Unknown operand '{node.id}'")
            used_names.add(node.id)
            return float(operands[node.id])
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARY_V2:
            return float(_SAFE_UNARY_V2[type(node.op)](_eval(node.operand)))
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS_V2:
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Div) and right == 0:
                raise ValueError("Division by zero")
            res = float(_SAFE_BINOPS_V2[type(node.op)](left, right))
            intermediates.append(res)
            return res
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS_V2:
            fn = _SAFE_FUNCS_V2[node.func.id]
            args = [_eval(a) for a in node.args]
            return float(fn(*args))
        raise ValueError(f"Disallowed expression node: {type(node).__name__}")

    result = _eval(tree)
    return result, literals, intermediates, used_names


def verify_derivations_v2(
    derivations: list[Derivation],
    evidence_text: str,
    anchors: list[AnchorResult],
) -> tuple[bool, float | None, str, bool, set[float]]:
    """Verify a sequential DAG of derivations against cited evidence + prior verified steps."""
    raw_pool = set(_extract_floats(evidence_text, include_words=True))
    if TABLE_ZERO_DASH_RE.search(evidence_text):
        raw_pool.add(0.0)
    row_sums = _cited_row_sums(anchors)

    working_pool = set(raw_pool) | row_sums
    exempt_nums: set[float] = set()
    verified_results: list[float] = []
    details: list[str] = []
    all_ok = True
    last_computed: float | None = None
    rescued_any = False

    def _operand_grounded(val: float, pool: set[float]) -> bool:
        aval = abs(val)
        if aval <= 1e-9:
            return any(abs(p) <= 1e-9 for p in pool)
        cands = [aval]
        if aval >= 0.01:
            cands.extend([aval * 1000.0, aval / 1000.0, aval * 100.0, aval / 100.0])
        if aval >= 0.1:
            cands.extend([aval * 1e6, aval / 1e6])
        for p in pool:
            ap = abs(p)
            if ap <= 1e-9:
                continue
            for idx_c, c in enumerate(cands):
                if idx_c > 0 and c < 0.01:
                    continue
                if abs(ap - c) <= max(0.015 * c, 0.01):
                    return True
        return False

    for d_item in derivations:
        try:
            computed, formula_literals, intermediates, used_names = _eval_formula_with_trace(
                d_item.formula, d_item.operands
            )
        except (SyntaxError, ValueError, TypeError, ZeroDivisionError, OverflowError) as exc:
            all_ok = False
            details.append(f"formula_error: {exc}")
            continue

        missing_ops: list[str] = []
        grounded_non_const = 0
        deferred_const_ops: list[tuple[str, float]] = []

        # Check operands actually referenced in formula PLUS all numeric literals embedded in formula
        active_ops = [(k, v) for k, v in d_item.operands.items() if k in used_names]
        check_items: list[tuple[str, float]] = list(active_ops)
        active_vals = [v for _, v in active_ops]
        for lit_i, lit_val in enumerate(formula_literals):
            if not any(abs(lit_val - ov) <= 1e-9 for ov in active_vals):
                check_items.append((f"lit{lit_i}", lit_val))

        for name, val in check_items:
            if _operand_grounded(val, working_pool):
                grounded_non_const += 1
            elif abs(val) in STRUCTURAL_CONSTANTS:
                deferred_const_ops.append((name, val))
            else:
                missing_ops.append(f"{name}={val}")

        # Only allow structural constants (e.g., *2 for half-year, *12 for months) if >=1 real operand is grounded
        if deferred_const_ops and grounded_non_const == 0:
            for name, val in deferred_const_ops:
                missing_ops.append(f"{name}={val}")

        claimed = d_item.claimed_result
        unit_low = (d_item.unit or "").lower()
        is_pct_or_bp = any(tok in unit_low for tok in ("%", "pct", "percent", "bp", "basis", "pp"))
        rel_tol = max(0.02 * abs(computed), 1e-9)
        rel_tol_100 = max(0.02 * abs(computed) * 100.0, 1e-9)
        # Allow exact 1-decimal half-ULP rounding (0.055) on percentage/bp claims (e.g. 1.3475% -> 1.3%)
        claimed_str = f"{claimed:g}"
        claimed_dec = len(claimed_str.split(".", 1)[1]) if "." in claimed_str else 0
        pct_round_floor = 0.055 if (is_pct_or_bp and claimed_dec == 1) else 0.01
        tol = max(rel_tol, pct_round_floor)
        tol_100 = max(rel_tol_100, 0.055)

        def _matches(t: float, t100: float) -> bool:
            return (
                abs(computed - claimed) <= t
                or abs(abs(computed) - abs(claimed)) <= t
                or (is_pct_or_bp and abs(abs(computed) * 100.0 - abs(claimed)) <= t100)
                or (abs(computed) <= 2.0 and abs(abs(computed) * 100.0 - abs(claimed)) <= t100)
                or (abs(abs(computed) / 1000.0 - abs(claimed)) <= max(0.02 * abs(computed) / 1000.0, 0.055))
                or (abs(abs(computed) * 1000.0 - abs(claimed)) <= max(0.02 * abs(computed) * 1000.0, 0.055))
            )

        matches_rel = _matches(rel_tol, rel_tol_100)
        value_matches = matches_rel or _matches(tol, tol_100)
        rescued = (not matches_rel) and value_matches

        if missing_ops:
            all_ok = False
            details.append(f"ungrounded_operands: {', '.join(missing_ops)}")
            continue
        if not value_matches:
            all_ok = False
            details.append(f"computed={computed:.6g} != claimed={claimed:.6g}")
            continue

        if rescued:
            rescued_any = True
            details.append("ok (rescued_by_abs_floor)")
        else:
            details.append("ok")

        last_computed = computed
        verified_results.append(computed)
        verified_results.append(claimed)

        # Feed verified results and intermediate AST values (e.g. 254 + 651 + 901 = 1806) forward!
        working_pool.add(computed)
        working_pool.add(claimed)
        exempt_nums.add(computed)
        exempt_nums.add(claimed)
        for iv in intermediates:
            exempt_nums.add(iv)
            working_pool.add(iv)

        op_vals = list(d_item.operands.values())
        if len(op_vals) >= 2:
            # Exempt total sum of grounded operands (e.g., 254 + 651 + 901 = 1,806)
            op_sum = sum(op_vals)
            exempt_nums.add(abs(op_sum))
            working_pool.add(abs(op_sum))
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
            exempt_nums.add(abs(computed) * 12.0)

    # Exempt pairwise deltas/ratios across verified derivations within the same claim (e.g. 67.15% - 65.59% = 1.56 pp)
    uniq_res = list(dict.fromkeys(verified_results))
    for i in range(len(uniq_res)):
        for j in range(i + 1, len(uniq_res)):
            a, b = uniq_res[i], uniq_res[j]
            exempt_nums.add(abs(a - b))
            exempt_nums.add(abs(a - b) * 100.0)
            exempt_nums.add(abs(a + b))
            if abs(b) > 1e-12:
                exempt_nums.add(abs(a / b))
            if abs(a) > 1e-12:
                exempt_nums.add(abs(b / a))

    return all_ok, last_computed, "; ".join(details), rescued_any, exempt_nums


def _filing_context_years(cited_chunks: list[PinnedChunk], chunks_by_id: dict[str, PinnedChunk]) -> set[float]:
    """Recover table-header calendar years from cited doc_id filing date & immediately preceding chunk."""
    years: set[float] = set()
    year_re = re.compile(r"\b(19\d{2}|20\d{2})\b")
    doc_date_re = re.compile(r"_(10-[KQ]|20-F|8-K)_(\d{4})-(\d{2})-\d{2}")
    cid_re = re.compile(r"^(.*::c)(\d+)$")

    for ch in cited_chunks:
        m_doc = doc_date_re.search(ch.doc_id)
        if m_doc:
            form = m_doc.group(1).upper()
            fyr = int(m_doc.group(2))
            fmo = int(m_doc.group(3))
            years.add(float(fyr))
            years.add(float(fyr - 1))
            if form in {"10-K", "20-F"}:
                years.add(float(fyr - 2))
            # Fiscal year may be calendar year + 1 (e.g., GitLab Q1 FY2023 filed June 2022)
            if fmo <= 6:
                years.add(float(fyr + 1))
        m_cid = cid_re.match(ch.chunk_id)
        if m_cid:
            prev_idx = int(m_cid.group(2)) - 1
            if prev_idx >= 0:
                prev_id = f"{m_cid.group(1)}{prev_idx:04d}"
                prev_ch = chunks_by_id.get(prev_id)
                if prev_ch is not None:
                    for ym in year_re.findall(prev_ch.text):
                        years.add(float(ym))
    return years


def ungrounded_terms_v2(
    claim_text: str,
    evidence_text: str,
    *,
    known_names: set[str] = frozenset(),
    exempt_numbers: set[float] | None = None,
    exempt_terms: set[str] = frozenset(),
    query_text: str = "",
    context_years: set[float] | None = None,
) -> list[str]:
    """Calibrated v2 entity & unit-aware numeric grounding check."""
    pool_lower = POSSESSIVE_RE.sub("", evidence_text).lower()
    exempt_lower = {t.lower().strip(".,;:") for t in exempt_terms if t}

    is_absence = bool(ABSENCE_CLAIM_RE.search(claim_text))
    query_lower = POSSESSIVE_RE.sub("", query_text).lower() if (is_absence and query_text) else ""
    query_floats = set(_extract_floats(query_text)) if (is_absence and query_text) else set()

    pool_floats = set(_extract_floats(evidence_text, include_words=True))
    if TABLE_ZERO_DASH_RE.search(evidence_text):
        pool_floats.add(0.0)
    if query_floats:
        pool_floats |= query_floats
    ctx_year_strs = {str(int(y)) for y in (context_years or ())}

    allow_scale = bool(SCALE_CUE_RE.search(claim_text) or SCALE_CUE_RE.search(evidence_text))
    allow_pct = bool(PCT_CUE_RE.search(claim_text) or PCT_CUE_RE.search(evidence_text))

    def _token_grounded(tok: str) -> bool:
        tl = tok.lower().strip(".,;:()")
        if not tl or len(tl) <= 1:
            return True
        if tl in exempt_lower or tl in FIN_VOCAB_V2 or tl in OPENERS_V2:
            return True
        if MULTI_PERIOD_RE.fullmatch(tl):
            return True
        if re.search(r"(?<!\w)" + re.escape(tl) + r"(?!\w)", pool_lower) is not None:
            return True
        if query_lower and re.search(r"(?<!\w)" + re.escape(tl) + r"(?!\w)", query_lower) is not None:
            return True
        # Simple plural/singular fallback (e.g., "Notes" <-> "Note", "Modifications" <-> "Modification")
        if tl.endswith("s") and len(tl) > 3:
            stem = tl[:-1]
            if stem in FIN_VOCAB_V2 or re.search(r"(?<!\w)" + re.escape(stem) + r"(?!\w)", pool_lower):
                return True
        # Dynamic initialism match against cited chunk (e.g. CFA, PFT, REC, EM)
        if tok.isupper() or ("&" in tok and tok.replace("&", "").isupper()):
            if _is_initialism_in_text(tok, evidence_text):
                return True
        return False

    def _seen_term(term: str) -> bool:
        if _token_grounded(term):
            return True
        # Multi-word phrase: check if every word (or hyphenated sub-word) is grounded
        words = [w.strip(".,;:()") for w in term.split() if w.strip(".,;:()")]
        if not words:
            return True
        all_parts_ok = True
        for w in words:
            if _token_grounded(w):
                continue
            if "-" in w:
                subparts = [sp for sp in w.split("-") if sp]
                if subparts and all(
                    _token_grounded(sp) or sp.lower() in HYPHEN_MODIFIERS or MULTI_PERIOD_RE.fullmatch(sp)
                    for sp in subparts
                ):
                    continue
            all_parts_ok = False
            break
        return all_parts_ok

    missing: list[str] = []
    cleaned_claim = re.sub(r"^\s*(?:Derived|Extracted)\s*:\s*", "", claim_text, flags=re.IGNORECASE)

    for sent in SENT_SPLIT_RE.split(cleaned_claim):
        start = re.search(r"\w", sent)
        for m in NAME_RE.finditer(sent):
            for i, part in enumerate(POSSESSIVE_RE.split(m.group())):
                words = [w for w in part.split() if w]
                if not words:
                    continue
                if start and m.start() == start.start() and i == 0:
                    # Always drop leading English sentence openers (e.g., "Unless Zscaler" -> "Zscaler", "Cost" -> skip)
                    while words and words[0].lower().strip(".,;:") in OPENERS_V2:
                        words = words[1:]
                    if not words:
                        continue
                    # Single sentence-initial word not in known_names (capitalized mid-sentence) is a normal sentence opener
                    if len(words) == 1 and (not known_names or words[0].lower() not in known_names):
                        continue
                term = " ".join(words).strip(".,;:")
                if not term or len(term) <= 1:
                    continue
                if MULTI_PERIOD_RE.fullmatch(term):
                    continue
                if not _seen_term(term):
                    missing.append(term)

        # Strip grounded MM/DD/YY dates, period shorthand (with negative lookbehind), and structural SEC labels
        sent_for_nums = _strip_grounded_numeric_dates(sent, pool_lower)
        sent_for_nums = STRUCTURAL_NUM_LABEL_RE.sub(" ", sent_for_nums)
        sent_for_nums = PERIOD_SHORTHAND_V2_RE.sub(" ", sent_for_nums)
        for n in NUMBER_RE.findall(sent_for_nums):
            if n in ctx_year_strs:
                continue
            if not _number_matches_pool(
                n,
                pool_floats,
                allow_scale=allow_scale,
                allow_pct=allow_pct,
                exempt_numbers=exempt_numbers,
            ):
                missing.append(n)

    return list(dict.fromkeys(missing))


def verify_response_v2(
    dataset_id: int,
    model_arm: str,
    response: ModelProposalResponse,
    chunks: list[PinnedChunk],
    *,
    nli_scorer: NLIScorer | None = None,
    nli_mode: NLIMode = "hybrid",
    nli_tau: float = 0.50,
    nli_contradiction_tau: float = 0.70,
    phi_abstain: float = 0.50,
    issuer_aliases: set[str] | None = None,
    query_text: str = "",
    reconstruct_mode: ReconstructMode = "concat",
) -> GateReport:
    """Run Gate v2 verification on a structured model proposal."""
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
    admitted_chunk_ids: set[str] = set()
    admitted_exempt_nums: set[float] = set()

    for claim in response.claims:
        codes: list[DenialCode] = []
        anchors: list[AnchorResult] = []

        if not claim.citations:
            codes.append(DenialCode.UNCITED)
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
                if cite.chunk_id in chunks_by_id:
                    cited_chunks.append(chunks_by_id[cite.chunk_id])

        anchor_exact_ok = bool(anchors) and all(a.status == "EXACT" for a in anchors)
        # Gate v2 admits WHITESPACE_ONLY (iXBRL inline newline breaks) while logging exactness separately
        anchor_ws_ok = bool(anchors) and all(a.status in {"EXACT", "WHITESPACE_ONLY"} for a in anchors)

        evidence_text = "\n".join(c.text for c in cited_chunks)
        ctx_years = _filing_context_years(cited_chunks, chunks_by_id) if cited_chunks else set()
        strict_missing = (
            ungrounded_terms_v2(
                claim.text,
                evidence_text,
                known_names=known_names,
                exempt_terms=exempt_terms,
                query_text=query_text,
                context_years=ctx_years,
            )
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
                deriv_ok, deriv_computed, deriv_detail, rescued_by_abs_floor, exempt_nums = verify_derivations_v2(
                    derivs, evidence_text, anchors
                )
                if not deriv_ok:
                    codes.append(DenialCode.ARITHMETIC_MISMATCH)

        arith_missing = (
            ungrounded_terms_v2(
                claim.text,
                evidence_text,
                known_names=known_names,
                exempt_numbers=exempt_nums,
                exempt_terms=exempt_terms,
                query_text=query_text,
                context_years=ctx_years,
            )
            if cited_chunks
            else ["<no_evidence>"]
        )
        if arith_missing:
            codes.append(DenialCode.UNGROUNDED_TERM)

        nli_ent: float | None = None
        nli_con: float | None = None
        nli_ok: bool | None = None
        if nli_scorer is not None and nli_mode != "off" and cited_chunks:
            ev_texts = [a.quote for a in anchors if a.status in {"EXACT", "WHITESPACE_ONLY"}] or [
                c.text for c in cited_chunks
            ]
            # Include full cited chunks alongside anchored quotes so context headers/dates are visible to NLI
            combined_ev = list(dict.fromkeys(ev_texts + [c.text for c in cited_chunks]))
            nli_ent, nli_con = score_nli_support(nli_scorer, claim.text, combined_ev)

            contradicted = nli_con >= nli_contradiction_tau
            if nli_mode == "contradiction_only":
                nli_ok = not contradicted
            elif nli_mode == "hybrid":
                if claim.kind == "derived":
                    nli_ok = not contradicted
                else:
                    nli_ok = (nli_ent >= nli_tau) and (not contradicted)
            else:  # strict_all
                nli_ok = (nli_ent >= nli_tau) and (not contradicted)

            if contradicted:
                codes.append(DenialCode.NLI_CONTRADICTED)
            elif not nli_ok:
                codes.append(DenialCode.NLI_NOT_ENTAILED)

        nli_pass = True if nli_ok is None else nli_ok
        strict_admitted = anchor_ws_ok and (len(strict_missing) == 0) and nli_pass
        arith_admitted = (
            anchor_ws_ok
            and (len(arith_missing) == 0)
            and (deriv_ok is not False)
            and nli_pass
        )
        if arith_admitted:
            for ch in cited_chunks:
                admitted_chunk_ids.add(ch.chunk_id)
            admitted_exempt_nums.update(exempt_nums)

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

    redaction_stats: dict[str, Any] | None = None
    if abstained:
        gated_answer = (
            "ABSTAIN: Pinned SEC filings did not support enough verified claims "
            f"({arith_cnt}/{total} admitted, threshold {phi_abstain:.2f})."
        )
    elif reconstruct_mode == "redact":
        admitted_chunks = [chunks_by_id[cid] for cid in sorted(admitted_chunk_ids) if cid in chunks_by_id]
        admitted_claims_text = "\n".join(v.text for v in verdicts if v.arith_aware_admitted)
        admitted_evidence_text = admitted_claims_text + "\n" + "\n".join(c.text for c in admitted_chunks)
        admitted_ctx_years = _filing_context_years(admitted_chunks, chunks_by_id) if admitted_chunks else set()
        gated_answer, redaction_stats = reconstruct_redacted_answer(
            response.answer,
            verdicts,
            admitted_evidence_text=admitted_evidence_text,
            known_names=known_names,
            admitted_exempt_nums=admitted_exempt_nums,
            exempt_terms=exempt_terms,
            query_text=query_text,
            admitted_ctx_years=admitted_ctx_years,
        )
    else:
        admitted_lines = [v.text for v in verdicts if v.arith_aware_admitted]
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
        redaction_stats=redaction_stats,
    )
