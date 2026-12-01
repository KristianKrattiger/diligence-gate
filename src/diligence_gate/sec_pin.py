"""Deterministic SEC EDGAR corpus pinner and lexical chunk retriever.

Pins immutable EDGAR filing URLs + raw/normalized SHA-256 hashes per task so
both arms (GLM-5.3-Flash and Ultramarine-1-Flash) operate on identical bytes.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
import warnings
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import httpx
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

from .schema import PinnedChunk, PinnedDoc, SourceFailure, TaskCorpusManifest

SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
SEC_ARCHIVES_URL = "https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_nodash}/{doc}"

# Explicit curated issuer hints for ambiguous / renamed / ticker-less names in dev & pool.
# Any issuer not listed here falls back to deterministic fuzzy matching against SEC company_tickers.json.
ISSUER_OVERRIDES: dict[str, dict[str, str]] = {
    "Capital One": {"cik": "0000927628", "ticker": "COF"},
    "Amgen": {"cik": "0000318154", "ticker": "AMGN"},
    "BeiGene": {"cik": "0001651308", "ticker": "ONC"},
    "MoonLake": {"cik": "0001821586", "ticker": "MLTX"},
    "Valaris": {"cik": "0000314808", "ticker": "VAL"},
    "Par Pacific": {"cik": "0000821483", "ticker": "PARR"},
    "AAR CORP.": {"cik": "0000001750", "ticker": "AIR"},
    "Erie Indemnity": {"cik": "0000922621", "ticker": "ERIE"},
    "Tesla": {"cik": "0001318605", "ticker": "TSLA"},
    "Rithm Capital": {"cik": "0001556593", "ticker": "RITM"},
    "Prestige Consumer Healthcare": {"cik": "0001295947", "ticker": "PBH"},
    "Yum China": {"cik": "0001673358", "ticker": "YUMC"},
    "Dave Inc.": {"cik": "0001841408", "ticker": "DAVE"},
    "Rubicon Project": {"cik": "0001595974", "ticker": "MGNI"},  # Renamed Magnite Inc.
    "PG&E Corporation": {"cik": "0001004980", "ticker": "PCG"},
    # Stage 2 test-split factual SEC CIK overrides (zero rubric inspection; audited in TEST_CORPUS_AUDIT.json)
    "Webster Financial": {"cik": "0000801337", "ticker": "WBS"},
    "Amicus Therapeutics": {"cik": "0001178879", "ticker": "FOLD"},
    "CM Life Sciences": {"cik": "0001818331", "ticker": "WGS"},  # Merged -> Sema4 -> GeneDx Holdings
    "Kiniksa": {"cik": "0001730430", "ticker": "KNSA"},
    "Collegium Pharmaceutical": {"cik": "0001267565", "ticker": "COLL"},
    "Sema4": {"cik": "0001818331", "ticker": "WGS"},  # Renamed GeneDx Holdings Corp.
    "Agios": {"cik": "0001439222", "ticker": "AGIO"},
    "Wave Life Sciences": {"cik": "0001631574", "ticker": "WVE"},
    "Oasis Petroleum": {"cik": "0001486159", "ticker": "CHRD"},  # Merged -> Chord Energy Corp
    "CVR Energy": {"cik": "0001376139", "ticker": "CVI"},
    "Occidental Petroleum": {"cik": "0000797468", "ticker": "OXY"},
    "Helix Energy Solutions": {"cik": "0000866829", "ticker": "HLX"},  # Renamed Hornbeck Offshore Services
    "Patterson-UTI Energy": {"cik": "0000889900", "ticker": "PTEN"},
    "Magnolia": {"cik": "0001698990", "ticker": "MGY"},  # Magnolia Oil & Gas Corp
    "SLB": {"cik": "0000087347", "ticker": "SLB"},
    "Comstock Resources": {"cik": "0000023194", "ticker": "CRK"},
    "Textron": {"cik": "0000217346", "ticker": "TXT"},
    "Federal Signal Corporation": {"cik": "0000277509", "ticker": "FSS"},
    "Arcosa": {"cik": "0001739445", "ticker": "ACA"},
    "Crane Company": {"cik": "0001944013", "ticker": "CR"},
    "Wabtec": {"cik": "0000943452", "ticker": "WAB"},
    "Core & Main": {"cik": "0001856525", "ticker": "CNM"},
    "Corebridge Financial": {"cik": "0001889539", "ticker": "CRBG"},
    "AFG": {"cik": "0001042046", "ticker": "AFG"},
    "WM Outrigger Re": {"cik": "0000776867", "ticker": "WTM"},  # White Mountains Insurance Group
    "DaVita": {"cik": "0000927066", "ticker": "DVA"},
    "McKesson": {"cik": "0000927653", "ticker": "MCK"},
    "AGNC": {"cik": "0001423689", "ticker": "AGNC"},
    "Regency Centers": {"cik": "0000910606", "ticker": "REG"},
    "Ralph Lauren": {"cik": "0001037038", "ticker": "RL"},
    "American Eagle Outfitters": {"cik": "0000919012", "ticker": "AEO"},
    "Restaurant Brands International": {"cik": "0001618756", "ticker": "QSR"},
    "Paycom": {"cik": "0001590955", "ticker": "PAYC"},
    "Datadog": {"cik": "0001561550", "ticker": "DDOG"},
    "Unity": {"cik": "0001810806", "ticker": "U"},
    "Sanmina": {"cik": "0000897723", "ticker": "SANM"},
    "nLIGHT": {"cik": "0001124796", "ticker": "LASR"},
    "DTE Electric": {"cik": "0000028385", "ticker": "DTE"},
    "CPK": {"cik": "0000019745", "ticker": "CPK"},
    "DTE Energy": {"cik": "0000936340", "ticker": "DTE"},
    "Middlesex Water Company": {"cik": "0000066004", "ticker": "MSEX"},
    "SJW Group": {"cik": "0000766829", "ticker": "HTO"},  # Renamed H2O America
    # Stage 5 reserve-split factual SEC CIK overrides (zero rubric inspection; audited in RESERVE_CORPUS_AUDIT.json)
    "Citigroup": {"cik": "0000831001", "ticker": "C"},
    "SBC Lending and Acquisitions": {"cik": "0001527590", "ticker": "RC"},  # Ready Capital Corp segment
    "Ford Credit": {"cik": "0000038009", "ticker": "F"},  # Ford Motor Credit Company LLC
    "Alnylam": {"cik": "0001178670", "ticker": "ALNY"},
    "Crinetics": {"cik": "0001658247", "ticker": "CRNX"},
    "Bristol-Myers Squibb": {"cik": "0000014272", "ticker": "BMY"},
    "Day One Biopharmaceuticals": {"cik": "0001845337", "ticker": "DAWN"},
    "IDEAYA Biosciences": {"cik": "0001676725", "ticker": "IDYA"},
    "Diversified Energy Company": {"cik": "0001922446", "ticker": "DEC"},
    "Clean Harbors": {"cik": "0000822818", "ticker": "CLH"},
    "Apollo": {"cik": "0001858681", "ticker": "APO"},
    "agilon health": {"cik": "0001831097", "ticker": "AGL"},
    "ProAssurance": {"cik": "0001127703", "ticker": "PRA"},
    "Digital World Acquisition": {"cik": "0001849635", "ticker": "DJT"},  # Merged -> Trump Media & Technology Group
    "DWAC": {"cik": "0001849635", "ticker": "DJT"},
    "PropTech Acquisition": {"cik": "0001784535", "ticker": "PRCH"},  # Merged -> Porch Group, Inc.
    "New Residential": {"cik": "0001556593", "ticker": "RITM"},  # Renamed Rithm Capital Corp.
    "Boston Properties": {"cik": "0001037540", "ticker": "BXP"},
    "Host Hotels & Resorts": {"cik": "0001070750", "ticker": "HST"},
    "Lowe's": {"cik": "0000060667", "ticker": "LOW"},
    "Toast": {"cik": "0001650164", "ticker": "TOST"},
    "Ultra Clean Holdings": {"cik": "0001275014", "ticker": "UCTT"},
    "Snap": {"cik": "0001564408", "ticker": "SNAP"},
    "Chesapeake Utilities": {"cik": "0000019745", "ticker": "CPK"},
    "PSEG": {"cik": "0000788784", "ticker": "PEG"},
    "CECONY": {"cik": "0000023632", "ticker": "ED"},  # Consolidated Edison Co. of New York, Inc.
}

STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "have", "what", "does", "show",
    "your", "into", "over", "about", "which", "their", "these", "those", "based", "using",
    "between", "against", "given", "whether", "summary", "executive", "deliver", "answer",
    "conclusion", "first", "sentences", "explicitly", "stating", "material", "assumptions",
    "disclosures", "disclosed", "data", "assess", "evaluate", "examine", "examining",
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def extract_years_from_query(query: str) -> list[int]:
    years = sorted({int(m) for m in re.findall(r"\b(20(?:1[5-9]|2[0-6]))\b", query)})
    return years


def extract_issuer_hint(query: str) -> str:
    """Heuristically extract the issuer name from a DiligenceBench query."""
    matches: list[tuple[int, int, str]] = []
    for known in ISSUER_OVERRIDES:
        # Word-boundary match (case-sensitive for short acronyms/common nouns, insensitive for multi-word names)
        flags = 0 if len(known) <= 5 and " " not in known else re.IGNORECASE
        m = re.search(r"(?<!\w)" + re.escape(known) + r"(?!\w)", query, flags=flags)
        if m:
            matches.append((m.start(), -len(known), known))
    if matches:
        matches.sort()
        return matches[0][2]
    # Look for parenthetical ticker like "(PBH)" or possessive near start of query
    m = re.search(r"\b([A-Z][A-Za-z0-9&.\- ]{1,40}?)(?:'s|\u2019s)\b", query[:180])
    if m:
        return m.group(1).strip()
    m = re.search(r"\bfor\s+([A-Z][A-Za-z0-9&.\- ]{1,35}?)(?:\s+by|\s+in|\s+as|\s*\(|,|\.)", query[:220])
    if m:
        return m.group(1).strip()
    return query.split()[0]


def html_to_clean_text(raw_html: bytes) -> str:
    """Convert SEC EDGAR HTML/iXBRL filing bytes into deterministic normalized text."""
    soup = BeautifulSoup(raw_html, "lxml")
    for tag in soup(["script", "style", "ix:header", "ix:hidden"]):
        tag.decompose()
    # Preserve table cell boundaries with " | " and rows with newlines so numbers don't fuse
    for tr in soup.find_all("tr"):
        cells = [
            re.sub(r"\s+", " ", td.get_text(" ", strip=True))
            for td in tr.find_all(["td", "th"])
        ]
        cells = [c for c in cells if c]
        if cells:
            tr.replace_with("\n" + " | ".join(cells) + "\n")
    text = soup.get_text("\n")
    # Normalize unicode spaces and collapse excessive blank lines, preserving line structure
    text = text.replace("\xa0", " ").replace("\u200b", "")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    cleaned_lines: list[str] = []
    blank_run = 0
    for line in lines:
        if not line:
            blank_run += 1
            if blank_run <= 1:
                cleaned_lines.append("")
        else:
            blank_run = 0
            cleaned_lines.append(line)
    return "\n".join(cleaned_lines).strip()


def chunk_document(
    doc_id: str,
    text: str,
    target_chars: int = 2400,
    overlap_chars: int = 300,
) -> list[PinnedChunk]:
    """Deterministically slice normalized filing text into chunks with exact char & byte offsets."""
    if not text:
        return []
    chunks: list[PinnedChunk] = []
    n = len(text)
    start = 0
    idx = 0
    while start < n:
        end = min(start + target_chars, n)
        if end < n:
            # Prefer breaking on a paragraph or line boundary in the last 25% of the window
            split_at = text.rfind("\n\n", start + int(target_chars * 0.7), end)
            if split_at == -1:
                split_at = text.rfind("\n", start + int(target_chars * 0.75), end)
            if split_at != -1 and split_at > start:
                end = split_at
        snippet = text[start:end]
        byte_start = len(text[:start].encode("utf-8"))
        byte_end = byte_start + len(snippet.encode("utf-8"))
        chunks.append(
            PinnedChunk(
                chunk_id=f"{doc_id}::c{idx:04d}",
                doc_id=doc_id,
                byte_start=byte_start,
                byte_end=byte_end,
                char_start=start,
                char_end=end,
                text=snippet,
            )
        )
        idx += 1
        if end >= n:
            break
        start = max(end - overlap_chars, start + 1)
    return chunks


def _tokenize_lexical(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]{2,}", text.lower()) if t not in STOPWORDS]


def retrieve_top_chunks(
    query: str,
    chunks: list[PinnedChunk],
    top_k: int = 18,
    pin_first_per_doc: bool = True,
) -> list[PinnedChunk]:
    """Deterministic BM25 lexical retrieval over pinned chunks (zero LLM calls)."""
    if len(chunks) <= top_k:
        return list(chunks)

    q_tokens = _tokenize_lexical(query)
    if not q_tokens:
        return chunks[:top_k]

    doc_tokens = [_tokenize_lexical(c.text) for c in chunks]
    avgdl = sum(len(d) for d in doc_tokens) / max(len(doc_tokens), 1)
    df: Counter[str] = Counter()
    for toks in doc_tokens:
        for t in set(toks):
            df[t] += 1

    n_docs = len(chunks)
    k1, b = 1.5, 0.75
    scored: list[tuple[float, int, PinnedChunk]] = []
    for i, (chunk, toks) in enumerate(zip(chunks, doc_tokens)):
        tf = Counter(toks)
        dl = len(toks) or 1
        score = 0.0
        for qt in q_tokens:
            if qt not in tf:
                continue
            idf = math.log((n_docs - df[qt] + 0.5) / (df[qt] + 0.5) + 1.0)
            freq = tf[qt]
            score += idf * (freq * (k1 + 1.0)) / (freq + k1 * (1.0 - b + b * dl / avgdl))
        scored.append((score, i, chunk))

    selected_ids: set[str] = set()
    selected: list[PinnedChunk] = []

    if pin_first_per_doc:
        seen_docs: set[str] = set()
        for c in chunks:
            if c.doc_id not in seen_docs:
                seen_docs.add(c.doc_id)
                selected.append(c)
                selected_ids.add(c.chunk_id)

    scored.sort(key=lambda x: (-x[0], x[1]))
    for _, _, chunk in scored:
        if len(selected) >= top_k:
            break
        if chunk.chunk_id not in selected_ids:
            selected.append(chunk)
            selected_ids.add(chunk.chunk_id)

    # Return in original document order for readable context
    order = {c.chunk_id: i for i, c in enumerate(chunks)}
    selected.sort(key=lambda c: order[c.chunk_id])
    return selected


class SecEdgarPinner:
    """Fetches and pins SEC EDGAR filings for DiligenceBench tasks."""

    def __init__(self, corpora_dir: Path, user_agent: str, min_interval_sec: float = 0.25):
        if not user_agent or "@" not in user_agent:
            raise ValueError(
                "SEC_USER_AGENT must include a contact email per SEC EDGAR fair-access policy "
                "(e.g. 'Name email@domain.com')."
            )
        self.corpora_dir = corpora_dir
        self.corpora_dir.mkdir(parents=True, exist_ok=True)
        self.min_interval_sec = min_interval_sec
        self._last_req = 0.0
        self.client = httpx.Client(
            headers={"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"},
            timeout=30.0,
            follow_redirects=True,
        )
        self._tickers_cache: list[dict] | None = None

    def close(self) -> None:
        self.client.close()

    def _get(self, url: str) -> httpx.Response:
        elapsed = time.monotonic() - self._last_req
        if elapsed < self.min_interval_sec:
            time.sleep(self.min_interval_sec - elapsed)
        resp = self.client.get(url)
        self._last_req = time.monotonic()
        resp.raise_for_status()
        return resp

    def load_tickers(self) -> list[dict]:
        if self._tickers_cache is not None:
            return self._tickers_cache
        cache_path = self.corpora_dir / "_sec_tickers.json"
        if cache_path.exists():
            data = json.loads(cache_path.read_text(encoding="utf-8"))
        else:
            resp = self._get(SEC_TICKERS_URL)
            data = resp.json()
            cache_path.write_text(json.dumps(data), encoding="utf-8")
        self._tickers_cache = list(data.values())
        return self._tickers_cache

    def resolve_cik(self, issuer_hint: str) -> tuple[str | None, str | None]:
        for k, v in ISSUER_OVERRIDES.items():
            if k.lower() == issuer_hint.lower() or k.lower() in issuer_hint.lower():
                return v["cik"], v["ticker"]
        tickers = self.load_tickers()
        needle = re.sub(r"[^a-z0-9 ]", "", issuer_hint.lower()).strip()
        best: tuple[int, dict] | None = None
        for row in tickers:
            title = re.sub(r"[^a-z0-9 ]", "", str(row.get("title", "")).lower())
            ticker = str(row.get("ticker", "")).lower()
            if needle == ticker or needle == title:
                return f"{int(row['cik_str']):010d}", str(row["ticker"])
            if needle and needle in title:
                score = len(needle) * 100 - len(title)
                if best is None or score > best[0]:
                    best = (score, row)
        if best is not None:
            row = best[1]
            return f"{int(row['cik_str']):010d}", str(row["ticker"])
        return None, None

    def _fetch_all_filings(self, cik: str) -> list[dict]:
        """Return combined recent + archived filing metadata records for a CIK."""
        sub = self._get(SEC_SUBMISSIONS_URL.format(cik=cik)).json()

        def unpack(block: dict) -> list[dict]:
            forms = block.get("form", [])
            n = len(forms)
            return [
                {
                    "form": forms[i],
                    "filingDate": block.get("filingDate", [""] * n)[i],
                    "reportDate": block.get("reportDate", [""] * n)[i],
                    "accessionNumber": block.get("accessionNumber", [""] * n)[i],
                    "primaryDocument": block.get("primaryDocument", [""] * n)[i],
                }
                for i in range(n)
            ]

        records = unpack(sub.get("filings", {}).get("recent", {}))
        # Pull older submission archive files if needed (for 2017-2021 tasks)
        for fmeta in sub.get("filings", {}).get("files", [])[:3]:
            fname = fmeta.get("name")
            if fname:
                try:
                    arch = self._get(f"https://data.sec.gov/submissions/{fname}").json()
                    records.extend(unpack(arch))
                except httpx.HTTPError:
                    pass
        return records

    @staticmethod
    def select_filings(query: str, records: list[dict], max_docs: int = 2) -> list[dict]:
        """Select the most relevant 10-K / 10-Q / 20-F filings matching query years/quarters."""
        years = extract_years_from_query(query)
        wants_quarter = bool(re.search(r"\b(Q[1-3]|March 31|June 30|September 30|nine months|six months|three months)\b", query, re.IGNORECASE))
        allowed_forms = {"10-K", "10-K/A", "20-F", "10-Q", "10-Q/A"}

        candidates = [r for r in records if r["form"] in allowed_forms and r.get("primaryDocument")]
        if not candidates:
            return []

        target_years = set(years) if years else {int(candidates[0]["filingDate"][:4])}
        # Include +1 year because FY2024 10-K is filed in early 2025
        expanded_years = target_years | {y + 1 for y in target_years}

        scored: list[tuple[int, str, dict]] = []
        for r in candidates:
            fyear = int(r["filingDate"][:4]) if r["filingDate"][:4].isdigit() else 0
            ryear = int(r["reportDate"][:4]) if r["reportDate"][:4].isdigit() else fyear
            if ryear not in target_years and fyear not in expanded_years:
                continue
            score = 0
            if ryear in target_years:
                score += 50
            if r["form"] in {"10-K", "20-F"}:
                score += 30 if not wants_quarter else 15
            elif r["form"] == "10-Q":
                score += 35 if wants_quarter else 10
            # Match specific quarter month hints
            rmonth = r["reportDate"][5:7] if len(r["reportDate"]) >= 7 else ""
            if re.search(r"\b(Q1|March 31)\b", query, re.IGNORECASE) and rmonth in {"03", "04"}:
                score += 40
            if re.search(r"\b(Q2|June 30)\b", query, re.IGNORECASE) and rmonth in {"06", "07"}:
                score += 40
            if re.search(r"\b(Q3|September 30|nine months)\b", query, re.IGNORECASE) and rmonth in {"09", "10"}:
                score += 40
            # Prefer latest matching year in multi-year ranges (10-Ks contain 3-year comparative statements!)
            if years and ryear == max(years):
                score += 20
            scored.append((score, r["filingDate"], r))

        # Higher score first; on ties prefer most recent filingDate descending
        scored.sort(key=lambda x: (x[0], x[1], x[2].get("accessionNumber", "")), reverse=True)
        chosen: list[dict] = []
        seen_acc: set[str] = set()
        for _, _, r in scored:
            if r["accessionNumber"] in seen_acc:
                continue
            seen_acc.add(r["accessionNumber"])
            chosen.append(r)
            if len(chosen) >= max_docs:
                break
        return chosen

    def pin_task(self, dataset_id: int, query: str, max_docs: int = 2, force: bool = False) -> TaskCorpusManifest:
        task_dir = self.corpora_dir / f"task_{dataset_id:03d}"
        manifest_path = task_dir / "manifest.json"
        if manifest_path.exists() and not force:
            return TaskCorpusManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))

        task_dir.mkdir(parents=True, exist_ok=True)
        (task_dir / "raw").mkdir(exist_ok=True)
        (task_dir / "text").mkdir(exist_ok=True)

        issuer_hint = extract_issuer_hint(query)
        cik, ticker = self.resolve_cik(issuer_hint)
        if not cik:
            manifest = TaskCorpusManifest(
                dataset_id=dataset_id,
                issuer_query=issuer_hint,
                failures=[SourceFailure(issuer=issuer_hint, reason="cik_not_found", detail="Could not map issuer to SEC CIK")],
            )
            manifest_path.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
            return manifest

        try:
            records = self._fetch_all_filings(cik)
        except httpx.HTTPError as exc:
            manifest = TaskCorpusManifest(
                dataset_id=dataset_id,
                issuer_query=issuer_hint,
                cik=cik,
                ticker=ticker,
                failures=[SourceFailure(issuer=issuer_hint, reason="http_error", detail=str(exc))],
            )
            manifest_path.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
            return manifest

        selected = self.select_filings(query, records, max_docs=max_docs)
        if not selected:
            manifest = TaskCorpusManifest(
                dataset_id=dataset_id,
                issuer_query=issuer_hint,
                cik=cik,
                ticker=ticker,
                failures=[
                    SourceFailure(
                        issuer=issuer_hint,
                        reason="no_matching_filing",
                        detail=f"No 10-K/10-Q/20-F matched years {extract_years_from_query(query)}",
                    )
                ],
            )
            manifest_path.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
            return manifest

        docs: list[PinnedDoc] = []
        failures: list[SourceFailure] = []
        all_chunks: list[PinnedChunk] = []

        for idx, rec in enumerate(selected):
            acc = rec["accessionNumber"]
            acc_nodash = acc.replace("-", "")
            primary_doc = rec["primaryDocument"]
            url = SEC_ARCHIVES_URL.format(cik_int=int(cik), acc_nodash=acc_nodash, doc=primary_doc)
            doc_id = f"sec_{ticker or cik}_{rec['form'].replace('/', '_')}_{rec['filingDate']}_{idx}"
            try:
                raw_bytes = self._get(url).content
            except httpx.HTTPError as exc:
                failures.append(SourceFailure(issuer=issuer_hint, reason="http_error", detail=str(exc), url=url))
                continue

            clean_text = html_to_clean_text(raw_bytes)
            if len(clean_text) < 200:
                failures.append(SourceFailure(issuer=issuer_hint, reason="empty_text", detail=f"Extracted only {len(clean_text)} chars", url=url))
                continue

            raw_path = task_dir / "raw" / f"{doc_id}.htm"
            text_path = task_dir / "text" / f"{doc_id}.txt"
            raw_path.write_bytes(raw_bytes)
            text_path.write_text(clean_text, encoding="utf-8")

            docs.append(
                PinnedDoc(
                    doc_id=doc_id,
                    cik=cik,
                    issuer=issuer_hint,
                    form=rec["form"],
                    filing_date=rec["filingDate"],
                    report_date=rec.get("reportDate") or None,
                    accession_number=acc,
                    url=url,
                    fetched_at=datetime.now(UTC).isoformat(),
                    raw_sha256=sha256_bytes(raw_bytes),
                    text_sha256=sha256_bytes(clean_text.encode("utf-8")),
                    text_chars=len(clean_text),
                    local_text_path=str(text_path.relative_to(self.corpora_dir.parent)),
                )
            )
            all_chunks.extend(chunk_document(doc_id, clean_text))

        chunks_jsonl = "\n".join(c.model_dump_json() for c in all_chunks) + ("\n" if all_chunks else "")
        chunks_path = task_dir / "chunks.jsonl"
        chunks_path.write_text(chunks_jsonl, encoding="utf-8")

        manifest = TaskCorpusManifest(
            dataset_id=dataset_id,
            issuer_query=issuer_hint,
            cik=cik,
            ticker=ticker,
            docs=docs,
            failures=failures,
            chunk_count=len(all_chunks),
            chunks_sha256=sha256_bytes(chunks_jsonl.encode("utf-8")) if all_chunks else None,
        )
        manifest_path.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return manifest


def load_task_chunks(corpora_dir: Path, dataset_id: int) -> list[PinnedChunk]:
    chunks_path = corpora_dir / f"task_{dataset_id:03d}" / "chunks.jsonl"
    if not chunks_path.exists():
        return []
    return [
        PinnedChunk.model_validate_json(line)
        for line in chunks_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
