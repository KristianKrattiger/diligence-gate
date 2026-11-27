# diligence-gate

Deterministic grounding gates (Assay-style byte-offset quote anchoring + SEAR v2 verbatim name/number & DeBERTa-v3 NLI verification + safe arithmetic checking) evaluated on Paper Instruments' **DiligenceBench** (`paperinstruments/diligence-bench`), cascading from a **Stage 1 dev pilot** (`N = 15`) into a **Stage 3 preregistered Base-vs-RL A/B study** (`zai-org/GLM-5.3-Flash` vs. `paperinstruments/Ultramarine-1-Flash`).

## Pipeline Architecture

1. **Pin shared SEC EDGAR filings (`diligence-gate pin`)** — Resolves each task's issuer CIK and immutable 10-K/10-Q/20-F accession URLs, normalizes HTML/iXBRL to text, records raw & text SHA-256 hashes, and chunks with exact byte offsets so retrieval never confounds the Base-vs-RL comparison.
2. **Propose + Deterministic Gate (`diligence-gate run`)** — Runs `glm_base` and `ultramarine` under identical prompts, temperature, seed, and pinned BM25-retrieved chunks (with SHA-256 on-disk replay caching, `reasoning_content`, and `top_logprobs`), then verifies every proposed claim on:
   - **Byte-offset verbatim anchor** (`EXACT` vs. `WHITESPACE_ONLY` vs. `NOT_FOUND`)
   - **Verbatim names & numbers** (both strict verbatim and arithmetic-aware via safe AST derivation verification)
   - **DeBERTa-v3 NLI entailment & contradiction** (`cross-encoder/nli-deberta-v3-base`)
3. **Rubric Grade (`diligence-gate grade`)** — Grades both raw and gated answers against DiligenceBench's binary positive & negative (active-error) criteria using Gemini structured JSON output (cached by SHA-256).
4. **Statistical Comparison (`diligence-gate report`)** — Computes paired bootstrap 95% CIs, paired permutation p-values, Wilson bounds, and Holm-Bonferroni corrections.

## Quickstart

```powershell
# 1. Activate environment & configure keys
.\.venv\Scripts\Activate.ps1
Copy-Item .env.example .env
# Fill in SEC_USER_AGENT, PAPERINSTRUMENTS_API_KEY, BASE_MODEL_API_KEY, GEMINI_API_KEY

# 2. Run unit tests (offline, zero API spend)
pytest

# 3. Pin SEC EDGAR filings for the frozen 15-task dev split (free SEC EDGAR)
python -m diligence_gate.cli pin --split data/splits/dev.jsonl

# 4. Run Stage 1 pilot on both arms (replay-cached)
python -m diligence_gate.cli run --split data/splits/dev.jsonl --arms glm_base,ultramarine --run-id stage1_dev

# 5. Grade raw + gated answers with Gemini rubric judge
python -m diligence_gate.cli grade --split data/splits/dev.jsonl --arms glm_base,ultramarine --run-id stage1_dev

# 6. Compare arms
python -m diligence_gate.cli report --run-id stage1_dev
```

## Split Discipline

- `data/splits/dev.jsonl` (15 tasks, SHA-256 in `data/splits/MANIFEST.json`) is **SPENT** for Stage 1 engineering and gate calibration.
- `data/splits/pool_remaining.jsonl` (135 tasks) remains **SEALED** until Stage 2 `PREREG.md` registration commits the test-draw seed.
