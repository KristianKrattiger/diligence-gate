# PREREG: Does Non-Verifiable Rubric RL (`Ultramarine-1-Flash`) Improve Analytical Quality Without Eroding Deterministic Source Grounding Relative to Base `GLM-5.3-Flash`? (`diligence-gate`)

**STATUS:** `DRAFT — READY FOR STAGE 2 REGISTRATION COMMIT (Monday)`  
This registration becomes **binding** from the commit that sets `STATUS: REGISTERED` and records the Monday 3-task `G-API` smoke pass (`study: PREREG registration`). That commit's SHA-1 hash and timestamp are the registration; the held-out test split (`data/splits/test.jsonl`) is drawn deterministically from its first 16 hex digits via `scripts/draw_test_split.py`. **Zero test tasks have been pinned, inspected, or sent to any model prior to registration.**

> **How to read this document:**
> - **Confirmatory** = fixed here before any test task is drawn or called; decides the study verdict.
> - **Registered secondary** = fixed here and reported verbatim, but does not decide the primary verdict.
> - **Exploratory** = post-hoc or optional addenda (Phase 4a LoRA forensics, Phase 4b `assay/openai` relation check); reported strictly under that label.

---

## 0. Background & Stage 1 Dev Pilot Summary (Spent Dev Evidence)

Paper Instruments released **`Ultramarine-1-Flash`** (October 14, 2026), built by applying large-scale **non-verifiable rubric reinforcement learning** on top of Z.ai's MIT-licensed **`zai-org/GLM-5.3-Flash`** (320B total / 18B active MoE, FP8). On Paper Instruments' open-ended agent benchmark **DiligenceBench** (`paperinstruments/diligence-bench`, 150 SEC-filing equity-research tasks, 5,428 binary positive/negative rubric criteria), they report `Ultramarine-1-Flash` beating `GLM-5.3-Flash` by **+2.4 pp** (`50.6` vs. `48.2`) while generating **6.5% fewer output tokens**.

Two open scientific questions remain unmeasured in public reports:
1. **Intrinsic reasoning vs. agent-harness search:** Does `Ultramarine-1-Flash` still outperform `GLM-5.3-Flash` when both models are restricted to the **exact same pinned SEC EDGAR excerpts** (removing search/tool-use variance)?
2. **Grounding under deterministic gates:** Does RL trained on *non-verifiable* LLM-judged rubrics improve strict source faithfulness, or does it reward plausible-sounding synthesis that triggers more deterministic verification failures (byte-offset quote errors, ungrounded numbers/entities, arithmetic mismatches)?

### Stage 1 Dev Pilot Findings (`data/splits/dev.jsonl`, N = 15, SPENT)
All Stage 1 development and gate calibration used a frozen 15-task dev split (`data/splits/MANIFEST.json`, `dev_sha256` committed in `cb259d7`) and is **permanently excluded** from confirmatory testing:
- **Corpus pinning (`G-Pin`):** 15/15 dev issuers resolved and pinned to immutable SEC EDGAR 10-K/10-Q/20-F accessions (100%, Wilson 95% CI `[79.6%, 100.0%]`); 83.2% (129/155) of factual-accuracy rubric numeric literals appeared in the pinned filings, and 76.8% (119/155) in top-40 BM25 chunks.
- **API & latency parity:** Fireworks `accounts/fireworks/models/glm-5p3-flash` (`33.6s`/task, `logprobs` 14/14) and Paper Instruments `ultramarine-1-flash` (`33.5s`/task, `logprobs` 13/13) showed matched latency, native FP8 weights, and **−5.9% reasoning tokens** on `ultramarine` (`2,241` vs. `2,381`), closely matching Paper Instruments' published efficiency figure.
- **Byte-offset quoting:** Both arms quoted nearly verbatim: `267/275` (`97.1%`) `EXACT` on `glm_base`, `276/279` (`98.9%`) `EXACT` on `ultramarine`.
- **Raw rubric scores (paired N = 12 dev):**
  - Overall normalized rubric: `glm_base = 0.342` vs. `ultramarine = 0.337` (`diff = -0.006`, 95% CI `[-0.045, +0.033]`).
  - `factual-accuracy`: `0.388` vs. `0.398` (`+0.010`).
  - `analytical-reasoning`: `0.252` vs. **`0.306`** (**`+0.054`** — largest dev signal).
  - `risk-awareness`: `0.205` vs. `0.200` (`-0.005`).
  - Active errors triggered: `glm_base = 3` (`0.25/task`), `ultramarine = 2` (`0.17/task`); deterministic gating eliminated active errors to **`0` on both arms**.
- **Stage 1 bugs caught & fixed prior to registration:**
  - *G-API parse failures (3/30 calls):* Multi-metric comparative derivations caused string `claimed_result` (Task 105) and malformed JSON (Tasks 87, 94). Fixed via `response_format={"type": "json_object"}` and `derivations: list[Derivation]` schema/prompt contract.
  - *G-Cal false alarms:* Period shorthand (`9M`, `YE2019`, `H2`), `"percent"` unit scaling, million↔billion scaling, `a - b` numerator alongside `(a - b) / b`, and SEC `"we"`/`"the Company"` issuer-alias provenance were fixed and verified offline (`$0` replay on dev cache), lifting arithmetic-aware survival from `51.0% → 67.3%` (`glm_base`) and `51.9% → 69.9%` (`ultramarine`), and cutting abstentions to `4/14` and `3/13`.

### Monday Pre-Registration Gate (Must Pass Before Committing `STATUS: REGISTERED`)
Before drawing `data/splits/test.jsonl`, run the updated `proposer.py` on the **3 previously failed dev tasks** (`105`, `87`, `94`) plus a 3-task sanity replay (`1`, `25`, `49`) on dev:
- **Pass bar:** `6/6` parse cleanly (`G-API >= 95%` projected across both arms) with no regression in `EXACT` quote rate or calibrated survival.
- **If fail:** Fix prompt/schema on dev before registering; do not touch `pool_remaining.jsonl`.

---

## 1. Confirmatory Research Questions & Hypotheses

Let arm `A = glm_base` (`accounts/fireworks/models/glm-5p3-flash` on Fireworks FP8) and arm `B = ultramarine` (`ultramarine-1-flash` on `api.paperinstruments.com/v1`), evaluated on identical pinned SEC EDGAR chunks (`top_k = 40`).

All three primary hypotheses are **family-wise error controlled via Holm-Bonferroni at α = 0.05**:

- **H1 (Overall Rubric Lift under Fixed Pinned Context — One-Sided, `B > A`):**  
  Mean task-level normalized DiligenceBench rubric score (raw answer, Gemini `gemini-3.8-flash` judge) is higher for `ultramarine` than `glm_base`.  
  *Test:* Paired sign-flip permutation test (10,000 resamples, one-sided `B > A`) + paired bootstrap 95% CI (`stats.py`).
- **H2 (Analytical-Reasoning Lift — One-Sided, `B > A`):**  
  Mean task-level `analytical-reasoning` rubric section score is higher for `ultramarine` than `glm_base` (testing the `+5.4 pp` Stage 1 dev signal).  
  *Test:* Paired sign-flip permutation test (10,000 resamples, one-sided `B > A`) + paired bootstrap 95% CI.
- **H3 (Deterministic Grounding Survival Delta — Two-Sided, `B != A`):**  
  Mean task-level arithmetic-aware deterministic gate survival rate (`arith_aware_survival_rate`: byte-offset `EXACT` quote anchor + verbatim name/number + safe AST arithmetic check [+ frozen DeBERTa-v3 NLI if enabled in §3]) differs between `ultramarine` and `glm_base`.  
  *Test:* Paired sign-flip permutation test (10,000 resamples, two-sided) + paired bootstrap 95% CI.  
  *Directional interpretation (registered):*
  - Significant `B > A`: non-verifiable rubric RL improves strict source grounding alongside synthesis.
  - Significant `B < A`: rubric RL induces a **faithfulness-vs-synthesis tax** (more ungrounded claims caught by deterministic gates).
  - Null (`adj_p >= 0.05` with narrow CI): grounding fidelity is largely inherited from the base model + deterministic scaffold rather than shifted by rubric RL.

---

## 2. Tasks, Corpus Pinning, & Split Rules

- **Source dataset:** `paperinstruments/diligence-bench` (`data/raw/diligence_bench.jsonl`, SHA-256 `86ed239ffb611f4ae0dbe885ddfd572121bf28b1c3a73c72adca9adc64bb8f2f`, 150 tasks).
- **Spent dev split (excluded):** `data/splits/dev.jsonl` (`N = 15` tasks, IDs `[1, 20, 25, 35, 49, 53, 63, 75, 87, 94, 105, 112, 123, 138, 141]`).
- **Confirmatory test split:** `N = 80` tasks drawn without replacement from `data/splits/pool_remaining.jsonl` (`N = 135`) via:
  ```powershell
  python scripts/draw_test_split.py --commit <registration_sha> --n 80
  ```
  `data/splits/test.jsonl` and `data/splits/TEST_MANIFEST.json` are committed **before** any SEC pinning or model calls on test.
- **Pinned SEC EDGAR corpus (frozen before inference):**
  - Run `diligence-gate pin --split data/splits/test.jsonl --max-docs 2`.
  - Any task whose issuer CIK cannot be resolved automatically via SEC `company_tickers.json` may have its official SEC CIK added to `ISSUER_OVERRIDES` (factual SEC identifier lookup only, zero rubric inspection) and logged in `data/splits/TEST_CORPUS_AUDIT.json`.
  - Tasks that still fail to pin a valid filing (`docs == []`) are excluded symmetrically from both arms and recorded explicitly as `source_missing` (never silently dropped).
  - **Minimum analyzable paired floor:** At least **N = 65** paired tasks with pinned filings and parseable outputs on both arms; if fewer than 65 tasks pin cleanly, the test run halts and logs a `CORPUS_PIN_BLOCKED` outcome.

---

## 3. Frozen Models, Inference, Gate, & Judge Configuration

| Component | Frozen Confirmatory Setting |
| :--- | :--- |
| **Arm A (`glm_base`)** | Fireworks AI (`https://api.fireworks.ai/inference/v1`), `accounts/fireworks/models/glm-5p3-flash` (native FP8) |
| **Arm B (`ultramarine`)** | Paper Instruments (`https://api.paperinstruments.com/v1`), `ultramarine-1-flash` (native FP8) |
| **Sampling** | `temperature = 0.0`, `seed = 42`, `max_tokens = 32768`, `reasoning_effort = "high"`, `response_format = {"type": "json_object"}`, `logprobs = True`, `top_logprobs = 5` |
| **Retrieval** | Deterministic BM25 (`sec_pin.py::retrieve_top_chunks`), `top_k = 40`, `pin_first_per_doc = True` |
| **Deterministic Gate** | `gate.py::verify_response` (`phi_abstain = 0.50`, `issuer_aliases` from `manifest.json`, calibrated `OPENERS`/`FIN_VOCAB`/`PERIOD_SHORTHAND_RE`, multi-derivation `derivations[]`). **Owner choice before Monday commit:** `[ ] skip_nli=True (purely deterministic)` vs. `[ ] DeBERTa-v3 NLI (tau=0.50)` — lock one checkbox in the registration commit. |
| **Rubric Judge** | Google AI Studio `gemini-3.8-flash`, `temperature = 0.0`, structured binary `MET`/`UNMET` schema (`judge.py`) |
| **Replay Cache** | All proposer & judge responses cached by SHA-256 request key under `data/cache/` |
| **Retry Policy** | Transient network/5xx errors retry up to 3×; JSON/schema parse failures are **not** silently retried or repaired—they are logged and counted against `G-API`. |

---

## 4. Hard Guardrails (Blocking Clean Verdict)

Failing any guardrail does not hide the data; it stamps the verdict **`GUARDRAIL FAILED — GAIN NOT CLEAN`** (mirroring `backstop-diagnosis`):

1. **`G-API` (Schema & Parity Integrity):**
   - Both arms achieve **≥ 95.0%** parseable structured outputs across pinned tasks, AND the absolute difference in parse-failure rate between arms is **≤ 5.0 pp** (prevents survivorship bias from asymmetric drop-outs).
2. **`G1` (Gated Coverage & Factual Retention — Anti-Latch Guardrail):**
   - Abstention rate (`arith_aware_survival_rate < 0.50`) is **≤ 25.0%** on each arm, AND on non-abstained tasks the gated answer retains **≥ 75.0%** of the raw answer's `factual-accuracy` rubric score.
3. **`G2` (Rubric Judge Stability & Human Spot-Audit):**
   - Re-grade a seeded **20-task subset** (40 raw answers across both arms) a second time under `gemini-3.8-flash` (bypassing judge cache on pass 2): require criterion-level **Cohen's κ ≥ 0.80**.
   - Manually audit **30 randomly sampled denied claims** (15 per arm) from the test run: report empirical gate precision (true ungrounded / total denied) with Wilson 95% bounds. If false-alarm rate exceeds 20%, flag H3 as confounded by gate precision.

---

## 5. Registered Secondary & Diagnostic Endpoints (Non-Decisive)

Reported in `study/analysis/report.txt` alongside confirmatory verdicts:
1. **Strict verbatim survival rate** (`strict_survival_rate`, without arithmetic derivation exemptions) vs. arithmetic-aware survival rate.
2. **Exact byte-offset quote anchor rate** (`EXACT`, `WHITESPACE_ONLY`, `NOT_FOUND`, `CHUNK_UNKNOWN`) per arm.
3. **Rubric section breakdown:** `factual-accuracy`, `analytical-reasoning`, `risk-awareness` (both raw and gated answers).
4. **Active-error suppression:** Count and rate of negative-weight active-error criteria triggered on `raw` vs. `gated` answers, plus odds ratio of active-error occurrence on tasks with low vs. high gate survival.
5. **Reasoning & output token efficiency:** Mean `completion_tokens`, `reasoning_tokens`, and wall-clock latency (`elapsed_ms`) across paired tasks.
6. **Token confidence diagnostic:** Spearman correlation between `logprobs_summary.mean_logprob` / `p10_logprob` and task-level deterministic gate survival rate.

---

## 6. Post-Confirmatory Exploratory Phases (Explicitly Non-Confirmatory)

Only executed **after** Stage 3 confirmatory analysis is frozen and committed:
- **Phase 4a (Static LoRA Forensics — $0 GPU):** Accept Hugging Face auto-gate on `paperinstruments/Ultramarine-1-Flash-LoRA` (10.15 GB), inspect `adapter_config.json` and `adapter_model.safetensors` on CPU to quantify where non-verifiable RL moved weights across attention vs. MoE routers/experts, contextualizing the behavioral H1–H3 results.
- **Phase 4b (`assay/openai` Relation-Check Side Study):** Implement an OpenAI-compatible `ProposalClient` + `MeasureVerifier` in sibling repo [`C:\Users\krist\Projects\assay`](file:///C:/Users/krist/Projects/assay) and re-run the existing 36-row hand-labelled relation benchmark (`#receipts-relation-check`, where `claude-opus-5` scored 30/30 negatives, 2/5 positives against a bar of 4) on `GLM-5.3-Flash` vs. `Ultramarine-1-Flash`.

---

## 7. Verdict Decision Matrix

| Outcome Pattern | Registered Interpretation |
| :--- | :--- |
| **H1 or H2 pass (`adj_p < 0.05`) + H3 `B >= A` + all guardrails pass** | **Clean Positive:** Non-verifiable rubric RL yields intrinsic analytical gains beyond agent-harness search *without* sacrificing deterministic source grounding. |
| **H1 or H2 pass + H3 significant `B < A` + all guardrails pass** | **Faithfulness-vs-Synthesis Tradeoff:** Rubric RL improves analytical synthesis while increasing ungrounded/unverifiable claims—directly validating the need for deterministic admission gates in front of RL-tuned models. |
| **H1 & H2 null + H3 null (narrow CIs) + all guardrails pass** | **Clean Null (Harness Attribution):** Paper Instruments' reported DiligenceBench gain does not appear under fixed pinned context, pointing to agent-harness/search behavior rather than single-pass grounded synthesis. |
| **Any guardrail (`G-API`, `G1`, `G2`) fails** | **Guardrail Failed — Gain Not Clean:** Reported transparently with failure diagnosis; no confirmatory promotion claim made. |
