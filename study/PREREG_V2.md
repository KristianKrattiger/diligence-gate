# PREREG V2: Prospective Confirmation of the Non-Verifiable Rubric RL Grounding Tradeoff Under Calibrated Deterministic Verification (`diligence-gate`)

**STATUS:** `REGISTERED (2026-12-01)`  
This registration is **binding** from the commit `study: PREREG_V2 registration` (locking Gate v2.1 commit `361ac95`, `reconstruct_mode = "redact"`, and standalone `G2a` pass-2 re-grading). **Zero reserve tasks have been pinned, inspected, or sent to any model prior to registration.**

**Immutable Reserve Split Provenance (Sealed Since `2618816`):**
- Split file: `data/splits/reserve.jsonl` (`N = 55` tasks)
- SHA-256: `4467621256119a30b6a8574dd24891dfb1e15ea0124ab2f9dcaee9b390305cd3` (locked in [`data/splits/TEST_MANIFEST.json`](../data/splits/TEST_MANIFEST.json) from Stage 2 registration commit `df2d16ce6ab02a0051a13e66282432afc0b897a7`)
- Permanently excluded spent splits: `data/splits/dev.jsonl` (`N = 15`, Stage 1) and `data/splits/test.jsonl` (`N = 80`, Stage 3 + Stage 4 Gate v2 calibration).
- **Zero reserve tasks have been pinned, read, inspected, or sent to any model or judge.**

---

## 0. Why a Prospective V2 Confirmation Is Required

Stage 3 (`study/PREREG.md`, `N = 79` paired tasks on `test.jsonl`, commit `6ebf24d`) established a confirmatory raw rubric lift for `Ultramarine-1-Flash` over base `GLM-5.3-Flash` (`+3.13 pp`, `adj_p = 0.0021`, `−17.4%` reasoning tokens), but stamped **`GUARDRAIL FAILED — GAIN NOT CLEAN`** because v1's deterministic gate failed both `G1` (`25.3%/28.7%` abstention; `62.5%/65.0%` factual retention) and `G2b` (`76.7%` false alarms across 30 audited denied claims).

Stage 4 (commit `420c75a`) diagnosed and calibrated **Gate v2** (`src/diligence_gate/gate_v2.py`) offline on spent `test.jsonl`:
- **Phase 4b (DeBERTa-v3 NLI replay, `$0` GPU):** Off-the-shelf `cross-encoder/nli-deberta-v3-base` collapsed into `71–100%` abstention across all configurations due to cross-year SEC table false contradictions (`full_con = 0.700`), unit scaling (`con = 0.999`), and derived math (`quote_ent ≥ 0.5` on `5.4%`). Gate v2 therefore locks **`nli_mode="off"`** (purely deterministic).
- **Phase 4c (Gate v2 calibration + `G1b` verification on spent `test.jsonl`, `N = 79`):**
  - `G1a` abstention: `0.0%` (`glm_base`) / `3.8%` (`ultramarine`) — **PASS** (`≤ 25%`)
  - `G1b` non-abstained `factual-accuracy` retention: **`86.3%`** (`glm_base`) / **`77.8%`** (`ultramarine`) — **PASS** (`≥ 75%`)
  - `G2b` out-of-sample 30-claim audit (`seed = 9999`): **`13.3%` false alarms (`86.7%` precision)** — **PASS** (`≤ 20%`)
  - **Exploratory discoveries requiring prospective confirmation:**
    1. **Grounding survival deficit:** `Ultramarine-1-Flash` fell `−4.28 pp` below `GLM-5.3-Flash` (`85.83%` vs. `90.11%`, paired permutation two-sided `p = 0.0280`, 95% CI `[−8.02, −0.61]` pp; `150` vs. `97` denied claims).
    2. **Factual-accuracy attenuation under gating:** `Ultramarine`'s `+3.51 pp` raw `factual-accuracy` lead (`0.3491` vs. `0.3140`) disappeared under Gate v2 (`0.2682` vs. `0.2709`, `diff = −0.28 pp`, CI `[−1.97, +1.41]`), yielding a **difference-in-differences attenuation of `+3.78 pp`** (`t = +3.32`, `Cohen's d_z = 0.374`).

Because `test.jsonl` was used to calibrate Gate v2, both findings above are **strictly exploratory**. This `PREREG_V2` tests them prospectively on the sealed `N = 55` `reserve.jsonl` split.

---

## 1. Locked Pre-Registration Decisions (Approved & Verified on Spent `test.jsonl`)

- [x] **Decision 1 — Gate Reconstruction Mode: Gate v2.1 (`reconstruct="redact"`)**
  - Verified on spent `test.jsonl` via `23/23` unit tests (including zero-smuggling invariant), `$0` offline audit across all `159` proposals (`82.6%` / `78.1%` sentences kept; `61` / `101` smuggled prose numbers blocked; `0` concat fallbacks), and a seeded 20-task Gemini spot-check (`seed = 42`, `data/runs/stage4_gate_v2_1_redact/spotcheck_20.json`):
    - **Overall rubric:** `0.1217/0.1347` (`v2.0`) → **`0.2125/0.2199`** (`v2.1`, `80.1% / 72.8%` of raw).
    - **`factual-accuracy` (`G1b`):** **`87.7%`** (`glm_base`, vs `75.8%` on `v2.0`) and **`74.8%`** (`ultramarine`, vs `73.5%` on `v2.0` on this 20-task slice; full `N = 79` `v2.0` was `77.8%`).
    - **`analytical-reasoning`:** `0.0073/0.0024` (`v2.0`) → **`0.1967/0.2480`** (`v2.1`, `73.6% / 87.5%` of raw).
    - **`risk-awareness`:** `−0.0331/−0.0405` (`v2.0`) → **`+0.0792/+0.0675`** (`v2.1`).
    - **Active errors:** `raw = 5/5` → `v2.0 = 6/10` → **`v2.1 = 6/6`** (cuts RL active errors `10 → 6`).
    - **Paired delta (`B − A`):** raw `+3.68` overall / `+4.20 pp` factual → `v2.1` `+0.74` overall / **`−0.63 pp` factual**.
- [x] **Decision 2 — `G2a` Pass-2 Judge Stability Re-Grade: Full Standalone (`+$0.95`, 40 calls)**
  - Re-grade 20 seeded reserve tasks (`40` raw answers across both arms, `seed = 42`, `cache_namespace = "g2_pass2_reserve"`) natively under `gemini-3.8-flash` to verify `κ ≥ 0.80` on `reserve.jsonl` without carrying over Stage 3's `κ`.

---

## 2. Confirmatory Primary Hypotheses & `N = 55` Power Analysis

Let arm `A = glm_base` (`accounts/fireworks/models/glm-5p3-flash`) and arm `B = ultramarine` (`ultramarine-1-flash`) evaluated on identical pinned SEC EDGAR excerpts (`top_k = 40`) from `data/splits/reserve.jsonl` (`N = 55`).

All three primary hypotheses are **family-wise error controlled via Holm-Bonferroni at α = 0.05** using 10,000-resample paired sign-flip permutation tests and paired bootstrap 95% CIs (`seed = 42`):

| ID | Confirmatory Hypothesis | Direction | Stage 3/4 Observed (`N = 79`) | Observed `d_z` | Projected `N = 55` Power (α = .05 / α/2 / α/3) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`H1_v2`** | **Overall Raw Rubric Lift Replication:** Mean normalized DiligenceBench raw rubric score (`B > A`) | One-sided `B > A` | `+3.13 pp` (`sd = 0.0823`) | `0.380` | **`88.0%`** / `80.5%` / `75.5%` |
| **`H2_v2`** | **Factual-Accuracy Attenuation Under Deterministic Gating (DiD):** Gating shrinks RL's `factual-accuracy` advantage relative to base: `(B_raw − A_raw) − (B_gated − A_gated) > 0` | One-sided `> 0` | `+3.78 pp` (`sd = 0.1013`) | `0.374` | **`87.0%`** / `79.1%` / `74.0%` |
| **`H3_v2`** | **Gate v2 Grounding Survival Deficit:** Mean task-level Gate v2 `arith_aware_survival_rate` is lower for RL than base (`B < A`) | One-sided `B < A` | `−4.28 pp` (`sd = 0.1682`) | `0.254` | **`59.6%`** / `47.1%` / `40.5%` *(moderately powered)* |

> **Explicit Power Disclosure (`H3_v2`):** Because per-task survival variance (`sd = 16.8 pp`) is wider than rubric variance, `N = 55` provides **`~60%` power** at α = 0.05 for `H3_v2` alone (vs. **`87–88%` power** for `H1_v2` and `H2_v2`). A null on `H3_v2` with a point estimate near `−3` to `−5 pp` will be interpreted alongside its 95% CI and pooled claim-level odds ratio (registered secondary endpoint §5.1), never misread as proof of parity.

### Registered Verdict Decision Rule
1. If **any hard guardrail (`G-API`, `G1`, `G2`) fails** → **`GUARDRAIL FAILED — RESULT NOT CLEAN`** (all numbers still reported verbatim).
2. If **all hard guardrails pass**:
   - `H1_v2` sig (`B > A`) AND (`H2_v2` sig OR `H3_v2` sig) → **`CONFIRMED GROUNDING TRADEOFF`** (non-verifiable rubric RL lifts raw quality while incurring a statistically significant deterministic grounding tax).
   - `H1_v2` sig (`B > A`) AND neither `H2_v2` nor `H3_v2` sig (with narrow CIs excluding `> 3 pp` erosion) → **`CLEAN RL LIFT WITHOUT GROUNDING TAX`**.
   - `H1_v2` null AND (`H2_v2` sig OR `H3_v2` sig) → **`GROUNDING TAX WITHOUT REPLICATED RAW LIFT`**.
   - Otherwise → **`INCONCLUSIVE / NULL`**.

---

## 3. Frozen Configuration (Locked at Registration Commit)

| Component | Frozen Setting |
| :--- | :--- |
| **Split** | `data/splits/reserve.jsonl` (`N = 55`, SHA-256 `4467621256119a30b6a8574dd24891dfb1e15ea0124ab2f9dcaee9b390305cd3`) |
| **Minimum Paired Floor** | **N ≥ 45** paired tasks with pinned filings and parseable outputs on both arms (`~82%` of 55; halts with `CORPUS_PIN_BLOCKED` if `< 45`) |
| **Arm A (`glm_base`)** | Fireworks AI (`https://api.fireworks.ai/inference/v1`), `accounts/fireworks/models/glm-5p3-flash` (native FP8) |
| **Arm B (`ultramarine`)** | Paper Instruments (`https://api.paperinstruments.com/v1`), `ultramarine-1-flash` (native FP8) |
| **Prompt & Sampling** | Exact Stage 3 `SYSTEM_PROMPT`, `temperature = 0.0`, `seed = 42`, `max_tokens = 32768`, `reasoning_effort = "high"`, `response_format = {"type": "json_object"}`, `logprobs = True`, `top_logprobs = 5` |
| **Retrieval** | Deterministic BM25 (`sec_pin.py::retrieve_top_chunks`), `top_k = 40`, `pin_first_per_doc = True` |
| **Gate** | `gate_v2.py::verify_response_v2`, `nli_mode = "off"`, `phi_abstain = 0.50`, **`reconstruct_mode = "redact"`** (Gate v2.1 2-pass deterministic in-place narrative redaction) |
| **Judge** | Google AI Studio `gemini-3.8-flash`, `temperature = 0.0`, structured binary `MET`/`UNMET` schema (`judge.py`) |
| **SEC Pinning Discipline** | `diligence-gate pin --split data/splits/reserve.jsonl --max-docs 2`; factual SEC CIK lookup only (zero rubric inspection) logged in `data/splits/RESERVE_CORPUS_AUDIT.json` |

---

## 4. Hard Guardrails (Blocking Clean Verdict)

1. **`G-API` (Schema & Parity Integrity):**
   - `≥ 95.0%` parseable structured outputs on each arm, `≤ 5.0 pp` absolute parse-rate difference, `0` degraded requests, and `N ≥ 45` paired tasks.
2. **`G1` (Anti-Latch Coverage & Factual Retention):**
   - `G1a`: Abstention rate (`arith_aware_survival_rate < 0.50`) **`≤ 25.0%`** on each arm.
   - `G1b`: Non-abstained `gated_answer` retains **`≥ 75.0%`** of raw `factual-accuracy` rubric score on each arm.
   - *(If Gate v2.1 `redact` is locked in Decision 1, add `G1c` secondary diagnostic: overall rubric retention ratio and `analytical-reasoning` / `risk-awareness` retention, plus zero ungrounded numeric leaks outside the admitted evidence envelope.)*
3. **`G2` (Judge Stability & Gate Precision):**
   - `G2a`: Standalone pass-2 re-grade of **20 seeded reserve tasks** (`40` raw answers, `seed = 42`) under `gemini-3.8-flash` (`bypass_cache = True`): require criterion-level Cohen's **`κ ≥ 0.80`**.
   - `G2b`: Blinded manual audit of **30 randomly sampled denied claims** (`15/arm`, or all denied claims on an arm if `< 15`) from the reserve run: empirical false-alarm rate **`≤ 20.0%`** (gate precision `≥ 80.0%`), with Wilson 95% CI reported.

---

## 5. Registered Secondary & Diagnostic Endpoints (Non-Decisive)

1. **Claim-level grounding odds ratio:** Pooled `denied / total` claims per arm (Fisher exact `p` and cluster-aware summary) + denial-code breakdown (`ANCHOR_NOT_FOUND`, `CHUNK_UNKNOWN`, `UNGROUNDED_TERM`, `ARITHMETIC_MISMATCH`).
2. **Gated vs. raw rubric sections:** `factual-accuracy`, `analytical-reasoning`, `risk-awareness`, and overall normalized rubric (paired raw AND gated deltas with 95% bootstrap CIs).
3. **Byte-offset quote anchor taxonomy:** `EXACT`, `WHITESPACE_ONLY`, `NOT_FOUND`, `CHUNK_UNKNOWN` per arm.
4. **Active-error suppression:** Negative-weight active-error criteria triggered on `raw` vs. `gated` answers per arm.
5. **Efficiency & confidence diagnostics:** Mean `reasoning_tokens`, `completion_tokens`, wall-clock latency (`elapsed_ms`), and Spearman correlation between `mean_logprob` and Gate v2 survival.

---

## 6. Projected Budget & Execution Order (Post-Registration Only)

| Step | API Calls | Est. Cost |
| :--- | :---: | :---: |
| 1. `pin` SEC EDGAR filings (`reserve.jsonl`, `N = 55`) | `55` SEC tasks | `$0.00` |
| 2. `run` both arms + Gate v2 (`--strict-prereg`) | `110` proposer calls (`55` Fireworks + `55` Paper Instruments) | `~$0.80` |
| 3. `grade` raw + gated via `gemini-3.8-flash` | `220` judge calls | `~$5.25` |
| 4. Optional `g2-regrade` (Decision 2) | `40` judge calls | `~$0.95` |
| 5. Manual `G2b` 30-claim audit + frozen `report` | `0` | `$0.00` |
| **Total** | **`330–370`** | **`~$6.05–$7.00`** |

---

## 7. Scope Discipline (*Shows / Does Not Show*)

- **Shows (if clean):** Whether non-verifiable rubric RL (`Ultramarine-1-Flash`) preserves or erodes deterministic SEC source grounding and verified factual accuracy relative to base `GLM-5.3-Flash` under identical pinned excerpts on a strictly unseen `N = 55` prospective split.
- **Does *not* show:**
  - Causality of specific LoRA weight subspaces (`kv_b_proj`, `g_b_proj`, vs. routed experts — requires inference-time selective-LoRA ablation).
  - End-to-end multi-turn agent search performance (Feather harness vs. single-pass pinned BM25).
  - Elimination of the Fireworks vs. Paper Instruments FP8 serving-stack confound (explicitly retained as a known limitation, identical to Stage 3 §8).
