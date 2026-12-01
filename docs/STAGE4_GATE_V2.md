# Stage 4b & 4c: DeBERTa-v3 NLI Sensitivity & Calibrated Gate v2 (`diligence-gate`)

**Status:** Calibrated offline (`$0 API`) on spent Stage 3 proposals (`data/splits/test.jsonl`, `N = 79` paired tasks, `2,119` claims). **`data/splits/reserve.jsonl` (`N = 55`) remains completely untouched and sealed** for prospective confirmation under `PREREG_V2.md`.

---

## 1. Phase 4b — Exploratory DeBERTa-v3 NLI Replay (`cross-encoder/nli-deberta-v3-base`)

Every Stage 3 claim (`2,119` total: `1,450` `extracted`, `669` `derived`) was scored on an NVIDIA RTX 4070 (`cuda`, `bf16`) against both **exact cited quotes** (`quote_ent`, `quote_con`) and **quotes + full cited chunk windows** (`full_ent`, `full_con`), cached at [`data/runs/stage4_gate_v2/stage3_nli_scores.json`](../data/runs/stage4_gate_v2/stage3_nli_scores.json).

### Empirical Negative Finding: Off-the-Shelf MNLI DeBERTa Fails on SEC Filings

| Claim Subset | `n` | Mean `quote_ent` | `quote_ent ≥ 0.5` | Mean `quote_con` | `quote_con ≥ 0.8` | Mean `full_ent` | Mean `full_con` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| All `extracted` claims | `1,450` | `0.301` | `29.7%` | `0.121` | `9.7%` | `0.448` | `0.700` |
| All `derived` claims | `669` | `0.065` | `5.4%` | `0.219` | `17.9%` | `0.242` | `0.665` |
| Stage 3 Audit: `true_ungrounded` | `7` | `0.143` | `14.3%` (`1/7`) | `0.264` | `28.6%` (`2/7`) | `0.139` | `0.478` |
| Stage 3 Audit: `false_alarm` *(valid)* | `23` | `0.053` | `4.3%` (`1/23`) | `0.333` | `30.4%` (`7/23`) | `0.181` | `0.684` |

**Root causes of NLI collapse (`71–100%` task abstention across all NLI configurations):**
1. **Windowed contradiction poison (`full_con = 0.700` vs `quote_con = 0.121`):** Taking `max_contradiction` over 16 sentence windows of a dense SEC chunk compares a 2022 claim against 2021 rows or adjacent segments, generating pervasive false contradictions.
2. **Domain & format mismatch even on exact quotes:** General-domain MNLI NLI cannot verify pipe-delimited SEC tables (`| $ | 172,337 |`), thousands↔millions unit conversions (`$40,000` thousand → `$40M`, scored `con = 0.999`), first-person SEC pronoun shifts (`"We"` → `"CVR Energy"`, scored `con = 0.997`), or multi-step financial arithmetic (`quote_ent ≥ 0.5` on only `5.4%` of valid derived claims).
3. **Validation of Stage 2 registration choice:** Locking `skip_nli=True` in `PREREG.md` prevented a catastrophic `98.7% / 95.0%` abstention collapse.

**Design consequence:** Gate v2 defaults to **purely deterministic provenance + safe AST verification (`nli_mode="off"`)**.

---

## 2. Phase 4c — Gate v2 Architecture (`src/diligence_gate/gate_v2.py`)

Keeping Stage 3's v1 gate (`gate.py`) frozen for bit-for-bit reproducibility, [`gate_v2.py`](../src/diligence_gate/gate_v2.py) fixes all 6 false-alarm root causes from Stage 3's 30-claim `G2` audit while hardening arithmetic provenance:

1. **iXBRL whitespace-only anchors admitted (`EXACT` vs `WHITESPACE_ONLY` still logged separately):** eliminates iXBRL inline-newline false alarms while hard-denying `ANCHOR_NOT_FOUND` and `CHUNK_UNKNOWN`.
2. **Regex & tokenizer bug fixes:** negative lookbehind `(?<![.\d])` on `PERIOD_SHORTHAND_V2_RE` (fixes `$672.9M` → `672`), SEC form/section label stripping (`10-Ks`, `10-Qs`, `ASC`, `Item`, `Note`, `Level`, `Rule`), `MM/DD/YY` numeric-date matching against spelled-out chunk dates, spelled-out small numbers (`"eight"` → `8`), and table em-dash zero grounding (`—` → `0`, strictly zero-only so scaled nonzero values never match `0.0`).
3. **Unit-aware precision-bounded numeric equivalence:** matches thousands↔millions↔billions on both `extracted` and `derived` claims using half-ULP displayed-decimal rounding tolerance (`±0.055` for 1-decimal figures like `18.7` vs `18,738`).
4. **Sequential derivation DAG + AST literal grounding:** feeds verified outputs forward to downstream steps, traces intermediate AST `BinOp` values (`254 + 651 + 901 = 1,806`), checks numeric literals embedded directly in `formula` (closing the formula-literal bypass), recognizes exact cited table-row sums, allows structural calendar constants (`2, 4, 12, 100, 365`) only when paired with grounded financial operands, and applies 1-decimal half-ULP rounding (`0.055`) to percentage derivations.
5. **Entity, acronym, hyphen, and table-header year recovery:** dynamic initialism matching against cited chunks (`CFA` ↔ `Commercial, Financial and Agricultural`, `PFT` ↔ `Process Flow Technologies`), hyphenated compound decomposition (`COVID-downgraded`, `Board-authorized`), expanded financial vocab & English sentence openers, same-doc filing-year header recovery (exact 4-digit year match only, never unit-scaled), and prompt-entity exemption for explicit data-gap/absence claims.

---

## 3. Offline Ablation Table on Frozen Stage 3 Proposals (`N = 79` Paired, `$0 API`)

From [`data/runs/stage4_gate_v2/ablation_summary.json`](../data/runs/stage4_gate_v2/ablation_summary.json) (10,000-resample paired permutation & bootstrap, `seed = 42`):

| Gate Configuration | `glm_base` Surv | `ultramarine` Surv | Delta (`B − A`) | Two-Sided `p` | `glm_base` Abstain | `ultramarine` Abstain | Stage 3 `TU` Caught | Stage 3 `FA` Remaining |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v1_det` *(Stage 3 frozen)* | `63.6%` | `60.5%` | `−3.11 pp` | `0.1900` | `25.3%` | `28.7%` | `7/7` | `23/23` |
| `v1_nli_0.50` *(4b baseline)* | `15.7%` | `16.7%` | `+1.02 pp` | `0.5248` | `98.7%` | `95.0%` | `7/7` | `23/23` |
| **`v2_det` *(Gate v2 deterministic)*** | **`90.1%`** | **`85.8%`** | **`−4.28 pp`** | **`0.0280`** | **`0.0%`** | **`3.8%`** | **`7/7`** | **`1/23`** |
| `v2_nli_contra_0.70` | `31.3%` | `29.9%` | `−1.42 pp` | `0.3919` | `77.2%` | `77.5%` | `7/7` | `16/23` |
| `v2_nli_contra_0.85` | `34.2%` | `33.1%` | `−1.13 pp` | `0.5023` | `73.4%` | `71.2%` | `7/7` | `15/23` |
| `v2_nli_hybrid_e0.30_c0.70` | `19.5%` | `19.3%` | `−0.18 pp` | `0.9121` | `91.1%` | `90.0%` | `7/7` | `18/23` |
| `v2_nli_hybrid_e0.50_c0.70` | `18.6%` | `18.3%` | `−0.29 pp` | `0.8384` | `92.4%` | `91.2%` | `7/7` | `18/23` |
| `v2_nli_strict_e0.50_c0.70` | `10.5%` | `11.6%` | `+1.07 pp` | `0.3855` | `97.5%` | `100.0%` | `7/7` | `21/23` |

---

## 4. Out-of-Sample `G2b` Precision Audit (`seed = 9999`, Unseen 30-Claim Denied Sample)

To verify Gate v2 precision without overfitting to the original 30-claim Stage 3 audit, a fresh unseen 30-claim sample (`15` per arm from the `97` `glm_base` and `150` `ultramarine` claims denied by `v2_det`) was drawn ([`unseen_denied_sample_30_seed9999.json`](../data/runs/stage4_gate_v2/unseen_denied_sample_30_seed9999.json)):

| Arm (`15` Unseen Denied Claims) | `true_ungrounded` | `false_alarm` | Gate v2 Precision | False-Alarm Rate | Dominant True-Ungrounded Catches |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`glm_base`** (`97/1,010` denied) | `13/15` | `2/15` (`E&Y`, `9080`) | `86.7%` | `13.3%` | Missing cross-chunk operands/figures, `ANCHOR_NOT_FOUND`, `CHUNK_UNKNOWN`, real `$10M` arithmetic error (`266,730 − 153,065 = 113,665 ≠ 103,665`) |
| **`ultramarine`** (`150/1,109` denied) | `13/15` | `2/15` (`FY2024/23/22`, `ICFR`) | `86.7%` | `13.3%` | `6` `ANCHOR_NOT_FOUND` / `CHUNK_UNKNOWN`, `7` missing cross-chunk operands/figures |
| **Combined (`N = 30`)** | **`26/30`** | **`4/30`** | **`86.7%`** *(Wilson 95% CI `[70.3%, 94.7%]`)* | **`13.3%`** *(bar `≤ 20.0%`)* | **PASSES `G2b` precision bar (`76.7%` → `13.3%` FA)** |

---

## 5. `G1b` Factual-Retention Verification (`stage4_gate_v2_replay`, `N = 79` Paired)

Replaying Gate v2 (`--gate-version v2 --skip-nli --cache-only`) on the cached Stage 3 proposals and grading Gate v2's `gated_answer` with `gemini-3.8-flash` (`143` new gated calls; `159/159` raw grades and `16/159` gated grades hit cache; [`data/runs/stage4_gate_v2_replay/report.txt`](../data/runs/stage4_gate_v2_replay/report.txt)) directly tests `G1` end-to-end:

| Metric (`N = 79` Paired) | Stage 3 (`v1_det`) | Stage 4 (`v2_det`) | Guardrail / Takeaway |
| :--- | :---: | :---: | :--- |
| **`G1a` Abstention** (`≤ 25%`) | `25.3%` / `28.7%` (FAIL) | **`0.0%` / `3.8%`** | **PASS** (both arms) |
| **`G1b` Non-Abstained `factual-accuracy` Retention** (`≥ 75%`) | `62.5%` / `65.0%` (FAIL) | **`86.3%` / `77.8%`** | **PASS** (`glm_base` retains `+8.5 pp` more than `ultramarine`) |
| **`factual-accuracy` RAW → GATED** | `+3.51 pp` → `−0.53 pp` | `+3.51 pp` → **`−0.28 pp`** | **RL's `+3.51 pp` raw factual lift disappears under verified gating** (`0.2709` vs `0.2682`, CI `[−1.97, +1.41]`) |
| **`analytical-reasoning` RAW → GATED** | `0.250/0.265` → `0.001/0.005` | `0.250/0.265` → **`0.013/0.018`** | **Reconstruction tax persists** (atomic-claim concatenation drops narrative synthesis) |
| **`risk-awareness` RAW → GATED** | `0.207/0.244` → `−0.013/−0.008` | `0.207/0.244` → **`−0.009/−0.005`** | **Reconstruction tax persists** (requires in-place narrative redaction, not `" ".join(claims)`) |
| **Arith-Aware Survival (`H3`)** | `63.6%` vs `60.5%` (`−3.11 pp`, `p = 0.190`) | **`90.1%` vs `85.8%`** (`−4.28 pp`) | Unadjusted `p = 0.0280`, Holm `adj_p = 0.0560`, 95% CI `[−8.02, −0.61]` pp |

---

## 6. Gate v2.1 In-Place Narrative Redaction (`--reconstruct redact`, 20-Task Spot-Check)

To solve the remaining atomic-concatenation reconstruction tax (`analytical-reasoning ~0.015`, `risk-awareness < 0`) without changing `SYSTEM_PROMPT`, Gate v2.1 (`gate_v2.py::reconstruct_redacted_answer`) applies a deterministic 2-pass sentence redactor to `proposal.answer`:
- **Pass 1 (Denied-Claim Suppression):** Removes sentences carrying ungrounded figures/entities (absent from the admitted-only envelope) or dominant lexical overlap with a denied claim.
- **Pass 2 (Anti-Smuggling Provenance Guard):** Verifies every surviving prose sentence against the admitted-only evidence envelope (`admitted_claims + admitted_cited_chunks + admitted_derivations`), blocking `61` smuggled prose numbers on `glm_base` and `101` on `ultramarine` (`1.66×` higher) across all `159` cached Stage 3 proposals (`82.6%` / `78.1%` sentences kept, `0` concat fallbacks).

**Seeded 20-Task Gemini Spot-Check on Spent `test.jsonl` (`seed = 42`, `40` calls, [`data/runs/stage4_gate_v2_1_redact/spotcheck_20.json`](../data/runs/stage4_gate_v2_1_redact/spotcheck_20.json)):**

| Metric (`N = 20` paired) | Arm | Raw | Gate v2.0 (`concat`) | Gate v2.1 (`redact`) | v2.1 vs. v2.0 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Overall Normalized Rubric** | `glm_base` / `ultramarine` | `0.2654` / `0.3022` | `0.1217` / `0.1347` | **`0.2125` / `0.2199`** | **`+9.08` / `+8.52 pp`** |
| **`factual-accuracy` (`G1b` ret.)** | `glm_base` / `ultramarine` | `0.2908` / `0.3328` | `0.2205` (`75.8%`) / `0.2445` (`73.5%`) | **`0.2551` (`87.7%`) / `0.2488` (`74.8%`)** | **`+11.9` / `+1.3 pp` ret.** |
| **`analytical-reasoning`** | `glm_base` / `ultramarine` | `0.2674` / `0.2833` | `0.0073` / `0.0024` | **`0.1967` / `0.2480`** | **`27×` / `103×` recovery** |
| **`risk-awareness`** | `glm_base` / `ultramarine` | `0.1542` / `0.1958` | `−0.0331` / `−0.0405` | **`+0.0792` / `+0.0675`** | **Both swing positive (`+11 pp`)** |
| **Active Errors (`neg` criteria)** | `glm_base` / `ultramarine` | `5` / `5` | `6` / `10` | **`6` / `6`** | **Cuts RL penalties `10 → 6`** |
| **Delta (`B − A`) Overall / Factual** | `B − A` | `+3.68` / `+4.20 pp` | `+1.30` / `+2.40 pp` | **`+0.74` / `−0.63 pp`** | **RL factual lead vanishes under verified gating** |

---

## 7. Exploratory Interpretation & Next Step (`reserve.jsonl`, `N = 55`)

- Removing lexical false-alarm noise lifts `G1a` abstention from `25.3% / 28.7%` to **`0.0% / 3.8%`** and `G2b` precision from `23.3%` to **`86.7%`** (unseen sample), while **unmasking a `−4.28 pp` grounding survival deficit on `Ultramarine-1-Flash`** (`85.8%` vs. `90.1%`, paired permutation `p = 0.0280`) driven by higher `ANCHOR_NOT_FOUND` (`38` vs `17`), `CHUNK_UNKNOWN` (`6` vs `2`), and cross-chunk operand omissions (`150` vs `97` total denied claims).
- **Discipline reminder:** Because `test.jsonl` (`N = 80`) was used to diagnose and calibrate Gate v2, this `−4.28 pp` (`p = 0.0280`) result is **exploratory**. Any confirmatory claim requires locking Gate v2 in `study/PREREG_V2.md` and running prospectively on the sealed `data/splits/reserve.jsonl` (`N = 55`) split.
