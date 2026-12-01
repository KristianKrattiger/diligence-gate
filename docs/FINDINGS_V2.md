# Findings V2: Prospective `PREREG_V2` Confirmation on Sealed Reserve Split (`N = 55`) & Full Study Synthesis (`diligence-gate`)

**Registered Study:** [`study/PREREG_V2.md`](../study/PREREG_V2.md) (`STATUS: REGISTERED (2026-12-01)`, binding commit `7492d5f`)  
**Frozen Verdict:** **`GUARDRAIL FAILED — RESULT NOT CLEAN`**  
**Analyzable Paired Split:** `N = 55` of `55` sealed DiligenceBench reserve tasks (`data/splits/reserve.jsonl`, SHA-256 `4467621256119a30b6a8574dd24891dfb1e15ea0124ab2f9dcaee9b390305cd3`; `dev.jsonl` `N = 15` and `test.jsonl` `N = 80` permanently excluded)  
**Locked Gate:** Gate v2.1 (`--gate-version v2 --reconstruct redact --skip-nli`, commit `361ac95`)

> **Reading discipline:** Sections 1–3 report **preregistered confirmatory results, hard guardrails, and secondary endpoints** verbatim from [`data/runs/stage5_reserve_confirmatory/prereg_v2_report.txt`](../data/runs/stage5_reserve_confirmatory/prereg_v2_report.txt) and [`prereg_v2_report.json`](../data/runs/stage5_reserve_confirmatory/prereg_v2_report.json). Section 4 reports **explicitly exploratory** cross-split comparisons (`test.jsonl` vs. `reserve.jsonl`), a pooled `N = 134` meta-summary, and the out-of-sample deterministic gate-drift post-mortem. Section 5 states what the full 5-stage study **shows** and **does not show**.

---

## 0. Immutable Stage 5 Provenance Chain

| Milestone | Commit SHA | Artifact |
| :--- | :---: | :--- |
| Stage 4a–4c calibration & LoRA forensics | `420c75a` | `docs/STAGE4_GATE_V2.md`, `docs/STAGE4_LORA_FORENSICS.md`, `stage4_gate_v2_replay` |
| Gate v2.1 2-pass narrative redaction + spot-check | `361ac95` | `src/diligence_gate/gate_v2.py` (`reconstruct_mode="redact"`), `spotcheck_20.json` |
| **Stage 5 binding registration** | **`7492d5f`** | `study/PREREG_V2.md` (`STATUS: REGISTERED (2026-12-01)`) |
| Frozen pinned `N = 55` reserve SEC corpus | `ef48cb9` | `55/55` (`100.0%`) pinned manifests, `data/splits/RESERVE_CORPUS_AUDIT.json` |

---

## 1. Confirmatory Primary Hypotheses (`PREREG_V2.md` §2, Holm-Bonferroni `α = 0.05`)

Paired `N = 55` unseen reserve tasks (`55/55` parsed on both arms; `0` errors), 10,000-resample paired sign-flip permutation tests and paired bootstrap 95% CIs (`seed = 42`):

| Hypothesis | Direction | `glm_base` (A) | `ultramarine` (B) | Delta (`B − A`) | 95% Bootstrap CI | Raw `p` | Holm `adj_p` | Confirmatory Result |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`H1_v2` Overall raw rubric** | `B > A` | `0.2890` | `0.3091` | `+0.0201` | `[-0.0065, +0.0455]` | `0.0692` | `0.2076` | **Null** |
| **`H2_v2` Factual gating DiD** | `dropB > dropA` | `0.0961` | `0.0862` | `-0.0099` | `[-0.0451, +0.0261]` | `0.7026` | `0.7026` | **Null** |
| **`H3_v2` Gate v2.1 survival** | `B < A` | `0.8500` | `0.8324` | `-0.0176` | `[-0.0528, +0.0148]` | `0.1585` | `0.3170` | **Null** |

---

## 2. Hard Guardrails (`PREREG_V2.md` §4)

| Guardrail | Bar | Measured Outcome (`N = 55`) | Status |
| :--- | :--- | :--- | :---: |
| **`G-API`** (Schema & Parity) | `≥ 95%` parsed per arm, `≤ 5 pp` gap, `N ≥ 45` paired | **`glm_base = 100.0%` (`55/55`)**, **`ultramarine = 100.0%` (`55/55`)**, `gap = 0.0%`, `0` degraded requests | **PASS** |
| **`G1`** (Anti-Latch Coverage) | Abstain `≤ 25.0%` & non-abstained `factual-accuracy` ret. `≥ 75.0%` per arm | Abstain: `glm_base = 1.8%` (`1/55`), `ultramarine = 5.5%` (`3/55`) (**PASS**). Factual retention: `glm_base = 71.1%` (**FAIL**, `−3.9 pp`), `ultramarine = 76.4%` (**PASS**). Overall retention: `69.7%` / `73.9%` | **FAIL** |
| **`G2a`** (Standalone Judge Stability) | Criterion-level Cohen's `κ ≥ 0.80` on 20 seeded reserve tasks (`40` raw answers) | **Cohen's `κ = 0.9399`** across `1,422` paired criteria (`data/runs/stage5_reserve_confirmatory/g2_regrade.json`) | **PASS** |
| **`G2b`** (Manual Denied Audit) | False-alarm rate `≤ 20.0%` across 30 sampled denied claims (`15/arm`) | **`46.7%` false alarms (`14/30`)**, gate precision **`53.3%`** (Wilson 95% CI `[36.1%, 69.8%]`; `glm_base = 9/15` TU / `6/15` FA, `ultramarine = 7/15` TU / `8/15` FA; `40.0%` FA if penalizing 2 borderline `extracted`-vs-`derived` schema omissions) | **FAIL** |

Because **`G1`** (`glm_base` `71.1% < 75.0%`) and **`G2b`** (`46.7% > 20.0%` FA) failed on the unseen split, the registered verdict is stamped **`GUARDRAIL FAILED — RESULT NOT CLEAN`**.

---

## 3. Registered Secondary & Diagnostic Endpoints (`PREREG_V2.md` §5)

1. **Overall & Section-Level Gated Rubric (Gate v2.1 `redact`, `N = 55` paired):**
   - **Overall GATED rubric:** `glm_base = 0.2014` vs. `ultramarine = 0.2227` (**`+2.13 pp`**, 95% CI `[−1.23, +5.17]`) — preserving the `+2.01 pp` raw delta under narrative redaction.
   - **`factual-accuracy`:** RAW `0.3330 → 0.3398` (`+0.68 pp`, CI `[−2.23, +3.39]`) | GATED `0.2369 → 0.2536` (`+1.67 pp`, CI `[−2.35, +5.22]`).
   - **`analytical-reasoning`:** RAW `0.2681 → 0.2960` (`+2.79 pp`, CI `[−2.96, +8.55]`) | GATED **`0.1980 → 0.2011`** (`+0.32 pp`, CI `[−4.68, +5.28]`) — Gate v2.1 retained `~70%` of analytical reasoning (vs. `~5%` under v2.0 `concat`).
   - **`risk-awareness`:** RAW `0.1551 → 0.2149` (`+5.98 pp`, CI `[−0.27, +12.13]`) | GATED **`0.0640 → 0.1414`** (**`+7.74 pp`**, 95% CI **`[+1.27, +14.30]`** — positive and CI excluding zero).
2. **Strict Verbatim Survival & Quote Anchoring:**
   - **Strict verbatim survival:** `glm_base = 0.6477` vs. `ultramarine = 0.6070` (**`−4.07 pp`**, 95% CI **`[−7.87, −0.33]`** — excludes zero).
   - **Quote anchors:** `glm_base`: `1,023` `EXACT`, `23` `WHITESPACE_ONLY`, **`23` `NOT_FOUND`**, `0` `CHUNK_UNKNOWN` | `ultramarine`: `1,279` `EXACT`, `36` `WHITESPACE_ONLY`, **`39` `NOT_FOUND`** (`1.70×`), `0` `CHUNK_UNKNOWN`.
   - **Pooled claim denials:** `glm_base = 96/657` (`14.6%`) vs. `ultramarine = 120/771` (`15.6%`), `OR = 1.0772` (Fisher `p = 0.6568`).
3. **Gate v2.1 Redaction & Anti-Smuggling Telemetry:**
   - `glm_base`: `668/869` (`76.9%`) sentences kept (`91` Pass-1 denied, `110` Pass-2 smuggled, **`64`** smuggled numbers blocked); `active_err`: `9 → 16`.
   - `ultramarine`: `896/1,124` (`79.7%`) sentences kept (`82` Pass-1 denied, `146` Pass-2 smuggled, **`84`** smuggled numbers blocked, `1.31×`); `active_err`: `11 → 17`.
4. **Efficiency & Confidence:**
   - Mean reasoning tokens: `2,561.6` (`glm_base`) vs. `2,562.6` (`ultramarine`); mean wall-clock latency: `46.7s` vs. `51.4s` (Stage 3's `−17.4%` reasoning-token reduction did not replicate on `reserve.jsonl`).
   - Spearman correlation (`mean_logprob` vs. survival): `glm_base ρ = +0.129` (`p = 0.348`), `ultramarine ρ = −0.078` (`p = 0.573`) — confirming token confidence cannot substitute for external verification.

---

## 4. Explicitly Exploratory Synthesis: Cross-Split Comparison & Pooled `N = 134` Meta-Summary

### 4.1 Stage 3/4 (`test.jsonl`, `N = 79`) vs. Stage 5 (`reserve.jsonl`, `N = 55`) vs. Exploratory Pooled (`N = 134`)

| Endpoint | Stage 3/4 `test` (`N = 79`) | Stage 5 `reserve` (`N = 55`) | Exploratory Pooled (`N = 134`) | Pooled 95% CI / Two-Sided `p` |
| :--- | :---: | :---: | :---: | :---: |
| **Raw overall rubric (`B − A`)** | `+3.13 pp` (`adj_p = 0.0021`) | `+2.01 pp` (`p = 0.069`) | **`+2.67 pp`** (`0.2831 → 0.3098`) | `[+1.16, +4.18]`, `p = 0.0007` |
| **Raw `factual-accuracy`** | `+3.51 pp` | `+0.68 pp` | **`+2.35 pp`** (`0.3218 → 0.3453`) | `[+0.77, +3.95]`, `p = 0.0034` |
| **Raw `analytical-reasoning`** | `+1.55 pp` | `+2.79 pp` | `+2.06 pp` (`0.2571 → 0.2777`) | `[−1.36, +5.50]`, `p = 0.2499` |
| **Raw `risk-awareness`** | `+3.69 pp` | `+5.98 pp` | **`+4.63 pp`** (`0.1856 → 0.2319`) | `[+1.43, +7.72]`, `p = 0.0044` |
| **Gate v2/v2.1 `arith` survival** | `−4.28 pp` (`p = 0.028`) | `−1.76 pp` (`p = 0.159`) | **`−3.24 pp`** (`0.8801 → 0.8477`) | `[−5.88, −0.67]`, `p = 0.0140` |
| **Gate v2/v2.1 `strict` survival** | `−2.10 pp` | `−4.07 pp` (CI excl. 0) | **`−2.91 pp`** (`0.6537 → 0.6246`) | `[−5.71, −0.03]`, `p = 0.0484` |
| **`NOT_FOUND` quotes (`B` vs `A`)** | `39` vs `17` (`2.29×`) | `39` vs `23` (`1.70×`) | **`78` vs `40`** (`2.38%` vs `1.42%`) | `1.95×` count (`1.68×` rate) |
| **`CHUNK_UNKNOWN` citations** | `13` vs `2` (`6.5×`) | `0` vs `0` | **`13` vs `2`** | `6.5×` |
| **Reasoning tokens (`B − A`)** | `−566` (`−17.4%`) | `+1` (`0.0%`) | `−333` (`−11.2%`) | `[−677, −7]`, `p = 0.0520` |

### 4.2 Why Prospective Testing Caught Out-of-Sample Gate Drift (`13.3% → 46.7%` FA)
On `test.jsonl` (where Gate v2 was calibrated), Gate v2 passed `G2b` on an unseen 30-claim sample at `13.3%` false alarms (`86.7%` precision). When deployed untouched onto **55 brand-new SEC issuers** in `reserve.jsonl`, false alarms rebounded to **`46.7%` (`14/30`)** due to genuinely unseen filing-formatting edge cases:
1. **Quote normalization gaps (`3/14` FA):** mid-sentence HTML page numbers (`property\n99\nand casualty`, `glm_base_01`), Unicode curly vs. straight apostrophes (`BPLP’s` vs `BPLP's`, `ultramarine_06`), and spaces inside parenthesized table negatives (`( 5,470 )` vs `(5,470)`, `ultramarine_07`).
2. **Shorthand & plural gaps (`5/14` FA):** `1H` parsed as `1` (`ultramarine_07`, `ultramarine_12`), `9/30/20` parsed as `20` (`ultramarine_05`), singular `"Nordic Bond"` vs. `"Nordic Bonds"` (`glm_base_06`), and prompt year `"2023"` (`glm_base_12`).
3. **Domain synonyms & openers (`4/14` FA):** `OPEB` (`glm_base_04`), JPMorgan's `"The Firm"` (`ultramarine_01`), `"Deductions"` (`ultramarine_11`), and `TMTG` (`ultramarine_15`, manifest alias was `DWAC`).
4. **Inline arithmetic on `extracted` claims (`2/14` FA) + 1 un-exempted chained delta (`glm_base_08`):** `57.5 − (−171.0) = 228.5` (`glm_base_10`) and `1 − 252/1009 = ~75%` (`ultramarine_14`).

Meanwhile, **`16/30` (`53.3%`)** of denials were **genuine cross-chunk/unverified provenance errors** (`TLANDO`, `$373M` beginning loans, `"Antares"`, `$19.7B` lease debt, `$125M` gross proceeds, `3,413,280` options, `$1,116M` reserve, unverified prompt rates `7.96%`/`8.69%`).

---

## 5. Final Study Boundaries (*Shows / Does Not Show*)

- **Shows (across `N = 79` Stage 3 + `N = 55` Stage 5 + Stage 4a/4b/4c):**
  1. **Intrinsic RL lift without the agent harness:** Non-verifiable rubric RL (`Ultramarine-1-Flash`) delivers a consistent `+2.0` to `+3.1 pp` raw rubric lift on pinned SEC excerpts (`+2.67 pp`, `p = 0.0007` exploratory pooled `N = 134`), led most reliably by **`risk-awareness`** (`+3.69 pp` Stage 3, `+5.98 pp` raw / `+7.74 pp` gated Stage 5, `+4.63 pp` pooled `p = 0.0044`).
  2. **Consistent strict-quoting & prose-smuggling drift (not catastrophic collapse):** Across *both* independent splits, `Ultramarine-1-Flash` exhibited lower strict verbatim survival (`−2.10 pp` test, `−4.07 pp` reserve CI `[−7.87, −0.33]`, `−2.91 pp` pooled `p = 0.048`), `~1.7–2.3×` more `NOT_FOUND` quote anchors (`78` vs `40` pooled), and `1.3–1.7×` more smuggled prose numbers blocked by Gate v2.1 (`185` vs `125` pooled). However, exploratory Stage 4's hypothesis that gating *wipes out* RL's factual lead (`H2_v2`) **did not replicate** on unseen reserve tasks (`−0.99 pp`, `p = 0.70`).
  3. **Verification engineering lessons:** Off-the-shelf MNLI DeBERTa collapses on SEC tables (`71–100%` abstention); in-place narrative redaction (Gate v2.1) solves atomic-concatenation collapse (`analytical-reasoning` `~5% → ~70%`, `risk-awareness` negative `→ +0.064/+0.141`); yet purely regex-based deterministic gates still exhibit substantial out-of-sample false-alarm drift (`13.3% → 46.7%`) when moved to unseen SEC filings.
  4. **Bimodal LoRA footprint (exploratory Stage 4a):** Frozen MoE routers + uniform diffuse expert energy (`Gini = 0.0029`, `97.16%`) paired with concentrated MLA `kv_b_proj` updates (`10/10` largest modules) and rank-4/5 gated-recurrence memory steering (`g_b_proj`, `f_b_proj`).
- **Does *not* show:**
  - A clean, guardrail-passing confirmatory verdict on deterministic gate survival (`G1` and `G2b` failed on both Stage 3 and Stage 5).
  - Causal attribution of behavioral differences to specific LoRA modules (requires inference-time selective-LoRA ablation).
  - Elimination of the Fireworks vs. Paper Instruments FP8 serving-stack confound.
