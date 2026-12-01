# Findings: `diligence-gate` Stage 3 Confirmatory Study (`GLM-5.3-Flash` vs. `Ultramarine-1-Flash`)

**Registered Study:** [`study/PREREG.md`](../study/PREREG.md) (`STATUS: REGISTERED (2026-11-30)`)  
**Frozen Verdict:** **`GUARDRAIL FAILED — GAIN NOT CLEAN`**  
**Analyzable Paired Split:** `N = 79` of `80` held-out DiligenceBench tasks (`data/splits/test.jsonl`, `15` spent dev tasks permanently excluded, `55` reserve tasks untouched)  
**Total Stage 3 API Spend:** `$9.68` (`$1.15` proposers across 160 calls + `$8.53` Gemini `gemini-3.8-flash` judge across 358 calls including `G2` pass-2 re-grading)

> **Reading discipline:** Sections 1–3 report **preregistered confirmatory results, guardrails, and secondary endpoints** verbatim from [`study/analysis/report.txt`](../study/analysis/report.txt) and [`comparison_report.json`](../data/runs/stage3_confirmatory/comparison_report.json). Section 4 reports **explicitly exploratory** diagnostics uncovered by the 30-claim manual audit. Section 5 states what this study **shows** and **does not show**.

---

## 0. Immutable Provenance Chain

| Milestone | Commit SHA | Artifact |
| :--- | :---: | :--- |
| Stage 1 dev pilot + calibration | `1794150` | `data/runs/stage1_dev/comparison_report.json` (spent dev split, `N = 15`) |
| Stage 2 binding registration | `df2d16c` | `study/PREREG.md` (`STATUS: REGISTERED`, `skip_nli=True` locked) |
| Commit-seeded held-out test draw | `2618816` | `data/splits/test.jsonl` (`N = 80`), `TEST_MANIFEST.json` (`seed = df2d16ce6ab02a00`) |
| Frozen pinned SEC EDGAR corpus | `9b8b002` | `80/80` (`100.0%`) pinned manifests, `data/splits/TEST_CORPUS_AUDIT.json` |
| Pre-Stage-3 validity sealing | `f9ed86b` | `run_manifest.json` `git_head`, `--strict-prereg` startup check, `assumptions[]` excluded from `gated_answer`, `G2` re-grade harness |

---

## 1. Confirmatory Primary Hypotheses (`PREREG.md` §1, Holm-Bonferroni α = 0.05)

Paired `N = 79` held-out tasks (`glm_base` parsed `79/80`—Task 78 returned an empty response; `ultramarine` parsed `80/80`), 10,000-resample paired sign-flip permutation tests and paired bootstrap 95% CIs (`seed = 42`):

| Hypothesis | Direction | `glm_base` (A) | `ultramarine` (B) | Delta (`B − A`) | 95% Bootstrap CI | Raw `p` | Holm `adj_p` | Confirmatory Result |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **H1 (Overall raw rubric)** | `B > A` | `0.2791` | **`0.3103`** | **`+0.0313`** | `[+0.0133, +0.0490]` | `0.0007` | **`0.0021`** | **SIGNIFICANT** |
| **H2 (`analytical-reasoning`)** | `B > A` | `0.2495` | `0.2650` | `+0.0155` | `[-0.0280, +0.0569]` | `0.2364` | `0.3800` | Null |
| **H3 (`arith_aware_survival`)** | `B != A` | `0.6358` | `0.6046` | `-0.0311` | `[-0.0771, +0.0172]` | `0.1900` | `0.3800` | Null *(confounded by `G2`)* |

---

## 2. Hard Guardrails (`PREREG.md` §4)

| Guardrail | Bar | Measured Outcome | Status |
| :--- | :--- | :--- | :---: |
| **`G-API` (Schema & Parity)** | `≥ 95%` parsed per arm, `≤ 5 pp` gap, `N ≥ 65` paired | `glm_base = 98.8%` (`79/80`), `ultramarine = 100.0%` (`80/80`), `abs_diff = 1.2 pp`, `0` degraded requests, `N = 79` paired | **PASS** |
| **`G1` (Anti-Latch Coverage)** | `≤ 25.0%` abstention & `≥ 75.0%` non-abstained `factual-accuracy` retention per arm | Abstention: `glm_base = 25.3%` (`20/79`), `ultramarine = 28.7%` (`23/80`). Factual retention: `glm_base = 62.5%`, `ultramarine = 65.0%` | **FAIL** |
| **`G2a` (Judge Stability)** | Criterion-level Cohen's `κ ≥ 0.80` on 20 seeded tasks (40 raw answers) | **Cohen's `κ = 0.9284`** across `1,464` paired criteria (`data/runs/stage3_confirmatory/g2_regrade.json`) | **PASS** |
| **`G2b` (Manual Denied Audit)** | Empirical false-alarm rate `≤ 20.0%` across 30 sampled denied claims (15/arm) | **`76.7%` false alarms (`23/30`)**, gate precision `23.3%` (Wilson 95% CI `[11.8%, 40.9%]`; `73.3%` [`22/30`] if borderline `glm_base_07` is `true_ungrounded`). Flags **H3 as confounded by gate precision** | **FAIL** |

Because **`G1`** and **`G2b`** failed, the registered study verdict is stamped **`GUARDRAIL FAILED — GAIN NOT CLEAN`**.

---

## 3. Registered Secondary & Diagnostic Endpoints (`PREREG.md` §5)

1. **Rubric section breakdown (paired `N = 79`, raw vs. gated):**
   * **Raw `factual-accuracy`:** `glm_base = 0.3140` vs. `ultramarine = 0.3491` (**`+3.51 pp`**, 95% CI `[+1.72 pp, +5.30 pp]`).
   * **Raw `risk-awareness`:** `glm_base = 0.2068` vs. `ultramarine = 0.2437` (**`+3.69 pp`**, 95% CI `[+0.56 pp, +6.77 pp]`).
   * **Raw `analytical-reasoning`:** `glm_base = 0.2495` vs. `ultramarine = 0.2650` (`+1.55 pp`, 95% CI `[-2.80 pp, +5.69 pp]`) — Stage 1 dev's `+5.4 pp` signal did not replicate at `N = 79`.
   * **Gated answers (verify-after mode, `assumptions[]` excluded):** `factual-accuracy` dropped to `0.1482` / `0.1671`, while `analytical-reasoning` (`0.0007` / `0.0049`) and `risk-awareness` (`-0.0129` / `-0.0040`) collapsed nearly to zero.
2. **Strict vs. arithmetic-aware claim survival:**
   * Strict verbatim survival: `0.4833` vs. `0.4809` (`diff = -0.23 pp`, 95% CI `[-4.33 pp, +4.07 pp]`).
   * Arithmetic-aware survival: `0.6358` vs. `0.6046` (`diff = -3.11 pp`, 95% CI `[-7.71 pp, +1.72 pp]`).
   * Tightened small-number `abs_floor_rescued`: `1/1,010` (`0.1%`) on `glm_base`, `0/1,096` (`0.0%`) on `ultramarine`.
3. **Byte-offset quote anchoring (all 3,685 paired-task quotes):**
   * `glm_base`: **`97.21%` `EXACT`** (`1,707/1,756`), `30` `WHITESPACE_ONLY`, **`17` `NOT_FOUND`**, **`2` `CHUNK_UNKNOWN`**.
   * `ultramarine`: **`95.65%` `EXACT`** (`1,845/1,929`), `32` `WHITESPACE_ONLY`, **`39` `NOT_FOUND`** (`2.3×` base), **`13` `CHUNK_UNKNOWN`** (`6.5×` base).
4. **Active-error suppression:**
   * `glm_base`: `24` raw active errors (`0.30/task`) → `16` gated (`0.20/task`); low-vs-high survival odds ratio **`1.38`**.
   * `ultramarine`: `22` raw active errors (`0.28/task`) → `14` gated (`0.18/task`); low-vs-high survival odds ratio **`2.45`**.
5. **Token & latency efficiency (paired `N = 79`):**
   * `glm_base`: `7,195` completion tokens (`3,254` reasoning tokens), `56.8s`/task.
   * `ultramarine`: `7,294` completion tokens (**`2,688` reasoning tokens, `−17.4%`**), **`47.8s`/task (`−15.9%`)**.
6. **Token confidence (`logprobs`) diagnostic:**
   * Spearman correlation between `mean_logprob` and `arith_aware_survival_rate`: `glm_base` `ρ = +0.0368 (p = 0.75)`, `ultramarine` `ρ = −0.0130 (p = 0.91)` (and `p10_logprob`: `+0.0330` / `−0.0265`). Token log-probabilities had **zero predictive signal** for deterministic verification survival.

---

## 4. Exploratory Diagnostic Analysis *(Explicitly Non-Confirmatory)*

Disaggregating the 30-claim `G2` manual audit ([`data/runs/stage3_confirmatory/manual_audit.json`](../data/runs/stage3_confirmatory/manual_audit.json)) by arm explains **both** why `G1` failed and why automated `H3` appeared null:

| Arm (15 Denied Claims Audited) | `true_ungrounded` | `false_alarm` | Gate Precision (Wilson 95% CI) | Dominant Failure Pattern |
| :--- | :---: | :---: | :---: | :--- |
| **`glm_base`** | **`0/15`** *(or `1/15` w/ `glm_base_07`)* | `15/15` (`100.0%`) | `0.0%` `[0.0%, 20.4%]` | Pure lexical/scaling false alarms (thousands↔millions conversion on extracted claims, chained derivations, `10` parsed from `10-K`, `672` vs `672.9`, iXBRL whitespace, hyphenated paraphrases, acronyms) |
| **`ultramarine`** | **`7/15`** (`46.7%`) | `8/15` (`53.3%`) | `46.7%` `[24.8%, 69.9%]` | **5 missing cross-chunk citations** (`ultramarine_01, 02, 04, 05, 10`) + **2 verbatim quote misses (`ANCHOR_NOT_FOUND`, `ultramarine_06, 13`)** |

* **Exploratory two-sided Fisher's exact test (true-ungrounded share among denied claims, `glm_base` vs. `ultramarine`):** **`p = 0.0063`** (or **`p = 0.0352`** under the conservative sensitivity counting borderline `glm_base_07` as `true_ungrounded`).
* **Converging noise-free evidence:** This per-arm audit asymmetry matches the deterministic quote-anchor counts (which are immune to lexical regex false alarms): `ultramarine` produced **`2.3×`** more `ANCHOR_NOT_FOUND` (`39` vs. `17`) and **`6.5×`** more `CHUNK_UNKNOWN` (`13` vs. `2`) quotes.
* **Root cause of the `G1`/`G2` failure:** The lexical gate's `~77%` false-alarm rate injected massive symmetric noise across both arms, simultaneously pushing abstention above `25%`, eroding gated factual retention to `62–65%`, and swamping `ultramarine`'s genuine citation-omission / quote-drift rate inside automated `H3`.

---

## 5. Shows / Does Not Show

### What this study shows
1. **Intrinsic single-pass rubric lift beyond agent-harness search:** Locked to identical pinned SEC EDGAR excerpts, `Ultramarine-1-Flash` (Paper Instruments) outperformed base `GLM-5.3-Flash` (Fireworks) by **`+3.13 pp`** overall (`0.3103` vs. `0.2791`, Holm-Bonferroni `adj_p = 0.0021`, `G-API` clean, judge `κ = 0.9284`) while using **`17.4%` fewer reasoning tokens** — driven by `factual-accuracy` (`+3.51 pp`) and `risk-awareness` (`+3.69 pp`), not `analytical-reasoning`.
2. **Token logprobs do not proxy source grounding:** Across `N = 79` tasks and `100%` `logprobs` coverage on both arms, `mean_logprob` and `p10_logprob` showed zero correlation with deterministic gate survival (`|ρ| < 0.04, p > 0.74`).
3. **Current lexical verify-after gating fails the anti-latch bar (`G1`) and precision bar (`G2`):** Without solving thousands↔millions extraction scaling, chained derivations, iXBRL whitespace, and hyphenated/acronym paraphrases, a lexical verify-after gate rejects `76.7%` valid claims and collapses gated `analytical-reasoning` / `risk-awareness` scores to `~0.00`.

### What this study does *not* show
1. **No clean confirmatory verdict on H3:** Because `G2` failed (`76.7%` false-alarm rate > `20%`), the automated H3 null (`p = 0.19`) is confounded by gate precision. The per-arm audit asymmetry (`7/15` vs. `0–1/15` true ungrounded, Fisher `p = 0.0063`) is an **exploratory hypothesis** requiring a recalibrated gate tested prospectively on the untouched `55`-task `data/splits/reserve.jsonl` split before any confirmatory claim.
2. **Residual serving-stack confound:** As registered in `PREREG.md` §8, `glm_base` ran on Fireworks and `ultramarine` on Paper Instruments; both used native FP8 and identical locked sampling parameters (`run_manifest.json`), but subtle provider-level template/kernel differences cannot be separated from RL weight updates without co-hosting both checkpoints on one engine.
3. **Single-pass vs. agentic regime:** Fixing BM25 `top_k = 40` excerpts isolates single-pass synthesis over provided filings, not multi-turn SEC search or tool use.
