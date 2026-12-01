---
title: "Does Non-Verifiable Rubric RL Preserve Source Faithfulness Without the Agent Harness?"
date: "2026-12-01"
summary: "Preregistered N=79 evaluation of Ultramarine-1-Flash vs. GLM-5.3-Flash on pinned SEC EDGAR filings: +3.13 pp rubric lift with 17.4% fewer reasoning tokens, alongside G1 reconstruction collapse and a 30-claim G2 audit uncovering 76.7% gate false alarms and RL-concentrated citation misses."
tags:
  - ai-evals
  - reinforcement-learning
  - financial-nlp
  - deterministic-verification
  - sec-edgar
---

**A Preregistered Evaluation of `Ultramarine-1-Flash` vs. Base `GLM-5.3-Flash` on Pinned SEC EDGAR Filings (`diligence-gate`)**

> **Preregistered Verdict: `GUARDRAIL FAILED — GAIN NOT CLEAN`**  
> Locked to identical pinned SEC EDGAR excerpts with the agent harness removed, `Ultramarine-1-Flash` outperformed base `GLM-5.3-Flash` by **+3.13 pp** on overall DiligenceBench rubric score (`adj_p = 0.0021`) while using **17.4% fewer reasoning tokens**, confirming a genuine single-pass quality lift beyond search-harness effects. However, the study failed both the anti-latch coverage guardrail (`G1`) and the manual denied-claim precision guardrail (`G2`, `76.7%` false alarms), confounding automated `H3` while exposing a sharp arm asymmetry in which genuine citation and quote misses concentrated almost exclusively in the RL arm (`7/15` vs. `0/15`, exploratory Fisher `p = 0.0063`).

| Endpoint / Guardrail | `glm_base` (Arm A) | `ultramarine` (Arm B) | Delta (`B − A`) | 95% Paired Bootstrap CI | Holm `adj_p` / Bar | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **H1: Overall Rubric (Raw, `B > A`)** | `0.2791` | **`0.3103`** | **`+0.0313`** | `[+0.0133, +0.0490]` | `adj_p = 0.0021` | **SIGNIFICANT** |
| **H2: Analytical Reasoning (Raw, `B > A`)** | `0.2495` | `0.2650` | `+0.0155` | `[-0.0280, +0.0569]` | `adj_p = 0.3800` | Null |
| **H3: Arith-Aware Gate Survival (`B != A`)** | `0.6358` | `0.6046` | `-0.0311` | `[-0.0771, +0.0172]` | `adj_p = 0.3800` | Null *(confounded by G2)* |
| **`G-API` (Schema & Parity)** | `98.8%` (`79/80`) | `100.0%` (`80/80`) | `+1.2 pp` | `N = 79` paired (`≥ 65` floor) | `≥ 95%`, `≤ 5 pp` diff | **PASS** |
| **`G1` (Anti-Latch Coverage)** | `25.3%` abstain / `62.5%` ret. | `28.7%` abstain / `65.0%` ret. | — | — | `≤ 25%` abstain, `≥ 75%` ret. | **FAIL** |
| **`G2` (Judge κ + Manual Audit)** | `0/15` true ungrounded (`100.0%` FA) | `7/15` true ungrounded (`53.3%` FA) | — | Judge `κ = 0.9284` (`1,464` crit.) | `κ ≥ 0.80`, FA `≤ 20.0%` (`76.7%`) | **FAIL** |

*Registered in [`study/PREREG.md`](https://github.com/KristianKrattiger/diligence-gate/blob/main/study/PREREG.md) (`df2d16c`); evaluated on `N = 79` paired held-out tasks (`10,000` resamples, `seed = 42`); frozen output in [`study/analysis/report.txt`](https://github.com/KristianKrattiger/diligence-gate/blob/main/study/analysis/report.txt).*

---

## 1. Why This Needed a Preregistered Test

Paper Instruments built `Ultramarine-1-Flash` by applying large-scale **non-verifiable rubric reinforcement learning** to Z.ai's MIT-licensed `GLM-5.3-Flash` (320B total / 18B active MoE, FP8). On **DiligenceBench** (`paperinstruments/diligence-bench`, 150 SEC-filing equity-research tasks, 5,428 binary positive and negative criteria), Paper Instruments reports `Ultramarine-1-Flash` beating `GLM-5.3-Flash` by **+2.4 pp** (`50.6` vs. `48.2`) with **6.5% fewer output tokens**.

Public agent-benchmark scores leave two scientific confounds unmeasured:

1. **Agent-harness and search variance.** When models query SEC EDGAR autonomously, score gains can reflect better search trajectories or document selection rather than stronger synthesis over the same filing text.
2. **Fluency vs. strict grounding.** Non-verifiable RL optimizes LLM-judged rubrics rather than deterministic verifiers. Because prose judges reward analytical polish and can miss subtle citation drift, rubric gains could mask unanchored quotes, cross-passage figure conflation, or unchecked math.

To isolate single-pass synthesis and measure deterministic faithfulness without p-hacking, we froze a three-split protocol before running any confirmatory model call:

* **Spent dev pilot (`N = 15`):** `data/splits/dev.jsonl` (`cb259d7`, calibrated in `1794150`) was used solely for engineering, gate calibration, and pre-registration `G-API` smoke verification (`12/12` clean parses), and is permanently excluded from confirmatory scoring.
* **Held-out test split (`N = 80`):** Drawn without replacement from the 135-task sealed pool using the first 16 hex digits (`df2d16ce6ab02a00`) of binding registration commit `df2d16c` (`data/splits/TEST_MANIFEST.json`, `2618816`).
* **Untouched reserve split (`N = 55`):** Sealed in `data/splits/reserve.jsonl` (`SHA-256: 44676212...`) and never pinned, inspected, or queried.
* **Identical pinned SEC context (`80/80` pinned, `9b8b002`):** Every test task was pinned to immutable EDGAR 10-K/10-Q/20-F accession URLs (factual CIK overrides logged in `TEST_CORPUS_AUDIT.json`, zero rubric inspection), normalized to deterministic text, and chunked with exact byte offsets. Both arms received identical BM25 `top_k = 40` chunks (`pin_first_per_doc = True`), identical prompts, and locked sampling (`temperature = 0.0`, `seed = 42`, `max_tokens = 32768`, `reasoning_effort = "high"`, `response_format = {"type": "json_object"}`, `logprobs = True`, `top_logprobs = 5`, `max_retries = 3`, enforced by `--strict-prereg` at `f9ed86b`).
* **Statistical controls:** Primary hypotheses H1–H3 were family-wise error controlled via **Holm-Bonferroni (α = 0.05)** using 10,000-resample paired sign-flip permutation tests and paired bootstrap 95% CIs, gated by hard blocking guardrails `G-API`, `G1`, and `G2`.

---

## 2. Deterministic Gate Architecture (With Two Verbatim SEC Examples)

Each arm returns structured JSON (`answer`, atomic `claims[]`, `assumptions[]`). A purely deterministic verifier (`skip_nli = True`, locked in `PREREG.md` §3) evaluates every claim across four layers:

1. **Byte-offset verbatim quote anchor (`anchor_quote`):** Re-locates every `{chunk_id, quote}` character-for-character inside the cited chunk (`EXACT`), distinguishing exact matches from `WHITESPACE_ONLY`, `NOT_FOUND`, and `CHUNK_UNKNOWN`.
2. **Verbatim term & number provenance (`ungrounded_terms`):** Requires proper names and numeric literals in extracted claims to appear verbatim in cited text, exempting manifest issuer aliases, structural financial vocabulary, and period shorthand (`9M`, `H1`, `YE2019`).
3. **Safe AST derivation check (`verify_derivation`):** Claims marked `kind = "derived"` must supply `derivations[]` (`formula`, numeric `operands`, `claimed_result`). Operands are verified against cited text and formulas evaluated in a restricted arithmetic AST (`0.01` direct / `0.05` percent-or-bps small-number floor, logged via `rescued_by_abs_floor`). Empty `derivations[]` fail strictly (`missing_derivation`).
4. **Anti-latch coverage gate (`verify_response`):** Tasks with arithmetic-aware claim survival `< 0.50` abstain. Non-abstained `gated_answer` text concatenates only admitted claims—excluding unverified `assumptions[]` so ungrounded prose cannot bypass the gate.

Two verbatim denied claims from [`data/runs/stage3_confirmatory/manual_audit.json`](https://github.com/KristianKrattiger/diligence-gate/blob/main/data/runs/stage3_confirmatory/manual_audit.json) illustrate how the gate behaves on real SEC filings:

* **Genuine `true_ungrounded` catch (`ultramarine_01`, Task 5 — Univest Financial 10-Q):**
  > *"CFA Substandard balances more than quadrupled during 2023, from $5,154 thousand at December 31, 2022 to $22,892 thousand at September 30, 2023 (4.44x), even as total CFA criticized fell from $73,688 thousand (6.77% of segment) to $44,673 thousand (4.25%)."*
  * **Outcome (`ARITHMETIC_MISMATCH`, `UNGROUNDED_TERM`):** Both cited quotes came solely from `sec_UVSP_10-Q_2023-11-01_0::c0027`, which holds only the December 31, 2022 table (`5,154`; `68,534`). None of the September 30, 2023 values (`22,892`, `44,673`, `4.25%`) appeared in the cited chunk, failing provenance on `a = 22892.0`.
* **Representative `false_alarm` (`glm_base_04`, Task 19 — Kiniksa Pharmaceuticals 10-K):**
  > *"FY2022 total income tax benefit of $172.3 million comprised a $13.2 million current tax provision and a $185.5 million deferred tax benefit."*
  * **Outcome (`UNGROUNDED_TERM: ['172.3', '185.5']`):** The model quoted all three exact rows verbatim from `sec_KNSA_10-K_2024-02-28_0::c0390` (`(13,158)`, `185,495`, `$172,337`, reported in thousands) and rounded them accurately to millions. Because the claim was `extracted` rather than `derived`, the verbatim number matcher did not apply `1,000×` table scaling.

---

## 3. Primary & Secondary Results

Both arms passed `G-API` cleanly (`glm_base = 79/80` [`98.8%`; Task 78 returned empty output], `ultramarine = 80/80` [`100.0%`], `0` degraded requests, `100%` `logprobs` capture, `N = 79` paired). Pass-2 rubric re-grading by `gemini-3.8-flash` on 20 seeded tasks (40 raw answers, `1,464` paired criteria) achieved **Cohen's κ = `0.9284`**, well above the `0.80` stability bar.

![Raw vs. Gated DiligenceBench Rubric Scores](./figures/fig1_rubric_raw_vs_gated.svg)

* **H1 significant (`+3.13 pp`, `adj_p = 0.0021`):** On identical pinned SEC chunks, `Ultramarine-1-Flash` scored **`0.3103`** vs. **`0.2791`** for `GLM-5.3-Flash` (`+0.0313`, 95% CI `[+0.0133, +0.0490]`, one-sided `p = 0.0007`). Removing the agent harness did not erase Paper Instruments' lift—the single-pass margin slightly exceeded the published `+2.4 pp` agent-benchmark delta.
* **H2 null; lift driven by facts and risk:** Stage 1 dev's `+5.4 pp` `analytical-reasoning` signal did not replicate at `N = 79` (`0.2650` vs. `0.2495`, `+1.55 pp`, 95% CI `[-2.80, +5.69]`, `adj_p = 0.3800`). Instead, H1 was driven by **`factual-accuracy` (`+3.51 pp`**, `0.3140 → 0.3491`, 95% CI `[+1.72, +5.30]`) and **`risk-awareness` (`+3.69 pp`**, `0.2068 → 0.2437`, 95% CI `[+0.56, +6.77]`).
* **H3 null—and confounded:** Task-level arithmetic-aware survival was `0.6358` (`glm_base`) vs. `0.6046` (`ultramarine`, `-3.11 pp`, 95% CI `[-7.71, +1.72]`, two-sided `p = 0.1900`, `adj_p = 0.3800`); strict verbatim survival was tied (`0.4833` vs. `0.4809`, `-0.23 pp`). Tightened tolerance floors barely fired (`abs_floor_rescued`: `1/1,010` base, `0/1,096` RL).
* **Active errors:** Raw active-error counts were comparable (`24` across 79 tasks on `glm_base`, `0.30/task`; `22` on `ultramarine`, `0.28/task`). Gating reduced active errors by roughly a third (`24 → 16` base, `22 → 14` RL), with higher raw active-error odds on low-survival tasks (`< 0.50` vs. `≥ 0.50`: `OR = 1.38` base, `OR = 2.45` RL).

![Efficiency and Quote Anchor Error Diagnostics](./figures/fig3_diagnostics_efficiency_quotes.svg)

* **Reasoning efficiency:** `Ultramarine-1-Flash` used **17.4% fewer reasoning tokens** (`2,688` vs. `3,254`/task) and ran **15.9% faster** (`47.8s` vs. `56.8s`/task) at matched total output tokens (`7,294` vs. `7,195`).
* **Logprobs fail as a grounding proxy:** Spearman correlation between `mean_logprob` and `arith_aware_survival_rate` was **`ρ = +0.0368` (`p = 0.7475`)** on `glm_base` and **`ρ = -0.0130` (`p = 0.9092`)** on `ultramarine` (`p10_logprob`: `+0.0330` / `-0.0265`). Model token confidence cannot substitute for external verification.
* **Quote anchoring divergence:** Across `3,685` total cited quotes (`1,756` base, `1,929` RL), `glm_base` hit `97.21%` `EXACT` vs. `95.65%` for `ultramarine`. While `WHITESPACE_ONLY` counts were matched (`30` vs. `32`), `ultramarine` generated **2.3× more `NOT_FOUND` quotes (`39` vs. `17`)** and **6.5× more `CHUNK_UNKNOWN` citations (`13` vs. `2`)**.

---

## 4. Why G1 & G2 Failed: The Deterministic Gate Post-Mortem

The preregistered guardrails prevented a misleadingly clean verdict and exposed two distinct failure mechanisms in the deterministic gate.

### The Reconstruction Tax (`G1` Failure)

| Rubric Score (`N = 79` Paired) | `glm_base` Raw | `glm_base` Gated | `ultramarine` Raw | `ultramarine` Gated |
| :--- | :---: | :---: | :---: | :---: |
| **Overall Normalized Rubric** | `0.2791` | `0.0808` | `0.3103` | `0.0935` |
| **`factual-accuracy`** | `0.3140` | `0.1482` | `0.3491` | `0.1671` |
| **`analytical-reasoning`** | `0.2495` | **`0.0007`** | `0.2650` | **`0.0049`** |
| **`risk-awareness`** | `0.2068` | **`-0.0129`** | `0.2437` | **`-0.0040`** |

Abstention rates slightly exceeded the `25.0%` ceiling on both arms (`25.3%` [`20/79`] base, `28.7%` [`23/80`] RL). Even on non-abstained tasks, `factual-accuracy` retention reached only **`62.5%`** (`glm_base`) and **`65.0%`** (`ultramarine`) against the `≥ 75.0%` bar, while gated `analytical-reasoning` (`0.0007` / `0.0049`) and `risk-awareness` (`-0.0129` / `-0.0040`) collapsed to zero or below. Reconstructing `gated_answer` by concatenating admitted atomic claims (and dropping `assumptions[]`) strips comparative synthesis, thesis structure, and caveats—the exact content scored by analytical and risk criteria.

### False-Alarm Taxonomy & Arm Asymmetry (`G2` Failure)

![G2 30-Claim Manual Audit Breakdown](./figures/fig2_g2_manual_audit.svg)

Manual audit of 30 sampled denied claims (`15` per arm, `seed = 42`, [`manual_audit.json`](https://github.com/KristianKrattiger/diligence-gate/blob/main/data/runs/stage3_confirmatory/manual_audit.json)) revealed **`23/30` (`76.7%`) false alarms** and **`7/30` (`23.3%`, Wilson 95% CI `[11.8%, 40.9%]`) true ungrounded errors** (`22/30 = 73.3%` false alarms if borderline `glm_base_07` is scored `true_ungrounded`). Because `76.7%` far exceeds the `20.0%` `G2` ceiling, automated `H3` is formally confounded by gate precision.

All 23 false alarms fell into five concrete engineering buckets:

1. **Hyphenated paraphrases, acronyms, and sentence openers (`10/23`: `5` base, `5` RL):** `CFA`, `PFT H1`, `Cost`, `COVID-downgraded`, `Board-authorized`, `GSE-guaranteed`, `FY2020-vs-FY2025`, `HQ-based`, `Unless Zscaler`, and absence/scope claim `glm_base_07`.
2. **Thousands-to-millions rounding / unit scaling (`5/23`: `4` base, `1` RL):** valid SEC table conversions (`18,738 → $18.7M`, `172,337 → $172.3M`, `40,964 → $40.964M`) denied on `extracted` claims.
3. **Chained multi-step derivations (`4/23`: `2` base, `2` RL):** valid step-2 math using a verified step-1 total (e.g., `ultramarine_09`: `$700M + $200M = $900M`, then `$900M - $242M = $658M`, denied because `900` was derived rather than verbatim).
4. **iXBRL whitespace & line breaks (`2/23`: `2` base, `0` RL):** exact quotes split by filing newlines (`ANCHOR_WHITESPACE_ONLY`).
5. **Numeric regex / tokenization (`2/23`: `2` base, `0` RL):** parsing `10` out of `10-K` (`glm_base_12`) and flagging `672` when `672.9` appeared verbatim (`glm_base_10`).

**The sharp arm split:** Separating the 30 audited denials by arm exposes two distinct error populations hidden under the false-alarm floor:

* **`glm_base` (`0/15` true ungrounded, `100.0%` false alarms; Wilson precision CI `[0.0%, 20.4%]`):** Every sampled base-model denial (or `14/15` counting `glm_base_07`) was a gate regex, unit-scaling, or whitespace artifact.
* **`ultramarine` (`7/15` true ungrounded, `46.7%` precision; Wilson CI `[24.8%, 69.9%]`):** Nearly half of sampled RL denials were genuine grounding misses—**5 missing cross-chunk citations** (`ultramarine_01, 02, 04, 05, 10`) and **2 verbatim quote failures** (`ultramarine_06, 13`, `ANCHOR_NOT_FOUND`).

On an **exploratory** two-sided Fisher's exact test, this per-arm difference is **`p = 0.0063`** (`p = 0.0352` under the conservative `glm_base_07` sensitivity), directly corroborating the noise-free `NOT_FOUND` (`39` vs. `17`) and `CHUNK_UNKNOWN` (`13` vs. `2`) quote-anchor counts. High lexical false-alarm noise simultaneously broke `G1` coverage and masked this citation-discipline divergence inside automated `H3`.

---

## 5. Explicit Limitations & Confounds

1. **Serving-stack residual confound:** `glm_base` ran on Fireworks (`api.fireworks.ai`) and `ultramarine` on Paper Instruments (`api.paperinstruments.com`). Both served native FP8 checkpoints under verified identical sampling parameters (`run_manifest.json`), but provider-level differences in chat template, reasoning-effort calibration, or sampler kernels cannot be ruled out without co-hosting both checkpoints on one inference engine.
2. **BM25 factual-recall ceiling:** Fixed BM25 retrieval (`top_k = 40`) eliminates retrieval variance between arms but caps absolute scores: in the Stage 1 dev audit, `76.8%` of factual-accuracy rubric numeric literals appeared in the top-40 chunks (`83.2%` in full pinned filings), leaving roughly a quarter of target figures out of context for both arms.
3. **Single-pass pinned context vs. agentic search:** Restricting both models to identical static excerpts isolates single-pass synthesis rather than multi-turn browsing trajectories (`Feather` harness), explaining why absolute scores (`~0.28–0.31`) sit below agentic DiligenceBench scores (`0.48–0.51`).

---

## 6. Design Implications

Stage 3 establishes five concrete engineering requirements for deterministic verification gates on financial disclosures:

1. **Use in-place narrative redaction instead of claim concatenation.** Replacing an analyst's prose with stitched atomic claims collapses `analytical-reasoning` (`~0.25 → ~0.00`) and `risk-awareness` (`~0.22 → < 0`). Production verifiers must badge or redact unverified spans *in situ*, preserving narrative reasoning and explicitly labeled caveats rather than discarding connective structure.
2. **Normalize SEC table scales and financial tokens at ingestion.** Because filings tabulate figures in thousands while analysts write in millions or billions, attaching table-unit scale factors (`10^3`, `10^6`) during chunking—alongside form-name (`10-K`) and rounded-decimal tokenization—eliminates the largest numeric false-alarm class without relaxing error bounds on genuinely wrong figures.
3. **Verify chained calculations as directed acyclic derivation graphs.** Real financial analysis chains subtotals into deltas and ratios. Arithmetic verifiers must allow step `k` to reference verified outputs of steps `1..k-1` rather than demanding every intermediate sum verbatim in source text.
4. **Separate iXBRL formatting friction from quote fabrication.** Accepting whitespace-normalized matches across filing newlines eliminates parser false alarms while preserving hard catches on `NOT_FOUND` quotes and `CHUNK_UNKNOWN` citations—the exact signals that separated RL citation sloppiness from base-model adherence.
5. **Do not rely on `logprobs`, and always gate on empirical precision.** Near-zero Spearman correlation (`|ρ| < 0.04`) shows token confidence cannot proxy grounding, and a `76.7%` false-alarm rate demonstrates that auditing verifier precision (`G2`) is mandatory before interpreting automated faithfulness deltas (`H3`).
