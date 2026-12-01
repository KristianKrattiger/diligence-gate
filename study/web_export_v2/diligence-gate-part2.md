---
title: "Testing Our Own Gate Out-of-Sample: NLI Failure, Bimodal LoRA Forensics, and Prospective Reserve Confirmation (`diligence-gate`, Part 2)"
date: "2026-12-01"
summary: "Part 2 of diligence-gate: DeBERTa-v3 NLI replay (71-100% abstention collapse), 2-pass anti-smuggling redaction (Gate v2.1), exact 5.08B-parameter LoRA weight forensics (frozen routers, MLA kv_b_proj spikes, rank-4/5 memory gates), and prospective confirmation on a sealed N=55 SEC reserve split showing what replicated and what overfit."
tags:
  - ai-evals
  - reinforcement-learning
  - financial-nlp
  - deterministic-verification
  - mechanistic-interpretability
  - sec-edgar
---

**Phases 4a–4c and Stage 5 (`PREREG_V2`) on `Ultramarine-1-Flash` vs. Base `GLM-5.3-Flash` Across Pinned SEC EDGAR Filings**  
*Follow-up to [Part 1 (`study/WRITEUP.md`)](https://github.com/KristianKrattiger/diligence-gate/blob/main/study/WRITEUP.md)*

> **Preregistered Verdict (`PREREG_V2`, Sealed Reserve `N = 55`): `GUARDRAIL FAILED — RESULT NOT CLEAN`**  
> On the strictly unseen `N = 55` reserve split (`data/splits/reserve.jsonl`), none of the three Holm-Bonferroni primary hypotheses reached significance (`H1_v2` raw lift `+2.01 pp`, `adj_p = 0.2076`; `H2_v2` factual-gating attenuation DiD `−0.99 pp`, `p = 0.7026`; `H3_v2` Gate v2.1 survival `−1.76 pp`, `adj_p = 0.3170`), and unseen SEC issuers pushed Gate v2.1 false alarms back from `13.3%` in-sample to `46.7%` (`G2b` FAIL) while nudging `glm_base` factual retention to `71.1%` (`G1` FAIL). Across the **explicitly exploratory pooled `N = 134` dataset** (`79` test + `55` reserve), however, a coherent pattern emerges: non-verifiable rubric RL delivers a reproducible **`+2.67 pp`** raw lift (`p = 0.0007`) led by **`risk-awareness` (`+4.63 pp`, surviving Gate v2.1 redaction at `+7.74 pp` on reserve)**, paired with persistent verbatim-quoting and prose-provenance drift (`1.95×` `NOT_FOUND` quotes, `1.48×` smuggled prose numbers blocked, `−2.91 pp` strict survival) that aligns mechanistically with a bimodal 5.08B-parameter LoRA footprint.

| Confirmatory Endpoint / Guardrail (`PREREG_V2`, `N = 55`) | `glm_base` (Arm A) | `ultramarine` (Arm B) | Delta (`B − A`) | 95% Paired Bootstrap CI | Holm `adj_p` / Bar | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`H1_v2`: Overall Raw Rubric (`B > A`)** | `0.2890` | `0.3091` | `+0.0201` | `[-0.0065, +0.0455]` | `p = 0.0692` / `adj_p = 0.2076` | Null |
| **`H2_v2`: Factual Gating DiD (`dropB > dropA`)** | `0.0961` | `0.0862` | `-0.0099` | `[-0.0451, +0.0261]` | `p = 0.7026` / `adj_p = 0.7026` | Null *(did not replicate)* |
| **`H3_v2`: Gate v2.1 Arith Survival (`B < A`)** | `0.8500` | `0.8324` | `-0.0176` | `[-0.0528, +0.0148]` | `p = 0.1585` / `adj_p = 0.3170` | Null |
| **`G-API` (Schema & Parity Integrity)** | `100.0%` (`55/55`) | `100.0%` (`55/55`) | `0.0 pp` | `N = 55` paired (`≥ 45` floor) | `≥ 95%`, `≤ 5 pp` gap | **PASS** |
| **`G1` (Anti-Latch Coverage & Retention)** | `1.8%` abs. / `71.1%` ret. | `5.5%` abs. / `76.4%` ret. | — | Overall ret.: `69.7%` / `73.9%` | `≤ 25%` abs., `≥ 75%` ret. | **FAIL** (`glm_base` `−3.9 pp`) |
| **`G2a` (Standalone Judge Stability)** | — | — | — | `1,422` paired criteria (`20` tasks) | Cohen's `κ = 0.9399 ≥ 0.80` | **PASS** |
| **`G2b` (Out-of-Sample Manual Audit, `N = 30`)** | `9/15` TU (`40.0%` FA) | `7/15` TU (`53.3%` FA) | — | Prec. `53.3%` CI `[36.1%, 69.8%]` | FA `46.7%` (`≤ 20.0%` bar) | **FAIL** |

*Registered in [`study/PREREG_V2.md`](https://github.com/KristianKrattiger/diligence-gate/blob/main/study/PREREG_V2.md) (`7492d5f`); locked Gate v2.1 commit `361ac95`; pinned `55/55` reserve SEC corpus frozen at `ef48cb9`; finalized outputs in [`prereg_v2_report.txt`](https://github.com/KristianKrattiger/diligence-gate/blob/main/data/runs/stage5_reserve_confirmatory/prereg_v2_report.txt) and [`docs/FINDINGS_V2.md`](https://github.com/KristianKrattiger/diligence-gate/blob/main/docs/FINDINGS_V2.md).*

---

## 1. Why Prospective Reserve Splits Matter: Recap & The Calibration Overfitting Trap

In [Part 1 (`study/WRITEUP.md`)](https://github.com/KristianKrattiger/diligence-gate/blob/main/study/WRITEUP.md), we tested `paperinstruments/Ultramarine-1-Flash` against base `zai-org/GLM-5.3-Flash` on `N = 79` paired held-out SEC EDGAR tasks (`data/splits/test.jsonl`). Removing the agent search harness confirmed an intrinsic single-pass rubric lift (`+3.13 pp`, `adj_p = 0.0021`) with `17.4%` fewer reasoning tokens, but our v1 deterministic gate failed both `G1` (`25.3%/28.7%` abstention; `62.5%/65.0%` factual retention) and `G2b` (`76.7%` false alarms across 30 manually audited denied claims).

When we diagnosed and repaired those six false-alarm classes offline on spent `test.jsonl` during Stage 4 (`420c75a`), the calibrated **Gate v2.0** looked like a decisive breakthrough:

* In-sample abstention collapsed from `25.3% / 28.7%` to **`0.0% / 3.8%`**, and non-abstained `factual-accuracy` retention rose to **`86.3% / 77.8%`** (`G1` PASS).
* An unseen 30-claim denied sample drawn from `test.jsonl` (`seed = 9999`) cleared `G2b` at **`13.3%` false alarms (`86.7%` precision)**.
* Most provocatively, removing lexical noise **unmasked two apparent RL grounding penalties**: a **`−4.28 pp`** drop in Gate v2 claim survival (`85.83%` vs. `90.11%`, two-sided `p = 0.0280`), and a **`+3.78 pp` factual-accuracy gating attenuation (DiD)** (`p = 0.0006`) in which Ultramarine's `+3.51 pp` raw factual lead vanished to `−0.28 pp` once ungrounded claims were stripped.

In most AI evaluation studies, the paper stops right there—and publishes a clean, dramatic finding. Because we had kept **`data/splits/reserve.jsonl` (`N = 55`, SHA-256 `4467621256119a30...`)** completely sealed since Stage 2 (`2618816`), we instead treated every Stage 4 result on `test.jsonl` as **strictly exploratory**, registered [`study/PREREG_V2.md`](https://github.com/KristianKrattiger/diligence-gate/blob/main/study/PREREG_V2.md) (`7492d5f`), pinned all `55/55` unseen reserve issuers (`ef48cb9`, `100.0%` coverage), and ran our own calibrated gate out-of-sample.

That single act of split discipline caught two major overfitting traps—one in our behavioral hypothesis (`H2_v2`) and one in our deterministic verifier (`G2b`)—while clarifying which RL behavioral shifts genuinely generalize across unseen SEC filings.

---

## 2. Why Off-the-Shelf NLI Fails on SEC Filings (Phase 4b Negative Result)

Before upgrading the deterministic verifier, we tested the obvious neural alternative: does adding a pretrained Natural Language Inference (NLI) cross-encoder catch semantic grounding errors that deterministic string matching misses?

We replayed `cross-encoder/nli-deberta-v3-base` (`cuda`, `bf16`, RTX 4070, `$0` API) across all **`2,119` claims** (`1,450` `extracted`, `669` `derived`) from the frozen Stage 3 proposals, scoring each claim against both its exact cited quotes (`quote_ent`, `quote_con`) and sliding windows over the full cited SEC chunks (`full_ent`, `full_con`) ([`stage3_nli_scores.json`](https://github.com/KristianKrattiger/diligence-gate/blob/main/data/runs/stage4_gate_v2/stage3_nli_scores.json)).

| Claim Subset (`test.jsonl`, `N = 79`) | `n` | Mean `quote_ent` | `quote_ent ≥ 0.5` | Mean `quote_con` | `quote_con ≥ 0.8` | Mean `full_ent` | Mean `full_con` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| All `extracted` claims | `1,450` | `0.301` | `29.7%` | `0.121` | `9.7%` | `0.448` | `0.700` |
| All `derived` claims | `669` | `0.065` | `5.4%` | `0.219` | `17.9%` | `0.242` | `0.665` |
| Stage 3 Audit: `true_ungrounded` | `7` | `0.143` | `14.3%` (`1/7`) | `0.264` | `28.6%` (`2/7`) | `0.139` | `0.478` |
| Stage 3 Audit: `false_alarm` *(valid)* | `23` | `0.053` | `4.3%` (`1/23`) | `0.333` | `30.4%` (`7/23`) | `0.181` | `0.684` |

The negative finding was unambiguous: **every single NLI configuration collapsed into `71.2%–100.0%` task abstention** (`98.7% / 95.0%` on v1 `tau = 0.50`, validating Stage 2's `skip_nli=True` lock; `73.4% / 71.2%` even under lenient `contradiction_only` at `tau = 0.85`; `92.4% / 91.2%` under `hybrid` `e = 0.50, c = 0.70`). Worse, NLI scored valid Stage 3 claims (`false_alarm`) *lower* on entailment (`0.053` vs. `0.143`) and *higher* on contradiction (`0.333` vs. `0.264`) than genuine errors.

Four structural domain mismatches explain the collapse:

1. **Windowed cross-year contradiction poison (`full_con = 0.700` vs. `quote_con = 0.121`).** Taking `max_contradiction` across sliding windows of a multi-year SEC chunk pits a 2022 claim against a 2021 row or adjacent segment, triggering pervasive false contradictions.
2. **Unit-scale blindness.** Converting a filing's `"(In thousands)"` table figure `$40,000` into `$40M` in claim prose was scored **`contradiction = 0.999`**.
3. **SEC first-person pronoun shifts.** Rewriting `"We recorded..."` from a 10-K into `"CVR Energy recorded..."` was scored **`contradiction = 0.997`**.
4. **Pipe-delimited tables and arithmetic.** General-domain MNLI cannot parse markdown table cells (`| $ | 172,337 |`) or verify ratios and sums (`quote_ent ≥ 0.5` on only **`5.4%`** of derived claims).

**Engineering consequence:** Off-the-shelf MNLI models are unsuitable as verification gates for structured SEC filings. Gate v2 locks **`nli_mode = "off"`** and invests exclusively in deterministic provenance plus safe AST arithmetic.

---

## 3. Gate v2.0 → v2.1: Solving the Reconstruction Tax & Blocking Prose Smuggling (Phase 4c)

Keeping `gate.py` (v1) frozen for reproducibility, [`src/diligence_gate/gate_v2.py`](https://github.com/KristianKrattiger/diligence-gate/blob/main/src/diligence_gate/gate_v2.py) addressed every Stage 3 failure mode in two stages.

### Stage 4c-1: Deterministic Provenance Calibration (Gate v2.0, `420c75a`)
Gate v2.0 admitted iXBRL `WHITESPACE_ONLY` anchors (still logged separately from `EXACT`), fixed the `PERIOD_SHORTHAND_RE` negative-lookbehind bug (`$672.9M` → `672`), stripped SEC form/section labels (`10-K`, `ASC`, `Item`, `Note`), added unit-aware half-ULP precision-bounded scaling (`thousands ↔ millions ↔ billions`), built a sequential derivation DAG with AST literal grounding (closing the formula-literal bypass), and added dynamic initialisms (`CFA`, `PFT`), hyphen decomposition, and same-doc filing-year header recovery.

On spent `test.jsonl` (`N = 79`), Gate v2.0 rescued `22/23` Stage 3 false alarms while catching `7/7` true ungrounded claims, lifted `G1a` abstention to `0.0% / 3.8%`, passed `G1b` factual retention at **`86.3% / 77.8%`**, and cleared an unseen 30-claim sample (`seed = 9999`) at **`13.3%` false alarms (`86.7%` precision)**.

Yet grading Gate v2.0's `gated_answer` exposed a sharp residual flaw: even with `90.1% / 85.8%` claim survival, **`analytical-reasoning` remained collapsed at `0.0130 / 0.0178`** (vs. `0.2495 / 0.2650` raw) and **`risk-awareness` remained negative (`−0.0091 / −0.0051`)**. Higher survival alone could not save synthesis because Gate v2.0 still reconstructed answers by concatenating atomic claim strings (`" ".join(admitted_lines)`).

### Stage 4c-2: Anti-Smuggling Discovery & 2-Pass In-Place Redaction (Gate v2.1, `361ac95`)
Inspecting all `159` cached Stage 3 proposals before designing in-place redaction revealed a critical security constraint:

* `proposal.answer` is nearly **2× longer** than `" ".join(admitted_claims)` (`3,781` vs. `2,110` chars on `glm_base`; `4,479` vs. `2,308` on `ultramarine`), and **`0/159`** answers embed `[c1]` claim IDs.
* Crucially, **`26.4%` (`1,250/4,728`)** of numeric tokens in `glm_base`'s raw answers and **`29.8%` (`1,739/5,836`)** in `ultramarine`'s raw answers do **not** appear verbatim in admitted `claims[]`. A naive redactor that only removes denied claims would allow models to **smuggle unverified prose figures** past the gate by omitting them from `claims[]`.

Gate v2.1 (`--reconstruct redact`) therefore keeps `SYSTEM_PROMPT` frozen and runs a **2-pass deterministic sentence redactor** directly on `proposal.answer`:

1. **Pass 1 (Denied-Claim Suppression):** Removes sentences containing ungrounded tokens from denied claims (strictly absent from the admitted-only evidence envelope, preventing collateral damage on shared dates/years) or dominant lexical overlap with a denied claim (`≥ 0.55`).
2. **Pass 2 (Anti-Smuggling Provenance Guard):** Verifies every surviving sentence against the **admitted-only evidence envelope** (`admitted_claims + chunks cited by admitted claims + verified derived outputs`). Pure qualitative synthesis and risk framing (e.g., *"Dilution risk: MATERIAL AND STRUCTURAL"*) survive verbatim in place; any prose sentence introducing an ungrounded number or entity is stripped.

On a `$0.95` seeded 20-task Gemini spot-check on spent `test.jsonl` (`seed = 42`, [`spotcheck_20.json`](https://github.com/KristianKrattiger/diligence-gate/blob/main/data/runs/stage4_gate_v2_1_redact/spotcheck_20.json)), Gate v2.1 beat Gate v2.0 on every section on both arms: `analytical-reasoning` jumped **`27×` / `103×`** (`0.0073 / 0.0024` → **`0.1967 / 0.2480`**), `risk-awareness` swung from negative (`−0.0331 / −0.0405`) to positive (**`+0.0792 / +0.0675`**), overall gated rubric rose from `0.1217 / 0.1347` to **`0.2125 / 0.2199`**, and RL active errors fell from `10` down to `6`. Across all `159` proposals, Pass 2 blocked **`61` smuggled prose numbers** on `glm_base` and **`101`** (`1.66×`) on `ultramarine`.

![Gate Evolution, DeBERTa-v3 NLI Collapse, and Out-of-Sample Regex Drift](./figures/fig2_gate_evolution_and_nli.svg)

*Side effect noted transparently:* When deployed prospectively on `reserve.jsonl` (`N = 55`), removing sentences in place caused negative-weight active-error penalties to tick up (`9 → 16` on `glm_base`, `11 → 17` on `ultramarine`), because excising a supporting sentence can leave a neighboring caveat incomplete under strict binary rubric grading.

---

## 4. Prospective Reserve Confirmation (`N = 55`): What Replicated and What Broke (Stage 5)

With `study/PREREG_V2.md` locked (`7492d5f`) and `55/55` reserve SEC corpora pinned (`ef48cb9`), both arms achieved **`100.0%` clean structured parsing (`55/55` each, `G-API` PASS)** and standalone pass-2 judge stability hit **Cohen's `κ = 0.9399`** across `1,422` paired criteria (`G2a` PASS). Yet the prospective test decisively separated signal from calibration artifacts.

![Prospective Replication on Sealed Reserve vs. Spent Test](./figures/fig1_prospective_replication.svg)

### What Did NOT Replicate Out-of-Sample
1. **Stage 4's factual-accuracy gating DiD (`H2_v2`) vanished completely.** On spent `test.jsonl` (Gate v2.0), gating eroded Ultramarine's factual lead by `+3.78 pp` (`+3.51 pp` raw → `−0.28 pp` gated, `p = 0.0006`). On sealed `reserve.jsonl` (Gate v2.1), the DiD flipped sign to **`−0.99 pp`** (`p = 0.7026`, 95% CI `[−4.51, +2.61]`), and Ultramarine retained *more* of its raw factual score (`76.4%`) than base (`71.1%`).
2. **Stage 3's reasoning-token efficiency gain disappeared.** On `test.jsonl`, Ultramarine used `17.4%` fewer reasoning tokens (`2,688` vs. `3,254`) and `15.9%` lower latency (`47.8s` vs. `56.8s`). On `reserve.jsonl`, mean reasoning tokens were virtually identical (**`2,562.6` vs. `2,561.6`**) and Ultramarine was slightly slower (`51.4s` vs. `46.7s`).
3. **Arithmetic-aware survival (`H3_v2`) attenuated to null.** The `−4.28 pp` gap on `test.jsonl` shrank to **`−1.76 pp`** (`85.00%` vs. `83.24%`, CI `[−5.28, +1.48]`, `p = 0.1585`, `adj_p = 0.3170`), with pooled claim-denial `OR = 1.0772` (`p = 0.6568`).

### Out-of-Sample Regex Fragility (`G1` & `G2b` FAIL)
The single sharpest engineering lesson from `PREREG_V2` is how quickly a deterministic regex verifier overfits to its calibration issuers. After clearing `G2b` at `13.3%` false alarms (`4/30`) on an unseen sample from `test.jsonl`, deploying the exact same code onto 55 brand-new SEC issuers pushed `G2b` false alarms back up to **`46.7%` (`14/30`, precision `53.3%`, Wilson 95% CI `[36.1%, 69.8%]`)**—and drove `glm_base` `G1b` factual retention to **`71.1%`** (`3.9 pp` shy of the `75.0%` floor).

Inspecting the 30 audited denials ([`manual_audit_sample_30_seed42.md`](https://github.com/KristianKrattiger/diligence-gate/blob/main/data/runs/stage5_reserve_confirmatory/manual_audit_sample_30_seed42.md)) reveals brand-new filing edge cases that never appeared in `test.jsonl`:

* **Mid-sentence HTML page numbers (`glm_base_01`, Yum! 10-K):** A 100% verbatim quote failed `ANCHOR_NOT_FOUND` solely because the EDGAR HTML contained an inline page number (`...reserves for property\n99\nand casualty losses...`).
* **Unicode curly apostrophes (`ultramarine_06`, BXP 10-K):** A 100% verbatim quote failed `ANCHOR_NOT_FOUND` solely on straight `BPLP's` vs. curly `BPLP’s`.
* **Table parenthesis spacing & `1H` shorthand (`ultramarine_07`, `ultramarine_12`, Rithm 10-Q):** Verbatim table rows failed on `( 5,470 )` vs. `(5,470)` spacing, and `1H 2020` (where Stage 4 calibrated `H1`, not `1H`) was tokenized as bare `1`.
* **Short dates, plurals, and domain acronyms:** `9/30/20` parsed as `20` (`ultramarine_05`), singular `"Nordic Bond"` vs. verbatim `"Nordic Bonds"` (`glm_base_06`), `"OPEB"` for `"other postretirement benefits"` (`glm_base_04`), JPMorgan's `"The Firm"` (`ultramarine_01`), and `"TMTG"` where the manifest alias was `"DWAC"` (`ultramarine_15`).

At the same time, **`16/30` (`53.3%`)** of denials were genuine provenance catches—omitted cross-chunk operands (`$373M` beginning loans, `$19.7B` lease debt, `$125M` gross proceeds, `3,413,280` options, `$1,116M` reserve) and unverified prompt rates (`7.96% / 8.69%`, `glm_base_13`).

### What DID Replicate Across Both Independent Splits
1. **RL lift survives in-place redaction—led by `risk-awareness`.** On `reserve.jsonl`, Ultramarine's `+2.01 pp` raw overall edge (`0.2890 → 0.3091`, `p = 0.0692`) **survived Gate v2.1 intact at `+2.13 pp`** (`0.2014 → 0.2227`). Most notably, `risk-awareness` replicated strongly across both splits: `+3.69 pp` raw on `test`, and `+5.98 pp` raw → **`+7.74 pp` gated** on `reserve` (`0.0640 → 0.1414`, 95% CI **`[+1.27, +14.30]`**). Gate v2.1 also preserved `~70%` of `analytical-reasoning` (`0.1980 / 0.2011` vs. `0.2681 / 0.2960` raw).
2. **Strict verbatim quoting and prose-smuggling drift replicated cleanly.** On `reserve.jsonl`, Ultramarine's strict verbatim survival dropped **`−4.07 pp`** (`64.77% → 60.70%`, 95% CI **`[−7.87, −0.33]`**, excluding zero), `NOT_FOUND` quotes remained **`1.70×` higher** (`39` vs. `23`), and Pass-2 smuggled prose numbers remained **`1.31×` higher** (`84` vs. `64`).
3. **Token confidence remained uncorrelated with grounding.** Spearman correlation between `mean_logprob` and Gate v2.1 survival was again statistically null on both arms (`glm_base ρ = +0.129, p = 0.348`; `ultramarine ρ = −0.0776, p = 0.573`).

![Cross-Split Consistency of RL Source-Provenance Drift](./figures/fig4_provenance_drift_pooled.svg)

### Exploratory Pooled `N = 134` Meta-Summary (`79` Test + `55` Reserve)
> *Label discipline:* Pooling spent `test.jsonl` and sealed `reserve.jsonl` is **explicitly exploratory** (non-confirmatory), computed directly from per-task JSON artifacts ([`pooled_n134_summary.json`](https://github.com/KristianKrattiger/diligence-gate/blob/main/study/analysis/pooled_n134_summary.json)).

| Exploratory Pooled Endpoint (`N = 134` paired) | `glm_base` (A) | `ultramarine` (B) | Delta (`B − A`) | 95% Bootstrap CI | Two-Sided `p` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Raw Overall Rubric** | `0.2831` | **`0.3098`** | **`+2.67 pp`** | `[+1.16, +4.18]` | `0.0007` |
| **Raw `factual-accuracy`** | `0.3218` | **`0.3453`** | **`+2.35 pp`** | `[+0.77, +3.95]` | `0.0034` |
| **Raw `analytical-reasoning`** | `0.2571` | `0.2777` | `+2.06 pp` | `[-1.36, +5.50]` | `0.2499` |
| **Raw `risk-awareness`** | `0.1856` | **`0.2319`** | **`+4.63 pp`** | `[+1.43, +7.72]` | `0.0044` |
| **Gate v2/v2.1 `arith_aware` Survival** | `0.8801` | `0.8477` | **`−3.24 pp`** | `[-5.88, -0.67]` | `0.0140` |
| **Gate v2/v2.1 `strict` Verbatim Survival** | `0.6537` | `0.6246` | **`−2.91 pp`** | `[-5.71, -0.03]` | `0.0484` |
| **Provenance Drift Counts (`N = 134`)** | `40` `NOT_FOUND` / `2` `CHUNK_UNK` / `125` smug. | **`78` `NOT_FOUND` / `13` `CHUNK_UNK` / `185` smug.** | `1.95×` / `6.50×` / `1.48×` | `2.38%` vs. `1.42%` quote miss rate | — |

The pooled `+2.67 pp` raw rubric lift lands almost directly on top of Paper Instruments' published `+2.4 pp` headline, while confirming a modest (`~3 pp`), persistent verbatim-quoting and prose-provenance drift rather than a catastrophic collapse in verified quality.

---

## 5. Mechanistic Context: Bimodal LoRA Weight Forensics (Phase 4a)

To contextualize where non-verifiable rubric RL actually moved parameters relative to base `GLM-5.3-Flash`, we ran exact thin-QR + `r × r` SVD across all **`5,076,623,360` adapter parameters (`36,784` modules, `10.15 GB`)** of `paperinstruments/Ultramarine-1-Flash-LoRA` (`r = 64, alpha = 64`, `65.7s` on RTX 4070; [`lora_forensics.json`](https://github.com/KristianKrattiger/diligence-gate/blob/main/data/runs/stage4_lora/lora_forensics.json), [`docs/STAGE4_LORA_FORENSICS.md`](https://github.com/KristianKrattiger/diligence-gate/blob/main/docs/STAGE4_LORA_FORENSICS.md)).

![Static LoRA Forensics on Ultramarine-1-Flash-LoRA](./figures/fig3_lora_bimodal_footprint.svg)

The weight geometry is sharply **bimodal**:

1. **Frozen routers and zero MoE expert specialization.** Exactly **`0` MoE router (`mlp.gate`) tensors** exist in the adapter; token-to-expert routing is untouched up to upstream activation shifts. Across all `36,288` routed-expert modules (`42` MoE layers `L3–L44` × `288` experts, carrying **`97.16%`** of total squared Frobenius energy), update energy is nearly flat across both depth (`2.33%–2.41%` per layer) and experts (**`Gini = 0.0029`** across `12,096` `(layer, expert)` units, per-layer range `0.0016–0.0033`). Routed-expert `w2` (`down_proj`, `48.43%` of total energy) remains almost completely isotropic full-rank (**`PR = 55.97 / 64`**, `top1 = 4.1%`). Non-verifiable rubric RL did not carve out specialist "finance experts."
2. **All `10/10` largest individual updates are MLA `kv_b_proj`.** In GLM-5.3-Flash's 3:1 hybrid attention stack (`34` gated linear-recurrence layers + `11` Multi-Head Latent Attention layers every 4th layer `L3..L43`), every single one of the top 10 largest modules in the 5.08B-param checkpoint is **`self_attn.kv_b_proj`** (the compressed-KV-to-head readout projection), peaking at **`L43`** (`‖ΔW‖_F = 0.2805`, `‖ΔW‖_2 = 0.1332`—**`3.8×`** mean expert Frobenius norm and **`5.8×`** its spectral norm).
3. **Rank-4 to rank-5 behavioral steering concentrates in gated-recurrence memory gates.** In stark contrast to full-rank routed experts, the 34 recurrent memory-gating projections collapsed onto narrow low-rank steering subspaces: **`attn_gated_aux::g_b_proj`** (`PR = 4.20 / 64`, **`top1 = 47.2%`**) and **`attn_gated_aux::f_b_proj`** (`PR = 5.28 / 64`, **`top1 = 39.1%`**), alongside early dense MLPs (`L0–L2` `up_proj` `PR = 7.88 / 64`, `top1 = 44.3%`).

**Explicit non-causal caveat:** Static weight norms cannot prove whether the `+2.67 pp` synthesis/risk lift or the `1.95×` `NOT_FOUND` verbatim-quoting drift originates in `kv_b_proj`/`g_b_proj` versus the `97.16%` diffuse expert mass; proving causality requires inference-time selective-LoRA ablation (e.g., loading only attention LoRA vs. only MoE expert LoRA on a self-hosted `GLM-5.3-Flash` checkpoint). Still, heavy adaptation of KV readout (`kv_b_proj`) and recurrent state gating (`g_b_proj`, `f_b_proj`) is mechanistically compatible with stronger thematic synthesis and risk framing paired with looser exact-copy quoting.

---

## 6. Strict *Shows / Does Not Show* & Engineering Takeaways

### What the Complete 5-Stage Study Shows — and Does Not Show

| Shows | Does *Not* Show |
| :--- | :--- |
| **Intrinsic RL lift without search harness:** `+3.13 pp` confirmatory on `test` (`N = 79`), `+2.01 pp` (null) on `reserve` (`N = 55`), `+2.67 pp` (`p = 0.0007`) exploratory pooled (`N = 134`), led by `risk-awareness` (`+4.63 pp` pooled; `+7.74 pp` gated on reserve). | A clean, guardrail-passing confirmatory verdict on deterministic grounding survival (`G1` and `G2b` failed on both Stage 3 and Stage 5). |
| **Persistent verbatim-quoting & prose-smuggling drift:** `1.70–2.29×` more `NOT_FOUND` quotes, `1.31–1.66×` more smuggled prose numbers blocked, and `−4.07 pp` strict survival on reserve (CI `[−7.87, −0.33]`). | That deterministic gating erases RL's factual advantage (`H2_v2` `+3.78 pp` DiD failed to replicate on reserve: `−0.99 pp`, `p = 0.7026`). |
| **In-place redaction fixes reconstruction collapse** (`analytical-reasoning` `~5% → ~70%`, `risk-awareness` negative `→` positive) while blocking prose smuggling (`310` unverified numbers across `N = 134`). | That regex-based deterministic gates generalize cleanly across unseen SEC issuers without upstream ingestion normalization (`13.3% → 46.7%` FA drift). |
| **Off-the-shelf MNLI DeBERTa fails on SEC filings** (`71–100%` abstention) and **token logprobs cannot predict grounding** (`ρ ∈ [−0.08, +0.13]`). | Causal attribution of behavioral shifts to `kv_b_proj` / `g_b_proj` vs. routed experts (requires selective-LoRA inference ablation) or removal of the Fireworks vs. Paper Instruments FP8 serving-stack confound. |

### Four Concrete Engineering Lessons for Production Verification Gates

1. **Normalize SEC ingestion upstream—never patch HTML artifacts inside verification regexes.** Three of Stage 5's false alarms (`\n99\n` mid-sentence page numbers, curly `’` vs. straight `'`, and `( 5,470 )` parenthesis spaces) belong in canonical filing ingestion, not downstream verifier heuristics. Deterministic quote matching should run over NFKC-normalized, page-break-stripped, whitespace-canonical text while retaining original byte offsets for audit links.
2. **Treat deterministic regex gates as statistical models that overfit their calibration set.** Passing an `86.7%`-precision audit on unseen claims from the *same* 80 calibration issuers (`test.jsonl`) gave a dangerously optimistic estimate of precision on *new* issuers (`53.3%` on `reserve.jsonl`). Any rule-based financial verifier needs issuer-disjoint holdout validation and periodic precision audits, just like a trained classifier.
3. **Do not deploy off-the-shelf MNLI cross-encoders over financial tables or derived arithmetic.** General-domain NLI confuses adjacent fiscal years for contradictions (`full_con = 0.700`), penalizes unit scaling (`con = 0.999`), and misses multi-step math (`5.4%` entailment). Use deterministic unit-aware AST math for quantitative claims and reserve learned verifiers (fine-tuned on financial tables or targeted LLM spot-checkers) only for residual lexical paraphrases (`OPEB`, `The Firm`, `TMTG`).
4. **Keep a sealed prospective reserve split in every serious eval project.** Without `data/splits/reserve.jsonl`, this study would have shipped two overconfident claims—that Gate v2 generalized at `86.7%` precision and that deterministic gating wiped out Ultramarine's factual advantage (`+3.78 pp` DiD). Spending `~$7` on a pre-committed `N = 55` reserve test turned an overfit post-hoc narrative into a durable, honest empirical result.
