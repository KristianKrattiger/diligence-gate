# Plan: Gate v2.1 In-Place Narrative Redaction (`diligence-gate`)

**Status:** `PROPOSED — AWAITING USER REVIEW` (no code modified yet; zero inference run)  
**Target Module:** `src/diligence_gate/gate_v2.py` (additive option `--reconstruct {concat,redact}`, preserving Gate v2.0 `concat` bit-for-bit)

---

## 1. Problem Isolated by Stage 4 `G1b` Replay

Grading Gate v2.0 (`420c75a`) on all `N = 79` paired Stage 3 tasks proved two things simultaneously:
1. **Over-denial / false-alarm failure is solved:** `G1a` abstention dropped `25.3%/28.7% → 0.0%/3.8%`, `G1b` non-abstained `factual-accuracy` retention rose `62.5%/65.0% → 86.3%/77.8%` (**PASS**), and unseen `G2b` false alarms fell `76.7% → 13.3%` (**PASS**).
2. **The narrative reconstruction tax is still severe on non-factual sections:**
   - `analytical-reasoning`: RAW `0.2495 / 0.2650` → GATED **`0.0130 / 0.0178`** (`~5–7%` retained)
   - `risk-awareness`: RAW `0.2068 / 0.2437` → GATED **`−0.0091 / −0.0051`** (negative)
   - **Cause:** `verify_response_v2` still discards `proposal.answer` and emits `gated_answer = " ".join(admitted_lines)`. Even when `15/16` claims survive (e.g., Task 30 `glm_base`, raw `0.543` → gated `0.133`), dropping `proposal.answer` wipes out headings, causal links, risk ratings (`Dilution risk: MATERIAL AND STRUCTURAL`), and synthesis framing.

---

## 2. Empirical Constraint Measured on 159 Real Stage 3 Proposals (`$0` Audit)

Before designing redaction, we measured how `proposal.answer` maps to `proposal.claims[]` across all `79` `glm_base` and `80` `ultramarine` proposals:

| Measurement (`N = 159` cached proposals) | `glm_base` (`N = 79`) | `ultramarine` (`N = 80`) | Design Implication |
| :--- | :---: | :---: | :--- |
| Mean `raw_answer` vs. `gated_answer` length | `3,781` vs. `2,110` chars (`55.8%`) | `4,479` vs. `2,308` chars (`51.5%`) | Nearly half the text in `raw_answer` is structural/synthesis prose |
| Tasks with **zero denied claims** | `28/79` (`35.4%`) | `19/80` (`23.8%`) | Even at `100%` claim survival, `concat` destroys narrative credit |
| `raw_answer` containing `[c1]` claim IDs | `0/79` (`0.0%`) | `0/80` (`0.0%`) | Cannot rely on inline claim IDs without changing `SYSTEM_PROMPT` |
| **Anti-smuggling alert:** numeric tokens in `raw_answer` NOT verbatim in admitted `claims[]` | `1,250 / 4,728` (**`26.4%`**) | `1,739 / 5,836` (**`29.8%`**) | **Naive redaction (deleting only denied claims) would smuggle unverified prose figures!** |

**Key security invariant:** A valid financial verification gate **must not** let a model smuggle an unverified number or entity into `proposal.answer` by omitting it from `claims[]`. Therefore, in-place redaction must enforce **both** denied-claim suppression **and** admitted-evidence provenance on every surviving prose sentence.

---

## 3. Proposed Gate v2.1 Architecture: Zero-Prompt-Change 2-Pass Deterministic Redaction

Keep `SYSTEM_PROMPT` **100% frozen** (maintaining direct comparability with Stage 3 and protecting `G-API` `98.8%/100.0%` parse rates). Replace only the final reconstruction step when `reconstruct_mode="redact"` (and `not abstained`):

### Algorithm (`reconstruct_redacted_answer`)
1. **Structure-preserving segmentation:** Split `proposal.answer` into paragraph/bullet blocks (`\n`) and sentences (respecting financial abbreviations like `Inc.`, `U.S.`, `No.`, `Corp.`, `vs.`, `Fig.`, `$1.5M`, decimal numbers, and numbered headings like `1)` / `2)`).
2. **Build the Admitted Evidence Envelope (strictly scoped to *admitted* claims only):**
   - `admitted_text`: concatenation of all `v.text` where `v.arith_aware_admitted == True`
   - `admitted_chunks_text`: union of chunk texts cited by **admitted** claims ONLY (chunks cited exclusively by denied claims are excluded!)
   - `admitted_exempt_nums`: union of all verified `deriv_computed` outputs + intermediate AST values from admitted derived claims
   - `denied_fingerprints`: for each denied claim `d`, collect its `arith_aware_new_terms` (the exact ungrounded numbers/entities that caused denial) + normalized content-word set
3. **Pass 1 — Denied-Claim Suppression:**
   For each sentence `s` in `proposal.answer`:
   - Redact `s` if `s` contains any **numeric** or **distinctive named-entity** ungrounded token from a denied claim `d` AND shares ≥ 2 content tokens (or ≥ 1 distinctive number) with `d.text`, **OR** has content-token overlap ≥ `0.45` with `d.text` (and higher overlap with `d` than with any admitted claim).
4. **Pass 2 — Anti-Smuggling Provenance Guard on Surviving Prose:**
   For every sentence `s` that survived Pass 1:
   - Run Gate v2's exact `ungrounded_terms_v2(s, admitted_evidence_text, known_names=..., exempt_numbers=admitted_exempt_nums, exempt_terms=..., query_text=query_text, context_years=ctx_years)` (ignoring pure list-marker numbers like leading `1)` / `2.` / `•`).
   - **If `missing == []`:** `s` **survives verbatim in place**! Pure analytical/risk synthesis sentences (e.g., *"Dilution risk: MATERIAL AND STRUCTURAL"*, *"This improvement is only partially durable because..."*) naturally have zero ungrounded numbers/entities and pass untouched.
   - **If `missing != []`:** `s` contains a figure or named entity not backed by any admitted claim or admitted chunk (either an omitted denied figure or a smuggled prose-only claim) → **redact `s`** cleanly (replace sentence with `[REDACTED — unverified detail]` or drop bullet if the entire bullet is redacted, collapsing consecutive markers so prose remains readable).
5. **Auditable Telemetry Logged in `GateReport`:**
   - `redaction_stats`: `total_sentences`, `kept_sentences`, `redacted_pass1_denied`, `redacted_pass2_smuggled`, `smuggled_numbers_blocked`, `char_retention_ratio`.
   - Zero-leak invariant assertion in unit tests: `ungrounded_terms_v2(redacted_answer, admitted_evidence_envelope) == []`.

---

## 4. Verification Plan Before Locking `PREREG_V2.md`

1. **Unit tests (`tests/test_gate_v2_redaction.py`, `$0`):**
   - Pure synthesis + admitted figures → 100% preserved.
   - Denied claim figure in prose → stripped by Pass 1.
   - Smuggled hallucinated figure (`"$999.9M"`) present ONLY in `proposal.answer` and omitted from `claims[]` → stripped by Pass 2 (proves zero smuggling).
   - Decimal / abbreviation / bullet-numbering sentence splitting edge cases.
2. **Offline `$0` Audit on All 159 Stage 3 Proposals:**
   - Run `reconstruct_redacted_answer` across all `79 + 80` cached proposals and verify:
     - `0` ungrounded numeric leaks relative to admitted evidence envelope,
     - Reasonable `char_retention_ratio` (target `~70–90%` on high-survival tasks vs `51–56%` under `concat`),
     - Spot-inspect 10 side-by-side raw vs. redacted answers (5 `glm_base`, 5 `ultramarine`) including Tasks 30 and 64.
3. **Optional Low-Cost `G1b` + Synthesis Retention Spot-Check (`~$0.75–$1.00`):**
   - Grade a seeded 20-task subset (`40` redacted answers × `$0.0238` ≈ **`$0.95`**) of spent `test.jsonl` to confirm:
     - `G1b` `factual-accuracy` retention stays `≥ 80%`,
     - `analytical-reasoning` and `risk-awareness` retention recovers from `~5%` / negative to `≥ 60–75%`,
     - Zero inflation of `active_err` (negative rubric penalties) relative to `raw_answer`.

---

## 5. Trade-Off Decision for User Review

| Option | Engineering / Cost Before `PREREG_V2` | Pros | Cons |
| :--- | :---: | :--- | :--- |
| **Option A: Build & Verify Gate v2.1 (`redact`)** *(Recommended if you want headline gated overall-rubric results)* | ~1 hr code + `$0` offline audit + optional `$0.95` 20-task Gemini spot-check | Solves BOTH Stage 3 gate failures (precision + reconstruction tax); lets `PREREG_V2` report meaningful gated `analytical-reasoning` & `risk-awareness` alongside `factual-accuracy` | Minor calibration step before locking `PREREG_V2.md` |
| **Option B: Lock Gate v2.0 (`concat`) As-Is** | `$0`, ready to register immediately | Already validated on full `N = 79` (`G1` PASS `86.3%/77.8%`, `G2b` PASS `86.7%`); zero extra moving parts | Gated `analytical-reasoning` (`~0.015`) and `risk-awareness` (`< 0`) remain collapsed on `reserve.jsonl` (only `factual-accuracy` gated score is interpretable) |
