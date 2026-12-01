# Stage 4a: Static LoRA Forensics on `paperinstruments/Ultramarine-1-Flash-LoRA`

> **Reading discipline:** Explicitly **exploratory / mechanistic** (`PREREG.md` §6). Static weight analysis quantifies *where* non-verifiable rubric RL moved parameters relative to base `zai-org/GLM-5.3-Flash`; it **contextualizes** behavioral findings from Stage 3 ([`docs/FINDINGS.md`](FINDINGS.md)) and Stage 4b/4c ([`docs/STAGE4_GATE_V2.md`](STAGE4_GATE_V2.md)) without claiming causal attribution without module ablation.

**Artifact:** [`data/runs/stage4_lora/lora_forensics.json`](../data/runs/stage4_lora/lora_forensics.json)  
**Script:** [`scripts/lora_forensics.py`](../scripts/lora_forensics.py) (exact thin-QR + $r \times r$ SVD on RTX 4070; zero dense $\Delta W$ materialization; `65.7s` runtime across all `5,076,623,360` parameters)  
**Adapter:** `paperinstruments/Ultramarine-1-Flash-LoRA` (`r = 64`, `lora_alpha = 64`, scaling $\alpha/r = 1.0$, `use_rslora = False`, `use_dora = False`, `1,244` tensors / `622` LoRA pairs / `0` non-LoRA tensors)

---

## 1. Adapter Architecture & Parameter Layout

Inspecting all `1,244` tensors (`5.077B` adapter params, `10.15 GB` BF16/FP16 safetensors) reveals the exact hybrid structure of `GLM-5.3-Flash` (`45` layers, `L0..L44`) and how Paper Instruments applied LoRA:

- **Hybrid 3:1 Attention Stack (`361` LoRA modules, `228.3M` params):**
  - **34 linear/gated-recurrence attention layers** (`q_proj`, `k_proj`, `v_proj`, `o_proj` + gated auxiliary projections `f_a_proj`, `f_b_proj`, `g_a_proj`, `g_b_proj`, `b_proj`).
  - **11 Multi-Head Latent Attention (MLA) layers** at every 4th layer (`L3, L7, L11, L15, L19, L23, L27, L31, L35, L39, L43`: `q_a_proj`, `q_b_proj`, `kv_a_proj_with_mqa`, `kv_b_proj`, `o_proj`).
- **MoE MLP Stack (`36,423` LoRA modules, `4.848B` params):**
  - `L0..L2`: 3 dense MLP layers (`9` modules, `9.44M` params).
  - `L3..L44`: **42 MoE layers**, each with 1 shared expert (`126` modules, `49.55M` params) + **288 routed experts** (`36,288` expert-projection LoRAs, `4.789B` params = **`94.34%`** of adapter parameters).
  - **Factor-shared MoE LoRA:** Routed experts share `lora_A` `[1, 64, 4096]` across all 288 experts on `w1`/`w3` (with per-expert `lora_B` `[288, 2048, 64]`) and share `lora_B` `[1, 4096, 64]` on `w2` (with per-expert `lora_A` `[288, 64, 2048]`).
- **MoE Routers Frozen:** **`0` router (`mlp.gate`) tensors** appear in the adapter. Non-verifiable rubric RL kept token-to-expert routing identical to base `GLM-5.3-Flash` (up to upstream activation shifts).

---

## 2. Exact Update Energy & Spectral Rank by Module Family

Exact $\|\Delta W\|_F = \|BA\|_F$, spectral norm $\|\Delta W\|_2 = \sigma_1(BA)$, Roy–Vetterli effective rank $\exp(H(\sigma/\sum\sigma))$, participation ratio $(\sum\sigma_i^2)^2 / \sum\sigma_i^4$, and top-1 singular-value energy share $\sigma_1^2 / \|\Delta W\|_F^2$ across all `36,784` LoRA modules (`100.0%` of checkpoint parameters):

| Module Family | Modules | Adapter Params | Total $\|\Delta W\|_F$ | Total Energy Share | Mean $\|\Delta W\|_F$ | Mean $\|\Delta W\|_2$ | Mean Eff. Rank (`/64`) | Mean PR (`/64`) | Mean Top-1 Energy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`moe_routed_expert`** | `36,288` | `4,789,370,880` (`94.3%`) | `14.354` | **`97.16%`** | `0.0743` | `0.0228` | **`61.00`** | **`36.55`** | `11.3%` |
| **`attention`** *(MLA + QKVO)* | `191` | `164,626,432` (`3.2%`) | `1.854` | `1.62%` | **`0.1243`** | **`0.0468`** | `59.29` | `27.09` | `15.7%` |
| **`attn_gated_aux`** *(f/g/b)* | `170` | `63,643,648` (`1.3%`) | `1.290` | `0.78%` | `0.0711` | `0.0446` | **`45.99`** | **`12.25`** | **`29.1%`** |
| **`moe_shared_expert`** | `126` | `49,545,216` (`1.0%`) | `0.859` | `0.35%` | `0.0753` | `0.0323` | `59.65` | `24.16` | `18.1%` |
| **`dense_mlp`** *(L0–L2)* | `9` | `9,437,184` (`0.2%`) | `0.426` | `0.09%` | **`0.1384`** | **`0.0832`** | `54.95` | **`10.23`** | **`36.1%`** |
| **All Modules** | **`36,784`** | **`5,076,623,360`** | **`14.562`** | **`100.0%`** | `0.0745` | `0.0231` | `60.92` | `36.34` | `11.4%` |

---

## 3. Four Key Mechanistic Findings

### Finding 1 — Near-Zero Expert Specialization (Flat Gini = `0.0029`) & Uniform Depth Profile
- Across all `12,096` `(layer, expert)` units (`42` MoE layers × `288` experts), the Frobenius-norm **Gini coefficient is `0.0029`** (per-layer range **`0.0016` to `0.0033`**).
- Layer energy across all 42 MoE layers (`L3..L44`) is nearly flat: **`2.33%` to `2.41%` per layer** (`middle L15..L29 = 35.63%`, `late L30..L44 = 35.43%`, `early L0..L14 = 28.94%` solely because `L0..L2` are dense MLPs).
- **Routed-expert `w2` (`down_proj`, shared `B`)** carries **`48.43%`** of total adapter energy (`w1` and `w3` carry `24.36%` each) and is almost completely isotropic full-rank (**`erank = 63.10 / 64`**, **`PR = 55.97 / 64`**, **`top1 = 4.1%`**).

### Finding 2 — Every Single One of the Top 10 Largest Updates Is MLA `kv_b_proj`
- Ranked by per-module $\|\Delta W\|_F$, **all 10 largest modules in the entire 5.08B-param checkpoint** are `self_attn.kv_b_proj` (the compressed-KV-to-head up-projection in the 11 full-attention MLA layers, led by **`L43` at $\|\Delta W\|_F = 0.2805$, $\|\Delta W\|_2 = 0.1332$** — **`3.8×`** the mean routed-expert Frobenius norm and **`5.8×`** its mean spectral norm).
- Across all 11 MLA layers, `kv_b_proj` averages `frob = 0.2760`, `spec = 0.1038`, followed by `q_b_proj` (`frob = 0.1879`, `spec = 0.0682`).

### Finding 3 — Sharp Low-Rank Behavioral Steering Concentrates in Gated-Recurrence Gates (`g_b_proj`, `f_b_proj`) and Early Dense MLPs
While routed experts stay near full rank (`PR = 36.6–56.0`), a small set of projections collapsed sharply onto rank-4 to rank-9 steering subspaces:

| Submodule | Count | Mean $\|\Delta W\|_F$ | Mean $\|\Delta W\|_2$ | Mean PR (`/64`) | Mean Top-1 Energy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`attn_gated_aux::g_b_proj`** | `34` | `0.1561` | **`0.1070`** | **`4.20`** | **`47.2%`** |
| **`dense_mlp::up_proj`** *(L0–L2)* | `3` | `0.1618` | `0.1054` | **`7.88`** | **`44.3%`** |
| **`attn_gated_aux::f_b_proj`** | `34` | `0.1545` | `0.0961` | **`5.28`** | **`39.1%`** |
| **`dense_mlp::gate_proj`** *(L0–L2)* | `3` | `0.1611` | `0.0978` | **`8.87`** | **`38.0%`** |
| **`moe_shared_expert::down_proj`** | `42` | `0.0943` | `0.0477` | `13.55` | `26.1%` |
| **`attention::o_proj`** | `45` | `0.0936` | `0.0442` | `17.61` | `23.4%` |

### Finding 4 — Contextualizing Stage 3 & Stage 4 Behavioral Results (*Shows / Does Not Show*)
- **What this shows:** Non-verifiable rubric RL on `GLM-5.3-Flash` produced a **bimodal weight footprint**: (1) ultra-diffuse, uniform, near-full-rank adjustments spread across all 288 routed experts (`Gini = 0.0029`, routers untouched), paired with (2) **concentrated high-spectral-norm updates in the 11 MLA KV-readout projections (`kv_b_proj`, top 10/10 largest modules)** and **rank-4/5 steering in the 34 gated-recurrence memory gates (`g_b_proj`, `f_b_proj`)**.
- **Behavioral hypothesis (exploratory):** Heavy adaptation of compressed-KV readout (`kv_b_proj`) and recurrent state gating (`g_b_proj`/`f_b_proj`) is mechanistically compatible with `Ultramarine-1-Flash`'s measured behavioral shift — `−17.4%` fewer reasoning tokens and `+3.13 pp` better factual/risk synthesis alongside `2.3×` more `ANCHOR_NOT_FOUND` quote misses, `6.5×` more `CHUNK_UNKNOWN` citations, and `−4.28 pp` exploratory Gate v2 survival.
- **What this does *not* show:** Static norms cannot prove whether the rubric lift or the verbatim-quoting drift originates in `kv_b_proj`/`g_b_proj` vs. the `97.2%` diffuse routed-expert energy without inference-time selective-LoRA ablation (e.g., applying only attention LoRA vs. only MoE expert LoRA on a self-hosted `GLM-5.3-Flash` checkpoint).
