"""Static LoRA Forensics for paperinstruments/Ultramarine-1-Flash-LoRA (Stage 4a).

Memory-safe exact low-rank spectral/Frobenius analysis via thin QR + r x r SVD:
never materializes dense (d_out x d_in) Delta-W matrices.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

DEFAULT_REPO_ID = "paperinstruments/Ultramarine-1-Flash-LoRA"
LAYER_RE = re.compile(r"\.layers\.(\d+)\.")
EXPERT_RE = re.compile(r"\.experts\.(\d+)\.")


def classify_module(module_key: str) -> tuple[str, str]:
    """Return (family, submodule_leaf) for a LoRA base module key."""
    leaf = module_key.split(".")[-1]
    k = module_key.lower()

    if "self_attn" in k or "attn" in k:
        if leaf in {"f_a_proj", "f_b_proj", "g_a_proj", "g_b_proj", "b_proj"}:
            return "attn_gated_aux", leaf
        return "attention", leaf
    if leaf in {"f_a_proj", "f_b_proj", "g_a_proj", "g_b_proj", "b_proj"}:
        return "linear_or_gated_proj", leaf
    if "shared_expert" in k or "shared_experts" in k:
        return "moe_shared_expert", leaf
    if ".experts." in k or ".experts" in k or "block_sparse_moe" in k:
        if "gate" in leaf and "gate_proj" not in leaf and "gate_up" not in leaf:
            return "moe_router", leaf
        return "moe_routed_expert", leaf
    if ".mlp.gate" in k and "gate_proj" not in k and "gate_up" not in k:
        return "moe_router", leaf
    if ".mlp." in k:
        return "dense_mlp", leaf
    if "embed" in k:
        return "embedding", leaf
    if "lm_head" in k:
        return "lm_head", leaf
    if "norm" in k:
        return "norm", leaf
    return "other", leaf


def parse_layer_idx(module_key: str) -> int | None:
    m = LAYER_RE.search(module_key)
    return int(m.group(1)) if m else None


def parse_expert_idx(module_key: str) -> int | None:
    m = EXPERT_RE.search(module_key)
    return int(m.group(1)) if m else None


def exact_lora_metrics_2d(
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    scale: float,
    device: torch.device,
) -> dict[str, float]:
    """Compute exact Frobenius norm, spectral norm, and effective rank of scale * (B @ A)."""
    # lora_a: (r, d_in), lora_b: (d_out, r)
    a = lora_a.to(device=device, dtype=torch.float32)
    b = lora_b.to(device=device, dtype=torch.float32)
    r_b = torch.linalg.qr(b, mode="r").R  # (r, r)
    r_a = torch.linalg.qr(a.T, mode="r").R  # (r, r)
    core = scale * (r_b @ r_a.T)
    sv = torch.linalg.svdvals(core).detach().cpu().numpy().astype(np.float64)

    sv_sq = sv * sv
    frob_sq = float(sv_sq.sum())
    frob = math.sqrt(max(frob_sq, 0.0))
    spec = float(sv[0]) if len(sv) else 0.0

    # Roy-Vetterli effective rank from singular value distribution
    sv_pos = sv[sv > 1e-12]
    if len(sv_pos) > 0:
        p = sv_pos / sv_pos.sum()
        erank = float(math.exp(-np.sum(p * np.log(p))))
    else:
        erank = 0.0

    # Participation ratio (energy effective rank): (sum sv^2)^2 / sum sv^4
    sv4_sum = float(np.sum(sv_sq * sv_sq))
    pr = (frob_sq * frob_sq / sv4_sum) if sv4_sum > 1e-30 else 0.0
    top1_energy = (float(sv_sq[0]) / frob_sq) if frob_sq > 1e-30 else 0.0
    top4_energy = (float(sv_sq[:4].sum()) / frob_sq) if frob_sq > 1e-30 else 0.0

    return {
        "rank": int(lora_a.shape[0]),
        "d_in": int(lora_a.shape[1]),
        "d_out": int(lora_b.shape[0]),
        "frob_norm": frob,
        "frob_sq": frob_sq,
        "spectral_norm": spec,
        "effective_rank": erank,
        "participation_ratio": pr,
        "top1_energy_share": top1_energy,
        "top4_energy_share": top4_energy,
        "lora_a_frob": float(torch.linalg.norm(a).item()),
        "lora_b_frob": float(torch.linalg.norm(b).item()),
    }


def exact_lora_metrics_batched_3d(
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    scale: float,
    device: torch.device,
) -> list[dict[str, float]]:
    """Batched exact QR + r x r SVD for 3D MoE expert LoRAs with optional batch-1 broadcasting.

    Handles:
      - A: (1, r, d_in), B: (E, d_out, r)  (shared A, per-expert B — e.g. w1/w3)
      - A: (E, r, d_in), B: (1, d_out, r)  (per-expert A, shared B — e.g. w2)
      - A: (E, r, d_in), B: (E, d_out, r)  (per-expert A and B)
    """
    a = lora_a.to(device=device, dtype=torch.float32)
    b = lora_b.to(device=device, dtype=torch.float32)
    e_a, r_val, d_in = a.shape
    e_b, d_out, _ = b.shape
    n_exp = max(e_a, e_b)

    r_b = torch.linalg.qr(b, mode="r").R  # (e_b, r, r)
    r_a = torch.linalg.qr(a.transpose(-2, -1), mode="r").R  # (e_a, r, r)
    if e_b == 1 and n_exp > 1:
        r_b = r_b.expand(n_exp, -1, -1)
    if e_a == 1 and n_exp > 1:
        r_a = r_a.expand(n_exp, -1, -1)

    core = scale * torch.bmm(r_b, r_a.transpose(-2, -1))  # (n_exp, r, r)
    sv_all = torch.linalg.svdvals(core).detach().cpu().numpy().astype(np.float64)  # (n_exp, r)

    a_norms = torch.linalg.norm(a.reshape(e_a, -1), dim=-1).detach().cpu().tolist()
    b_norms = torch.linalg.norm(b.reshape(e_b, -1), dim=-1).detach().cpu().tolist()

    out: list[dict[str, float]] = []
    for e in range(n_exp):
        sv = sv_all[e]
        sv_sq = sv * sv
        frob_sq = float(sv_sq.sum())
        frob = math.sqrt(max(frob_sq, 0.0))
        spec = float(sv[0]) if len(sv) else 0.0
        sv_pos = sv[sv > 1e-12]
        if len(sv_pos) > 0:
            p = sv_pos / sv_pos.sum()
            erank = float(math.exp(-np.sum(p * np.log(p))))
        else:
            erank = 0.0
        sv4_sum = float(np.sum(sv_sq * sv_sq))
        pr = (frob_sq * frob_sq / sv4_sum) if sv4_sum > 1e-30 else 0.0
        top1_energy = (float(sv_sq[0]) / frob_sq) if frob_sq > 1e-30 else 0.0
        top4_energy = (float(sv_sq[:4].sum()) / frob_sq) if frob_sq > 1e-30 else 0.0
        out.append(
            {
                "rank": int(r_val),
                "d_in": int(d_in),
                "d_out": int(d_out),
                "frob_norm": frob,
                "frob_sq": frob_sq,
                "spectral_norm": spec,
                "effective_rank": erank,
                "participation_ratio": pr,
                "top1_energy_share": top1_energy,
                "top4_energy_share": top4_energy,
                "lora_a_frob": float(a_norms[0 if e_a == 1 else e]),
                "lora_b_frob": float(b_norms[0 if e_b == 1 else e]),
            }
        )
    return out


def gini_coefficient(values: list[float]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0 or np.all(arr == 0):
        return 0.0
    arr = np.sort(np.abs(arr))
    n = arr.size
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * arr) / (n * np.sum(arr))) - (n + 1.0) / n)


def download_adapter(repo_id: str, local_dir: Path | None = None) -> Path:
    t0 = time.monotonic()
    kwargs: dict[str, Any] = {"repo_id": repo_id}
    if local_dir is not None:
        kwargs["local_dir"] = str(local_dir)
    path = Path(snapshot_download(**kwargs))
    elapsed = time.monotonic() - t0
    print(f"Snapshot ready at {path} ({elapsed:.1f}s)", flush=True)
    return path


def inspect_adapter(adapter_dir: Path, device_str: str = "auto") -> dict[str, Any]:
    cfg_path = adapter_dir / "adapter_config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing {cfg_path}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    r_default = int(cfg.get("r", 16))
    alpha_default = float(cfg.get("lora_alpha", r_default))
    use_rslora = bool(cfg.get("use_rslora", False))
    r_pattern: dict[str, int] = cfg.get("rank_pattern") or {}
    alpha_pattern: dict[str, float] = cfg.get("alpha_pattern") or {}

    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)
    print(f"Running static LoRA forensics on {adapter_dir} using device={device}", flush=True)

    # Locate safetensors shards
    st_files = sorted(adapter_dir.glob("*.safetensors"))
    if not st_files:
        raise FileNotFoundError(f"No .safetensors files found in {adapter_dir}")

    # Index all keys -> shard file
    key_to_shard: dict[str, Path] = {}
    tensor_shapes: dict[str, list[int]] = {}
    tensor_dtypes: dict[str, str] = {}
    total_params = 0
    for st_file in st_files:
        with safe_open(str(st_file), framework="pt", device="cpu") as f:
            for k in f.keys():
                key_to_shard[k] = st_file
                sl = f.get_slice(k)
                shape = list(sl.get_shape())
                tensor_shapes[k] = shape
                tensor_dtypes[k] = str(sl.get_dtype())
                total_params += math.prod(shape)

    # Pair lora_A and lora_B keys
    pairs: dict[str, dict[str, str]] = defaultdict(dict)
    non_lora_keys: list[str] = []
    for k in sorted(key_to_shard):
        if ".lora_A." in k or k.endswith(".lora_A"):
            base = k.replace(".lora_A.weight", "").replace(".lora_A.default.weight", "").replace(".lora_A", "")
            pairs[base]["A"] = k
        elif ".lora_B." in k or k.endswith(".lora_B"):
            base = k.replace(".lora_B.weight", "").replace(".lora_B.default.weight", "").replace(".lora_B", "")
            pairs[base]["B"] = k
        else:
            non_lora_keys.append(k)

    print(
        f"Indexed {len(key_to_shard)} tensors ({total_params:,} params) across {len(st_files)} shard(s): "
        f"{len(pairs)} LoRA pairs, {len(non_lora_keys)} non-LoRA tensors.",
        flush=True,
    )

    # Group pairs by shard to minimize open handles
    shard_handles: dict[Path, Any] = {}

    def get_tensor(key: str) -> torch.Tensor:
        p = key_to_shard[key]
        if p not in shard_handles:
            shard_handles[p] = safe_open(str(p), framework="pt", device="cpu")
        return shard_handles[p].get_tensor(key)

    records: list[dict[str, Any]] = []
    non_lora_records: list[dict[str, Any]] = []
    t0 = time.monotonic()

    try:
        for idx, (base_key, ab) in enumerate(sorted(pairs.items()), start=1):
            if "A" not in ab or "B" not in ab:
                non_lora_keys.extend(ab.values())
                continue
            ta = get_tensor(ab["A"])
            tb = get_tensor(ab["B"])

            # Resolve rank/alpha pattern overrides if any
            r_val = r_default
            alpha_val = alpha_default
            for pat, val in r_pattern.items():
                if pat in base_key:
                    r_val = int(val)
            for pat, val in alpha_pattern.items():
                if pat in base_key:
                    alpha_val = float(val)
            scale = alpha_val / (math.sqrt(r_val) if use_rslora else r_val)

            family, leaf = classify_module(base_key)
            layer_idx = parse_layer_idx(base_key)
            expert_idx = parse_expert_idx(base_key)

            if ta.ndim == 2 and tb.ndim == 2:
                # Ensure orientation: A is (r, d_in), B is (d_out, r)
                if ta.shape[0] != tb.shape[1] and ta.shape[1] == tb.shape[0]:
                    ta, tb = ta.T, tb.T
                m = exact_lora_metrics_2d(ta, tb, scale=scale, device=device)
                records.append(
                    {
                        "module": base_key,
                        "family": family,
                        "submodule": leaf,
                        "layer": layer_idx,
                        "expert": expert_idx,
                        "scale": scale,
                        "params": int(ta.numel() + tb.numel()),
                        **m,
                    }
                )
            elif ta.ndim == 3 and tb.ndim == 3 and (
                ta.shape[0] == tb.shape[0] or ta.shape[0] == 1 or tb.shape[0] == 1
            ):
                # Batched 3D experts with optional batch-1 broadcasting:
                # e.g. w1/w3: A=(1, r, d_in), B=(E, d_out, r); w2: A=(E, r, d_in), B=(1, d_out, r)
                n_exp = max(int(ta.shape[0]), int(tb.shape[0]))
                # Attribute shared factor params fractionally so total params sum exactly to checkpoint size
                params_per_expert = (ta.numel() + tb.numel()) / n_exp
                metrics_list = exact_lora_metrics_batched_3d(ta, tb, scale=scale, device=device)
                for e, m in enumerate(metrics_list):
                    records.append(
                        {
                            "module": f"{base_key}[{e}]",
                            "family": family,
                            "submodule": leaf,
                            "layer": layer_idx,
                            "expert": e,
                            "scale": scale,
                            "params": params_per_expert,
                            "shared_a": bool(ta.shape[0] == 1),
                            "shared_b": bool(tb.shape[0] == 1),
                            **m,
                        }
                    )
            else:
                non_lora_records.append(
                    {
                        "module": base_key,
                        "note": f"Unexpected ndim A={list(ta.shape)} B={list(tb.shape)}",
                        "params": int(ta.numel() + tb.numel()),
                    }
                )

            if idx % 200 == 0 or idx == len(pairs):
                print(f"  processed {idx}/{len(pairs)} LoRA module pairs ({time.monotonic() - t0:.1f}s)", flush=True)

        for nk in sorted(set(non_lora_keys)):
            t = get_tensor(nk).to(dtype=torch.float32)
            fn = float(torch.linalg.norm(t).item())
            fam, leaf = classify_module(nk)
            non_lora_records.append(
                {
                    "key": nk,
                    "family": fam,
                    "submodule": leaf,
                    "layer": parse_layer_idx(nk),
                    "shape": list(t.shape),
                    "dtype": tensor_dtypes.get(nk),
                    "params": int(t.numel()),
                    "frob_norm": fn,
                    "frob_sq": fn * fn,
                }
            )
    finally:
        shard_handles.clear()

    # Aggregations
    total_frob_sq = sum(r["frob_sq"] for r in records)

    def _agg_group(group: list[dict[str, Any]]) -> dict[str, Any]:
        fsq = sum(r["frob_sq"] for r in group)
        fnorms = [r["frob_norm"] for r in group]
        snorms = [r["spectral_norm"] for r in group]
        eranks = [r["effective_rank"] for r in group]
        prs = [r["participation_ratio"] for r in group]
        top1s = [r["top1_energy_share"] for r in group]
        return {
            "count": len(group),
            "params": int(round(sum(r["params"] for r in group))),
            "total_frob_norm": round(math.sqrt(fsq), 6),
            "energy_share": round(fsq / total_frob_sq, 6) if total_frob_sq > 0 else 0.0,
            "mean_frob_norm": round(float(np.mean(fnorms)), 6) if fnorms else 0.0,
            "median_frob_norm": round(float(np.median(fnorms)), 6) if fnorms else 0.0,
            "max_frob_norm": round(float(np.max(fnorms)), 6) if fnorms else 0.0,
            "mean_spectral_norm": round(float(np.mean(snorms)), 6) if snorms else 0.0,
            "mean_effective_rank": round(float(np.mean(eranks)), 4) if eranks else 0.0,
            "mean_participation_ratio": round(float(np.mean(prs)), 4) if prs else 0.0,
            "mean_top1_energy_share": round(float(np.mean(top1s)), 4) if top1s else 0.0,
        }

    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_submodule: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_layer: dict[int, list[dict[str, Any]]] = defaultdict(list)
    by_layer_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    expert_energy: dict[tuple[int, int], float] = defaultdict(float)

    for r in records:
        by_family[r["family"]].append(r)
        by_submodule[f"{r['family']}::{r['submodule']}"].append(r)
        if r["layer"] is not None:
            by_layer[r["layer"]].append(r)
            by_layer_family[f"L{r['layer']:02d}::{r['family']}"].append(r)
            if r["expert"] is not None:
                expert_energy[(r["layer"], r["expert"])] += r["frob_sq"]

    # Layer depth terciles (early / middle / late)
    layer_ids = sorted(by_layer.keys())
    depth_summary: dict[str, Any] = {}
    if layer_ids:
        n_layers = len(layer_ids)
        t1 = n_layers // 3
        t2 = (2 * n_layers) // 3
        buckets = {
            f"early (L{layer_ids[0]}..L{layer_ids[max(t1 - 1, 0)]})": [
                r for lid in layer_ids[:t1] for r in by_layer[lid]
            ],
            f"middle (L{layer_ids[t1]}..L{layer_ids[max(t2 - 1, t1)]})": [
                r for lid in layer_ids[t1:t2] for r in by_layer[lid]
            ],
            f"late (L{layer_ids[t2]}..L{layer_ids[-1]})": [
                r for lid in layer_ids[t2:] for r in by_layer[lid]
            ],
        }
        depth_summary = {k: _agg_group(v) for k, v in buckets.items() if v}

    # Expert inequality (if routed experts exist)
    expert_inequality: dict[str, Any] = {}
    if expert_energy:
        per_layer_ginis: dict[str, float] = {}
        by_layer_exp: dict[int, list[float]] = defaultdict(list)
        for (lid, _eid), esq in expert_energy.items():
            by_layer_exp[lid].append(math.sqrt(esq))
        for lid, vals in sorted(by_layer_exp.items()):
            per_layer_ginis[str(lid)] = round(gini_coefficient(vals), 4)
        all_exp_norms = [math.sqrt(v) for v in expert_energy.values()]
        expert_inequality = {
            "num_layer_expert_units": len(all_exp_norms),
            "overall_gini_frob": round(gini_coefficient(all_exp_norms), 4),
            "mean_per_layer_gini_frob": round(float(np.mean(list(per_layer_ginis.values()))), 4),
            "min_per_layer_gini_frob": round(float(np.min(list(per_layer_ginis.values()))), 4),
            "max_per_layer_gini_frob": round(float(np.max(list(per_layer_ginis.values()))), 4),
            "per_layer_gini": per_layer_ginis,
        }

    top_modules = sorted(records, key=lambda x: x["frob_norm"], reverse=True)[:25]
    bottom_modules = sorted(records, key=lambda x: x["frob_norm"])[:15]

    return {
        "adapter_dir": str(adapter_dir),
        "adapter_config": cfg,
        "summary": {
            "total_safetensor_shards": len(st_files),
            "total_tensors": len(key_to_shard),
            "total_params": total_params,
            "lora_module_count": len(records),
            "non_lora_tensor_count": len(non_lora_records),
            "num_layers_touched": len(layer_ids),
            "layer_min": min(layer_ids) if layer_ids else None,
            "layer_max": max(layer_ids) if layer_ids else None,
            "overall_delta_w": _agg_group(records),
        },
        "by_family": {k: _agg_group(v) for k, v in sorted(by_family.items())},
        "by_submodule": {k: _agg_group(v) for k, v in sorted(by_submodule.items())},
        "by_depth_tercile": depth_summary,
        "by_layer": {str(lid): _agg_group(by_layer[lid]) for lid in layer_ids},
        "expert_inequality": expert_inequality,
        "top_25_modules_by_frob": top_modules,
        "bottom_15_modules_by_frob": bottom_modules,
        "non_lora_tensors": non_lora_records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4a Static LoRA Forensics")
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--local-dir", default=None)
    parser.add_argument("--adapter-dir", default=None, help="Skip download and inspect an existing local snapshot directory")
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", default="data/runs/stage4_lora/lora_forensics.json")
    args = parser.parse_args()

    if args.adapter_dir:
        adapter_dir = Path(args.adapter_dir)
    else:
        local_dir = Path(args.local_dir) if args.local_dir else None
        adapter_dir = download_adapter(args.repo_id, local_dir=local_dir)

    if args.download_only:
        print(f"Download complete: {adapter_dir}")
        return

    report = inspect_adapter(adapter_dir, device_str=args.device)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved static LoRA forensics report -> {out_path}")
    print("\n--- SUMMARY BY FAMILY ---")
    for fam, stats in report["by_family"].items():
        print(
            f"  {fam:<20} n={stats['count']:>5}  params={stats['params']:>12,}  "
            f"frob={stats['total_frob_norm']:>8.3f}  energy={stats['energy_share']:>6.1%}  "
            f"erank={stats['mean_effective_rank']:>5.2f}  top1={stats['mean_top1_energy_share']:>5.1%}"
        )


if __name__ == "__main__":
    main()
