"""Analyze DiligenceBench and generate a deterministic, frozen dev split (N=15).

Usage:
    python scripts/prepare_splits.py --dev-n 15 --seed 20261127
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "diligence_bench.jsonl"
SPLITS_DIR = ROOT / "data" / "splits"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_rubric(raw: str | dict) -> dict:
    return json.loads(raw) if isinstance(raw, str) else raw


def summarize_dataset(rows: list[dict]) -> dict:
    crit_counts: list[int] = []
    neg_counts: list[int] = []
    sec_counts: collections.Counter[str] = collections.Counter()

    for r in rows:
        rub = parse_rubric(r["rubric"])
        c, n = 0, 0
        for sec in rub.get("sections", []):
            sec_counts[sec.get("id") or sec.get("title") or "unknown"] += 1
            for cr in sec.get("criteria", []):
                c += 1
                if cr.get("weight", 0) < 0:
                    n += 1
        crit_counts.append(c)
        neg_counts.append(n)

    return {
        "total_rows": len(rows),
        "total_criteria": sum(crit_counts),
        "mean_criteria_per_task": round(sum(crit_counts) / max(len(rows), 1), 2),
        "min_criteria": min(crit_counts) if crit_counts else 0,
        "max_criteria": max(crit_counts) if crit_counts else 0,
        "total_negative_criteria": sum(neg_counts),
        "rows_with_negative_criteria": sum(1 for x in neg_counts if x > 0),
        "top_sections": sec_counts.most_common(12),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev-n", type=int, default=15)
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    rows = [json.loads(line) for line in RAW_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    summary = summarize_dataset(rows)
    print(json.dumps(summary, indent=2))

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    dev_path = SPLITS_DIR / "dev.jsonl"
    pool_path = SPLITS_DIR / "pool_remaining.jsonl"
    manifest_path = SPLITS_DIR / "MANIFEST.json"

    if manifest_path.exists() and not args.force:
        print(f"\nSplit manifest already exists at {manifest_path}; pass --force to regenerate.")
        return

    # Deterministic stratified-by-bucket draw across datasetId order (which spans sectors/issuers)
    # plus balanced coverage of tasks with negative-weight criteria.
    rng = random.Random(args.seed)
    indexed = list(rows)
    # Bucket into `dev_n` equal-sized strata by datasetId so dev spans the full dataset uniformly
    indexed.sort(key=lambda r: int(r["datasetId"]))
    dev_rows: list[dict] = []
    dev_ids: set[int] = set()
    stratum_size = len(indexed) / args.dev_n
    for i in range(args.dev_n):
        lo = round(i * stratum_size)
        hi = round((i + 1) * stratum_size)
        bucket = indexed[lo:hi]
        # Prefer tasks with negative-weight active-error criteria when available so Stage 1 calibrates H3
        with_neg = [
            r
            for r in bucket
            if any(
                cr.get("weight", 0) < 0
                for sec in parse_rubric(r["rubric"]).get("sections", [])
                for cr in sec.get("criteria", [])
            )
        ]
        choice = rng.choice(with_neg if with_neg else bucket)
        dev_rows.append(choice)
        dev_ids.add(int(choice["datasetId"]))

    pool_rows = [r for r in indexed if int(r["datasetId"]) not in dev_ids]
    assert len(dev_rows) == args.dev_n
    assert len(dev_rows) + len(pool_rows) == len(rows)

    dev_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in dev_rows) + "\n", encoding="utf-8")
    pool_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in pool_rows) + "\n", encoding="utf-8")

    manifest = {
        "source_dataset": "paperinstruments/diligence-bench",
        "raw_file": "data/raw/diligence_bench.jsonl",
        "raw_sha256": sha256_file(RAW_PATH),
        "raw_rows": len(rows),
        "dataset_summary": summary,
        "dev_seed": args.seed,
        "dev_file": "data/splits/dev.jsonl",
        "dev_sha256": sha256_file(dev_path),
        "dev_count": len(dev_rows),
        "dev_dataset_ids": sorted(dev_ids),
        "pool_remaining_file": "data/splits/pool_remaining.jsonl",
        "pool_remaining_sha256": sha256_file(pool_path),
        "pool_remaining_count": len(pool_rows),
        "note": "dev.jsonl is SPENT for Stage 1 engineering/calibration and MUST be excluded from Stage 3 confirmatory runs. Test split will be drawn from pool_remaining.jsonl using the Stage 2 PREREG.md registration commit SHA.",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote frozen dev split ({len(dev_rows)} tasks) and remaining pool ({len(pool_rows)} tasks).")
    print("\nDev tasks:")
    for r in dev_rows:
        q = r["query"].replace("\n", " ")[:110]
        print(f"  [{int(r['datasetId']):>3}] {q}")


if __name__ == "__main__":
    main()
