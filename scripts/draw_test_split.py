"""Draw the Stage 3 confirmatory test split from data/splits/pool_remaining.jsonl
using the Stage 2 PREREG.md registration commit SHA as the sole RNG seed.

Usage (ONLY after committing study/PREREG.md):
    python scripts/draw_test_split.py --commit <registration_sha> --n 80
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPLITS_DIR = ROOT / "data" / "splits"
DEV_PATH = SPLITS_DIR / "dev.jsonl"
POOL_PATH = SPLITS_DIR / "pool_remaining.jsonl"
TEST_PATH = SPLITS_DIR / "test.jsonl"
RESERVE_PATH = SPLITS_DIR / "reserve.jsonl"
TEST_MANIFEST_PATH = SPLITS_DIR / "TEST_MANIFEST.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--commit", required=True, help="Git commit SHA that registered study/PREREG.md")
    parser.add_argument("--n", type=int, default=80, help="Number of held-out confirmatory test tasks")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if TEST_MANIFEST_PATH.exists() and not args.force:
        raise SystemExit(f"{TEST_MANIFEST_PATH} already exists; refusing to overwrite registered test split.")

    hex_prefix = args.commit.strip()[:16]
    seed = int(hex_prefix, 16)

    dev_ids = {int(json.loads(line)["datasetId"]) for line in DEV_PATH.read_text(encoding="utf-8").splitlines() if line.strip()}
    pool_rows = [json.loads(line) for line in POOL_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    pool_ids = {int(r["datasetId"]) for r in pool_rows}
    if dev_ids & pool_ids:
        raise RuntimeError(f"Split contamination detected: overlapping IDs {sorted(dev_ids & pool_ids)}")
    if args.n > len(pool_rows):
        raise ValueError(f"Requested n={args.n} exceeds pool size {len(pool_rows)}")

    rng = random.Random(seed)
    shuffled = list(pool_rows)
    rng.shuffle(shuffled)
    test_rows = sorted(shuffled[: args.n], key=lambda r: int(r["datasetId"]))
    reserve_rows = sorted(shuffled[args.n :], key=lambda r: int(r["datasetId"]))

    TEST_PATH.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in test_rows) + "\n", encoding="utf-8")
    RESERVE_PATH.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in reserve_rows) + "\n", encoding="utf-8")

    manifest = {
        "registration_commit": args.commit.strip(),
        "seed_hex_16": hex_prefix,
        "seed_int": seed,
        "pool_remaining_sha256": sha256_file(POOL_PATH),
        "dev_excluded_count": len(dev_ids),
        "test_count": len(test_rows),
        "test_sha256": sha256_file(TEST_PATH),
        "test_dataset_ids": [int(r["datasetId"]) for r in test_rows],
        "reserve_count": len(reserve_rows),
        "reserve_sha256": sha256_file(RESERVE_PATH),
    }
    TEST_MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Registered test split (n={len(test_rows)}) seeded from {args.commit.strip()} -> {TEST_PATH}")


if __name__ == "__main__":
    main()
