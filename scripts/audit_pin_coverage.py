"""Empirical G-Pin audit on the dev split (zero API spend).

Checks how many factual-accuracy numeric literals referenced in each dev task's
rubric appear inside (a) the full pinned SEC filings and (b) the top-K BM25 chunks.
Note: uses dev split ONLY for Stage 1 retrieval/pinning calibration—NEVER run on test split!
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from diligence_gate.sec_pin import load_task_chunks, retrieve_top_chunks

ROOT = Path(__file__).resolve().parents[1]
NUM_RE = re.compile(r"\b\d[\d,]*(?:\.\d+)?\b")
YEAR_SET = {str(y) for y in range(2015, 2028)}


def extract_rubric_numbers(rubric_obj: dict) -> list[str]:
    nums: list[str] = []
    for sec in rubric_obj.get("sections", []):
        if sec.get("id") != "factual-accuracy":
            continue
        for cr in sec.get("criteria", []):
            req = cr.get("requirement", "")
            # Skip criteria that explicitly ask to "Calculates" a derived number
            if "calculates" in req.lower():
                continue
            for n in NUM_RE.findall(req):
                clean = n.replace(",", "")
                if clean in YEAR_SET or len(clean) == 1:
                    continue
                nums.append(clean)
    return list(dict.fromkeys(nums))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default=str(ROOT / "data" / "splits" / "dev.jsonl"))
    parser.add_argument("--top-k", type=int, default=18)
    args = parser.parse_args()

    rows = [json.loads(line) for line in Path(args.split).read_text(encoding="utf-8").splitlines() if line.strip()]
    corpora_dir = ROOT / "data" / "corpora"

    total_nums = 0
    in_all_total = 0
    in_top_total = 0

    for row in rows:
        tid = int(row["datasetId"])
        rub = json.loads(row["rubric"]) if isinstance(row["rubric"], str) else row["rubric"]
        nums = extract_rubric_numbers(rub)
        chunks = load_task_chunks(corpora_dir, tid)
        top = retrieve_top_chunks(row["query"], chunks, top_k=args.top_k)

        all_text = "\n".join(c.text for c in chunks).replace(",", "")
        top_text = "\n".join(c.text for c in top).replace(",", "")

        in_all = sum(1 for n in nums if n in all_text)
        in_top = sum(1 for n in nums if n in top_text)
        total_nums += len(nums)
        in_all_total += in_all
        in_top_total += in_top
        print(
            f"[task {tid:>3}] chunks={len(chunks):>3} | rubric_nums={len(nums):>2} "
            f"| in_pinned={in_all:>2}/{len(nums):<2} ({in_all/max(len(nums),1):>5.0%}) "
            f"| in_top{args.top_k}={in_top:>2}/{len(nums):<2} ({in_top/max(len(nums),1):>5.0%})"
        )

    print(
        f"\nAGGREGATE (dev N={len(rows)}): "
        f"in_pinned={in_all_total}/{total_nums} ({in_all_total/max(total_nums,1):.1%}), "
        f"in_top{args.top_k}={in_top_total}/{total_nums} ({in_top_total/max(total_nums,1):.1%})"
    )


if __name__ == "__main__":
    main()
