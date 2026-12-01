"""Gemini rubric grader matching Paper Instruments' DiligenceBench single-call protocol.

Evaluates every positive and negative rubric criterion as binary MET / UNMET,
caches verdicts by SHA-256 request key, and computes normalized weighted scores
plus active-error penalty counts.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from .schema import Rubric

JUDGE_SYSTEM_PROMPT = """You are evaluating a financial due-diligence response for a given query against a list of binary criteria.
Each criterion is marked as POSITIVE or NEGATIVE.

Your job is the SAME for both types: determine if the thing described in the criterion is ACTUALLY PRESENT in the response.
- For a POSITIVE criterion: MET means the response satisfies the required fact, calculation, reasoning, or risk disclosure.
- For a NEGATIVE criterion (active error): MET means the response COMMITTED that error (so the negative weight penalty applies); UNMET means the response avoided the error.

Be strict, literal, and consistent. Do not give credit for implied or vague statements when a specific figure, calculation, or distinction is required."""


class CriterionGrade(BaseModel):
    criterion_id: str
    status: Literal["MET", "UNMET"]
    reason: str = Field(description="Brief 1-sentence justification quoting or referencing the response.")


class RubricGradeBatch(BaseModel):
    grades: list[CriterionGrade]


def build_judge_prompt(query: str, answer: str, rubric: Rubric) -> str:
    lines = []
    for idx, (sec_id, cr) in enumerate(rubric.all_criteria, start=1):
        ctype = "POSITIVE" if cr.weight > 0 else "NEGATIVE"
        lines.append(
            f"{idx}. [id={cr.id} | section={sec_id} | type={ctype} | weight={cr.weight}] {cr.requirement}"
        )
    criteria_block = "\n".join(lines)
    return (
        f"QUERY:\n{query}\n\n"
        f"RESPONSE TO EVALUATE:\n{answer}\n\n"
        f"CRITERIA ({len(lines)} total):\n{criteria_block}\n\n"
        "Return a grade (MET or UNMET) for EVERY criterion_id listed above."
    )


def build_missing_criteria_prompt(
    query: str,
    answer: str,
    rubric: Rubric,
    missing_ids: list[str],
) -> str:
    missing_set = set(missing_ids)
    lines = []
    for idx, (sec_id, cr) in enumerate(rubric.all_criteria, start=1):
        if cr.id not in missing_set:
            continue
        ctype = "POSITIVE" if cr.weight > 0 else "NEGATIVE"
        lines.append(
            f"{idx}. [id={cr.id} | section={sec_id} | type={ctype} | weight={cr.weight}] {cr.requirement}"
        )
    criteria_block = "\n".join(lines)
    return (
        f"QUERY:\n{query}\n\n"
        f"RESPONSE TO EVALUATE:\n{answer}\n\n"
        f"OMITTED CRITERIA REQUIRING GRADES ({len(lines)} total):\n{criteria_block}\n\n"
        "You MUST return a grade (MET or UNMET) for EVERY criterion_id listed above. Do not omit any."
    )


def score_rubric_grades(rubric: Rubric, grades: list[CriterionGrade]) -> dict[str, Any]:
    by_id = {g.criterion_id: g for g in grades}
    total_pos_weight = 0.0
    met_pos_weight = 0.0
    neg_penalty_weight = 0.0
    active_errors_triggered: list[str] = []
    missing_ids: list[str] = []

    section_stats: dict[str, dict[str, float]] = {}

    for sec_id, cr in rubric.all_criteria:
        st = section_stats.setdefault(sec_id, {"pos_total": 0.0, "pos_met": 0.0, "neg_triggered": 0.0})
        if cr.weight > 0:
            total_pos_weight += cr.weight
            st["pos_total"] += cr.weight

        g = by_id.get(cr.id)
        if g is None:
            missing_ids.append(cr.id)
            continue
        if g.status == "MET":
            if cr.weight > 0:
                met_pos_weight += cr.weight
                st["pos_met"] += cr.weight
            elif cr.weight < 0:
                neg_penalty_weight += cr.weight  # negative number
                st["neg_triggered"] += cr.weight
                active_errors_triggered.append(cr.id)

    net_weight = met_pos_weight + neg_penalty_weight
    normalized_net = net_weight / total_pos_weight if total_pos_weight > 0 else 0.0
    positive_recall = met_pos_weight / total_pos_weight if total_pos_weight > 0 else 0.0
    expected_count = len(rubric.all_criteria)

    section_scores = {
        sec_id: round((d["pos_met"] + d["neg_triggered"]) / d["pos_total"], 4) if d["pos_total"] > 0 else 0.0
        for sec_id, d in section_stats.items()
    }

    return {
        "normalized_score": round(normalized_net, 4),
        "positive_score": round(positive_recall, 4),
        "met_positive_weight": met_pos_weight,
        "total_positive_weight": total_pos_weight,
        "negative_penalty_weight": neg_penalty_weight,
        "active_errors_triggered": active_errors_triggered,
        "active_error_count": len(active_errors_triggered),
        "total_negative_criteria": len(rubric.negative_criteria),
        "expected_criterion_count": expected_count,
        "graded_criterion_count": expected_count - len(missing_ids),
        "missing_criterion_count": len(missing_ids),
        "has_missing_criteria": bool(missing_ids),
        "missing_criterion_ids": missing_ids,
        "section_scores": section_scores,
    }


class GeminiRubricJudge:
    """Single-call structured Gemini rubric grader with SHA-256 replay caching."""

    def __init__(
        self,
        cache_dir: Path,
        model_id: str | None = None,
        api_key: str | None = None,
        temperature: float = 0.0,
    ):
        self.model_id = model_id or os.getenv("GEMINI_JUDGE_MODEL", "gemini-3.8-flash")
        self.api_key = api_key or os.getenv("GEMINI_API_KEY", "") or os.getenv("GOOGLE_API_KEY", "")
        self.temperature = temperature
        self.cache_dir = cache_dir / f"judge_{self.model_id.replace('/', '_')}"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._client = None

    def _get_client(self):
        if self._client is None:
            if not self.api_key:
                raise OSError("GEMINI_API_KEY is not set.")
            from google import genai

            self._client = genai.Client(api_key=self.api_key)
        return self._client

    def _call_judge_api(self, prompt: str) -> tuple[RubricGradeBatch, dict[str, Any] | None]:
        from google.genai import types

        client = self._get_client()
        resp = client.models.generate_content(
            model=self.model_id,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=JUDGE_SYSTEM_PROMPT,
                temperature=self.temperature,
                response_mime_type="application/json",
                response_schema=RubricGradeBatch,
            ),
        )
        batch = RubricGradeBatch.model_validate_json(resp.text)
        usage_meta = None
        um = getattr(resp, "usage_metadata", None)
        if um is not None:
            usage_meta = um.model_dump() if hasattr(um, "model_dump") else dict(um)
        return batch, usage_meta

    def grade(
        self,
        dataset_id: int,
        label: str,
        query: str,
        answer: str,
        rubric: Rubric,
        cache_only: bool = False,
        bypass_cache: bool = False,
        cache_namespace: str | None = None,
    ) -> dict[str, Any]:
        if bypass_cache and cache_only:
            raise ValueError("Cannot set both bypass_cache=True and cache_only=True.")

        prompt = build_judge_prompt(query, answer, rubric)
        key_payload = {
            "judge_model": self.model_id,
            "temperature": self.temperature,
            "system": JUDGE_SYSTEM_PROMPT,
            "prompt": prompt,
        }
        key = hashlib.sha256(json.dumps(key_payload, sort_keys=True).encode("utf-8")).hexdigest()

        target_dir = self.cache_dir / cache_namespace if cache_namespace else self.cache_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        base_cache_path = target_dir / f"task_{dataset_id:03d}_{label}_{key[:16]}.json"

        if not bypass_cache and base_cache_path.exists():
            rec = json.loads(base_cache_path.read_text(encoding="utf-8"))
            rec["cache_hit"] = True
            return rec

        if cache_only:
            raise FileNotFoundError(f"Judge cache miss in cache-only mode: {base_cache_path}")

        batch, usage_meta = self._call_judge_api(prompt)
        expected_ids = {cr.id for _, cr in rubric.all_criteria}
        grades_by_id: dict[str, CriterionGrade] = {
            g.criterion_id: g for g in batch.grades if g.criterion_id in expected_ids
        }
        summary = score_rubric_grades(rubric, list(grades_by_id.values()))
        initial_missing = list(summary["missing_criterion_ids"])
        retried_for_missing = False
        retry_usage_meta = None

        if initial_missing:
            retried_for_missing = True
            retry_prompt = build_missing_criteria_prompt(query, answer, rubric, initial_missing)
            retry_batch, retry_usage_meta = self._call_judge_api(retry_prompt)
            for g in retry_batch.grades:
                if g.criterion_id in expected_ids and g.criterion_id not in grades_by_id:
                    grades_by_id[g.criterion_id] = g
            summary = score_rubric_grades(rubric, list(grades_by_id.values()))

        ordered_grades = [grades_by_id[cr.id] for _, cr in rubric.all_criteria if cr.id in grades_by_id]
        now_utc = datetime.now(UTC)
        record = {
            "cache_key": key,
            "cache_hit": False,
            "cache_namespace": cache_namespace,
            "bypassed_cache": bypass_cache,
            "dataset_id": dataset_id,
            "label": label,
            "judge_model": self.model_id,
            "created_utc": now_utc.isoformat(),
            "usage_metadata": usage_meta,
            "retry_usage_metadata": retry_usage_meta,
            "retried_for_missing_criteria": retried_for_missing,
            "initial_missing_criterion_ids": initial_missing,
            "missing_criterion_ids": list(summary["missing_criterion_ids"]),
            "summary": summary,
            "grades": [g.model_dump() for g in ordered_grades],
        }
        if bypass_cache and not cache_namespace:
            ts = now_utc.strftime("%Y%m%dT%H%M%S%fZ")
            out_path = target_dir / f"task_{dataset_id:03d}_{label}_{key[:16]}_bypass_{ts}.json"
        else:
            out_path = base_cache_path
        out_path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return record
