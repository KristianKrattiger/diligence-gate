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

    def grade(
        self,
        dataset_id: int,
        label: str,
        query: str,
        answer: str,
        rubric: Rubric,
        cache_only: bool = False,
    ) -> dict[str, Any]:
        prompt = build_judge_prompt(query, answer, rubric)
        key_payload = {
            "judge_model": self.model_id,
            "temperature": self.temperature,
            "system": JUDGE_SYSTEM_PROMPT,
            "prompt": prompt,
        }
        key = hashlib.sha256(json.dumps(key_payload, sort_keys=True).encode("utf-8")).hexdigest()
        cache_path = self.cache_dir / f"task_{dataset_id:03d}_{label}_{key[:16]}.json"
        if cache_path.exists():
            rec = json.loads(cache_path.read_text(encoding="utf-8"))
            rec["cache_hit"] = True
            return rec

        if cache_only:
            raise FileNotFoundError(f"Judge cache miss in cache-only mode: {cache_path}")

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
        summary = score_rubric_grades(rubric, batch.grades)
        record = {
            "cache_key": key,
            "cache_hit": False,
            "dataset_id": dataset_id,
            "label": label,
            "judge_model": self.model_id,
            "created_utc": datetime.now(UTC).isoformat(),
            "summary": summary,
            "grades": [g.model_dump() for g in batch.grades],
        }
        cache_path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return record
