"""OpenAI-compatible proposer client with SHA-256 replay caching.

Supports both Arm A (GLM-5.3-Flash via any OpenAI-compatible provider) and
Arm B (Ultramarine-1-Flash via api.paperinstruments.com/v1) under identical
prompts, sampling controls, reasoning capture, and top_logprobs capture.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from openai import BadRequestError, OpenAI
from pydantic import ValidationError

from .schema import ModelProposalResponse, PinnedChunk

SYSTEM_PROMPT = """You are a financial due-diligence analyst operating under a strict deterministic verification gate.

You are given:
1. A DiligenceBench analytical question.
2. Pinned excerpts from SEC EDGAR filings, each labeled with a `chunk_id`.

Rules:
- Ground every factual figure and disclosure strictly in the provided SEC excerpts.
- Do NOT fabricate numbers, dates, or quotes that do not appear in the excerpts.
- If a figure is absent from the excerpts, state the data gap explicitly instead of guessing.
- Return ONLY a valid JSON object matching this exact schema (no prose outside JSON):
{
  "answer": "<complete executive summary answering the user's question in the requested format>",
  "claims": [
    {
      "claim_id": "c1",
      "text": "<single concise atomic claim backing the answer>",
      "kind": "extracted",
      "citations": [
        {"chunk_id": "<exact chunk_id from excerpts>", "quote": "<EXACT verbatim substring copied character-for-character from that chunk>"}
      ]
    },
    {
      "claim_id": "c2",
      "text": "<derived calculation claim>",
      "kind": "derived",
      "citations": [
        {"chunk_id": "<exact chunk_id>", "quote": "<EXACT verbatim substring containing operand(s)>"}
      ],
      "derivations": [
        {
          "formula": "a - b",
          "operands": {"a": 1.21, "b": 0.39},
          "claimed_result": 0.82,
          "unit": "percentage points"
        }
      ]
    }
  ],
  "assumptions": ["<explicit material assumption or data gap>"]
}

CRITICAL:
- Output STRICT valid JSON only (never unquoted math expressions like `0.47 - 0.22` as JSON values).
- Every `quote` MUST be an exact, unmodified verbatim substring of its cited chunk text—do not paraphrase, add ellipses, or alter punctuation.
- For `kind == "derived"`, put each separate calculation as its own entry in `derivations` with a single Python arithmetic expression (`formula`), numeric `operands`, and a single JSON number for `claimed_result` (never a string)."""


@dataclass(frozen=True)
class ArmConfig:
    arm_name: str
    model_id: str
    base_url: str
    api_key: str
    temperature: float = 0.0
    seed: int = 42
    max_tokens: int = 8192
    reasoning_effort: str | None = "max"
    request_logprobs: bool = True
    top_logprobs: int = 5


def arm_from_env(arm_name: str) -> ArmConfig:
    temp = float(os.getenv("INFERENCE_TEMPERATURE", "0.0"))
    seed = int(os.getenv("INFERENCE_SEED", "42"))
    max_tokens = int(os.getenv("INFERENCE_MAX_TOKENS", "8192"))
    reasoning = os.getenv("INFERENCE_REASONING_EFFORT", "max") or None

    if arm_name == "ultramarine":
        api_key = os.getenv("PAPERINSTRUMENTS_API_KEY", "")
        if not api_key:
            raise OSError("PAPERINSTRUMENTS_API_KEY is not set.")
        return ArmConfig(
            arm_name="ultramarine",
            model_id=os.getenv("ULTRAMARINE_MODEL_ID", "ultramarine-1-flash"),
            base_url=os.getenv("ULTRAMARINE_BASE_URL", "https://api.paperinstruments.com/v1"),
            api_key=api_key,
            temperature=temp,
            seed=seed,
            max_tokens=max_tokens,
            reasoning_effort=reasoning,
        )
    if arm_name == "glm_base":
        api_key = os.getenv("BASE_MODEL_API_KEY", "")
        if not api_key:
            raise OSError("BASE_MODEL_API_KEY is not set.")
        return ArmConfig(
            arm_name="glm_base",
            model_id=os.getenv("BASE_MODEL_ID", "z-ai/glm-5.3-flash"),
            base_url=os.getenv("BASE_MODEL_BASE_URL", "https://openrouter.ai/api/v1"),
            api_key=api_key,
            temperature=temp,
            seed=seed,
            max_tokens=max_tokens,
            reasoning_effort=reasoning,
        )
    raise ValueError(f"Unknown arm '{arm_name}'. Expected 'ultramarine' or 'glm_base'.")


def build_user_prompt(query: str, chunks: list[PinnedChunk]) -> str:
    blocks = [
        f"=== CHUNK {c.chunk_id} (doc={c.doc_id}, bytes={c.byte_start}:{c.byte_end}) ===\n{c.text}"
        for c in chunks
    ]
    joined = "\n\n".join(blocks)
    return f"QUESTION:\n{query}\n\nPINNED SEC FILING EXCERPTS:\n\n{joined}"


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse JSON response, handling optional ```json fences cleanly."""
    s = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", s, re.DOTALL)
    if fence:
        s = fence.group(1)
    else:
        first = s.find("{")
        last = s.rfind("}")
        if first != -1 and last != -1 and last > first:
            s = s[first : last + 1]
    return json.loads(s)


def cache_key(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


class CachedProposerClient:
    """Calls an OpenAI-compatible endpoint with deterministic on-disk replay caching."""

    def __init__(self, config: ArmConfig, cache_dir: Path):
        self.config = config
        self.cache_dir = cache_dir / config.arm_name
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._client = OpenAI(base_url=config.base_url, api_key=config.api_key)

    def propose(
        self,
        dataset_id: int,
        query: str,
        chunks: list[PinnedChunk],
        cache_only: bool = False,
    ) -> dict[str, Any]:
        user_msg = build_user_prompt(query, chunks)
        req_fingerprint = {
            "arm": self.config.arm_name,
            "model": self.config.model_id,
            "base_url": self.config.base_url,
            "temperature": self.config.temperature,
            "seed": self.config.seed,
            "max_tokens": self.config.max_tokens,
            "reasoning_effort": self.config.reasoning_effort,
            "system": SYSTEM_PROMPT,
            "user": user_msg,
        }
        key = cache_key(req_fingerprint)
        cache_path = self.cache_dir / f"task_{dataset_id:03d}_{key[:16]}.json"
        if cache_path.exists():
            record = json.loads(cache_path.read_text(encoding="utf-8"))
            record["cache_hit"] = True
            return record

        if cache_only:
            raise FileNotFoundError(f"Cache miss in cache-only mode: {cache_path}")

        kwargs: dict[str, Any] = {
            "model": self.config.model_id,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            "temperature": self.config.temperature,
            "seed": self.config.seed,
            "max_tokens": self.config.max_tokens,
            "response_format": {"type": "json_object"},
        }
        if self.config.request_logprobs:
            kwargs["logprobs"] = True
            kwargs["top_logprobs"] = self.config.top_logprobs
        extra_body: dict[str, Any] = {}
        if self.config.reasoning_effort:
            extra_body["reasoning_effort"] = self.config.reasoning_effort
        if extra_body:
            kwargs["extra_body"] = extra_body

        t0 = time.monotonic()
        try:
            completion = self._client.chat.completions.create(**kwargs)
        except BadRequestError:
            # Fallback retry without optional params only if provider returns HTTP 400 rejecting them
            kwargs.pop("logprobs", None)
            kwargs.pop("top_logprobs", None)
            kwargs.pop("extra_body", None)
            kwargs.pop("response_format", None)
            completion = self._client.chat.completions.create(**kwargs)
        elapsed_ms = int((time.monotonic() - t0) * 1000)

        choice = completion.choices[0]
        msg = choice.message
        content = msg.content or ""
        reasoning_content = getattr(msg, "reasoning_content", None)
        if reasoning_content is None and hasattr(msg, "model_extra") and msg.model_extra:
            reasoning_content = msg.model_extra.get("reasoning_content") or msg.model_extra.get("reasoning")

        logprobs_summary = None
        if getattr(choice, "logprobs", None) is not None:
            try:
                lp_dump = choice.logprobs.model_dump()
                lp_items = lp_dump.get("content") or []
                vals = [float(x["logprob"]) for x in lp_items if isinstance(x, dict) and x.get("logprob") is not None]
                if vals:
                    vals_sorted = sorted(vals)
                    p10_idx = max(0, int(len(vals_sorted) * 0.10) - 1)
                    logprobs_summary = {
                        "token_count": len(vals),
                        "mean_logprob": round(sum(vals) / len(vals), 5),
                        "min_logprob": round(vals_sorted[0], 5),
                        "p10_logprob": round(vals_sorted[p10_idx], 5),
                        "max_logprob": round(vals_sorted[-1], 5),
                    }
            except (AttributeError, TypeError, ValueError):
                logprobs_summary = None

        parse_error: str | None = None
        parsed: dict[str, Any] | None = None
        try:
            obj = extract_json_object(content)
            validated = ModelProposalResponse.model_validate(obj)
            parsed = validated.model_dump()
        except (json.JSONDecodeError, ValidationError, ValueError, TypeError) as exc:
            parse_error = f"{type(exc).__name__}: {exc}"

        usage = completion.usage.model_dump() if completion.usage else None
        record = {
            "cache_key": key,
            "cache_hit": False,
            "dataset_id": dataset_id,
            "arm": self.config.arm_name,
            "model_requested": self.config.model_id,
            "model_returned": getattr(completion, "model", None),
            "base_url": self.config.base_url,
            "created_utc": datetime.now(UTC).isoformat(),
            "elapsed_ms": elapsed_ms,
            "finish_reason": choice.finish_reason,
            "usage": usage,
            "reasoning_content": reasoning_content,
            "raw_content": content,
            "parsed": parsed,
            "parse_error": parse_error,
            "logprobs_present": logprobs_summary is not None,
            "logprobs_summary": logprobs_summary,
            "chunk_ids": [c.chunk_id for c in chunks],
        }
        cache_path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return record
