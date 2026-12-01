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

from openai import OpenAI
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


PREREG_LOCKED_ENDPOINTS: dict[str, dict[str, str]] = {
    "glm_base": {
        "base_url": "https://api.fireworks.ai/inference/v1",
        "model_id": "accounts/fireworks/models/glm-5p3-flash",
    },
    "ultramarine": {
        "base_url": "https://api.paperinstruments.com/v1",
        "model_id": "ultramarine-1-flash",
    },
}

PREREG_LOCKED_SAMPLING: dict[str, Any] = {
    "temperature": 0.0,
    "seed": 42,
    "max_tokens": 32768,
    "reasoning_effort": "high",
    "request_logprobs": True,
    "top_logprobs": 5,
    "max_retries": 3,
}


@dataclass(frozen=True)
class ArmConfig:
    arm_name: str
    model_id: str
    base_url: str
    api_key: str
    temperature: float = 0.0
    seed: int = 42
    max_tokens: int = 32768
    reasoning_effort: str | None = "high"
    request_logprobs: bool = True
    top_logprobs: int = 5
    max_retries: int = 3

    def public_dict(self) -> dict[str, Any]:
        """Serializable config view with API key redacted for run manifests."""
        return {
            "arm_name": self.arm_name,
            "model_id": self.model_id,
            "base_url": self.base_url,
            "api_key_present": bool(self.api_key),
            "temperature": self.temperature,
            "seed": self.seed,
            "max_tokens": self.max_tokens,
            "reasoning_effort": self.reasoning_effort,
            "request_logprobs": self.request_logprobs,
            "top_logprobs": self.top_logprobs,
            "max_retries": self.max_retries,
            "response_format": {"type": "json_object"},
        }


def validate_prereg_config(
    cfg: ArmConfig,
    *,
    top_k: int | None = None,
    phi_abstain: float | None = None,
    skip_nli: bool | None = None,
) -> list[str]:
    """Validate an ArmConfig (and optional CLI gate params) against PREREG.md §3."""
    errors: list[str] = []
    expected_ep = PREREG_LOCKED_ENDPOINTS.get(cfg.arm_name)
    if expected_ep is None:
        errors.append(f"Unknown arm '{cfg.arm_name}' not in PREREG_LOCKED_ENDPOINTS.")
    else:
        if cfg.base_url.rstrip("/") != expected_ep["base_url"].rstrip("/"):
            errors.append(
                f"{cfg.arm_name}: base_url={cfg.base_url!r} != PREREG {expected_ep['base_url']!r}"
            )
        if cfg.model_id != expected_ep["model_id"]:
            errors.append(
                f"{cfg.arm_name}: model_id={cfg.model_id!r} != PREREG {expected_ep['model_id']!r}"
            )

    if abs(cfg.temperature - PREREG_LOCKED_SAMPLING["temperature"]) > 1e-9:
        errors.append(f"{cfg.arm_name}: temperature={cfg.temperature} != PREREG 0.0")
    if cfg.seed != PREREG_LOCKED_SAMPLING["seed"]:
        errors.append(f"{cfg.arm_name}: seed={cfg.seed} != PREREG 42")
    if cfg.max_tokens != PREREG_LOCKED_SAMPLING["max_tokens"]:
        errors.append(f"{cfg.arm_name}: max_tokens={cfg.max_tokens} != PREREG 32768")
    if cfg.reasoning_effort != PREREG_LOCKED_SAMPLING["reasoning_effort"]:
        errors.append(f"{cfg.arm_name}: reasoning_effort={cfg.reasoning_effort!r} != PREREG 'high'")
    if cfg.request_logprobs is not PREREG_LOCKED_SAMPLING["request_logprobs"]:
        errors.append(f"{cfg.arm_name}: request_logprobs={cfg.request_logprobs} != PREREG True")
    if cfg.top_logprobs != PREREG_LOCKED_SAMPLING["top_logprobs"]:
        errors.append(f"{cfg.arm_name}: top_logprobs={cfg.top_logprobs} != PREREG 5")
    if cfg.max_retries != PREREG_LOCKED_SAMPLING["max_retries"]:
        errors.append(f"{cfg.arm_name}: max_retries={cfg.max_retries} != PREREG 3")

    if top_k is not None and top_k != 40:
        errors.append(f"top_k={top_k} != PREREG 40")
    if phi_abstain is not None and abs(phi_abstain - 0.50) > 1e-9:
        errors.append(f"phi_abstain={phi_abstain} != PREREG 0.50")
    if skip_nli is not None and skip_nli is not True:
        errors.append(f"skip_nli={skip_nli} != PREREG True (purely deterministic gate locked in §3)")
    return errors


def assert_prereg_config(
    configs: list[ArmConfig],
    *,
    top_k: int | None = None,
    phi_abstain: float | None = None,
    skip_nli: bool | None = None,
) -> None:
    """Raise ValueError if any resolved config deviates from PREREG.md §3."""
    all_errors: list[str] = []
    for i, cfg in enumerate(configs):
        all_errors.extend(
            validate_prereg_config(
                cfg,
                top_k=top_k if i == 0 else None,
                phi_abstain=phi_abstain if i == 0 else None,
                skip_nli=skip_nli if i == 0 else None,
            )
        )
    if all_errors:
        joined = "\n  - ".join(all_errors)
        raise ValueError(f"PREREG.md §3 strict config check failed:\n  - {joined}")


def arm_from_env(arm_name: str) -> ArmConfig:
    temp = float(os.getenv("INFERENCE_TEMPERATURE", "0.0"))
    seed = int(os.getenv("INFERENCE_SEED", "42"))
    max_tokens = int(os.getenv("INFERENCE_MAX_TOKENS", "32768"))
    reasoning = os.getenv("INFERENCE_REASONING_EFFORT", "high") or None
    max_retries = int(os.getenv("INFERENCE_MAX_RETRIES", "3"))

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
            max_retries=max_retries,
        )
    if arm_name == "glm_base":
        api_key = os.getenv("BASE_MODEL_API_KEY", "")
        if not api_key:
            raise OSError("BASE_MODEL_API_KEY is not set.")
        return ArmConfig(
            arm_name="glm_base",
            model_id=os.getenv("BASE_MODEL_ID", "accounts/fireworks/models/glm-5p3-flash"),
            base_url=os.getenv("BASE_MODEL_BASE_URL", "https://api.fireworks.ai/inference/v1"),
            api_key=api_key,
            temperature=temp,
            seed=seed,
            max_tokens=max_tokens,
            reasoning_effort=reasoning,
            max_retries=max_retries,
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
        self._client = OpenAI(
            base_url=config.base_url,
            api_key=config.api_key,
            max_retries=config.max_retries,
        )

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
        # No silent BadRequestError fallback: dropping response_format/logprobs/reasoning_effort
        # would break cross-arm parity; fail hard so the call is logged and counted against G-API.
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
            "degraded_request": False,
            "request_params": {
                "temperature": self.config.temperature,
                "seed": self.config.seed,
                "max_tokens": self.config.max_tokens,
                "reasoning_effort": self.config.reasoning_effort,
                "response_format": {"type": "json_object"},
                "logprobs": self.config.request_logprobs,
                "top_logprobs": self.config.top_logprobs,
                "max_retries": self.config.max_retries,
            },
            "logprobs_present": logprobs_summary is not None,
            "logprobs_summary": logprobs_summary,
            "chunk_ids": [c.chunk_id for c in chunks],
        }
        cache_path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return record
