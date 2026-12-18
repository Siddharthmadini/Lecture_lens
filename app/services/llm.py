"""Structured LLM client with Gemini primary and Groq automatic fallback."""

import json
import logging
import re
import threading
import time
from typing import Any, TypeVar

import httpx
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from pydantic import BaseModel, ValidationError

from app.config import get_settings

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_FALLBACK_MODELS: tuple[str, ...] = (
    GEMINI_MODEL,
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
)
GROQ_MODEL = "openai/gpt-oss-20b"
GROQ_SECONDARY_MODEL = "llama-3.1-8b-instant"
GROQ_CHAT_COMPLETIONS_URL = "https://api.groq.com/openai/v1/chat/completions"

DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_BASE_DELAY_SECONDS = 1.0
GROQ_429_DELAY_MULTIPLIER = 5.0
DEFAULT_TIMEOUT_SECONDS = 90.0
DEFAULT_MAX_OUTPUT_TOKENS = 16384
GROQ_MAX_OUTPUT_TOKENS = 4096
RETRYABLE_HTTP_STATUSES = frozenset({408, 429, 500, 502, 503, 504})

_GROQ_SERIAL_LOCK = threading.Lock()

_SECRET_PATTERN = re.compile(
    r"(AIza[0-9A-Za-z_\-]{6,}|gsk_[0-9A-Za-z_\-]{6,}|key=[0-9A-Za-z_\-]+)"
)


def _sanitize_error_message(exc: BaseException) -> str:
    """Return a safe error summary stripped of potential API keys or long payloads."""
    raw = str(exc).strip().splitlines()[0] if str(exc) else ""
    scrubbed = _SECRET_PATTERN.sub("[REDACTED]", raw)
    return f"{type(exc).__name__}: {scrubbed[:240]}"


def _sanitize_http_body(body: str, limit: int = 300) -> str:
    """Collapse whitespace and scrub secrets from HTTP error response bodies."""
    collapsed = re.sub(r"\s+", " ", (body or "").strip())
    return _SECRET_PATTERN.sub("[REDACTED]", collapsed)[:limit]


_UNSUPPORTED_GEMINI_SCHEMA_KEYS = frozenset(
    {
        "additionalProperties",
        "additional_properties",
        "$schema",
        "$defs",
        "definitions",
        "$id",
        "default",
    }
)


def _sanitize_schema_node(node: Any, defs: dict[str, Any]) -> Any:
    """Recursively inline $ref definitions and strip Gemini-unsupported JSON Schema keys."""
    if isinstance(node, list):
        return [_sanitize_schema_node(item, defs) for item in node]
    if not isinstance(node, dict):
        return node

    if "$ref" in node:
        ref_name = str(node["$ref"]).rsplit("/", 1)[-1]
        target = defs.get(ref_name, {})
        merged = dict(target)
        for key, value in node.items():
            if key != "$ref":
                merged[key] = value
        return _sanitize_schema_node(merged, defs)

    if "anyOf" in node and isinstance(node["anyOf"], list):
        non_null = [
            opt for opt in node["anyOf"]
            if not (isinstance(opt, dict) and opt.get("type") == "null")
        ]
        has_null = len(non_null) < len(node["anyOf"])
        if len(non_null) == 1:
            resolved = dict(_sanitize_schema_node(non_null[0], defs))
            if has_null:
                resolved["nullable"] = True
            for key, value in node.items():
                if key not in {"anyOf"} and key not in _UNSUPPORTED_GEMINI_SCHEMA_KEYS:
                    resolved.setdefault(key, _sanitize_schema_node(value, defs))
            return resolved

    cleaned: dict[str, Any] = {}
    for key, value in node.items():
        if key in _UNSUPPORTED_GEMINI_SCHEMA_KEYS:
            continue
        if key == "enum" and node.get("type") != "string":
            allowed = ", ".join(str(v) for v in value)
            existing_desc = str(node.get("description") or "").strip()
            cleaned["description"] = (
                f"{existing_desc} Allowed values: {allowed}."
                if existing_desc
                else f"Allowed values: {allowed}."
            )
            continue
        cleaned[key] = _sanitize_schema_node(value, defs)
    return cleaned


def _build_gemini_response_schema(response_model: type[BaseModel]) -> dict[str, Any]:
    """Build a Gemini-compatible OpenAPI JSON schema for response_model."""
    raw_schema = response_model.model_json_schema()
    defs = raw_schema.get("$defs") or raw_schema.get("definitions") or {}
    return _sanitize_schema_node(raw_schema, defs)


def _strip_json_fences(raw_text: str) -> str:
    """Strip optional markdown ```json fences around JSON responses."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _parse_structured_response(raw_text: str, response_model: type[T]) -> T:
    """Parse and strictly validate raw JSON string against a Pydantic model."""
    cleaned = _strip_json_fences(raw_text)
    if not cleaned:
        raise ValueError("LLM returned an empty JSON response.")
    return response_model.model_validate_json(cleaned)


def _is_retryable_gemini_error(exc: BaseException) -> bool:
    """Determine if a Gemini exception is transient (429, 5xx, timeout)."""
    if isinstance(exc, (TimeoutError, httpx.TimeoutException)):
        return True
    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        if code in RETRYABLE_HTTP_STATUSES:
            return True
    msg = str(exc).lower()
    return any(
        marker in msg
        for marker in ("429", "rate limit", "resource_exhausted", "quota", "timeout", "503", "500", "502", "504")
    )


def _should_fallback_to_groq(exc: BaseException) -> bool:
    """Trigger Groq fallback on Gemini 429, timeout, validation, or API errors."""
    if isinstance(exc, (ValidationError, json.JSONDecodeError, ValueError, TimeoutError, httpx.TimeoutException, genai_errors.APIError)):
        return True
    return _is_retryable_gemini_error(exc)


def _call_gemini_structured(
    *,
    system_prompt: str,
    user_prompt: str,
    response_model: type[T],
    temperature: float,
    max_attempts: int,
    base_delay: float,
    timeout_seconds: float,
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
) -> T:
    """Call Google Gemini with structured JSON output and exponential backoff retries."""
    api_key = get_settings().gemini_api_key.strip()
    if not api_key:
        raise ValueError("GEMINI_API_KEY is not configured.")

    client = genai.Client(
        api_key=api_key,
        http_options=genai_types.HttpOptions(timeout=int(timeout_seconds * 1000)),
    )
    cleaned_schema = _build_gemini_response_schema(response_model)
    config = genai_types.GenerateContentConfig(
        system_instruction=system_prompt,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        response_mime_type="application/json",
        response_schema=cleaned_schema,
    )

    last_exc: Exception | None = None
    for attempt in range(max_attempts):
        model_name = GEMINI_FALLBACK_MODELS[min(attempt, len(GEMINI_FALLBACK_MODELS) - 1)]
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=user_prompt,
                config=config,
            )
            parsed = getattr(response, "parsed", None)
            if isinstance(parsed, response_model):
                return parsed
            if parsed is not None:
                return response_model.model_validate(parsed)

            text = getattr(response, "text", None) or ""
            return _parse_structured_response(text, response_model)
        except Exception as exc:
            last_exc = exc
            retryable = _is_retryable_gemini_error(exc) or isinstance(
                exc, (ValidationError, json.JSONDecodeError)
            )
            logger.warning(
                "Gemini (%s) structured generation attempt %d/%d failed (%s).",
                model_name,
                attempt + 1,
                max_attempts,
                _sanitize_error_message(exc),
            )
            if retryable and attempt < max_attempts - 1:
                time.sleep(base_delay * (2**attempt))
                continue
            raise

    assert last_exc is not None
    raise last_exc


def _strip_schema_descriptions(node: Any) -> Any:
    """Remove verbose description keys from schema JSON sent to token-capped fallback models."""
    if isinstance(node, list):
        return [_strip_schema_descriptions(item) for item in node]
    if not isinstance(node, dict):
        return node
    return {
        k: _strip_schema_descriptions(v)
        for k, v in node.items()
        if k != "description"
    }


def _extract_retry_after_seconds(response: httpx.Response) -> float | None:
    """Parse Retry-After header or Groq 'try again in Xs' body hint (capped at 60s)."""
    retry_after_raw = response.headers.get("Retry-After")
    if retry_after_raw:
        try:
            return min(max(0.5, float(retry_after_raw)), 60.0)
        except ValueError:
            pass

    body = response.text or ""
    min_sec_match = re.search(
        r"try again in\s+(?:(\d+)m)?(\d+(?:\.\d+)?)(ms|s)",
        body,
        re.IGNORECASE,
    )
    if min_sec_match:
        mins = float(min_sec_match.group(1) or 0.0)
        val = float(min_sec_match.group(2))
        unit = min_sec_match.group(3).lower()
        seconds = (mins * 60.0) + (val / 1000.0 if unit == "ms" else val)
        return min(max(1.0, seconds + 1.0), 60.0)
    return None


def _call_groq_structured(
    *,
    system_prompt: str,
    user_prompt: str,
    response_model: type[T],
    temperature: float,
    max_attempts: int,
    base_delay: float,
    timeout_seconds: float,
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
) -> T:
    """Call Groq fallback models in JSON object mode with TPM compaction and 429 recovery."""
    api_key = get_settings().groq_api_key.strip()
    if not api_key:
        raise ValueError("GROQ_API_KEY is not configured.")

    compact_schema = _strip_schema_descriptions(
        _build_gemini_response_schema(response_model)
    )
    schema_json = json.dumps(compact_schema, ensure_ascii=True, separators=(",", ":"))
    groq_system = (
        f"{system_prompt}\n\n"
        "Respond with a single valid json object matching this JSON Schema:\n"
        f"{schema_json}"
    )
    groq_user = (
        f"{user_prompt}\n\n"
        "Return only a valid json object matching the schema."
    )
    groq_models = (GROQ_MODEL, GROQ_SECONDARY_MODEL, GROQ_MODEL)
    groq_max_tokens = min(max_output_tokens, GROQ_MAX_OUTPUT_TOKENS)

    last_exc: Exception | None = None
    active_model = GROQ_MODEL
    for attempt in range(max_attempts):
        payload = {
            "model": active_model,
            "temperature": temperature,
            "max_tokens": groq_max_tokens,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": groq_system},
                {"role": "user", "content": groq_user},
            ],
        }
        try:
            with _GROQ_SERIAL_LOCK, httpx.Client(timeout=timeout_seconds) as client:
                response = client.post(
                    GROQ_CHAT_COMPLETIONS_URL,
                    headers={"Authorization": f"Bearer {api_key}"},
                    json=payload,
                )
        except httpx.RequestError as exc:
            last_exc = exc
            logger.warning(
                "Groq (%s) request attempt %d/%d failed (%s).",
                active_model,
                attempt + 1,
                max_attempts,
                _sanitize_error_message(exc),
            )
            if attempt < max_attempts - 1:
                time.sleep(base_delay * (2**attempt))
                continue
            raise RuntimeError(
                f"Groq fallback failed after {max_attempts} attempts: {_sanitize_error_message(exc)}"
            ) from exc

        if response.status_code == 200:
            try:
                body = response.json()
                content = body["choices"][0]["message"]["content"]
                return _parse_structured_response(content, response_model)
            except (KeyError, IndexError, TypeError, ValidationError, json.JSONDecodeError, ValueError) as exc:
                last_exc = exc
                logger.warning(
                    "Groq (%s) response validation attempt %d/%d failed (%s).",
                    active_model,
                    attempt + 1,
                    max_attempts,
                    _sanitize_error_message(exc),
                )
                if attempt < max_attempts - 1:
                    time.sleep(base_delay * (2**attempt))
                    continue
                raise

        if response.status_code in RETRYABLE_HTTP_STATUSES or 500 <= response.status_code < 600:
            body_detail = _sanitize_http_body(response.text)
            last_exc = RuntimeError(
                f"HTTP {response.status_code}: {body_detail}"
                if body_detail
                else f"HTTP {response.status_code}"
            )
            if response.status_code == 429:
                backoff = base_delay * GROQ_429_DELAY_MULTIPLIER * (2**attempt)
                hinted = _extract_retry_after_seconds(response)
                if hinted is not None:
                    backoff = max(backoff, hinted)
                # Try secondary Groq model bucket on TPM exhaustion if another attempt remains
                if attempt + 1 < len(groq_models):
                    active_model = groq_models[attempt + 1]
            else:
                backoff = base_delay * (2**attempt)

            logger.warning(
                "Groq (%s) HTTP %d on attempt %d/%d (retrying with %s in %.1fs).",
                payload["model"],
                response.status_code,
                attempt + 1,
                max_attempts,
                active_model,
                backoff,
            )
            if attempt < max_attempts - 1:
                time.sleep(backoff)
                continue
            raise last_exc

        # If a secondary fallback model is unavailable on this account, restore primary & continue
        if active_model != GROQ_MODEL and response.status_code in {400, 404} and attempt < max_attempts - 1:
            active_model = GROQ_MODEL
            continue

        body_detail = _sanitize_http_body(response.text)
        raise ValueError(
            f"HTTP {response.status_code}: {body_detail}"
            if body_detail
            else f"HTTP {response.status_code}"
        )

    assert last_exc is not None
    raise last_exc


def generate_structured_json(
    system_prompt: str,
    user_prompt: str,
    response_model: type[T],
    *,
    temperature: float = 0.2,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    base_delay: float = DEFAULT_BASE_DELAY_SECONDS,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
) -> T:
    """Generate schema-validated output via Gemini with automatic Groq fallback."""
    try:
        return _call_gemini_structured(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=response_model,
            temperature=temperature,
            max_attempts=max_attempts,
            base_delay=base_delay,
            timeout_seconds=timeout_seconds,
            max_output_tokens=max_output_tokens,
        )
    except Exception as gemini_exc:
        if not _should_fallback_to_groq(gemini_exc):
            raise
        gemini_reason = _sanitize_error_message(gemini_exc)
        logger.warning(
            "Primary Gemini provider (%s) failed (%s); falling back to Groq (%s).",
            GEMINI_MODEL,
            gemini_reason,
            GROQ_MODEL,
        )
        try:
            return _call_groq_structured(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                response_model=response_model,
                temperature=temperature,
                max_attempts=max_attempts,
                base_delay=base_delay,
                timeout_seconds=timeout_seconds,
                max_output_tokens=max_output_tokens,
            )
        except Exception as groq_exc:
            groq_reason = _sanitize_error_message(groq_exc)
            raise RuntimeError(
                f"Gemini failed: {gemini_reason}; Groq fallback failed: {groq_reason}"
            ) from groq_exc
