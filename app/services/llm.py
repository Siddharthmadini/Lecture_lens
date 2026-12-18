"""Structured LLM client with Gemini primary and configurable OpenRouter/Groq fallbacks."""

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
GROQ_MODEL = "openai/gpt-oss-20b"
OPENROUTER_FREE_MODEL = "meta-llama/llama-3.3-70b-instruct:free"
GROQ_CHAT_COMPLETIONS_URL = "https://api.groq.com/openai/v1/chat/completions"
OPENROUTER_CHAT_COMPLETIONS_URL = "https://openrouter.ai/api/v1/chat/completions"

DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_BASE_DELAY_SECONDS = 1.0
GROQ_429_DELAY_MULTIPLIER = 5.0
DEFAULT_TIMEOUT_SECONDS = 90.0
DEFAULT_MAX_OUTPUT_TOKENS = 16384
GROQ_MAX_OUTPUT_TOKENS = 4096
RETRYABLE_HTTP_STATUSES = frozenset({408, 429, 500, 502, 503, 504})

_GROQ_SERIAL_LOCK = threading.Lock()

_SECRET_PATTERN = re.compile(
    r"(AIza[0-9A-Za-z_\-]{6,}|gsk_[0-9A-Za-z_\-]{6,}|sk-or-[0-9A-Za-z_\-]{6,}|key=[0-9A-Za-z_\-]+)"
)


def _sanitize_error_message(exc: BaseException) -> str:
    """Return a safe error summary stripped of potential API keys or private payloads."""
    if isinstance(exc, ValidationError):
        issues = []
        for err in exc.errors()[:5]:
            loc = ".".join(str(p) for p in err.get("loc", ()))
            msg = str(err.get("msg", "validation error"))
            issues.append(f"{loc}: {msg}" if loc else msg)
        summary = "; ".join(issues) or "ValidationError"
        return f"ValidationError: {_SECRET_PATTERN.sub('[REDACTED]', summary)[:240]}"

    raw = str(exc).strip().splitlines()[0] if str(exc) else ""
    scrubbed = _SECRET_PATTERN.sub("[REDACTED]", raw)
    return f"{type(exc).__name__}: {scrubbed[:240]}"


def _sanitize_http_body(body: str, limit: int = 300) -> str:
    """Collapse whitespace and scrub secrets from HTTP error response bodies."""
    collapsed = re.sub(r"\s+", " ", (body or "").strip())
    return _SECRET_PATTERN.sub("[REDACTED]", collapsed)[:limit]


def _extract_http_status(exc: BaseException) -> int | None:
    """Best-effort extraction of HTTP status code from SDK/HTTP exceptions for structured logs."""
    code = getattr(exc, "code", None)
    if isinstance(code, int):
        return code
    match = re.search(r"\b(400|401|403|404|408|422|429|500|502|503|504)\b", str(exc))
    if match:
        return int(match.group(1))
    return None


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


def _strip_json_fences(raw_text: str) -> str:
    """Strip optional markdown ```json fences and extract outermost JSON object/array if wrapped."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        cleaned = cleaned.strip()

    if not cleaned:
        return ""

    if not cleaned.startswith(("{", "[")):
        first_brace = cleaned.find("{")
        last_brace = cleaned.rfind("}")
        if first_brace != -1 and last_brace > first_brace:
            return cleaned[first_brace : last_brace + 1].strip()
    return cleaned


def _parse_structured_response(raw_text: str, response_model: type[T]) -> T:
    """Extract JSON from raw LLM output, normalize/repair structure, and validate."""
    cleaned = _strip_json_fences(raw_text)
    if not cleaned:
        raise ValueError("LLM returned an empty JSON response.")
    try:
        parsed_obj = json.loads(cleaned)
    except json.JSONDecodeError:
        first_brace = cleaned.find("{")
        last_brace = cleaned.rfind("}")
        if first_brace != -1 and last_brace > first_brace:
            parsed_obj = json.loads(cleaned[first_brace : last_brace + 1])
        else:
            raise
    return response_model.model_validate(parsed_obj)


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


def _should_fallback(exc: BaseException) -> bool:
    """Trigger configured fallback on 404, 429, 503, timeout, validation, or API errors."""
    if isinstance(
        exc,
        (
            ValidationError,
            json.JSONDecodeError,
            ValueError,
            TimeoutError,
            httpx.TimeoutException,
            genai_errors.APIError,
            RuntimeError,
        ),
    ):
        return True
    return _is_retryable_gemini_error(exc)


def _build_repair_prompt(
    original_prompt: str,
    validation_summary: str,
) -> str:
    """Build a short repair prompt instructing the model to fix schema validation issues."""
    return (
        f"{original_prompt}\n\n"
        f"IMPORTANT REPAIR INSTRUCTION: Your previous response failed schema validation "
        f"({validation_summary}). Output ONLY a single valid JSON object with the exact "
        "expected field names and types (no markdown fences or extra commentary)."
    )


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
    model_name: str | None = None,
) -> T:
    """Call Google Gemini with structured JSON output, repair-once on validation error, and backoff."""
    api_key = get_settings().gemini_api_key.strip()
    if not api_key:
        raise ValueError("GEMINI_API_KEY is not configured.")

    target_model = (
        (model_name or get_settings().gemini_primary_model or GEMINI_MODEL).strip()
        or GEMINI_MODEL
    )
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
    active_prompt = user_prompt
    repaired_once = False

    for attempt in range(max_attempts):
        try:
            response = client.models.generate_content(
                model=target_model,
                contents=active_prompt,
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
            is_validation = isinstance(exc, (ValidationError, json.JSONDecodeError, ValueError))
            retryable = _is_retryable_gemini_error(exc) or is_validation
            http_status = _extract_http_status(exc)
            logger.warning(
                "LLM error provider=gemini model=%s status=%s attempt=%d/%d (%s).",
                target_model,
                http_status if http_status is not None else "n/a",
                attempt + 1,
                max_attempts,
                _sanitize_error_message(exc),
            )
            if is_validation and not repaired_once:
                repaired_once = True
                active_prompt = _build_repair_prompt(
                    user_prompt, _sanitize_error_message(exc)
                )
            if retryable and attempt < max_attempts - 1:
                time.sleep(base_delay * (2**attempt))
                continue
            raise

    assert last_exc is not None
    raise last_exc


def _extract_retry_after_seconds(response: httpx.Response) -> float | None:
    """Parse Retry-After header or provider 'try again in Xs' body hint (capped at 60s)."""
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


def _call_openai_compatible_structured(
    *,
    provider: str,
    endpoint_url: str,
    api_key: str,
    model_name: str,
    system_prompt: str,
    user_prompt: str,
    response_model: type[T],
    temperature: float,
    max_attempts: int,
    base_delay: float,
    timeout_seconds: float,
    max_output_tokens: int,
    use_json_object_format: bool = True,
    serialize_requests: bool = False,
) -> T:
    """Call OpenAI-compatible chat completions (OpenRouter / Groq) with validation repair & 429 backoff."""
    compact_schema = _strip_schema_descriptions(
        _build_gemini_response_schema(response_model)
    )
    schema_json = json.dumps(compact_schema, ensure_ascii=True, separators=(",", ":"))
    structured_system = (
        f"{system_prompt}\n\n"
        "Respond with a single valid json object matching this JSON Schema:\n"
        f"{schema_json}"
    )

    headers: dict[str, str] = {"Authorization": f"Bearer {api_key}"}
    if provider == "openrouter":
        headers["HTTP-Referer"] = "https://lecturelens.app"
        headers["X-Title"] = "LectureLens"

    last_exc: Exception | None = None
    active_user_prompt = f"{user_prompt}\n\nReturn only a valid json object matching the schema."
    repaired_once = False
    json_format_enabled = use_json_object_format

    for attempt in range(max_attempts):
        payload: dict[str, Any] = {
            "model": model_name,
            "temperature": temperature,
            "max_tokens": max_output_tokens,
            "messages": [
                {"role": "system", "content": structured_system},
                {"role": "user", "content": active_user_prompt},
            ],
        }
        if json_format_enabled:
            payload["response_format"] = {"type": "json_object"}

        try:
            if serialize_requests:
                with _GROQ_SERIAL_LOCK, httpx.Client(timeout=timeout_seconds) as client:
                    response = client.post(endpoint_url, headers=headers, json=payload)
            else:
                with httpx.Client(timeout=timeout_seconds) as client:
                    response = client.post(endpoint_url, headers=headers, json=payload)
        except httpx.RequestError as exc:
            last_exc = exc
            logger.warning(
                "LLM error provider=%s model=%s status=network attempt=%d/%d (%s).",
                provider,
                model_name,
                attempt + 1,
                max_attempts,
                _sanitize_error_message(exc),
            )
            if attempt < max_attempts - 1:
                time.sleep(base_delay * (2**attempt))
                continue
            raise RuntimeError(
                f"{provider} failed after {max_attempts} attempts: {_sanitize_error_message(exc)}"
            ) from exc

        if response.status_code == 200:
            try:
                body = response.json()
                content = body["choices"][0]["message"]["content"]
                return _parse_structured_response(content, response_model)
            except (KeyError, IndexError, TypeError, ValidationError, json.JSONDecodeError, ValueError) as exc:
                last_exc = exc
                logger.warning(
                    "LLM validation error provider=%s model=%s status=200 attempt=%d/%d (%s).",
                    provider,
                    model_name,
                    attempt + 1,
                    max_attempts,
                    _sanitize_error_message(exc),
                )
                if not repaired_once:
                    repaired_once = True
                    active_user_prompt = _build_repair_prompt(
                        active_user_prompt, _sanitize_error_message(exc)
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
            else:
                backoff = base_delay * (2**attempt)

            logger.warning(
                "LLM error provider=%s model=%s status=%d attempt=%d/%d (retrying in %.1fs).",
                provider,
                model_name,
                response.status_code,
                attempt + 1,
                max_attempts,
                backoff,
            )
            if attempt < max_attempts - 1:
                time.sleep(backoff)
                continue
            raise last_exc

        # Some OpenRouter free models reject response_format=json_object with HTTP 400; retry once without it
        if (
            provider == "openrouter"
            and json_format_enabled
            and response.status_code == 400
            and "response_format" in (response.text or "").lower()
            and attempt < max_attempts - 1
        ):
            json_format_enabled = False
            continue

        body_detail = _sanitize_http_body(response.text)
        logger.warning(
            "LLM error provider=%s model=%s status=%d (%s).",
            provider,
            model_name,
            response.status_code,
            body_detail,
        )
        raise ValueError(
            f"HTTP {response.status_code}: {body_detail}"
            if body_detail
            else f"HTTP {response.status_code}"
        )

    assert last_exc is not None
    raise last_exc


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
    model_name: str | None = None,
) -> T:
    """Call Groq chat completions in JSON object mode with TPM compaction & 429 recovery."""
    api_key = get_settings().groq_api_key.strip()
    if not api_key:
        raise ValueError("GROQ_API_KEY is not configured.")
    target_model = (
        (model_name or get_settings().groq_fallback_model or GROQ_MODEL).strip()
        or GROQ_MODEL
    )
    return _call_openai_compatible_structured(
        provider="groq",
        endpoint_url=GROQ_CHAT_COMPLETIONS_URL,
        api_key=api_key,
        model_name=target_model,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        response_model=response_model,
        temperature=temperature,
        max_attempts=max_attempts,
        base_delay=base_delay,
        timeout_seconds=timeout_seconds,
        max_output_tokens=min(max_output_tokens, GROQ_MAX_OUTPUT_TOKENS),
        use_json_object_format=True,
        serialize_requests=True,
    )


def _call_openrouter_structured(
    *,
    system_prompt: str,
    user_prompt: str,
    response_model: type[T],
    temperature: float,
    max_attempts: int,
    base_delay: float,
    timeout_seconds: float,
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    model_name: str | None = None,
) -> T:
    """Call OpenRouter free OpenAI-compatible models as a fallback provider."""
    api_key = get_settings().openrouter_api_key.strip()
    if not api_key:
        raise ValueError("OPENROUTER_API_KEY is not configured.")
    target_model = (
        (model_name or get_settings().openrouter_free_model or OPENROUTER_FREE_MODEL).strip()
        or OPENROUTER_FREE_MODEL
    )
    return _call_openai_compatible_structured(
        provider="openrouter",
        endpoint_url=OPENROUTER_CHAT_COMPLETIONS_URL,
        api_key=api_key,
        model_name=target_model,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        response_model=response_model,
        temperature=temperature,
        max_attempts=max_attempts,
        base_delay=base_delay,
        timeout_seconds=timeout_seconds,
        max_output_tokens=min(max_output_tokens, 8192),
        use_json_object_format=True,
        serialize_requests=False,
    )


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
    """Generate schema-validated output using gemini-3.5-flash-lite and ordered configured fallbacks."""
    app_settings = get_settings()
    primary_model = (app_settings.gemini_primary_model or GEMINI_MODEL).strip() or GEMINI_MODEL

    failures: list[str] = []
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
            model_name=primary_model,
        )
    except Exception as gemini_exc:
        if not _should_fallback(gemini_exc):
            raise
        gemini_reason = _sanitize_error_message(gemini_exc)
        failures.append(f"Gemini failed: [{primary_model}] {gemini_reason}")

    fallback_targets = app_settings.parsed_llm_fallback_models()
    if not fallback_targets:
        # Preserve explicit Groq fallback if configured later or to surface clear missing-key error
        fallback_targets = [("groq", app_settings.groq_fallback_model or GROQ_MODEL)]

    for provider, model_id in fallback_targets:
        logger.warning(
            "Primary LLM failed (%s); falling back to provider=%s model=%s.",
            failures[-1],
            provider,
            model_id,
        )
        try:
            if provider == "gemini":
                return _call_gemini_structured(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    response_model=response_model,
                    temperature=temperature,
                    max_attempts=max_attempts,
                    base_delay=base_delay,
                    timeout_seconds=timeout_seconds,
                    max_output_tokens=max_output_tokens,
                    model_name=model_id,
                )
            if provider == "openrouter":
                return _call_openrouter_structured(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    response_model=response_model,
                    temperature=temperature,
                    max_attempts=max_attempts,
                    base_delay=base_delay,
                    timeout_seconds=timeout_seconds,
                    max_output_tokens=max_output_tokens,
                    model_name=model_id,
                )
            return _call_groq_structured(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                response_model=response_model,
                temperature=temperature,
                max_attempts=max_attempts,
                base_delay=base_delay,
                timeout_seconds=timeout_seconds,
                max_output_tokens=max_output_tokens,
                model_name=model_id,
            )
        except Exception as exc:
            reason = _sanitize_error_message(exc)
            failures.append(
                f"{provider.capitalize()} fallback failed: [{model_id}] {reason}"
            )

    raise RuntimeError("; ".join(failures))
