"""Speech-to-Text (STT) service with Groq Whisper, retries, hallucination filtering, and chunk stitching."""

import logging
import re
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import httpx

from app.config import get_settings
from app.schemas import TranscriptResult, TranscriptSegment

logger = logging.getLogger(__name__)

GROQ_TRANSCRIPTIONS_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
GROQ_WHISPER_MODEL = "whisper-large-v3-turbo"
MAX_RETRY_ATTEMPTS = 3
RETRY_BASE_DELAY_SECONDS = 1.0
RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})

_MIME_TYPES: dict[str, str] = {
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".m4a": "audio/mp4",
    ".mp4": "video/mp4",
    ".mkv": "video/x-matroska",
    ".webm": "audio/webm",
}

_SILENCE_HALLUCINATIONS: frozenset[str] = frozenset(
    {
        "thank you for watching",
        "thanks for watching",
        "thank you for listening",
        "thanks for listening",
        "please subscribe",
        "like and subscribe",
        "please like and subscribe",
        "subscribe to my channel",
        "subtitles by the amara org community",
        "subtitles by amara org",
        "music",
        "applause",
        "silence",
    }
)


def _normalize_text(text: str) -> str:
    """Lowercase and strip punctuation/extra whitespace for comparison."""
    cleaned = re.sub(r"[^\w\s]", " ", text.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def is_hallucination_text(text: str) -> bool:
    """Return True if a transcript snippet matches known Whisper silence hallucinations."""
    stripped = text.strip()
    if not stripped:
        return True

    # Bracketed non-speech markers such as [Music], (Silence), or pure punctuation
    if re.fullmatch(r"[\[\(].*[\]\)]", stripped):
        inner = _normalize_text(stripped[1:-1])
        if not inner or inner in _SILENCE_HALLUCINATIONS:
            return True

    normalized = _normalize_text(stripped)
    if not normalized:
        return True

    if normalized in _SILENCE_HALLUCINATIONS:
        return True

    # Detect single short word/phrase repeated >= 3 times consecutively in one segment
    words = normalized.split()
    if len(words) >= 3 and len(set(words)) == 1:
        return True

    return False


def filter_hallucinations(
    segments: Sequence[TranscriptSegment],
) -> list[TranscriptSegment]:
    """Remove silence hallucinations and back-to-back identical repeated phrases."""
    filtered: list[TranscriptSegment] = []
    prev_normalized: str | None = None

    for seg in segments:
        text = seg.text.strip()
        if is_hallucination_text(text):
            continue

        normalized = _normalize_text(text)
        if prev_normalized is not None and normalized == prev_normalized:
            continue

        filtered.append(
            TranscriptSegment(
                start=seg.start,
                end=max(seg.start, seg.end),
                text=text,
            )
        )
        prev_normalized = normalized

    return filtered


def transcribe_with_groq_whisper(
    chunk_path: str | Path,
    language: str | None = None,
    *,
    max_attempts: int = MAX_RETRY_ATTEMPTS,
    base_delay: float = RETRY_BASE_DELAY_SECONDS,
) -> TranscriptResult:
    """Transcribe an audio chunk using Groq's whisper-large-v3-turbo API."""
    path = Path(chunk_path)
    if not path.exists() or not path.is_file():
        raise ValueError(f"Audio chunk does not exist: {path}")

    api_key = get_settings().groq_api_key.strip()
    if not api_key:
        raise ValueError("GROQ_API_KEY is not configured.")

    mime_type = _MIME_TYPES.get(path.suffix.lower(), "application/octet-stream")
    form_data: dict[str, str] = {
        "model": GROQ_WHISPER_MODEL,
        "response_format": "verbose_json",
    }
    if language:
        form_data["language"] = language

    last_error: Exception | None = None
    response: httpx.Response | None = None

    for attempt in range(max_attempts):
        try:
            with path.open("rb") as audio_file, httpx.Client(timeout=120.0) as client:
                response = client.post(
                    GROQ_TRANSCRIPTIONS_URL,
                    headers={"Authorization": f"Bearer {api_key}"},
                    data=form_data,
                    files={"file": (path.name, audio_file, mime_type)},
                )
        except httpx.RequestError as exc:
            last_error = exc
            if attempt < max_attempts - 1:
                time.sleep(base_delay * (2**attempt))
                continue
            raise RuntimeError(
                f"Groq Whisper request failed after {max_attempts} attempts: {exc}"
            ) from exc

        if response.status_code == 200:
            break

        if (
            response.status_code in RETRYABLE_STATUS_CODES
            or 500 <= response.status_code < 600
        ):
            last_error = RuntimeError(
                f"Groq API returned HTTP {response.status_code}: {response.text}"
            )
            if attempt < max_attempts - 1:
                time.sleep(base_delay * (2**attempt))
                continue
            raise RuntimeError(
                f"Groq Whisper API failed after {max_attempts} attempts "
                f"(last status {response.status_code}): {response.text}"
            )

        raise ValueError(
            f"Groq Whisper API rejected request (HTTP {response.status_code}): {response.text}"
        )

    if response is None or response.status_code != 200:
        raise RuntimeError(
            f"Groq Whisper transcription failed: {last_error}"
        )

    payload = response.json()
    detected_language = str(payload.get("language") or language or "en")
    duration = float(payload.get("duration") or 0.0)

    raw_segments: list[TranscriptSegment] = []
    for item in payload.get("segments") or []:
        text = str(item.get("text") or "").strip()
        if not text:
            continue
        start = max(0.0, float(item.get("start", 0.0)))
        end = max(start, float(item.get("end", start)))
        raw_segments.append(TranscriptSegment(start=start, end=end, text=text))

    if not raw_segments and payload.get("text"):
        fallback_text = str(payload["text"]).strip()
        if fallback_text:
            raw_segments.append(
                TranscriptSegment(start=0.0, end=max(0.0, duration), text=fallback_text)
            )

    cleaned_segments = filter_hallucinations(raw_segments)
    full_text = " ".join(seg.text for seg in cleaned_segments).strip()

    return TranscriptResult(
        language=detected_language,
        engine="groq_whisper",
        duration=duration,
        segments=cleaned_segments,
        full_text=full_text,
    )


def transcribe_with_shruti(chunk_path: str | Path, lang: str = "hi") -> TranscriptResult:
    """Transcribe an audio chunk using a local Shruti (<30MB) Indic ASR model.

    This pluggable hook allows regional Indian language transcription to run locally
    without changing the downstream stitching, generation, or RAG pipeline.

    Args:
        chunk_path: Path to the 16kHz mono audio chunk.
        lang: ISO-639-1 language code for the target Indic language (e.g., "hi", "ta").

    Raises:
        NotImplementedError: Raised when the local Shruti runtime/weights are not installed,
            signaling the dispatcher to fall back to Groq Whisper.
    """
    raise NotImplementedError(
        f"Local Shruti ASR model for lang='{lang}' is not installed "
        f"(chunk='{chunk_path}'); falling back to Groq Whisper."
    )


def transcribe_with_indic_conformer(
    chunk_path: str | Path,
    lang: str = "hi",
) -> TranscriptResult:
    """Transcribe an audio chunk using a local IndicConformer ASR model.

    This pluggable hook enables offline Indic speech recognition via
    DEFAULT_STT_ENGINE='indic_conformer' with zero changes to the rest of the pipeline.

    Args:
        chunk_path: Path to the 16kHz mono audio chunk.
        lang: ISO-639-1 language code for the target Indic language (e.g., "hi", "te").

    Raises:
        NotImplementedError: Raised when local IndicConformer weights/dependencies are
            unavailable, signaling the dispatcher to fall back to Groq Whisper.
    """
    raise NotImplementedError(
        f"Local IndicConformer ASR model for lang='{lang}' is not installed "
        f"(chunk='{chunk_path}'); falling back to Groq Whisper."
    )


def transcribe_chunk(
    chunk_path: str | Path,
    engine: str | None = None,
    language: str | None = None,
) -> TranscriptResult:
    """Dispatch chunk transcription to the configured STT engine with Whisper fallback."""
    selected_engine = (engine or get_settings().default_stt_engine).strip().lower()

    if selected_engine == "groq_whisper":
        return transcribe_with_groq_whisper(chunk_path, language=language)

    if selected_engine == "shruti":
        try:
            return transcribe_with_shruti(chunk_path, lang=language or "hi")
        except NotImplementedError as exc:
            logger.warning("%s", exc)
            return transcribe_with_groq_whisper(chunk_path, language=language)

    if selected_engine == "indic_conformer":
        try:
            return transcribe_with_indic_conformer(chunk_path, lang=language or "hi")
        except NotImplementedError as exc:
            logger.warning("%s", exc)
            return transcribe_with_groq_whisper(chunk_path, language=language)

    raise ValueError(f"Unsupported STT engine: '{selected_engine}'")


def _extract_offset_and_result(item: Any) -> tuple[float, TranscriptResult]:
    """Normalize chunk result entries from dicts or (offset, TranscriptResult) tuples."""
    if isinstance(item, tuple) and len(item) == 2:
        return float(item[0]), item[1]
    if isinstance(item, dict):
        offset = float(item.get("offset_seconds", 0.0))
        result = item.get("transcript") or item.get("result")
        if isinstance(result, TranscriptResult):
            return offset, result
    raise TypeError(
        "Each chunk_results item must be a dict with 'offset_seconds' and "
        "'transcript' (TranscriptResult), or a (offset_seconds, TranscriptResult) tuple."
    )


def _segments_overlap_duplicate(
    prev_seg: TranscriptSegment,
    curr_seg: TranscriptSegment,
) -> bool:
    """Determine if an overlapping-window segment duplicates an already stitched one."""
    prev_norm = _normalize_text(prev_seg.text)
    curr_norm = _normalize_text(curr_seg.text)

    if not curr_norm or prev_norm == curr_norm:
        return True

    if curr_norm in prev_norm or prev_norm in curr_norm:
        return True

    similarity = SequenceMatcher(None, prev_norm, curr_norm).ratio()
    return similarity >= 0.65


def stitch_transcript_chunks(
    chunk_results: Sequence[dict[str, Any] | tuple[float, TranscriptResult]],
    overlap_seconds: float = 5.0,
) -> TranscriptResult:
    """Shift chunk segment timestamps by offset_seconds and deduplicate overlap windows."""
    if not chunk_results:
        raise ValueError("chunk_results must contain at least one transcribed chunk.")

    normalized_chunks = sorted(
        (_extract_offset_and_result(item) for item in chunk_results),
        key=lambda pair: pair[0],
    )

    stitched_segments: list[TranscriptSegment] = []
    language = "en"
    engine = normalized_chunks[0][1].engine
    max_duration = 0.0
    prev_chunk_end = 0.0

    for chunk_idx, (offset, result) in enumerate(normalized_chunks):
        if chunk_idx == 0:
            language = result.language
            engine = result.engine
        max_duration = max(max_duration, offset + result.duration)

        overlap_window_end = (
            max(prev_chunk_end, offset + overlap_seconds) if chunk_idx > 0 else 0.0
        )

        for seg in result.segments:
            shifted = TranscriptSegment(
                start=round(offset + seg.start, 3),
                end=round(offset + seg.end, 3),
                text=seg.text.strip(),
            )
            if is_hallucination_text(shifted.text):
                continue

            if chunk_idx > 0 and shifted.start < overlap_window_end + 0.5:
                recent_candidates = [
                    (idx, existing)
                    for idx, existing in enumerate(stitched_segments)
                    if existing.end >= offset - 1.0
                ]
                handled = False
                for idx, existing in recent_candidates:
                    if _segments_overlap_duplicate(existing, shifted):
                        # Keep the longer/more complete sentence if it extends beyond previous chunk
                        if shifted.end > existing.end + 0.25 and len(shifted.text) > len(existing.text):
                            stitched_segments[idx] = shifted
                        handled = True
                        break
                if handled:
                    continue

            if stitched_segments and _normalize_text(stitched_segments[-1].text) == _normalize_text(shifted.text):
                continue

            stitched_segments.append(shifted)

        chunk_seg_end = max(
            (offset + seg.end for seg in result.segments),
            default=offset + result.duration,
        )
        prev_chunk_end = max(prev_chunk_end, offset + result.duration, chunk_seg_end)

    stitched_segments = filter_hallucinations(stitched_segments)
    total_duration = round(
        max(max_duration, *(seg.end for seg in stitched_segments))
        if stitched_segments
        else max_duration,
        3,
    )
    full_text = " ".join(seg.text for seg in stitched_segments).strip()

    return TranscriptResult(
        language=language,
        engine=engine,
        duration=total_duration,
        segments=stitched_segments,
        full_text=full_text,
    )


def transcribe_chunks(
    chunks: Sequence[dict[str, Any]],
    engine: str | None = None,
    language: str | None = None,
    overlap_seconds: float = 5.0,
) -> TranscriptResult:
    """Transcribe audio chunks (concurrently when multiple) and stitch them together."""
    chunk_list = list(chunks)
    if len(chunk_list) <= 1:
        chunk_results = [
            {
                "offset_seconds": float(chunk["offset_seconds"]),
                "transcript": transcribe_chunk(
                    chunk["path"],
                    engine=engine,
                    language=language,
                ),
            }
            for chunk in chunk_list
        ]
        return stitch_transcript_chunks(chunk_results, overlap_seconds=overlap_seconds)

    def _run_one(chunk: dict[str, Any]) -> dict[str, Any]:
        return {
            "offset_seconds": float(chunk["offset_seconds"]),
            "transcript": transcribe_chunk(
                chunk["path"],
                engine=engine,
                language=language,
            ),
        }

    max_workers = min(4, len(chunk_list))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        chunk_results = list(executor.map(_run_one, chunk_list))

    return stitch_transcript_chunks(chunk_results, overlap_seconds=overlap_seconds)
