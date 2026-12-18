"""Phase 3 tests for LectureLens STT service, retries, hallucination filtering, stitching, and fallbacks."""

from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

from app.config import get_settings
from app.schemas import TranscriptResult, TranscriptSegment
from app.services import stt
from app.services.stt import (
    filter_hallucinations,
    stitch_transcript_chunks,
    transcribe_chunk,
    transcribe_with_groq_whisper,
    transcribe_with_indic_conformer,
    transcribe_with_shruti,
)


def _mock_groq_response(status_code: int, payload: dict) -> httpx.Response:
    """Construct a synthetic httpx.Response for Groq Whisper API tests."""
    request = httpx.Request("POST", stt.GROQ_TRANSCRIPTIONS_URL)
    return httpx.Response(status_code=status_code, json=payload, request=request)


def test_groq_whisper_filters_hallucinations_and_repeats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Groq Whisper transcription filters 'Thank you for watching', empty strings, and back-to-back repeats."""
    chunk = tmp_path / "chunk0.mp3"
    chunk.write_bytes(b"fake-mp3-bytes")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    get_settings.cache_clear()

    payload = {
        "language": "en",
        "duration": 18.0,
        "segments": [
            {"start": 0.0, "end": 4.0, "text": "Welcome to operating systems."},
            {"start": 4.0, "end": 7.0, "text": "   "},
            {"start": 7.0, "end": 10.0, "text": "Thank you for watching."},
            {"start": 10.0, "end": 13.0, "text": "Today we study processes."},
            {"start": 13.0, "end": 16.0, "text": "Today we study processes."},
            {"start": 16.0, "end": 18.0, "text": "Thanks for watching!"},
        ],
    }

    captured_data: dict = {}

    def fake_post(self, url, headers=None, data=None, files=None):
        captured_data.update(data or {})
        return _mock_groq_response(200, payload)

    try:
        with patch.object(httpx.Client, "post", new=fake_post):
            result = transcribe_with_groq_whisper(chunk)
    finally:
        get_settings.cache_clear()

    assert captured_data["model"] == "whisper-large-v3-turbo"
    assert captured_data["response_format"] == "verbose_json"
    assert len(result.segments) == 2
    assert [s.text for s in result.segments] == [
        "Welcome to operating systems.",
        "Today we study processes.",
    ]
    assert result.full_text == "Welcome to operating systems. Today we study processes."
    assert "Thank you for watching" not in result.full_text


def test_groq_whisper_exponential_backoff_retries_on_429_and_5xx(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Retry up to 3 attempts with exponential backoff on 429 and 5xx errors."""
    chunk = tmp_path / "chunk_retry.mp3"
    chunk.write_bytes(b"fake-mp3-bytes")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    get_settings.cache_clear()

    responses = [
        _mock_groq_response(429, {"error": "rate_limited"}),
        _mock_groq_response(503, {"error": "service_unavailable"}),
        _mock_groq_response(
            200,
            {
                "language": "en",
                "duration": 5.0,
                "segments": [{"start": 0.0, "end": 5.0, "text": "Recovered cleanly."}],
            },
        ),
    ]
    sleep_calls: list[float] = []

    try:
        with (
            patch.object(httpx.Client, "post", side_effect=responses) as mock_post,
            patch("app.services.stt.time.sleep", side_effect=sleep_calls.append),
        ):
            result = transcribe_with_groq_whisper(chunk, max_attempts=3, base_delay=1.0)
    finally:
        get_settings.cache_clear()

    assert mock_post.call_count == 3
    assert sleep_calls == [1.0, 2.0]
    assert result.full_text == "Recovered cleanly."

    # Exhausting all 3 attempts raises RuntimeError
    all_500 = [
        _mock_groq_response(500, {"error": "err1"}),
        _mock_groq_response(502, {"error": "err2"}),
        _mock_groq_response(500, {"error": "err3"}),
    ]
    get_settings.cache_clear()
    try:
        monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
        with (
            patch.object(httpx.Client, "post", side_effect=all_500),
            patch("app.services.stt.time.sleep"),
        ):
            with pytest.raises(RuntimeError, match="failed after 3 attempts"):
                transcribe_with_groq_whisper(chunk, max_attempts=3, base_delay=0.1)
    finally:
        get_settings.cache_clear()


def test_stitch_transcript_chunks_offsets_and_deduplicates_overlap() -> None:
    """Stitching adds offset_seconds accurately and deduplicates segments in the 5s overlap window."""
    chunk0 = TranscriptResult(
        language="en",
        engine="groq_whisper",
        duration=60.0,
        segments=[
            TranscriptSegment(start=0.0, end=25.0, text="Linear algebra foundations."),
            TranscriptSegment(start=55.2, end=59.6, text="Eigenvalues describe scaling factors."),
        ],
        full_text="Linear algebra foundations. Eigenvalues describe scaling factors.",
    )
    chunk1 = TranscriptResult(
        language="en",
        engine="groq_whisper",
        duration=20.0,
        segments=[
            # Inside 5s overlap window [55.0, 60.0]: shifts to [55.1, 59.5] and duplicates chunk0 tail
            TranscriptSegment(start=0.1, end=4.5, text="Eigenvalues describe scaling factors."),
            TranscriptSegment(start=5.5, end=14.0, text="Eigenvectors remain invariant in direction."),
            TranscriptSegment(start=14.0, end=19.0, text="Thank you for watching."),
        ],
        full_text="Eigenvalues describe scaling factors. Eigenvectors remain invariant in direction. Thank you for watching.",
    )

    stitched = stitch_transcript_chunks(
        [
            {"offset_seconds": 0.0, "transcript": chunk0},
            {"offset_seconds": 55.0, "transcript": chunk1},
        ],
        overlap_seconds=5.0,
    )

    assert len(stitched.segments) == 3
    assert stitched.segments[0].start == 0.0
    assert stitched.segments[0].end == 25.0
    assert stitched.segments[1].start == 55.2
    assert stitched.segments[1].end == 59.6
    assert stitched.segments[2].start == 60.5
    assert stitched.segments[2].end == 69.0
    assert stitched.segments[2].text == "Eigenvectors remain invariant in direction."
    assert stitched.duration == 75.0
    assert stitched.full_text == (
        "Linear algebra foundations. "
        "Eigenvalues describe scaling factors. "
        "Eigenvectors remain invariant in direction."
    )


def test_shruti_and_indic_conformer_fallback_to_groq_whisper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When local Shruti / IndicConformer are unavailable, dispatcher falls back cleanly to Groq Whisper."""
    chunk = tmp_path / "indic_chunk.mp3"
    chunk.write_bytes(b"fake-mp3-bytes")

    with pytest.raises(NotImplementedError):
        transcribe_with_shruti(chunk, lang="hi")

    with pytest.raises(NotImplementedError):
        transcribe_with_indic_conformer(chunk, lang="ta")

    expected_result = TranscriptResult(
        language="hi",
        engine="groq_whisper",
        duration=4.0,
        segments=[TranscriptSegment(start=0.0, end=4.0, text="Namaste students.")],
        full_text="Namaste students.",
    )

    monkeypatch.setenv("DEFAULT_STT_ENGINE", "shruti")
    get_settings.cache_clear()
    try:
        with patch(
            "app.services.stt.transcribe_with_groq_whisper",
            return_value=expected_result,
        ) as mock_groq:
            result = transcribe_chunk(chunk, language="hi")
    finally:
        get_settings.cache_clear()

    mock_groq.assert_called_once_with(chunk, language="hi")
    assert result == expected_result


def test_filter_hallucinations_standalone() -> None:
    """Verify standalone hallucination filter catches repeated words and phrases."""
    segments = [
        TranscriptSegment(start=0.0, end=1.0, text="you you you you"),
        TranscriptSegment(start=1.0, end=2.0, text="[Music]"),
        TranscriptSegment(start=2.0, end=5.0, text="Real lecture content."),
        TranscriptSegment(start=5.0, end=8.0, text="Real lecture content!"),
    ]
    cleaned = filter_hallucinations(segments)
    assert [s.text for s in cleaned] == ["Real lecture content."]
