"""Phase 2 tests for LectureLens media validation, FFmpeg extraction, chunking, and cleanup."""

import json
import subprocess
from pathlib import Path

import pytest

from app.services import media
from app.services.media import (
    _resolve_binary,
    cleanup_files,
    extract_audio,
    get_audio_duration,
    split_audio_into_chunks,
    validate_media_file,
)


def _generate_silent_wav(target: Path, duration_seconds: float = 3.0) -> Path:
    """Create a synthetic silent WAV file using FFmpeg."""
    ffmpeg_bin = _resolve_binary("ffmpeg")
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=44100:cl=stereo",
            "-t",
            str(duration_seconds),
            str(target),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return target


def _generate_silent_mp4(target: Path, duration_seconds: float = 3.0) -> Path:
    """Create a synthetic 3-second silent MP4 with video + audio streams using FFmpeg."""
    ffmpeg_bin = _resolve_binary("ffmpeg")
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=duration={duration_seconds}:size=160x120:rate=10",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=44100:cl=stereo",
            "-t",
            str(duration_seconds),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(target),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return target


def _probe_streams(file_path: Path) -> list[dict]:
    """Inspect media streams via ffprobe."""
    ffprobe_bin = _resolve_binary("ffprobe")
    res = subprocess.run(
        [
            ffprobe_bin,
            "-v",
            "error",
            "-show_streams",
            "-of",
            "json",
            str(file_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(res.stdout)["streams"]


def test_extract_audio_from_mp4_and_wav_and_cleanup(tmp_path: Path) -> None:
    """Extract mono 16kHz MP3 from synthetic WAV/MP4, verify duration, and test cleanup."""
    raw_wav = _generate_silent_wav(tmp_path / "sample.wav", duration_seconds=3.0)
    raw_mp4 = _generate_silent_mp4(tmp_path / "lecture.mp4", duration_seconds=3.0)
    audio_dir = tmp_path / "audio"

    extracted_from_wav = extract_audio(raw_wav, audio_dir)
    extracted_from_mp4 = extract_audio(raw_mp4, audio_dir)

    assert Path(extracted_from_wav).is_file()
    assert Path(extracted_from_mp4).is_file()

    # Verify video stripped, mono, 16kHz MP3 properties
    streams = _probe_streams(Path(extracted_from_mp4))
    assert len(streams) == 1
    assert streams[0]["codec_type"] == "audio"
    assert streams[0]["codec_name"] == "mp3"
    assert int(streams[0]["channels"]) == 1
    assert int(streams[0]["sample_rate"]) == 16000

    # Verify duration check via ffprobe
    duration = get_audio_duration(extracted_from_mp4)
    assert duration == pytest.approx(3.0, abs=0.35)

    # Under 22 MB returns single chunk with offset 0.0
    chunks = split_audio_into_chunks(extracted_from_mp4)
    assert chunks == [{"path": extracted_from_mp4, "offset_seconds": 0.0}]

    # Verify cleanup deletes raw and extracted files
    deleted_count = cleanup_files(
        [str(raw_wav), str(raw_mp4), extracted_from_wav, extracted_from_mp4]
    )
    assert deleted_count == 4
    assert not raw_wav.exists()
    assert not raw_mp4.exists()
    assert not Path(extracted_from_wav).exists()
    assert not Path(extracted_from_mp4).exists()


def test_split_audio_into_overlapping_chunks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Files >= chunk threshold must split into overlapping chunks with accurate offsets."""
    long_wav = _generate_silent_wav(tmp_path / "long_lecture.wav", duration_seconds=75.0)
    extracted_mp3 = extract_audio(long_wav, tmp_path / "audio")

    # Force chunking branch without creating a 22 MB fixture on disk
    monkeypatch.setattr(media, "SINGLE_CHUNK_MAX_BYTES", 1024)

    chunks = split_audio_into_chunks(
        extracted_mp3,
        chunk_minutes=1,
        overlap_seconds=5,
        output_dir=tmp_path / "chunks",
    )

    assert len(chunks) == 2
    assert chunks[0]["offset_seconds"] == 0.0
    assert chunks[1]["offset_seconds"] == 55.0
    assert Path(chunks[0]["path"]).is_file()
    assert Path(chunks[1]["path"]).is_file()
    assert get_audio_duration(chunks[0]["path"]) == pytest.approx(60.0, abs=0.5)
    assert get_audio_duration(chunks[1]["path"]) == pytest.approx(20.0, abs=0.5)

    cleanup_files([str(long_wav), extracted_mp3, *(c["path"] for c in chunks)])
    assert not Path(chunks[0]["path"]).exists()
    assert not Path(chunks[1]["path"]).exists()


def test_invalid_and_corrupted_files_raise_value_error(tmp_path: Path) -> None:
    """Unsupported extensions, empty files, oversized files, and corrupt media fail cleanly."""
    # Unsupported extension
    bad_ext = tmp_path / "notes.txt"
    bad_ext.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported media extension"):
        validate_media_file(bad_ext)

    # Empty file
    empty_mp3 = tmp_path / "empty.mp3"
    empty_mp3.write_bytes(b"")
    with pytest.raises(ValueError, match="empty"):
        validate_media_file(empty_mp3)

    # Corrupted / non-media content with valid extension
    corrupt_mp3 = tmp_path / "corrupt.mp3"
    corrupt_mp3.write_bytes(b"definitely not valid mp3 audio bytes")
    with pytest.raises(ValueError, match="Corrupted or invalid media file"):
        extract_audio(corrupt_mp3, tmp_path / "audio")

    # Exceeding MAX_UPLOAD_MB
    oversized = tmp_path / "huge.mp3"
    oversized.write_bytes(b"\x00" * (1100 * 1024))
    with pytest.raises(ValueError, match="MAX_UPLOAD_MB"):
        validate_media_file(oversized, max_upload_mb=1)

    # Missing file
    with pytest.raises(ValueError, match="does not exist"):
        get_audio_duration(tmp_path / "missing.mp3")
