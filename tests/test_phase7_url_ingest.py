"""Phase 7 tests for SSRF protection and multi-source URL ingestion in LectureLens."""

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import docx
import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from fpdf import FPDF

from app.config import get_settings
from app.main import app
from app.schemas import (
    ExamQuestion,
    LecturePack,
    MCQItem,
    TranscriptResult,
    TranscriptSegment,
)
from app.services import media
from app.services.media import (
    UrlAccessError,
    _resolve_binary,
    classify_url,
    ingest_from_url,
    validate_safe_url,
)


def _fake_public_getaddrinfo(host, *args, **kwargs):
    """Resolve test hostnames to a public documentation IP (93.184.216.34)."""
    return [(2, 1, 6, "", ("93.184.216.34", 0))]


def _make_wav_file(target_path: Path) -> Path:
    """Create a valid 2-second silent WAV file using FFmpeg."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = _resolve_binary("ffmpeg")
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=16000:cl=mono",
            "-t",
            "2",
            str(target_path),
        ],
        check=True,
        capture_output=True,
    )
    return target_path


def _sample_transcript() -> TranscriptResult:
    return TranscriptResult(
        language="en",
        engine="groq_whisper",
        duration=2.0,
        segments=[
            TranscriptSegment(
                start=0.0,
                end=2.0,
                text="Gradient descent updates model weights iteratively to minimize loss.",
            )
        ],
        full_text="Gradient descent updates model weights iteratively to minimize loss.",
    )


def _sample_pack() -> LecturePack:
    return LecturePack(
        short_summary="Covers gradient descent optimization.",
        detailed_summary="Explains iterative weight updates along negative loss gradients.",
        structured_notes_markdown="# Optimization\n- Gradient descent minimizes loss.",
        exam_questions=[
            ExamQuestion(
                marks=2,
                question="What does gradient descent minimize?",
                answer="It minimizes an objective or loss function.",
            )
        ],
        quiz=[
            MCQItem(
                question="Which direction does gradient descent step?",
                options=[
                    "Positive gradient",
                    "Negative gradient",
                    "Random axis",
                    "Orthogonal vector",
                ],
                correct_index=1,
                explanation="Stepping in the negative gradient direction reduces loss.",
            )
        ],
    )


class _FakeStreamResponse:
    """Minimal httpx.Response stand-in supporting streaming and headers."""

    def __init__(
        self,
        *,
        status_code: int = 200,
        headers: dict[str, str] | None = None,
        body: bytes = b"",
        url: str = "https://example.com/resource",
    ) -> None:
        self.status_code = status_code
        self.headers = headers or {}
        self._body = body
        self.url = url

    def __enter__(self) -> "_FakeStreamResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    def iter_bytes(self, chunk_size: int = 65536):
        for idx in range(0, len(self._body), chunk_size):
            yield self._body[idx : idx + chunk_size]

    def read(self) -> bytes:
        return self._body

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            request = httpx.Request("GET", self.url)
            response = httpx.Response(self.status_code, request=request)
            raise httpx.HTTPStatusError(
                f"HTTP {self.status_code}", request=request, response=response
            )


def test_classify_url_sources() -> None:
    """Verify URL classifier distinguishes Drive, YouTube/video, docs, media, and webpages."""
    assert (
        classify_url("https://drive.google.com/file/d/1AbCdEfGhIjK/view?usp=sharing")
        == "google_drive"
    )
    assert (
        classify_url("https://docs.google.com/document/d/1AbCdEfGhIjK/edit")
        == "google_drive"
    )
    assert classify_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ") == "youtube"
    assert classify_url("https://youtu.be/dQw4w9WgXcQ") == "youtube"
    assert classify_url("https://vimeo.com/12345678") == "youtube"
    assert classify_url("https://example.com/slides/lecture1.pdf") == "document"
    assert classify_url("https://example.com/notes/week2.docx") == "document"
    assert classify_url("https://example.com/notes/readme.md") == "document"
    assert classify_url("https://cdn.example.com/audio/lecture.mp3") == "media"
    assert classify_url("https://cdn.example.com/video/lecture.mp4") == "media"
    assert classify_url("https://ocw.mit.edu/courses/intro-to-algorithms/") == "webpage"


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "   ",
        "file:///etc/passwd",
        "ftp://example.com/lecture.mp3",
        "javascript:alert(1)",
        "http://localhost:8000/health",
        "http://127.0.0.1:8000/lectures",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.5/private.pdf",
        "http://192.168.1.10/video.mp4",
        "http://[::1]/secret",
        "http://printer.local/status",
        "https://metadata.google.internal/computeMetadata/v1/",
    ],
)
def test_ssrf_blocks_invalid_and_private_urls(bad_url: str) -> None:
    """Reject non-HTTP schemes, localhost, internal domains, and private/metadata IPs."""
    with pytest.raises(ValueError):
        validate_safe_url(bad_url)


def test_ssrf_blocks_dns_resolving_to_private_ip(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject external hostnames whose DNS resolves to a loopback or private address."""
    monkeypatch.setattr(
        media.socket,
        "getaddrinfo",
        lambda *args, **kwargs: [(2, 1, 6, "", ("127.0.0.1", 0))],
    )
    with pytest.raises(ValueError, match="(private|loopback|blocked|public)"):
        validate_safe_url("https://rebind.example.com/lecture")


def test_ssrf_allows_public_nat64_ipv6(monkeypatch: pytest.MonkeyPatch) -> None:
    """Allow RFC 6052 NAT64 IPv6 addresses whose embedded IPv4 is globally routable."""
    monkeypatch.setattr(
        media.socket,
        "getaddrinfo",
        lambda *args, **kwargs: [(10, 1, 6, "", ("64:ff9b::9765:8284", 0, 0, 0))],
    )
    assert validate_safe_url("https://medium.com/lecture-article") == "https://medium.com/lecture-article"
    assert validate_safe_url("https://[64:ff9b::9765:8284]/lecture") == "https://[64:ff9b::9765:8284]/lecture"


@pytest.mark.parametrize(
    "blocked_ipv6",
    [
        "64:ff9b::7f00:1",       # 127.0.0.1 via NAT64
        "64:ff9b::c0a8:101",     # 192.168.1.1 via NAT64
        "64:ff9b::a9fe:a9fe",    # 169.254.169.254 metadata via NAT64
        "64:ff9b:1::9765:8284",  # RFC 8215 local-use NAT64 prefix
        "::ffff:127.0.0.1",      # IPv4-mapped loopback
        "::ffff:10.0.0.1",       # IPv4-mapped RFC1918 private
    ],
)
def test_ssrf_blocks_private_nat64_and_mapped_ipv6(
    blocked_ipv6: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Block NAT64/IPv4-mapped IPv6 addresses encoding private, loopback, or metadata IPs."""
    monkeypatch.setattr(
        media.socket,
        "getaddrinfo",
        lambda *args, **kwargs: [(10, 1, 6, "", (blocked_ipv6, 0, 0, 0))],
    )
    with pytest.raises(ValueError, match="Blocked"):
        validate_safe_url("https://nat64-test.example.com/resource")
    with pytest.raises(ValueError, match="Blocked"):
        validate_safe_url(f"https://[{blocked_ipv6}]/resource")


def test_google_drive_doc_export_and_permission_denied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify public Google Docs export works and private Drive links raise UrlAccessError."""
    monkeypatch.setattr(media.socket, "getaddrinfo", _fake_public_getaddrinfo)

    doc_text = (
        b"Machine Learning Lecture Notes\n"
        b"Supervised learning uses labeled input-output pairs to train predictive models."
    )

    class _MockDocClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return None

        def stream(self, method: str, url: str, **kwargs):
            return _FakeStreamResponse(
                status_code=200,
                headers={"content-type": "text/plain; charset=utf-8"},
                body=doc_text,
                url=url,
            )

    with patch("app.services.media.httpx.Client", _MockDocClient):
        result = ingest_from_url(
            "https://docs.google.com/document/d/1AbCdEfGhIjKlMnOpQrStUvWxYz/edit",
            tmp_path,
        )

    assert result["source_type"] == "google_drive"
    assert result["kind"] == "text"
    assert "Supervised learning uses labeled input-output pairs" in result["text"]

    class _MockPrivateDriveClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return None

        def stream(self, method: str, url: str, **kwargs):
            return _FakeStreamResponse(
                status_code=403,
                headers={"content-type": "text/html"},
                body=b"<html><title>You need access</title></html>",
                url=url,
            )

    with patch("app.services.media.httpx.Client", _MockPrivateDriveClient):
        with pytest.raises(UrlAccessError, match="(permission|public|Anyone with the link)"):
            ingest_from_url(
                "https://drive.google.com/file/d/1AbCdEfGhIjKlMnOpQrStUvWxYz/view",
                tmp_path,
            )


def test_webpage_and_document_extraction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify BeautifulSoup webpage cleanup and PDF/DOCX extraction work offline."""
    monkeypatch.setattr(media.socket, "getaddrinfo", _fake_public_getaddrinfo)

    html_bytes = (
        b"<html><head><title>Dynamic Programming</title>"
        b"<style>.hidden{display:none}</style><script>console.log(1)</script></head>"
        b"<body><nav>Home | About</nav>"
        b"<main><h1>Memoization & Tabulation</h1>"
        b"<p>Dynamic programming solves overlapping subproblems efficiently.</p></main>"
        b"<footer>Copyright 2026</footer></body></html>"
    )

    class _MockWebClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return None

        def stream(self, method: str, url: str, **kwargs):
            return _FakeStreamResponse(
                status_code=200,
                headers={"content-type": "text/html; charset=utf-8"},
                body=html_bytes,
                url=url,
            )

    with patch("app.services.media.httpx.Client", _MockWebClient):
        web_res = ingest_from_url("https://example.com/cs101/dp", tmp_path)

    assert web_res["source_type"] == "webpage"
    assert web_res["kind"] == "text"
    assert web_res["title"] == "Dynamic Programming"
    assert "overlapping subproblems" in web_res["text"]
    assert "console.log" not in web_res["text"]

    # Real DOCX extraction test via local byte payload
    docx_file = tmp_path / "sample.docx"
    document = docx.Document()
    document.add_paragraph("Binary search reduces lookup complexity to O(log n).")
    document.save(docx_file)
    docx_bytes = docx_file.read_bytes()

    class _MockDocxClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return None

        def stream(self, method: str, url: str, **kwargs):
            return _FakeStreamResponse(
                status_code=200,
                headers={
                    "content-type": (
                        "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
                    )
                },
                body=docx_bytes,
                url=url,
            )

    with patch("app.services.media.httpx.Client", _MockDocxClient):
        docx_res = ingest_from_url("https://example.com/notes/lecture2.docx", tmp_path)

    assert docx_res["source_type"] == "document"
    assert docx_res["kind"] == "text"
    assert "Binary search reduces lookup complexity" in docx_res["text"]

    # Real PDF extraction test via local FPDF bytes
    pdf_file = tmp_path / "sample.pdf"
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=12)
    pdf.cell(0, 10, "Dijkstra finds shortest paths in graphs with non-negative weights.")
    pdf.output(str(pdf_file))
    pdf_bytes = pdf_file.read_bytes()

    class _MockPdfClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return None

        def stream(self, method: str, url: str, **kwargs):
            return _FakeStreamResponse(
                status_code=200,
                headers={"content-type": "application/pdf"},
                body=pdf_bytes,
                url=url,
            )

    with patch("app.services.media.httpx.Client", _MockPdfClient):
        pdf_res = ingest_from_url("https://example.com/slides/graphs.pdf", tmp_path)

    assert pdf_res["source_type"] == "document"
    assert pdf_res["kind"] == "text"
    assert "Dijkstra finds shortest paths" in pdf_res["text"]


def test_youtube_ytdlp_fallback_and_drm_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify caption-miss falls back to yt-dlp format/client retry and DRM raises UrlAccessError."""
    monkeypatch.setattr(media.socket, "getaddrinfo", _fake_public_getaddrinfo)
    download_attempts: list[list[str]] = []

    def _fake_subprocess_fallback(cmd, **kwargs):
        if "--skip-download" in cmd:
            # Simulate captions unavailable on video -> fall back to audio download
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        download_attempts.append(cmd)
        if len(download_attempts) == 1:
            return SimpleNamespace(
                returncode=1,
                stdout="",
                stderr="ERROR: Requested format is not available.",
            )
        media_out = tmp_path / "yt_lecture.m4a"
        media_out.write_bytes(b"fake-audio-data")
        return SimpleNamespace(
            returncode=0,
            stdout=json.dumps({"title": "MIT Neural Nets", "_filename": str(media_out)})
            + "\n"
            + str(media_out),
            stderr="",
        )

    with patch("app.services.media.subprocess.run", side_effect=_fake_subprocess_fallback):
        yt_res = ingest_from_url("https://youtu.be/dQw4w9WgXcQ", tmp_path)

    assert len(download_attempts) == 2
    assert "--no-playlist" in download_attempts[0]
    assert yt_res["source_type"] == "youtube"
    assert yt_res["kind"] == "media"
    assert yt_res["title"] == "MIT Neural Nets"
    assert Path(yt_res["file_path"]).exists()

    def _fake_subprocess_drm(cmd, **kwargs):
        return SimpleNamespace(
            returncode=1,
            stdout="",
            stderr="ERROR: This video is DRM protected.",
        )

    with patch("app.services.media.subprocess.run", side_effect=_fake_subprocess_drm):
        with pytest.raises(UrlAccessError, match="DRM"):
            ingest_from_url("https://www.youtube.com/watch?v=drm12345678", tmp_path)

    def _fake_subprocess_private(cmd, **kwargs):
        return SimpleNamespace(
            returncode=1,
            stdout="",
            stderr="ERROR: [youtube] priv123: Private video. Sign in if you've been granted access.",
        )

    with patch("app.services.media.subprocess.run", side_effect=_fake_subprocess_private):
        with pytest.raises(UrlAccessError, match="private"):
            ingest_from_url("https://www.youtube.com/watch?v=priv1234567", tmp_path)


def test_youtube_caption_first_skips_audio_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Usable YouTube captions return timestamped text segments without running audio download."""
    monkeypatch.setattr(media.socket, "getaddrinfo", _fake_public_getaddrinfo)

    json3_payload = {
        "events": [
            {
                "tStartMs": 0,
                "dDurationMs": 4500,
                "segs": [{"utf8": "Welcome to deep learning optimization lecture one."}],
            },
            {
                "tStartMs": 4500,
                "dDurationMs": 5000,
                "segs": [{"utf8": "Adam combines momentum with adaptive per-parameter scaling."}],
            },
        ]
    }

    def _fake_caption_subprocess(cmd, **kwargs):
        assert "--skip-download" in cmd
        out_tmpl = cmd[cmd.index("-o") + 1]
        prefix = Path(out_tmpl).name.split("_%(id)s")[0]
        cap_file = tmp_path / f"{prefix}_vid123.en.json3"
        cap_file.write_text(json.dumps(json3_payload), encoding="utf-8")
        return SimpleNamespace(
            returncode=0,
            stdout=json.dumps({"title": "Deep Learning Optimizers"}),
            stderr="",
        )

    with (
        patch("app.services.media.subprocess.run", side_effect=_fake_caption_subprocess),
        patch("app.services.media._download_with_ytdlp") as mock_download,
    ):
        res = ingest_from_url("https://www.youtube.com/watch?v=vid12345678", tmp_path)

    mock_download.assert_not_called()
    assert res["source_type"] == "youtube"
    assert res["kind"] == "text"
    assert res["title"] == "Deep Learning Optimizers"
    assert len(res["segments"]) == 2
    assert res["segments"][1]["start"] == 4.5
    assert "Adam combines momentum" in res["text"]
    assert list(tmp_path.glob("cap_*")) == []

    # Verify rolling VTT parsing strips tags and deduplicates repeated lines
    vtt_file = tmp_path / "sample.en.vtt"
    vtt_file.write_text(
        "WEBVTT\n\n"
        "00:00:01.000 --> 00:00:03.000\n<c>Hello students today we learn caches.</c>\n\n"
        "00:00:03.000 --> 00:00:06.000\nHello students today we learn caches.\nLocality improves hit rate.\n",
        encoding="utf-8",
    )
    parsed_vtt = media._parse_caption_file(vtt_file)
    assert len(parsed_vtt) == 2
    assert parsed_vtt[0]["text"] == "Hello students today we learn caches."
    assert parsed_vtt[1]["text"] == "Locality improves hit rate."


def test_api_youtube_caption_pipeline_preserves_timestamps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """POST /lectures/ingest-url routes YouTube captions through _text_to_transcript -> pack -> RAG."""
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("AUTH_REQUIRED", "true")
    monkeypatch.setattr(media.socket, "getaddrinfo", _fake_public_getaddrinfo)
    get_settings.cache_clear()

    try:
        with TestClient(app) as client:
            reg = client.post(
                "/auth/register",
                json={
                    "name": "Caption Tester",
                    "email": "captions_yt@example.com",
                    "password": "Password123!",
                },
            )
            assert reg.status_code == 201
            headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}

            caption_ingest = {
                "source_type": "youtube",
                "kind": "text",
                "title": "Caching & Memory Hierarchy",
                "text": "CPU caches store recently accessed lines. Spatial locality keeps nearby words together.",
                "segments": [
                    {"start": 0.0, "end": 12.5, "text": "CPU caches store recently accessed lines."},
                    {"start": 12.5, "end": 28.0, "text": "Spatial locality keeps nearby words together."},
                ],
            }

            with (
                patch("app.main.media.ingest_from_url", return_value=caption_ingest),
                patch("app.main.generator.generate_lecture_pack", return_value=_sample_pack()),
                patch(
                    "app.services.rag.embed_texts",
                    side_effect=lambda texts: np.ones((len(texts), 8), dtype=np.float32),
                ),
            ):
                res = client.post(
                    "/lectures/ingest-url",
                    headers=headers,
                    json={"url": "https://www.youtube.com/watch?v=cap98765432"},
                )

            assert res.status_code == 202
            lid = res.json()["lecture_id"]
            detail = client.get(f"/lectures/{lid}", headers=headers).json()
            assert detail["lecture"]["status"] == "ready"
            assert detail["transcript"]["engine"] == "url_youtube_captions"
            assert detail["transcript"]["duration"] == 28.0
            assert detail["transcript"]["segments"][1]["start"] == 12.5
    finally:
        get_settings.cache_clear()


def test_api_ingest_url_auth_isolation_and_pipelines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify /lectures/ingest-url auth enforcement, per-user isolation, and cleanup."""
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("AUTH_REQUIRED", "true")
    monkeypatch.setattr(media.socket, "getaddrinfo", _fake_public_getaddrinfo)
    get_settings.cache_clear()

    try:
        with TestClient(app) as client:
            # 1. Unauthenticated request is rejected
            unauth_res = client.post(
                "/lectures/ingest-url",
                json={"url": "https://example.com/article"},
            )
            assert unauth_res.status_code == 401

            # Register User A and User B
            reg_a = client.post(
                "/auth/register",
                json={
                    "name": "Alice",
                    "email": "alice_url@example.com",
                    "password": "Password123!",
                },
            )
            assert reg_a.status_code == 201
            headers_a = {"Authorization": f"Bearer {reg_a.json()['access_token']}"}

            reg_b = client.post(
                "/auth/register",
                json={
                    "name": "Bob",
                    "email": "bob_url@example.com",
                    "password": "Password123!",
                },
            )
            assert reg_b.status_code == 201
            headers_b = {"Authorization": f"Bearer {reg_b.json()['access_token']}"}

            # 2. SSRF local IP blocked with 400
            ssrf_res = client.post(
                "/lectures/ingest-url",
                headers=headers_a,
                json={"url": "http://127.0.0.1:8000/internal"},
            )
            assert ssrf_res.status_code == 400

            # 3. Text webpage ingestion for User A
            with (
                patch(
                    "app.main.media.ingest_from_url",
                    return_value={
                        "source_type": "webpage",
                        "kind": "text",
                        "title": "Gradient Descent Notes",
                        "text": " ".join(
                            [
                                "Gradient descent updates parameters iteratively to minimize loss."
                                for _ in range(30)
                            ]
                        ),
                    },
                ),
                patch(
                    "app.main.generator.generate_lecture_pack",
                    return_value=_sample_pack(),
                ),
                patch(
                    "app.services.rag.embed_texts",
                    side_effect=lambda texts: np.ones(
                        (len(texts), 8), dtype=np.float32
                    ),
                ),
            ):
                web_res = client.post(
                    "/lectures/ingest-url",
                    headers=headers_a,
                    json={"url": "https://example.com/ml-notes", "language": "en"},
                )

            assert web_res.status_code == 202
            web_body = web_res.json()
            lecture_a_id = web_body["lecture_id"]
            assert web_body["source_type"] == "webpage"

            status_a = client.get(f"/lectures/{lecture_a_id}/status", headers=headers_a)
            assert status_a.status_code == 200
            assert status_a.json()["status"] == "ready"
            assert status_a.json()["progress"] == 100

            detail_a = client.get(f"/lectures/{lecture_a_id}", headers=headers_a)
            assert detail_a.status_code == 200
            assert detail_a.json()["lecture"]["title"] == "Gradient Descent Notes"
            assert not (tmp_path / "data" / "uploads" / f"url_{lecture_a_id}").exists()

            # 4. Strict isolation: User B cannot read or list User A's imported URL lecture
            assert (
                client.get(f"/lectures/{lecture_a_id}", headers=headers_b).status_code
                == 403
            )
            list_b = client.get("/lectures", headers=headers_b)
            assert list_b.status_code == 200
            assert all(
                item["id"] != lecture_a_id for item in list_b.json()["lectures"]
            )

            # 5. Video/YouTube URL ingestion runs full media pipeline and cleans temp files
            def _mock_video_ingest(url: str, output_dir: Path, **kwargs):
                wav_file = _make_wav_file(Path(output_dir) / "yt_clip.wav")
                return {
                    "source_type": "youtube",
                    "kind": "media",
                    "title": "Backprop Lecture",
                    "file_path": str(wav_file),
                }

            with (
                patch("app.main.media.ingest_from_url", side_effect=_mock_video_ingest),
                patch(
                    "app.main.stt.transcribe_chunks",
                    return_value=_sample_transcript(),
                ),
                patch(
                    "app.main.generator.generate_lecture_pack",
                    return_value=_sample_pack(),
                ),
                patch(
                    "app.services.rag.embed_texts",
                    side_effect=lambda texts: np.ones(
                        (len(texts), 8), dtype=np.float32
                    ),
                ),
            ):
                vid_res = client.post(
                    "/lectures/ingest-url",
                    headers=headers_b,
                    json={"url": "https://youtu.be/dQw4w9WgXcQ"},
                )

            assert vid_res.status_code == 202
            vid_body = vid_res.json()
            lecture_b_id = vid_body["lecture_id"]
            assert vid_body["source_type"] == "youtube"

            status_b = client.get(f"/lectures/{lecture_b_id}/status", headers=headers_b)
            assert status_b.status_code == 200
            assert status_b.json()["status"] == "ready"
            assert not (tmp_path / "data" / "uploads" / f"url_{lecture_b_id}").exists()
    finally:
        get_settings.cache_clear()
