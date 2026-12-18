"""Phase 6 end-to-end API and pipeline integration tests for LectureLens."""

import subprocess
from pathlib import Path
from unittest.mock import AsyncMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from app.main import app
from app.schemas import (
    ExamQuestion,
    LecturePack,
    MCQItem,
    TranscriptResult,
    TranscriptSegment,
)
from app.services.media import _resolve_binary
from app.services.rag import DoubtAnswer, TimestampCitation


def _make_wav_bytes(tmp_path: Path) -> bytes:
    """Generate a valid 2-second silent WAV file using FFmpeg and return its bytes."""
    wav_path = tmp_path / "fixture.wav"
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
            str(wav_path),
        ],
        check=True,
        capture_output=True,
    )
    return wav_path.read_bytes()


def _sample_transcript() -> TranscriptResult:
    return TranscriptResult(
        language="en",
        engine="groq_whisper",
        duration=2.0,
        segments=[
            TranscriptSegment(
                start=0.0,
                end=2.0,
                text="Virtual memory maps virtual addresses to physical frames using page tables.",
            )
        ],
        full_text="Virtual memory maps virtual addresses to physical frames using page tables.",
    )


def _sample_pack() -> LecturePack:
    return LecturePack(
        short_summary="Overview of virtual memory and page tables.",
        detailed_summary="Explains virtual addresses, physical frames, and page table translation.",
        structured_notes_markdown="# Virtual Memory\n- Maps virtual addresses to physical frames.",
        exam_questions=[
            ExamQuestion(
                marks=2,
                question="What is a page table?",
                answer="A data structure mapping virtual pages to physical frames.",
            ),
            ExamQuestion(
                marks=5,
                question="Explain address translation in virtual memory.",
                answer="The MMU splits virtual addresses into page number and offset.",
            ),
            ExamQuestion(
                marks=10,
                question="Discuss paging, TLB caching, and page faults in detail.",
                answer="TLB accelerates translation; page faults trigger OS disk loading.",
            ),
        ],
        quiz=[
            MCQItem(
                question="What maps virtual pages to physical frames?",
                options=["Page table", "Stack pointer", "ALU", "Program counter"],
                correct_index=0,
                explanation="The page table holds virtual-to-physical frame mappings.",
            )
        ],
    )


def test_full_upload_to_export_and_doubt_flow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise upload -> background pipeline -> status -> detail -> doubt -> quiz -> exports."""
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    get_settings.cache_clear()

    wav_bytes = _make_wav_bytes(tmp_path)
    fake_embed = lambda texts: np.ones((len(texts), 8), dtype=np.float32) / np.sqrt(8.0)

    async def fake_audio_save(text: str, out_path: Path, voice: str = "en-US-AriaNeural") -> str:
        Path(out_path).write_bytes(b"ID3\x03\x00mock-summary-audio")
        return str(out_path)

    try:
        with (
            patch("app.main.stt.transcribe_chunks", return_value=_sample_transcript()),
            patch("app.main.generator.generate_lecture_pack", return_value=_sample_pack()),
            patch("app.services.rag.embed_texts", side_effect=fake_embed),
            patch(
                "app.main.rag.answer_doubt",
                return_value=DoubtAnswer(
                    lecture_id="placeholder",
                    question="What does virtual memory use?",
                    answer="It uses page tables [00:00 - 00:02].",
                    covered_in_lecture=True,
                    citations=[
                        TimestampCitation(
                            start_time=0.0,
                            end_time=2.0,
                            timestamp_label="[00:00 - 00:02]",
                            excerpt="Virtual memory maps virtual addresses to physical frames.",
                        )
                    ],
                ),
            ),
            patch(
                "app.main.export.generate_audio_summary_async",
                new=AsyncMock(side_effect=fake_audio_save),
            ),
            TestClient(app) as client,
        ):
            reg = client.post(
                "/auth/register",
                json={
                    "name": "Phase6 Student",
                    "email": "phase6@example.com",
                    "password": "StrongPassword123!",
                },
            )
            assert reg.status_code == 201
            headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}

            # 1. Upload triggers background pipeline
            upload_res = client.post(
                "/lectures/upload",
                headers=headers,
                files={"file": ("os_lecture.wav", wav_bytes, "audio/wav")},
                data={"title": "Virtual Memory", "language": "en"},
            )
            assert upload_res.status_code == 202
            lecture_id = upload_res.json()["lecture_id"]

            # Raw uploaded file should have been cleaned up after STT
            assert not (tmp_path / "data" / "uploads" / f"{lecture_id}.wav").exists()

            # 2. Status endpoint reports ready
            status_res = client.get(f"/lectures/{lecture_id}/status", headers=headers)
            assert status_res.status_code == 200
            assert status_res.json()["status"] == "ready"
            assert status_res.json()["progress"] == 100

            # 3. History lists lecture
            history_res = client.get("/lectures", headers=headers)
            assert history_res.status_code == 200
            assert any(item["id"] == lecture_id for item in history_res.json()["lectures"])

            # 4. Detail returns transcript, pack, and quiz
            detail_res = client.get(f"/lectures/{lecture_id}", headers=headers)
            assert detail_res.status_code == 200
            detail = detail_res.json()
            assert detail["transcript"]["language"] == "en"
            assert len(detail["pack"]["exam_questions"]) == 3

            # 5. Doubt Q&A returns answer + timestamp citations
            doubt_res = client.post(
                f"/lectures/{lecture_id}/doubt",
                headers=headers,
                json={"question": "What does virtual memory use?", "top_k": 4},
            )
            assert doubt_res.status_code == 200
            assert doubt_res.json()["citations"][0]["timestamp_label"] == "[00:00 - 00:02]"

            # 6. Quiz grading persists score to SQLite
            quiz_res = client.post(
                f"/lectures/{lecture_id}/quiz/submit",
                headers=headers,
                json={"answers": [0]},
            )
            assert quiz_res.status_code == 200
            assert quiz_res.json()["score"] == 1
            assert quiz_res.json()["total_questions"] == 1

            # 7. Exports (pdf, txt, audio)
            pdf_res = client.get(f"/lectures/{lecture_id}/export/pdf", headers=headers)
            assert pdf_res.status_code == 200
            assert pdf_res.headers["content-type"] == "application/pdf"
            assert pdf_res.content.startswith(b"%PDF-")

            txt_res = client.get(f"/lectures/{lecture_id}/export/txt", headers=headers)
            assert txt_res.status_code == 200
            assert "Virtual Memory" in txt_res.text

            audio_res = client.get(f"/lectures/{lecture_id}/export/audio", headers=headers)
            assert audio_res.status_code == 200
            assert audio_res.headers["content-type"] == "audio/mpeg"
            assert len(audio_res.content) > 0

            bad_export = client.get(f"/lectures/{lecture_id}/export/docx", headers=headers)
            assert bad_export.status_code == 400
    finally:
        get_settings.cache_clear()


def test_upload_rejects_bad_extension_and_handles_pipeline_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unsupported extensions fail immediately; corrupted media sets status='failed' and cleans up."""
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    get_settings.cache_clear()

    try:
        with TestClient(app) as client:
            reg = client.post(
                "/auth/register",
                json={
                    "name": "Phase6 Failure Tester",
                    "email": "phase6fail@example.com",
                    "password": "StrongPassword123!",
                },
            )
            headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}

            bad_res = client.post(
                "/lectures/upload",
                headers=headers,
                files={"file": ("notes.txt", b"hello", "text/plain")},
            )
            assert bad_res.status_code == 400

            corrupt_res = client.post(
                "/lectures/upload",
                headers=headers,
                files={"file": ("broken.mp3", b"not real audio", "audio/mpeg")},
            )
            assert corrupt_res.status_code == 202
            lecture_id = corrupt_res.json()["lecture_id"]

            status_res = client.get(f"/lectures/{lecture_id}/status", headers=headers)
            assert status_res.status_code == 200
            body = status_res.json()
            assert body["status"] == "failed"
            assert body["error_message"]
            assert not (tmp_path / "data" / "uploads" / f"{lecture_id}.mp3").exists()
    finally:
        get_settings.cache_clear()


def test_doubt_auto_rebuilds_missing_faiss_index_after_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If ephemeral FAISS directory was wiped, /doubt lazily rebuilds it from persisted transcript."""
    from app.db import create_lecture, save_transcript, update_job_status
    from app.services.rag import _LLMDoubtOutput

    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("RAG_LIGHTWEIGHT_EMBEDDINGS", "true")
    get_settings.cache_clear()

    try:
        with TestClient(app) as client:
            reg = client.post(
                "/auth/register",
                json={
                    "name": "FAISS Recovery User",
                    "email": "faiss_recovery@example.com",
                    "password": "StrongPassword123!",
                },
            )
            assert reg.status_code == 201
            body = reg.json()
            headers = {"Authorization": f"Bearer {body['access_token']}"}
            uid = body["user"]["id"]

            lec = create_lecture(
                title="Persisted Lecture Without Disk FAISS",
                original_filename="notes.pdf",
                file_path="",
                user_id=uid,
            )
            save_transcript(lec["id"], _sample_transcript())
            update_job_status(lec["id"], "ready", 100)

            assert not (tmp_path / "data" / "faiss_indexes" / lec["id"]).exists()

            with patch(
                "app.services.rag.generate_structured_json",
                return_value=_LLMDoubtOutput(
                    answer="Page tables map virtual addresses to physical frames [00:00 - 00:02].",
                    covered_in_lecture=True,
                    cited_chunk_indices=[0],
                ),
            ):
                res = client.post(
                    f"/lectures/{lec['id']}/doubt",
                    headers=headers,
                    json={"question": "What does a page table do?"},
                )

            assert res.status_code == 200
            ans = res.json()
            assert ans["covered_in_lecture"] is True
            assert "Page tables" in ans["answer"]
            assert (tmp_path / "data" / "faiss_indexes" / lec["id"] / "index.faiss").is_file()
    finally:
        get_settings.cache_clear()
