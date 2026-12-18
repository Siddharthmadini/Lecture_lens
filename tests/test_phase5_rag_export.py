"""Phase 5 tests for LectureLens isolated FAISS RAG and PDF/TXT/audio exports."""

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest

from app.schemas import TranscriptResult, TranscriptSegment
from app.services.export import export_pdf, export_txt, generate_audio_summary
from app.services.rag import (
    _LLMDoubtOutput,
    answer_doubt,
    build_lecture_index,
    chunk_transcript_segments,
    format_timestamp_range,
    search_lecture_chunks,
)


def _deterministic_embed(texts) -> np.ndarray:
    """Create deterministic L2-normalized vectors for offline FAISS unit testing."""
    vectors = []
    for text in texts:
        lower = text.lower()
        vec = np.zeros(8, dtype=np.float32)
        if "photosynthesis" in lower or "chlorophyll" in lower:
            vec[0] = 1.0
        if "atp" in lower or "light" in lower:
            vec[1] = 1.0
        if "raft" in lower or "consensus" in lower or "byzantine" in lower:
            vec[2] = 1.0
        if "leader" in lower or "quorum" in lower:
            vec[3] = 1.0
        if np.linalg.norm(vec) == 0:
            vec[7] = 1.0
        vec = vec / np.linalg.norm(vec)
        vectors.append(vec)
    return np.vstack(vectors)


def test_chunk_transcript_segments_preserves_timestamps_and_overlap() -> None:
    """Whisper segments are grouped into ~400-word overlapping blocks keeping timestamps."""
    segments = [
        TranscriptSegment(
            start=float(i * 30),
            end=float((i + 1) * 30),
            text=" ".join([f"word{i}_{j}" for j in range(120)]),
        )
        for i in range(8)
    ]
    transcript = TranscriptResult(
        language="en",
        engine="groq_whisper",
        duration=240.0,
        segments=segments,
        full_text=" ".join(s.text for s in segments),
    )

    chunks = chunk_transcript_segments(
        transcript,
        lecture_id="lec-timestamps",
        target_words=400,
        overlap_words=60,
    )

    assert len(chunks) >= 2
    assert chunks[0]["start_time"] == 0.0
    assert chunks[0]["end_time"] == 90.0
    assert chunks[0]["timestamp_label"] == format_timestamp_range(0.0, 90.0)
    assert chunks[0]["timestamp_label"] == "[00:00 - 01:30]"
    # Overlap carries trailing segment from chunk 0 into chunk 1
    assert chunks[1]["start_time"] < chunks[0]["end_time"]
    assert all(chunk["lecture_id"] == "lec-timestamps" for chunk in chunks)


def test_rag_strict_lecture_isolation_and_doubt_answering(tmp_path: Path) -> None:
    """Querying Lecture A must never leak Lecture B content; citations include [MM:SS - MM:SS]."""
    index_root = tmp_path / "faiss_indexes"

    lecture_a = TranscriptResult(
        language="en",
        engine="groq_whisper",
        duration=130.0,
        segments=[
            TranscriptSegment(
                start=65.0,
                end=125.0,
                text="Photosynthesis uses chlorophyll to convert light energy into ATP.",
            )
        ],
        full_text="Photosynthesis uses chlorophyll to convert light energy into ATP.",
    )
    lecture_b = TranscriptResult(
        language="en",
        engine="groq_whisper",
        duration=180.0,
        segments=[
            TranscriptSegment(
                start=10.0,
                end=90.0,
                text="Raft consensus elects a leader using a quorum against Byzantine faults.",
            )
        ],
        full_text="Raft consensus elects a leader using a quorum against Byzantine faults.",
    )

    with patch("app.services.rag.embed_texts", side_effect=_deterministic_embed):
        info_a = build_lecture_index("lecture-a", lecture_a, index_root=index_root)
        info_b = build_lecture_index("lecture-b", lecture_b, index_root=index_root)

        assert (index_root / "lecture-a" / "index.faiss").is_file()
        assert (index_root / "lecture-b" / "index.faiss").is_file()
        assert info_a["chunk_count"] == 1
        assert info_b["chunk_count"] == 1

        # Query Lecture A using Lecture B keywords: only Lecture A chunks may ever be returned
        hits_a = search_lecture_chunks(
            "lecture-a",
            "How does Raft consensus elect a leader?",
            top_k=4,
            index_root=index_root,
        )
        assert len(hits_a) == 1
        assert hits_a[0]["lecture_id"] == "lecture-a"
        assert "Raft" not in hits_a[0]["text"]
        assert "Photosynthesis" in hits_a[0]["text"]

        # Grounded doubt answering formats [MM:SS - MM:SS] and returns citations
        captured_prompt: dict[str, str] = {}

        def fake_llm(*, system_prompt, user_prompt, response_model, **kwargs):
            captured_prompt["user_prompt"] = user_prompt
            return _LLMDoubtOutput(
                answer="Chlorophyll captures light energy to produce ATP [01:05 - 02:05].",
                covered_in_lecture=True,
                cited_chunk_indices=[0],
            )

        with patch("app.services.rag.generate_structured_json", side_effect=fake_llm):
            ans = answer_doubt(
                "lecture-a",
                "What does chlorophyll do?",
                top_k=4,
                index_root=index_root,
            )

    assert "[01:05 - 02:05]" in captured_prompt["user_prompt"]
    assert ans.covered_in_lecture is True
    assert "ATP" in ans.answer
    assert len(ans.citations) == 1
    assert ans.citations[0].timestamp_label == "[01:05 - 02:05]"
    assert ans.citations[0].start_time == 65.0
    assert ans.citations[0].end_time == 125.0

    # Out-of-scope question returns covered_in_lecture=False without citations
    with (
        patch("app.services.rag.embed_texts", side_effect=_deterministic_embed),
        patch(
            "app.services.rag.generate_structured_json",
            return_value=_LLMDoubtOutput(
                answer="This topic was not covered in the lecture.",
                covered_in_lecture=False,
                cited_chunk_indices=[],
            ),
        ),
    ):
        missing_ans = answer_doubt(
            "lecture-a",
            "Explain Raft leader election.",
            index_root=index_root,
        )

    assert missing_ans.covered_in_lecture is False
    assert "not covered in the lecture" in missing_ans.answer.lower()
    assert missing_ans.citations == []


def test_export_pdf_txt_and_audio_summary(tmp_path: Path) -> None:
    """PDF, UTF-8 TXT, and edge-tts audio summary files are created and non-empty."""
    title = "Lecture 5: Neural Networks & Backpropagation"
    markdown_notes = (
        "# Core Concepts\n"
        "- **Gradient Descent**: Minimizes loss iteratively.\n"
        "- Chain rule computes parameter gradients.\n\n"
        "## Summary\n"
        "Backpropagation propagates errors backward through layers — cleanly and efficiently."
    )

    pdf_path = tmp_path / "exports" / "lecture_notes.pdf"
    pdf_bytes = export_pdf(title, markdown_notes, output_path=pdf_path)
    assert pdf_path.is_file()
    assert pdf_path.stat().st_size > 100
    assert pdf_bytes.startswith(b"%PDF-")

    txt_path = tmp_path / "exports" / "lecture_notes.txt"
    txt_content = export_txt(title, markdown_notes, output_path=txt_path)
    assert txt_path.is_file()
    assert txt_path.stat().st_size > 0
    assert title in txt_content
    assert "Gradient Descent" in txt_path.read_text(encoding="utf-8")

    # Verify edge-tts audio summary helper creates non-empty output file
    audio_path = tmp_path / "exports" / "summary.mp3"

    async def fake_save(dest: str) -> None:
        Path(dest).write_bytes(b"ID3\x03\x00fake-mp3-audio-summary")

    mock_comm = MagicMock()
    mock_comm.save = AsyncMock(side_effect=fake_save)

    with patch("app.services.export.edge_tts.Communicate", return_value=mock_comm) as mock_cls:
        out_str = generate_audio_summary("Short lecture summary.", audio_path)

    mock_cls.assert_called_once()
    assert Path(out_str).is_file()
    assert Path(out_str).stat().st_size > 0


def test_export_pdf_and_txt_full_15_questions_and_10_mcqs(tmp_path: Path) -> None:
    """Verify _build_export_markdown + PDF/TXT exports handle >=15 exam questions across pages cleanly."""
    from app.main import _build_export_markdown
    from app.schemas import ExamQuestion, LecturePack, MCQItem

    pack = LecturePack(
        short_summary="Concise overview of distributed systems.",
        detailed_summary="Detailed summary covering consensus, replication, and partitioning.",
        structured_notes_markdown="# Distributed Systems\n- Raft consensus\n- Replication logs",
        exam_questions=[
            *[ExamQuestion(marks=2, question=f"2M Q{i}: Define term {i}.", answer=f"2M answer {i}.") for i in range(1, 6)],
            *[ExamQuestion(marks=5, question=f"5M Q{i}: Explain protocol {i}.", answer=f"5M answer {i}.") for i in range(1, 6)],
            *[ExamQuestion(marks=10, question=f"10M Q{i}: Analyze architecture {i}.", answer=f"10M answer {i}.") for i in range(1, 6)],
        ],
        quiz=[
            MCQItem(
                question=f"Quiz Q{i}?",
                options=["A", "B", "C", "D"],
                correct_index=i % 4,
                explanation=f"Explanation {i}.",
            )
            for i in range(1, 11)
        ],
    )

    md = _build_export_markdown("Distributed Systems Lecture", pack)
    pdf_bytes = export_pdf("Distributed Systems Lecture", md)
    txt_out = export_txt("Distributed Systems Lecture", md)

    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 1500
    assert "Q15 (10 Marks)" in txt_out
    assert "10M Q5: Analyze architecture 5." in txt_out


def test_lightweight_rag_embeddings_index_and_search(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RAG_LIGHTWEIGHT_EMBEDDINGS=true builds FAISS index and retrieves relevant chunk without PyTorch."""
    from app.config import get_settings

    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("RAG_LIGHTWEIGHT_EMBEDDINGS", "true")
    get_settings.cache_clear()

    try:
        transcript = TranscriptResult(
            language="en",
            engine="url_document",
            duration=0.0,
            segments=[
                TranscriptSegment(
                    start=0.0,
                    end=0.0,
                    text="Quantum mechanics describes wave-particle duality and the Schrodinger equation.",
                ),
                TranscriptSegment(
                    start=0.0,
                    end=0.0,
                    text="Classical thermodynamics studies entropy, heat engines, and Carnot efficiency.",
                ),
            ],
            full_text="Quantum mechanics and thermodynamics.",
        )

        with patch("app.services.rag._get_embedding_model", side_effect=AssertionError("Should not load SentenceTransformer")):
            info = build_lecture_index(
                "lec-light",
                transcript,
                target_words=12,
                overlap_words=0,
                index_root=tmp_path / "faiss",
            )
            assert info["chunk_count"] >= 2
            hits = search_lecture_chunks(
                "lec-light",
                "What does Schrodinger equation describe in quantum mechanics?",
                top_k=1,
                index_root=tmp_path / "faiss",
            )
            assert len(hits) == 1
            assert "Schrodinger" in hits[0]["text"]
    finally:
        get_settings.cache_clear()
