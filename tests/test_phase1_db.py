"""Phase 1 tests for LectureLens configuration, schemas, SQLite WAL DB, and /health."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.config import Settings, get_settings
from app.db import (
    create_lecture,
    create_user,
    get_connection,
    get_job_status,
    get_lecture,
    get_lecture_output,
    get_transcript,
    init_db,
    list_quiz_results,
    save_lecture_output,
    save_quiz_result,
    save_transcript,
    update_job_status,
)
from app.main import app
from app.schemas import (
    ExamQuestion,
    JobStatus,
    LecturePack,
    MCQItem,
    TranscriptResult,
    TranscriptSegment,
)


def test_settings_creates_data_directories(tmp_path: Path) -> None:
    """Settings initialization must automatically create data subdirectories."""
    data_root = tmp_path / "data"
    cfg = Settings(data_dir=data_root)

    assert cfg.data_dir.is_dir()
    assert (data_root / "uploads").is_dir()
    assert (data_root / "audio").is_dir()
    assert (data_root / "faiss_indexes").is_dir()


def test_sqlite_wal_mode_and_tables_created(tmp_path: Path) -> None:
    """init_db must enable WAL journal mode and create all required tables."""
    db_file = tmp_path / "lecturelens_test.db"
    init_db(db_file)

    conn = get_connection(db_file)
    try:
        journal_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert str(journal_mode).lower() == "wal"

        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table';"
        ).fetchall()
        table_names = {row["name"] for row in rows}
    finally:
        conn.close()

    expected_tables = {
        "users",
        "lectures",
        "transcripts",
        "outputs",
        "quiz_results",
    }
    assert expected_tables.issubset(table_names)


def test_mcq_validation_rejects_three_options() -> None:
    """MCQItem must reject quizzes that do not have exactly 4 options."""
    with pytest.raises(ValidationError):
        MCQItem(
            question="What is the time complexity of binary search?",
            options=["O(1)", "O(log n)", "O(n)"],
            correct_index=1,
            explanation="Binary search halves the search space each iteration.",
        )

    with pytest.raises(ValidationError):
        MCQItem(
            question="Too many options?",
            options=["A", "B", "C", "D", "E"],
            correct_index=0,
            explanation="Must be strictly 4 options.",
        )


def test_other_strict_schema_validations() -> None:
    """Verify strict field constraints across schemas."""
    with pytest.raises(ValidationError):
        ExamQuestion(marks=3, question="Invalid mark weight?", answer="Yes")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        JobStatus(lecture_id="lec-1", status="unknown_stage", progress=10)  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        TranscriptSegment(start=5.0, end=2.0, text="Invalid range")


def test_db_crud_and_job_status_lifecycle(tmp_path: Path) -> None:
    """Verify CRUD operations and job status updates across all tables."""
    db_file = tmp_path / "crud_test.db"
    init_db(db_file)

    user = create_user(
        email="student@example.com",
        name="Ada Lovelace",
        db_path=db_file,
    )
    lecture = create_lecture(
        title="Intro to Algorithms",
        original_filename="lecture1.mp4",
        file_path="data/uploads/lecture1.mp4",
        user_id=user["id"],
        file_size_bytes=1024,
        stt_engine="groq_whisper",
        db_path=db_file,
    )
    lecture_id = lecture["id"]

    status_obj = update_job_status(
        lecture_id=lecture_id,
        status="transcribing",
        progress=45,
        db_path=db_file,
    )
    assert status_obj is not None
    assert status_obj.status == "transcribing"
    assert status_obj.progress == 45

    fetched_status = get_job_status(lecture_id, db_path=db_file)
    assert fetched_status == status_obj

    transcript = TranscriptResult(
        language="en",
        engine="groq_whisper",
        duration=120.5,
        segments=[
            TranscriptSegment(start=0.0, end=4.5, text="Welcome to algorithms."),
        ],
        full_text="Welcome to algorithms.",
    )
    save_transcript(lecture_id, transcript, db_path=db_file)
    loaded_transcript = get_transcript(lecture_id, db_path=db_file)
    assert loaded_transcript == transcript

    pack = LecturePack(
        short_summary="Brief overview of algorithms.",
        detailed_summary="Detailed overview covering sorting and asymptotic analysis.",
        structured_notes_markdown="# Intro\n- Big-O notation",
        exam_questions=[
            ExamQuestion(
                marks=5,
                question="Explain Big-O notation.",
                answer="Upper bound on algorithm growth rate.",
            )
        ],
        quiz=[
            MCQItem(
                question="Which bound describes worst-case upper growth?",
                options=["Omega", "Theta", "Big-O", "Little-o"],
                correct_index=2,
                explanation="Big-O denotes an asymptotic upper bound.",
            )
        ],
    )
    save_lecture_output(lecture_id, pack, db_path=db_file)
    loaded_pack = get_lecture_output(lecture_id, db_path=db_file)
    assert loaded_pack == pack

    save_quiz_result(
        lecture_id=lecture_id,
        user_id=user["id"],
        score=1,
        total_questions=1,
        answers=[{"question_index": 0, "selected_index": 2, "is_correct": True}],
        db_path=db_file,
    )
    results = list_quiz_results(lecture_id, user_id=user["id"], db_path=db_file)
    assert len(results) == 1
    assert results[0]["score"] == 1
    assert get_lecture(lecture_id, db_path=db_file)["status"] == "transcribing"


def test_health_endpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """GET /health should return 200 OK with WAL database status."""
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    get_settings.cache_clear()
    try:
        with TestClient(app) as client:
            response = client.get("/health")
        assert response.status_code == 200
        payload = response.json()
        assert payload["status"] == "ok"
        assert payload["database"] == "ok"
        assert str(payload["journal_mode"]).lower() == "wal"
    finally:
        get_settings.cache_clear()


def test_parsed_cors_origins_normalizes_render_hosts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify CORS_ORIGINS normalizes trailing slashes and bare Render hostnames."""
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv(
        "CORS_ORIGINS",
        "https://lecturelens-web.onrender.com/, lecturelens-preview.onrender.com , http://localhost:5173/",
    )
    get_settings.cache_clear()
    try:
        origins = get_settings().parsed_cors_origins()
        assert origins == [
            "https://lecturelens-web.onrender.com",
            "https://lecturelens-preview.onrender.com",
            "http://localhost:5173",
        ]
    finally:
        get_settings.cache_clear()


def test_fail_stale_in_progress_jobs_recovers_stuck_jobs(tmp_path: Path) -> None:
    """Interrupted jobs from prior crashes are marked failed on startup without touching ready rows."""
    from app.db import fail_stale_in_progress_jobs

    db_file = tmp_path / "stale_jobs.db"
    init_db(db_file)

    stuck = create_lecture(
        title="Stuck at 85%",
        original_filename="stuck.pdf",
        file_path="",
        db_path=db_file,
    )
    update_job_status(stuck["id"], "indexing_rag", 85, db_path=db_file)

    ready = create_lecture(
        title="Completed Lecture",
        original_filename="ready.mp3",
        file_path="",
        db_path=db_file,
    )
    update_job_status(ready["id"], "ready", 100, db_path=db_file)

    recovered = fail_stale_in_progress_jobs(db_path=db_file)
    assert recovered == 1
    assert get_job_status(stuck["id"], db_path=db_file).status == "failed"  # type: ignore[union-attr]
    assert get_job_status(ready["id"], db_path=db_file).status == "ready"  # type: ignore[union-attr]


def test_postgres_url_and_sql_translation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify DATABASE_URL normalization and SQLite-to-PostgreSQL SQL translation."""
    from app.db import _translate_sqlite_to_pg

    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("DATABASE_URL", "  'postgres://user:pass@ep-demo.neon.tech/neondb?sslmode=require'  ")
    get_settings.cache_clear()
    try:
        assert (
            get_settings().resolved_database_url()
            == "postgresql://user:pass@ep-demo.neon.tech/neondb?sslmode=require"
        )
    finally:
        get_settings.cache_clear()

    translated = _translate_sqlite_to_pg(
        "UPDATE sessions SET revoked_at = datetime('now') WHERE token_hash = ? AND note = 'keep?'"
    )
    assert "(CURRENT_TIMESTAMP::TEXT)" in translated
    assert "token_hash = %s" in translated
    assert "'keep?'" in translated
