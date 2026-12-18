"""SQLite database initialization and CRUD helpers for LectureLens."""

import json
import re
import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from app.config import get_settings
from app.schemas import (
    ExamQuestion,
    JobStage,
    JobStatus,
    LecturePack,
    MCQItem,
    TranscriptResult,
    TranscriptSegment,
)

_USER_UPDATABLE_FIELDS = frozenset(
    {"name", "default_language", "theme", "hashed_password"}
)

_LECTURE_UPDATABLE_FIELDS = frozenset(
    {
        "user_id",
        "title",
        "original_filename",
        "file_path",
        "audio_path",
        "file_size_bytes",
        "duration_seconds",
        "stt_engine",
        "status",
        "progress",
        "error_message",
    }
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    email TEXT NOT NULL UNIQUE,
    name TEXT NOT NULL,
    hashed_password TEXT,
    default_language TEXT NOT NULL DEFAULT '',
    theme TEXT NOT NULL DEFAULT 'dark' CHECK (theme IN ('dark', 'light')),
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    token_hash TEXT NOT NULL UNIQUE,
    expires_at TEXT NOT NULL,
    revoked_at TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS lectures (
    id TEXT PRIMARY KEY,
    user_id TEXT REFERENCES users(id) ON DELETE SET NULL,
    title TEXT NOT NULL,
    original_filename TEXT NOT NULL,
    file_path TEXT NOT NULL,
    audio_path TEXT,
    file_size_bytes INTEGER,
    duration_seconds REAL,
    stt_engine TEXT,
    status TEXT NOT NULL DEFAULT 'uploaded'
        CHECK (status IN (
            'uploaded',
            'extracting_audio',
            'transcribing',
            'generating',
            'indexing_rag',
            'ready',
            'failed'
        )),
    progress INTEGER NOT NULL DEFAULT 0 CHECK (progress >= 0 AND progress <= 100),
    error_message TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS transcripts (
    id TEXT PRIMARY KEY,
    lecture_id TEXT NOT NULL UNIQUE REFERENCES lectures(id) ON DELETE CASCADE,
    language TEXT NOT NULL,
    engine TEXT NOT NULL,
    duration REAL NOT NULL,
    segments_json TEXT NOT NULL,
    full_text TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS outputs (
    id TEXT PRIMARY KEY,
    lecture_id TEXT NOT NULL UNIQUE REFERENCES lectures(id) ON DELETE CASCADE,
    short_summary TEXT NOT NULL,
    detailed_summary TEXT NOT NULL,
    structured_notes_markdown TEXT NOT NULL,
    exam_questions_json TEXT NOT NULL,
    quiz_json TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS quiz_results (
    id TEXT PRIMARY KEY,
    lecture_id TEXT NOT NULL REFERENCES lectures(id) ON DELETE CASCADE,
    user_id TEXT REFERENCES users(id) ON DELETE SET NULL,
    score INTEGER NOT NULL CHECK (score >= 0),
    total_questions INTEGER NOT NULL CHECK (total_questions > 0),
    percentage REAL NOT NULL DEFAULT 0.0,
    answers_json TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS completed_topics (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    lecture_id TEXT REFERENCES lectures(id) ON DELETE SET NULL,
    title TEXT NOT NULL,
    completed INTEGER NOT NULL DEFAULT 0 CHECK (completed IN (0, 1)),
    source TEXT NOT NULL DEFAULT 'manual',
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS study_todos (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    note TEXT NOT NULL DEFAULT '',
    completed INTEGER NOT NULL DEFAULT 0 CHECK (completed IN (0, 1)),
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_lectures_user_id ON lectures(user_id);
CREATE INDEX IF NOT EXISTS idx_lectures_status ON lectures(status);
CREATE INDEX IF NOT EXISTS idx_quiz_results_lecture_id ON quiz_results(lecture_id);
CREATE INDEX IF NOT EXISTS idx_quiz_results_user_id ON quiz_results(user_id);
CREATE INDEX IF NOT EXISTS idx_completed_topics_user_id ON completed_topics(user_id);
CREATE INDEX IF NOT EXISTS idx_study_todos_user_id ON study_todos(user_id);
CREATE INDEX IF NOT EXISTS idx_sessions_token_hash ON sessions(token_hash);
CREATE INDEX IF NOT EXISTS idx_sessions_user_id ON sessions(user_id);
"""


_PG_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    email TEXT NOT NULL UNIQUE,
    name TEXT NOT NULL,
    hashed_password TEXT,
    default_language TEXT NOT NULL DEFAULT '',
    theme TEXT NOT NULL DEFAULT 'dark' CHECK (theme IN ('dark', 'light')),
    created_at TEXT NOT NULL DEFAULT (CURRENT_TIMESTAMP::TEXT)
);

CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    token_hash TEXT NOT NULL UNIQUE,
    expires_at TEXT NOT NULL,
    revoked_at TEXT,
    created_at TEXT NOT NULL DEFAULT (CURRENT_TIMESTAMP::TEXT)
);

CREATE TABLE IF NOT EXISTS lectures (
    id TEXT PRIMARY KEY,
    user_id TEXT REFERENCES users(id) ON DELETE SET NULL,
    title TEXT NOT NULL,
    original_filename TEXT NOT NULL,
    file_path TEXT NOT NULL,
    audio_path TEXT,
    file_size_bytes BIGINT,
    duration_seconds DOUBLE PRECISION,
    stt_engine TEXT,
    status TEXT NOT NULL DEFAULT 'uploaded'
        CHECK (status IN (
            'uploaded',
            'extracting_audio',
            'transcribing',
            'generating',
            'indexing_rag',
            'ready',
            'failed'
        )),
    progress INTEGER NOT NULL DEFAULT 0 CHECK (progress >= 0 AND progress <= 100),
    error_message TEXT,
    created_at TEXT NOT NULL DEFAULT (CURRENT_TIMESTAMP::TEXT),
    updated_at TEXT NOT NULL DEFAULT (CURRENT_TIMESTAMP::TEXT)
);

CREATE TABLE IF NOT EXISTS transcripts (
    id TEXT PRIMARY KEY,
    lecture_id TEXT NOT NULL UNIQUE REFERENCES lectures(id) ON DELETE CASCADE,
    language TEXT NOT NULL,
    engine TEXT NOT NULL,
    duration DOUBLE PRECISION NOT NULL,
    segments_json TEXT NOT NULL,
    full_text TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (CURRENT_TIMESTAMP::TEXT)
);

CREATE TABLE IF NOT EXISTS outputs (
    id TEXT PRIMARY KEY,
    lecture_id TEXT NOT NULL UNIQUE REFERENCES lectures(id) ON DELETE CASCADE,
    short_summary TEXT NOT NULL,
    detailed_summary TEXT NOT NULL,
    structured_notes_markdown TEXT NOT NULL,
    exam_questions_json TEXT NOT NULL,
    quiz_json TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (CURRENT_TIMESTAMP::TEXT),
    updated_at TEXT NOT NULL DEFAULT (CURRENT_TIMESTAMP::TEXT)
);

CREATE TABLE IF NOT EXISTS quiz_results (
    id TEXT PRIMARY KEY,
    lecture_id TEXT NOT NULL REFERENCES lectures(id) ON DELETE CASCADE,
    user_id TEXT REFERENCES users(id) ON DELETE SET NULL,
    score INTEGER NOT NULL CHECK (score >= 0),
    total_questions INTEGER NOT NULL CHECK (total_questions > 0),
    percentage DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    answers_json TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (CURRENT_TIMESTAMP::TEXT)
);

CREATE TABLE IF NOT EXISTS completed_topics (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    lecture_id TEXT REFERENCES lectures(id) ON DELETE SET NULL,
    title TEXT NOT NULL,
    completed INTEGER NOT NULL DEFAULT 0 CHECK (completed IN (0, 1)),
    source TEXT NOT NULL DEFAULT 'manual',
    created_at TEXT NOT NULL DEFAULT (CURRENT_TIMESTAMP::TEXT),
    updated_at TEXT NOT NULL DEFAULT (CURRENT_TIMESTAMP::TEXT)
);

CREATE TABLE IF NOT EXISTS study_todos (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    note TEXT NOT NULL DEFAULT '',
    completed INTEGER NOT NULL DEFAULT 0 CHECK (completed IN (0, 1)),
    created_at TEXT NOT NULL DEFAULT (CURRENT_TIMESTAMP::TEXT),
    updated_at TEXT NOT NULL DEFAULT (CURRENT_TIMESTAMP::TEXT)
);

CREATE INDEX IF NOT EXISTS idx_lectures_user_id ON lectures(user_id);
CREATE INDEX IF NOT EXISTS idx_lectures_status ON lectures(status);
CREATE INDEX IF NOT EXISTS idx_quiz_results_lecture_id ON quiz_results(lecture_id);
CREATE INDEX IF NOT EXISTS idx_quiz_results_user_id ON quiz_results(user_id);
CREATE INDEX IF NOT EXISTS idx_completed_topics_user_id ON completed_topics(user_id);
CREATE INDEX IF NOT EXISTS idx_study_todos_user_id ON study_todos(user_id);
CREATE INDEX IF NOT EXISTS idx_sessions_token_hash ON sessions(token_hash);
CREATE INDEX IF NOT EXISTS idx_sessions_user_id ON sessions(user_id);
ALTER TABLE users ADD COLUMN IF NOT EXISTS default_language TEXT NOT NULL DEFAULT '';
ALTER TABLE users ADD COLUMN IF NOT EXISTS theme TEXT NOT NULL DEFAULT 'dark';
ALTER TABLE quiz_results ADD COLUMN IF NOT EXISTS percentage DOUBLE PRECISION NOT NULL DEFAULT 0.0;
"""


def _translate_sqlite_to_pg(sql: str) -> str:
    """Convert SQLite '?' placeholders and datetime('now') calls for PostgreSQL."""
    converted = re.sub(r"datetime\(\s*'now'\s*\)", "(CURRENT_TIMESTAMP::TEXT)", sql, flags=re.IGNORECASE)
    # Replace '?' outside single-quoted string literals with '%s'
    parts = re.split(r"('(?:''|[^'])*')", converted)
    for idx in range(0, len(parts), 2):
        parts[idx] = parts[idx].replace("?", "%s")
    return "".join(parts)


class _PgConnectionAdapter:
    """Minimal sqlite3-compatible adapter around a psycopg v3 connection."""

    is_postgres = True

    def __init__(self, raw_conn: Any) -> None:
        self._conn = raw_conn

    def execute(self, sql: str, params: Any = ()) -> Any:
        pg_sql = _translate_sqlite_to_pg(sql)
        if params:
            return self._conn.execute(pg_sql, tuple(params))
        return self._conn.execute(pg_sql)

    def executescript(self, sql: str) -> None:
        for stmt in sql.split(";"):
            cleaned = stmt.strip()
            if cleaned:
                self._conn.execute(cleaned)

    def commit(self) -> None:
        self._conn.commit()

    def rollback(self) -> None:
        self._conn.rollback()

    def close(self) -> None:
        self._conn.close()


def _using_postgres(db_path: Path | str | None = None) -> bool:
    """Return True when DATABASE_URL is configured and no explicit SQLite db_path was given."""
    return db_path is None and bool(get_settings().resolved_database_url())


def _resolve_db_path(db_path: Path | str | None = None) -> Path:
    """Resolve database file path from explicit argument or active settings."""
    if db_path is not None:
        return Path(db_path)
    resolved = get_settings().db_path
    assert resolved is not None
    return resolved


def get_connection(db_path: Path | str | None = None) -> Any:
    """Open a PostgreSQL (if DATABASE_URL is set) or WAL-mode SQLite connection."""
    if _using_postgres(db_path):
        import psycopg
        from psycopg.rows import dict_row

        db_url = get_settings().resolved_database_url()
        raw_conn = psycopg.connect(db_url, row_factory=dict_row, connect_timeout=15)
        return _PgConnectionAdapter(raw_conn)

    path = _resolve_db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA busy_timeout=5000;")
    return conn


@contextmanager
def db_session(db_path: Path | str | None = None) -> Iterator[Any]:
    """Yield a transactional DB connection (PostgreSQL or SQLite) and ensure clean close."""
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path | str | None = None) -> None:
    """Initialize PostgreSQL or SQLite schema and run safe column migrations."""
    with db_session(db_path) as conn:
        if getattr(conn, "is_postgres", False):
            conn.executescript(_PG_SCHEMA_SQL)
            return

        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.executescript(_SCHEMA_SQL)
        user_cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(users);").fetchall()
        }
        if "default_language" not in user_cols:
            conn.execute(
                "ALTER TABLE users ADD COLUMN default_language TEXT NOT NULL DEFAULT '';"
            )
        if "theme" not in user_cols:
            conn.execute(
                "ALTER TABLE users ADD COLUMN theme TEXT NOT NULL DEFAULT 'dark';"
            )
        quiz_cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(quiz_results);").fetchall()
        }
        if "percentage" not in quiz_cols:
            conn.execute(
                "ALTER TABLE quiz_results ADD COLUMN percentage REAL NOT NULL DEFAULT 0.0;"
            )


# ---------------------------------------------------------------------------
# Users CRUD
# ---------------------------------------------------------------------------


def create_user(
    email: str,
    name: str,
    hashed_password: str | None = None,
    user_id: str | None = None,
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """Insert a new user record and return it."""
    uid = user_id or str(uuid.uuid4())
    with db_session(db_path) as conn:
        conn.execute(
            """
            INSERT INTO users (id, email, name, hashed_password)
            VALUES (?, ?, ?, ?)
            """,
            (uid, email, name, hashed_password),
        )
        row = conn.execute("SELECT * FROM users WHERE id = ?", (uid,)).fetchone()
    return dict(row)


def get_user(user_id: str, db_path: Path | str | None = None) -> dict[str, Any] | None:
    """Fetch a user by primary key."""
    with db_session(db_path) as conn:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    return dict(row) if row is not None else None


def get_user_by_email(
    email: str, db_path: Path | str | None = None
) -> dict[str, Any] | None:
    """Fetch a user by unique email address."""
    with db_session(db_path) as conn:
        row = conn.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
    return dict(row) if row is not None else None


def delete_user(user_id: str, db_path: Path | str | None = None) -> bool:
    """Delete a user by ID; return True if a row was removed."""
    with db_session(db_path) as conn:
        cursor = conn.execute("DELETE FROM users WHERE id = ?", (user_id,))
    return cursor.rowcount > 0


def update_user(
    user_id: str,
    db_path: Path | str | None = None,
    **fields: Any,
) -> dict[str, Any] | None:
    """Update whitelisted profile/preference fields on a user record."""
    if not fields:
        return get_user(user_id, db_path=db_path)

    invalid = set(fields) - _USER_UPDATABLE_FIELDS
    if invalid:
        raise ValueError(f"Unsupported user update fields: {sorted(invalid)}")

    assignments = ", ".join(f"{col} = ?" for col in fields)
    values = [*fields.values(), user_id]

    with db_session(db_path) as conn:
        cursor = conn.execute(
            f"UPDATE users SET {assignments} WHERE id = ?",
            values,
        )
        if cursor.rowcount == 0:
            return None
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    return dict(row) if row is not None else None


# ---------------------------------------------------------------------------
# Sessions CRUD
# ---------------------------------------------------------------------------


def create_session(
    user_id: str,
    token_hash: str,
    expires_at: str,
    session_id: str | None = None,
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """Persist an authenticated session token hash for a user."""
    sid = session_id or str(uuid.uuid4())
    with db_session(db_path) as conn:
        conn.execute(
            """
            INSERT INTO sessions (id, user_id, token_hash, expires_at)
            VALUES (?, ?, ?, ?)
            """,
            (sid, user_id, token_hash, expires_at),
        )
        row = conn.execute("SELECT * FROM sessions WHERE id = ?", (sid,)).fetchone()
    return dict(row)


def get_session_with_user(
    token_hash: str,
    db_path: Path | str | None = None,
) -> dict[str, Any] | None:
    """Look up a session by token_hash joined with its owning user."""
    with db_session(db_path) as conn:
        row = conn.execute(
            """
            SELECT
                s.id AS session_id,
                s.expires_at,
                s.revoked_at,
                u.id AS id,
                u.email AS email,
                u.name AS name,
                u.default_language AS default_language,
                u.theme AS theme,
                u.created_at AS created_at
            FROM sessions s
            JOIN users u ON u.id = s.user_id
            WHERE s.token_hash = ?
            """,
            (token_hash,),
        ).fetchone()
    return dict(row) if row is not None else None


def revoke_session(
    token_hash: str,
    db_path: Path | str | None = None,
) -> bool:
    """Revoke an active session token by setting revoked_at."""
    with db_session(db_path) as conn:
        cursor = conn.execute(
            """
            UPDATE sessions
            SET revoked_at = datetime('now')
            WHERE token_hash = ? AND revoked_at IS NULL
            """,
            (token_hash,),
        )
    return cursor.rowcount > 0


# ---------------------------------------------------------------------------
# Lectures CRUD & Job Status
# ---------------------------------------------------------------------------


def create_lecture(
    title: str,
    original_filename: str,
    file_path: str,
    user_id: str | None = None,
    file_size_bytes: int | None = None,
    stt_engine: str | None = None,
    lecture_id: str | None = None,
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """Create a lecture record in initial 'uploaded' state."""
    lid = lecture_id or str(uuid.uuid4())
    with db_session(db_path) as conn:
        conn.execute(
            """
            INSERT INTO lectures (
                id, user_id, title, original_filename, file_path,
                file_size_bytes, stt_engine, status, progress
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, 'uploaded', 0)
            """,
            (lid, user_id, title, original_filename, file_path, file_size_bytes, stt_engine),
        )
        row = conn.execute("SELECT * FROM lectures WHERE id = ?", (lid,)).fetchone()
    return dict(row)


def get_lecture(
    lecture_id: str, db_path: Path | str | None = None
) -> dict[str, Any] | None:
    """Fetch a single lecture record by ID."""
    with db_session(db_path) as conn:
        row = conn.execute("SELECT * FROM lectures WHERE id = ?", (lecture_id,)).fetchone()
    return dict(row) if row is not None else None


def list_lectures(
    user_id: str | None = None,
    limit: int = 50,
    offset: int = 0,
    anonymous_only: bool = False,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """List lectures ordered newest first, optionally scoped by user_id or anonymous."""
    with db_session(db_path) as conn:
        if user_id is not None:
            rows = conn.execute(
                """
                SELECT * FROM lectures
                WHERE user_id = ?
                ORDER BY created_at DESC
                LIMIT ? OFFSET ?
                """,
                (user_id, limit, offset),
            ).fetchall()
        elif anonymous_only:
            rows = conn.execute(
                """
                SELECT * FROM lectures
                WHERE user_id IS NULL
                ORDER BY created_at DESC
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT * FROM lectures
                ORDER BY created_at DESC
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            ).fetchall()
    return [dict(r) for r in rows]


def update_lecture(
    lecture_id: str,
    db_path: Path | str | None = None,
    **fields: Any,
) -> dict[str, Any] | None:
    """Update whitelisted metadata columns on a lecture record."""
    if not fields:
        return get_lecture(lecture_id, db_path=db_path)

    invalid = set(fields) - _LECTURE_UPDATABLE_FIELDS
    if invalid:
        raise ValueError(f"Unsupported lecture update fields: {sorted(invalid)}")

    assignments = ", ".join(f"{col} = ?" for col in fields)
    values = [*fields.values(), lecture_id]

    with db_session(db_path) as conn:
        cursor = conn.execute(
            f"""
            UPDATE lectures
            SET {assignments}, updated_at = datetime('now')
            WHERE id = ?
            """,
            values,
        )
        if cursor.rowcount == 0:
            return None
        row = conn.execute("SELECT * FROM lectures WHERE id = ?", (lecture_id,)).fetchone()
    return dict(row) if row is not None else None


def delete_lecture(lecture_id: str, db_path: Path | str | None = None) -> bool:
    """Delete a lecture and cascade to dependent records."""
    with db_session(db_path) as conn:
        cursor = conn.execute("DELETE FROM lectures WHERE id = ?", (lecture_id,))
    return cursor.rowcount > 0


def update_job_status(
    lecture_id: str,
    status: JobStage,
    progress: int,
    error_message: str | None = None,
    db_path: Path | str | None = None,
) -> JobStatus | None:
    """Validate and persist a lecture's background processing status."""
    validated = JobStatus(
        lecture_id=lecture_id,
        status=status,
        progress=progress,
        error_message=error_message,
    )
    with db_session(db_path) as conn:
        cursor = conn.execute(
            """
            UPDATE lectures
            SET status = ?, progress = ?, error_message = ?, updated_at = datetime('now')
            WHERE id = ?
            """,
            (
                validated.status,
                validated.progress,
                validated.error_message,
                validated.lecture_id,
            ),
        )
        if cursor.rowcount == 0:
            return None
    return validated


def fail_stale_in_progress_jobs(db_path: Path | str | None = None) -> int:
    """Mark any incomplete jobs left running from a prior server process as failed."""
    recovery_msg = (
        "Processing was interrupted by a server restart or memory limit. "
        "Please click Retry or re-submit the lecture."
    )
    with db_session(db_path) as conn:
        cursor = conn.execute(
            """
            UPDATE lectures
            SET status = 'failed',
                error_message = COALESCE(error_message, ?),
                updated_at = datetime('now')
            WHERE status IN (
                'uploaded',
                'extracting_audio',
                'transcribing',
                'generating',
                'indexing_rag'
            )
            """,
            (recovery_msg,),
        )
    return cursor.rowcount


def get_job_status(
    lecture_id: str, db_path: Path | str | None = None
) -> JobStatus | None:
    """Retrieve a lecture's current job status as a JobStatus schema."""
    with db_session(db_path) as conn:
        row = conn.execute(
            "SELECT id, status, progress, error_message FROM lectures WHERE id = ?",
            (lecture_id,),
        ).fetchone()
    if row is None:
        return None
    return JobStatus(
        lecture_id=row["id"],
        status=row["status"],
        progress=row["progress"],
        error_message=row["error_message"],
    )


# ---------------------------------------------------------------------------
# Transcripts CRUD
# ---------------------------------------------------------------------------


def save_transcript(
    lecture_id: str,
    transcript: TranscriptResult,
    transcript_id: str | None = None,
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """Insert or update the transcript for a lecture."""
    tid = transcript_id or str(uuid.uuid4())
    segments_json = json.dumps([seg.model_dump() for seg in transcript.segments])
    with db_session(db_path) as conn:
        conn.execute(
            """
            INSERT INTO transcripts (
                id, lecture_id, language, engine, duration, segments_json, full_text
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(lecture_id) DO UPDATE SET
                language = excluded.language,
                engine = excluded.engine,
                duration = excluded.duration,
                segments_json = excluded.segments_json,
                full_text = excluded.full_text
            """,
            (
                tid,
                lecture_id,
                transcript.language,
                transcript.engine,
                transcript.duration,
                segments_json,
                transcript.full_text,
            ),
        )
        row = conn.execute(
            "SELECT * FROM transcripts WHERE lecture_id = ?", (lecture_id,)
        ).fetchone()
    return dict(row)


def get_transcript(
    lecture_id: str, db_path: Path | str | None = None
) -> TranscriptResult | None:
    """Load and validate a lecture's transcript as TranscriptResult."""
    with db_session(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM transcripts WHERE lecture_id = ?", (lecture_id,)
        ).fetchone()
    if row is None:
        return None
    segments = [
        TranscriptSegment.model_validate(item)
        for item in json.loads(row["segments_json"])
    ]
    return TranscriptResult(
        language=row["language"],
        engine=row["engine"],
        duration=row["duration"],
        segments=segments,
        full_text=row["full_text"],
    )


# ---------------------------------------------------------------------------
# Outputs (LecturePack) CRUD
# ---------------------------------------------------------------------------


def save_lecture_output(
    lecture_id: str,
    pack: LecturePack,
    output_id: str | None = None,
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """Insert or update generated study outputs for a lecture."""
    oid = output_id or str(uuid.uuid4())
    exam_questions_json = json.dumps([q.model_dump() for q in pack.exam_questions])
    quiz_json = json.dumps([item.model_dump() for item in pack.quiz])

    with db_session(db_path) as conn:
        conn.execute(
            """
            INSERT INTO outputs (
                id, lecture_id, short_summary, detailed_summary,
                structured_notes_markdown, exam_questions_json, quiz_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(lecture_id) DO UPDATE SET
                short_summary = excluded.short_summary,
                detailed_summary = excluded.detailed_summary,
                structured_notes_markdown = excluded.structured_notes_markdown,
                exam_questions_json = excluded.exam_questions_json,
                quiz_json = excluded.quiz_json,
                updated_at = datetime('now')
            """,
            (
                oid,
                lecture_id,
                pack.short_summary,
                pack.detailed_summary,
                pack.structured_notes_markdown,
                exam_questions_json,
                quiz_json,
            ),
        )
        row = conn.execute(
            "SELECT * FROM outputs WHERE lecture_id = ?", (lecture_id,)
        ).fetchone()
    return dict(row)


def get_lecture_output(
    lecture_id: str, db_path: Path | str | None = None
) -> LecturePack | None:
    """Load and validate generated study outputs as LecturePack."""
    with db_session(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM outputs WHERE lecture_id = ?", (lecture_id,)
        ).fetchone()
    if row is None:
        return None
    exam_questions = [
        ExamQuestion.model_validate(q)
        for q in json.loads(row["exam_questions_json"])
    ]
    quiz = [MCQItem.model_validate(item) for item in json.loads(row["quiz_json"])]
    return LecturePack(
        short_summary=row["short_summary"],
        detailed_summary=row["detailed_summary"],
        structured_notes_markdown=row["structured_notes_markdown"],
        exam_questions=exam_questions,
        quiz=quiz,
    )


# ---------------------------------------------------------------------------
# Quiz Results CRUD
# ---------------------------------------------------------------------------


def save_quiz_result(
    lecture_id: str,
    score: int,
    total_questions: int,
    answers: list[dict[str, Any]] | list[int],
    user_id: str | None = None,
    result_id: str | None = None,
    percentage: float | None = None,
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """Persist a completed quiz attempt including score percentage."""
    rid = result_id or str(uuid.uuid4())
    answers_json = json.dumps(answers)
    computed_pct = (
        round(float(percentage), 1)
        if percentage is not None
        else round((score / total_questions) * 100.0, 1)
    )
    with db_session(db_path) as conn:
        conn.execute(
            """
            INSERT INTO quiz_results (
                id, lecture_id, user_id, score, total_questions, percentage, answers_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (rid, lecture_id, user_id, score, total_questions, computed_pct, answers_json),
        )
        row = conn.execute(
            "SELECT * FROM quiz_results WHERE id = ?", (rid,)
        ).fetchone()
    return dict(row)


def list_quiz_results(
    lecture_id: str,
    user_id: str | None = None,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Return quiz attempts for a lecture, optionally filtered by user_id."""
    with db_session(db_path) as conn:
        if user_id is not None:
            rows = conn.execute(
                """
                SELECT * FROM quiz_results
                WHERE lecture_id = ? AND user_id = ?
                ORDER BY created_at DESC
                """,
                (lecture_id, user_id),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT * FROM quiz_results
                WHERE lecture_id = ?
                ORDER BY created_at DESC
                """,
                (lecture_id,),
            ).fetchall()
    return [dict(r) for r in rows]


def get_user_quiz_analytics(
    user_id: str,
    lecture_id: str | None = None,
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """Return chronological per-user quiz attempt metrics and aggregate KPIs."""
    with db_session(db_path) as conn:
        if lecture_id:
            rows = conn.execute(
                """
                SELECT
                    qr.id AS result_id,
                    qr.lecture_id AS lecture_id,
                    COALESCE(l.title, 'Lecture') AS lecture_title,
                    qr.score AS score,
                    qr.total_questions AS total_questions,
                    qr.percentage AS percentage,
                    qr.created_at AS submitted_at
                FROM quiz_results qr
                LEFT JOIN lectures l ON l.id = qr.lecture_id
                WHERE qr.user_id = ? AND qr.lecture_id = ?
                ORDER BY qr.created_at ASC, qr.id ASC
                """,
                (user_id, lecture_id),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT
                    qr.id AS result_id,
                    qr.lecture_id AS lecture_id,
                    COALESCE(l.title, 'Lecture') AS lecture_title,
                    qr.score AS score,
                    qr.total_questions AS total_questions,
                    qr.percentage AS percentage,
                    qr.created_at AS submitted_at
                FROM quiz_results qr
                LEFT JOIN lectures l ON l.id = qr.lecture_id
                WHERE qr.user_id = ?
                ORDER BY qr.created_at ASC, qr.id ASC
                """,
                (user_id,),
            ).fetchall()

    attempts: list[dict[str, Any]] = []
    for idx, row in enumerate(rows, start=1):
        rec = dict(row)
        total = max(1, int(rec["total_questions"]))
        pct = rec.get("percentage")
        if pct is None or (pct == 0.0 and int(rec["score"]) > 0):
            pct = round((int(rec["score"]) / total) * 100.0, 1)
        attempts.append(
            {
                "attempt_number": idx,
                "result_id": rec["result_id"],
                "lecture_id": rec["lecture_id"],
                "lecture_title": rec["lecture_title"],
                "score": int(rec["score"]),
                "total_questions": total,
                "percentage": round(float(pct), 1),
                "submitted_at": rec["submitted_at"],
            }
        )

    if not attempts:
        return {
            "average_score": 0.0,
            "best_score": 0.0,
            "attempts_count": 0,
            "attempts": [],
        }

    percentages = [a["percentage"] for a in attempts]
    return {
        "average_score": round(sum(percentages) / len(percentages), 1),
        "best_score": round(max(percentages), 1),
        "attempts_count": len(attempts),
        "attempts": attempts,
    }


# ---------------------------------------------------------------------------
# Completed Topics CRUD (per-user)
# ---------------------------------------------------------------------------


def _serialize_topic(row: Any) -> dict[str, Any]:
    rec = dict(row)
    rec["completed"] = bool(rec.get("completed"))
    return rec


def list_completed_topics(
    user_id: str,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """List a user's completed/pending topics ordered newest first."""
    with db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT * FROM completed_topics
            WHERE user_id = ?
            ORDER BY completed ASC, updated_at DESC, created_at DESC
            """,
            (user_id,),
        ).fetchall()
    return [_serialize_topic(r) for r in rows]


def get_completed_topic(
    topic_id: str,
    db_path: Path | str | None = None,
) -> dict[str, Any] | None:
    """Fetch a completed_topics row by primary key."""
    with db_session(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM completed_topics WHERE id = ?", (topic_id,)
        ).fetchone()
    return _serialize_topic(row) if row is not None else None


def create_completed_topic(
    user_id: str,
    title: str,
    *,
    completed: bool = False,
    lecture_id: str | None = None,
    source: str = "manual",
    topic_id: str | None = None,
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """Create a per-user topic checklist item."""
    tid = topic_id or str(uuid.uuid4())
    cleaned_title = title.strip()[:200]
    with db_session(db_path) as conn:
        conn.execute(
            """
            INSERT INTO completed_topics (id, user_id, lecture_id, title, completed, source)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (tid, user_id, lecture_id, cleaned_title, 1 if completed else 0, source),
        )
        row = conn.execute(
            "SELECT * FROM completed_topics WHERE id = ?", (tid,)
        ).fetchone()
    return _serialize_topic(row)


def upsert_lecture_topic(
    user_id: str,
    lecture_id: str,
    title: str,
    *,
    completed: bool,
    source: str = "lecture",
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """Create or update a lecture-linked topic for user_id without duplicating rows."""
    cleaned_title = title.strip()[:200] or "Lecture Topic"
    with db_session(db_path) as conn:
        existing = conn.execute(
            """
            SELECT * FROM completed_topics
            WHERE user_id = ? AND lecture_id = ?
            """,
            (user_id, lecture_id),
        ).fetchone()
        if existing is not None:
            next_completed = 1 if (completed or bool(existing["completed"])) else 0
            conn.execute(
                """
                UPDATE completed_topics
                SET title = ?, completed = ?, source = ?, updated_at = datetime('now')
                WHERE id = ? AND user_id = ?
                """,
                (cleaned_title, next_completed, source, existing["id"], user_id),
            )
            updated = conn.execute(
                "SELECT * FROM completed_topics WHERE id = ?", (existing["id"],)
            ).fetchone()
            return _serialize_topic(updated)

    return create_completed_topic(
        user_id=user_id,
        title=cleaned_title,
        completed=completed,
        lecture_id=lecture_id,
        source=source,
        db_path=db_path,
    )


def update_completed_topic(
    topic_id: str,
    user_id: str,
    *,
    title: str | None = None,
    completed: bool | None = None,
    db_path: Path | str | None = None,
) -> dict[str, Any] | None:
    """Update title or completed state for a topic owned by user_id."""
    updates: list[str] = []
    values: list[Any] = []
    if title is not None:
        cleaned = title.strip()[:200]
        if not cleaned:
            raise ValueError("Topic title must not be empty.")
        updates.append("title = ?")
        values.append(cleaned)
    if completed is not None:
        updates.append("completed = ?")
        values.append(1 if completed else 0)

    if not updates:
        existing = get_completed_topic(topic_id, db_path=db_path)
        return existing if existing and existing["user_id"] == user_id else None

    values.extend([topic_id, user_id])
    with db_session(db_path) as conn:
        cursor = conn.execute(
            f"""
            UPDATE completed_topics
            SET {', '.join(updates)}, updated_at = datetime('now')
            WHERE id = ? AND user_id = ?
            """,
            values,
        )
        if cursor.rowcount == 0:
            return None
        row = conn.execute(
            "SELECT * FROM completed_topics WHERE id = ?", (topic_id,)
        ).fetchone()
    return _serialize_topic(row) if row is not None else None


def delete_completed_topic(
    topic_id: str,
    user_id: str,
    db_path: Path | str | None = None,
) -> bool:
    """Delete a completed topic strictly owned by user_id."""
    with db_session(db_path) as conn:
        cursor = conn.execute(
            "DELETE FROM completed_topics WHERE id = ? AND user_id = ?",
            (topic_id, user_id),
        )
    return cursor.rowcount > 0


# ---------------------------------------------------------------------------
# Study To-Do & Short Notes CRUD (per-user)
# ---------------------------------------------------------------------------


def _serialize_todo(row: Any) -> dict[str, Any]:
    rec = dict(row)
    rec["completed"] = bool(rec.get("completed"))
    return rec


def list_study_todos(
    user_id: str,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """List a user's study to-do & short-note items ordered active first, newest first."""
    with db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT * FROM study_todos
            WHERE user_id = ?
            ORDER BY completed ASC, updated_at DESC, created_at DESC
            """,
            (user_id,),
        ).fetchall()
    return [_serialize_todo(r) for r in rows]


def get_study_todo(
    todo_id: str,
    db_path: Path | str | None = None,
) -> dict[str, Any] | None:
    """Fetch a study_todos item by primary key."""
    with db_session(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM study_todos WHERE id = ?", (todo_id,)
        ).fetchone()
    return _serialize_todo(row) if row is not None else None


def create_study_todo(
    user_id: str,
    title: str,
    *,
    note: str = "",
    completed: bool = False,
    todo_id: str | None = None,
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """Create a per-user study to-do task with optional short note."""
    tid = todo_id or str(uuid.uuid4())
    cleaned_title = title.strip()[:200]
    cleaned_note = note.strip()[:2000]
    with db_session(db_path) as conn:
        conn.execute(
            """
            INSERT INTO study_todos (id, user_id, title, note, completed)
            VALUES (?, ?, ?, ?, ?)
            """,
            (tid, user_id, cleaned_title, cleaned_note, 1 if completed else 0),
        )
        row = conn.execute(
            "SELECT * FROM study_todos WHERE id = ?", (tid,)
        ).fetchone()
    return _serialize_todo(row)


def update_study_todo(
    todo_id: str,
    user_id: str,
    *,
    title: str | None = None,
    note: str | None = None,
    completed: bool | None = None,
    db_path: Path | str | None = None,
) -> dict[str, Any] | None:
    """Update title, note, or completion state for a to-do item owned by user_id."""
    updates: list[str] = []
    values: list[Any] = []
    if title is not None:
        cleaned = title.strip()[:200]
        if not cleaned:
            raise ValueError("Task title must not be empty.")
        updates.append("title = ?")
        values.append(cleaned)
    if note is not None:
        updates.append("note = ?")
        values.append(note.strip()[:2000])
    if completed is not None:
        updates.append("completed = ?")
        values.append(1 if completed else 0)

    if not updates:
        existing = get_study_todo(todo_id, db_path=db_path)
        return existing if existing and existing["user_id"] == user_id else None

    values.extend([todo_id, user_id])
    with db_session(db_path) as conn:
        cursor = conn.execute(
            f"""
            UPDATE study_todos
            SET {', '.join(updates)}, updated_at = datetime('now')
            WHERE id = ? AND user_id = ?
            """,
            values,
        )
        if cursor.rowcount == 0:
            return None
        row = conn.execute(
            "SELECT * FROM study_todos WHERE id = ?", (todo_id,)
        ).fetchone()
    return _serialize_todo(row) if row is not None else None


def delete_study_todo(
    todo_id: str,
    user_id: str,
    db_path: Path | str | None = None,
) -> bool:
    """Delete a study to-do item strictly owned by user_id."""
    with db_session(db_path) as conn:
        cursor = conn.execute(
            "DELETE FROM study_todos WHERE id = ? AND user_id = ?",
            (todo_id, user_id),
        )
    return cursor.rowcount > 0
