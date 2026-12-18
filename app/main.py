"""FastAPI application and background processing pipeline for LectureLens."""

import logging
import re
import shutil
import uuid
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    UploadFile,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from pydantic import Field

from app.config import get_settings
from app.db import (
    create_completed_topic,
    create_lecture,
    create_study_todo,
    db_session,
    delete_completed_topic,
    delete_lecture,
    delete_study_todo,
    fail_stale_in_progress_jobs,
    get_completed_topic,
    get_job_status,
    get_lecture,
    get_lecture_output,
    get_study_todo,
    get_transcript,
    get_user_quiz_analytics,
    init_db,
    list_completed_topics,
    list_lectures,
    list_quiz_results,
    list_study_todos,
    save_lecture_output,
    save_quiz_result,
    save_transcript,
    update_completed_topic,
    update_job_status,
    update_lecture,
    update_study_todo,
    update_user,
    upsert_lecture_topic,
)
from app.schemas import (
    JobStatus,
    LecturePack,
    StrictSchema,
    TranscriptResult,
    TranscriptSegment,
)
from app.services import auth, export, generator, media, rag, stt

logger = logging.getLogger(__name__)


class DoubtRequest(StrictSchema):
    """Request body for grounded per-lecture RAG Q&A."""

    question: str = Field(..., min_length=1)
    top_k: int = Field(default=4, ge=1, le=10)


class QuizSubmitRequest(StrictSchema):
    """Request body containing selected option indices for a lecture's MCQ quiz."""

    answers: list[int] = Field(..., min_length=1)


class IngestUrlRequest(StrictSchema):
    """Request body for ingesting a Google Drive, webpage, document, or video URL."""

    url: str = Field(..., min_length=1, max_length=2048)
    title: str | None = Field(default=None, max_length=255)
    language: str | None = Field(default=None, max_length=32)


class RegisterRequest(StrictSchema):
    """Request body for new user account registration."""

    name: str = Field(..., min_length=1, max_length=120)
    email: str = Field(..., min_length=3, max_length=254)
    password: str = Field(..., min_length=8, max_length=128)


class LoginRequest(StrictSchema):
    """Request body for email + password login."""

    email: str = Field(..., min_length=3, max_length=254)
    password: str = Field(..., min_length=1, max_length=128)


class ProfileUpdateRequest(StrictSchema):
    """Request body for updating user display name and preferences."""

    name: str | None = Field(default=None, min_length=1, max_length=120)
    default_language: str | None = Field(default=None, max_length=16)
    theme: Literal["dark", "light"] | None = None


class TranscriptUpdateRequest(StrictSchema):
    """Request body for reviewing/editing a lecture transcript."""

    segments: list[TranscriptSegment] | None = None
    full_text: str | None = None


class OutputsUpdateRequest(StrictSchema):
    """Request body for reviewing/editing generated title, summaries, or notes."""

    title: str | None = Field(default=None, min_length=1, max_length=240)
    short_summary: str | None = None
    detailed_summary: str | None = None
    structured_notes_markdown: str | None = None


class TopicCreateRequest(StrictSchema):
    """Request body to create a per-user completed/pending topic item."""

    title: str = Field(..., min_length=1, max_length=200)
    completed: bool = False
    lecture_id: str | None = None


class TopicUpdateRequest(StrictSchema):
    """Request body to update a per-user topic title or completion state."""

    title: str | None = Field(default=None, min_length=1, max_length=200)
    completed: bool | None = None


class TodoCreateRequest(StrictSchema):
    """Request body to create a per-user study to-do task with optional short note."""

    title: str = Field(..., min_length=1, max_length=200)
    note: str = Field(default="", max_length=2000)
    completed: bool = False


class TodoUpdateRequest(StrictSchema):
    """Request body to edit a per-user study to-do task or note."""

    title: str | None = Field(default=None, min_length=1, max_length=200)
    note: str | None = Field(default=None, max_length=2000)
    completed: bool | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Initialize storage directories, SQLite database, and recover interrupted jobs on startup."""
    app_settings = get_settings()
    app_settings.ensure_data_dirs()
    init_db()
    recovered = fail_stale_in_progress_jobs()
    if recovered:
        logger.warning("Marked %d interrupted background job(s) as failed after restart.", recovered)
    yield


app = FastAPI(
    title="LectureLens",
    version="0.1.0",
    description="AI-powered lecture transcription, notes, exam prep, and RAG Q&A.",
    lifespan=lifespan,
)

_cors_origins = get_settings().parsed_cors_origins()

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _extract_bearer_token(authorization: str | None) -> str | None:
    """Parse an HTTP 'Authorization: Bearer <token>' header."""
    if not authorization:
        return None
    parts = authorization.strip().split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authorization header format. Expected Bearer token.",
        )
    return parts[1].strip()


def get_optional_user(
    authorization: str | None = Header(default=None),
) -> dict[str, Any] | None:
    """Resolve authenticated user if Bearer token is provided; enforce AUTH_REQUIRED if set."""
    token = _extract_bearer_token(authorization)
    if token is not None:
        user = auth.resolve_user_from_token(token)
        if user is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or expired session token.",
            )
        return user
    if get_settings().auth_required:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Please sign in.",
        )
    return None


def get_current_user(
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    """Require a valid authenticated user session."""
    token = _extract_bearer_token(authorization)
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Please sign in.",
        )
    user = auth.resolve_user_from_token(token)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired session token.",
        )
    return user


def _authorize_lecture_access(
    lecture_id: str,
    current_user: dict[str, Any] | None,
) -> dict[str, Any]:
    """Fetch lecture and enforce strict per-user ownership isolation."""
    if get_settings().auth_required and current_user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Please sign in.",
        )

    lecture = get_lecture(lecture_id)
    if lecture is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Lecture '{lecture_id}' not found.",
        )

    owner_id = lecture.get("user_id")
    if current_user is not None:
        if owner_id is None or current_user["id"] != owner_id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You do not have permission to access this lecture.",
            )
    elif owner_id is not None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required to access this lecture.",
        )

    return lecture


def _safe_slug(name: str, fallback: str = "lecture") -> str:
    """Produce a filesystem-safe filename slug for download headers."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip()).strip("_")
    return cleaned or fallback


def _build_export_markdown(title: str, pack: LecturePack) -> str:
    """Assemble summaries, structured notes, and exam Q&As into exportable Markdown."""
    sections = [
        f"# {title}",
        "## Short Summary\n" + pack.short_summary.strip(),
        "## Detailed Summary\n" + pack.detailed_summary.strip(),
        "## Structured Study Notes\n" + pack.structured_notes_markdown.strip(),
    ]
    if pack.exam_questions:
        q_lines = ["## Exam Questions"]
        for idx, item in enumerate(pack.exam_questions, start=1):
            q_lines.append(
                f"### Q{idx} ({item.marks} Marks)\n{item.question}\n\n**Answer:** {item.answer}"
            )
        sections.append("\n\n".join(q_lines))
    return "\n\n".join(sections)


def process_lecture_pipeline(
    lecture_id: str,
    raw_file_path: str,
    language: str | None = None,
) -> None:
    """Run full lecture ingestion pipeline in background and persist outputs."""
    app_settings = get_settings()
    assert app_settings.audio_dir is not None

    audio_path: str | None = None
    chunk_paths: list[str] = []

    try:
        update_job_status(lecture_id, "extracting_audio", 15)
        audio_path = media.extract_audio(raw_file_path, app_settings.audio_dir)
        duration = media.get_audio_duration(audio_path)
        update_lecture(lecture_id, audio_path=audio_path, duration_seconds=duration)

        chunks = media.split_audio_into_chunks(
            audio_path,
            chunk_minutes=app_settings.chunk_minutes,
            overlap_seconds=5,
        )
        chunk_paths = [
            c["path"]
            for c in chunks
            if Path(c["path"]).resolve() != Path(audio_path).resolve()
        ]

        update_job_status(lecture_id, "transcribing", 40)
        transcript = stt.transcribe_chunks(
            chunks,
            engine=app_settings.default_stt_engine,
            language=language,
        )
        save_transcript(lecture_id, transcript)

        # Immediately remove raw video/upload and temporary audio chunks after STT
        media.cleanup_files([raw_file_path, *chunk_paths, audio_path])
        chunk_paths = []

        update_job_status(lecture_id, "generating", 65)
        pack = generator.generate_lecture_pack(transcript)
        save_lecture_output(lecture_id, pack)

        update_job_status(lecture_id, "indexing_rag", 85)
        rag.build_lecture_index(lecture_id, transcript)

        update_job_status(lecture_id, "ready", 100)
        lec_row = get_lecture(lecture_id)
        if lec_row and lec_row.get("user_id"):
            try:
                upsert_lecture_topic(
                    user_id=lec_row["user_id"],
                    lecture_id=lecture_id,
                    title=lec_row["title"],
                    completed=False,
                    source="lecture",
                )
            except Exception as topic_exc:
                logger.warning("Failed to seed topic for lecture %s: %s", lecture_id, topic_exc)
    except Exception as exc:
        logger.exception("Lecture pipeline failed for lecture_id=%s", lecture_id)
        current = get_job_status(lecture_id)
        progress = current.progress if current is not None else 0
        update_job_status(
            lecture_id,
            "failed",
            progress,
            error_message=str(exc)[:500] or "Unexpected error during lecture processing.",
        )
    finally:
        cleanup_targets = [raw_file_path, *chunk_paths]
        if audio_path is not None:
            cleanup_targets.append(audio_path)
        media.cleanup_files(cleanup_targets)


def _text_to_transcript(
    text: str,
    *,
    source_type: str,
    language: str | None = None,
    raw_segments: Sequence[dict[str, Any]] | None = None,
) -> TranscriptResult:
    """Convert extracted document, webpage, or caption text into a TranscriptResult."""
    segments: list[TranscriptSegment] = []
    if raw_segments:
        for item in raw_segments:
            seg_text = re.sub(r"\s+", " ", str(item.get("text") or "")).strip()
            if not seg_text:
                continue
            start = max(0.0, float(item.get("start") or 0.0))
            end = max(start, float(item.get("end") or start))
            segments.append(TranscriptSegment(start=start, end=end, text=seg_text))

    if segments:
        full_text = " ".join(seg.text for seg in segments).strip()
        duration = max((seg.end for seg in segments), default=0.0)
        return TranscriptResult(
            language=(language or "en").strip() or "en",
            engine=f"url_{source_type}_captions",
            duration=duration,
            segments=segments,
            full_text=full_text,
        )

    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        raise ValueError("No readable text content could be extracted from the URL.")

    words = cleaned.split()
    block_size = 250
    for idx in range(0, len(words), block_size):
        chunk_text = " ".join(words[idx : idx + block_size]).strip()
        if chunk_text:
            segments.append(TranscriptSegment(start=0.0, end=0.0, text=chunk_text))

    return TranscriptResult(
        language=(language or "en").strip() or "en",
        engine=f"url_{source_type}",
        duration=0.0,
        segments=segments,
        full_text=cleaned,
    )


def process_url_ingestion_pipeline(
    lecture_id: str,
    url: str,
    user_title: str | None = None,
    language: str | None = None,
) -> None:
    """Download/extract content from a URL and route through media or text study-pack generation."""
    app_settings = get_settings()
    assert app_settings.uploads_dir is not None

    temp_download_dir = app_settings.uploads_dir / f"url_{lecture_id}"
    downloaded_file_path: str | None = None

    try:
        update_job_status(lecture_id, "extracting_audio", 10)
        ingested = media.ingest_from_url(
            url,
            temp_download_dir,
            max_upload_mb=app_settings.max_upload_mb,
            language=language,
        )

        detected_title = (ingested.get("title") or "").strip()
        final_title = (user_title or "").strip() or detected_title or "Imported Lecture"
        source_type = str(ingested.get("source_type") or "webpage")

        if ingested.get("kind") == "media":
            downloaded_file_path = str(ingested["file_path"])
            file_path_obj = Path(downloaded_file_path)
            update_lecture(
                lecture_id,
                title=final_title[:255],
                original_filename=file_path_obj.name,
                file_path=downloaded_file_path,
                file_size_bytes=file_path_obj.stat().st_size if file_path_obj.exists() else None,
            )
            process_lecture_pipeline(
                lecture_id,
                downloaded_file_path,
                language=language,
            )
            return

        # Text sources (YouTube captions, Google Docs/Sheets/Slides, webpages, PDF/DOCX/TXT/MD)
        transcript = _text_to_transcript(
            str(ingested.get("text") or ""),
            source_type=source_type,
            language=language,
            raw_segments=ingested.get("segments"),
        )
        update_lecture(
            lecture_id,
            title=final_title[:255],
            stt_engine=transcript.engine,
            duration_seconds=transcript.duration if transcript.duration > 0 else None,
        )
        update_job_status(lecture_id, "transcribing", 40)
        save_transcript(lecture_id, transcript)

        update_job_status(lecture_id, "generating", 65)
        pack = generator.generate_lecture_pack(transcript)
        save_lecture_output(lecture_id, pack)

        update_job_status(lecture_id, "indexing_rag", 85)
        rag.build_lecture_index(lecture_id, transcript)

        update_job_status(lecture_id, "ready", 100)
        lec_row = get_lecture(lecture_id)
        if lec_row and lec_row.get("user_id"):
            try:
                upsert_lecture_topic(
                    user_id=lec_row["user_id"],
                    lecture_id=lecture_id,
                    title=lec_row["title"],
                    completed=False,
                    source="lecture",
                )
            except Exception as topic_exc:
                logger.warning("Failed to seed topic for lecture %s: %s", lecture_id, topic_exc)
    except Exception as exc:
        logger.exception("URL ingestion failed for lecture_id=%s", lecture_id)
        try:
            update_job_status(
                lecture_id,
                "failed",
                0,
                error_message=str(exc) or "URL ingestion failed.",
            )
        except Exception:
            logger.exception("Failed to persist failed status for lecture_id=%s", lecture_id)
    finally:
        if downloaded_file_path:
            media.cleanup_files([downloaded_file_path])
        shutil.rmtree(temp_download_dir, ignore_errors=True)


@app.get("/health")
def health_check() -> JSONResponse:
    """Verify application and database (PostgreSQL or WAL SQLite) health."""
    app_settings = get_settings()
    try:
        with db_session() as conn:
            conn.execute("SELECT 1").fetchone()
            if getattr(conn, "is_postgres", False):
                journal_mode = "postgresql"
            else:
                journal_row = conn.execute("PRAGMA journal_mode;").fetchone()
                journal_mode = journal_row[0] if journal_row else "unknown"
    except Exception as exc:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "status": "error",
                "app": app_settings.app_name,
                "database": "unavailable",
                "detail": str(exc),
            },
        )

    return JSONResponse(
        status_code=status.HTTP_200_OK,
        content={
            "status": "ok",
            "app": app_settings.app_name,
            "database": "ok",
            "journal_mode": journal_mode,
        },
    )


@app.post("/auth/register", status_code=status.HTTP_201_CREATED)
def register_account(payload: RegisterRequest) -> dict[str, Any]:
    """Register a new student account, hash password with bcrypt, and return a session token."""
    try:
        user, token = auth.register_user(
            name=payload.name,
            email=payload.email,
            password=payload.password,
        )
    except FileExistsError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    return {
        "access_token": token,
        "token_type": "bearer",
        "user": user,
    }


@app.post("/auth/login")
def login_account(payload: LoginRequest) -> dict[str, Any]:
    """Authenticate an existing account and issue a session bearer token."""
    result = auth.authenticate_user(email=payload.email, password=payload.password)
    if result is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )
    user, token = result
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": user,
    }


@app.post("/auth/logout")
def logout_account(authorization: str | None = Header(default=None)) -> dict[str, str]:
    """Revoke the active bearer session token."""
    token = _extract_bearer_token(authorization)
    if token:
        auth.logout_token(token)
    return {"status": "logged_out"}


@app.get("/auth/me")
def get_profile(
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """Return the authenticated user's profile and study preferences."""
    return {"user": current_user}


@app.patch("/auth/me")
def update_profile(
    payload: ProfileUpdateRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """Update display name, default spoken language, or UI theme preference."""
    updates: dict[str, Any] = {}
    if payload.name is not None:
        cleaned_name = payload.name.strip()
        if not cleaned_name:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Name must not be empty.",
            )
        updates["name"] = cleaned_name
    if payload.default_language is not None:
        updates["default_language"] = payload.default_language.strip()
    if payload.theme is not None:
        updates["theme"] = payload.theme

    updated = update_user(current_user["id"], **updates)
    if updated is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found.",
        )
    return {"user": auth.sanitize_user(updated)}


@app.post("/lectures/upload", status_code=status.HTTP_202_ACCEPTED)
async def upload_lecture(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    language: str | None = Form(default=None),
    title: str | None = Form(default=None),
    current_user: dict[str, Any] | None = Depends(get_optional_user),
) -> dict[str, Any]:
    """Accept an audio/video upload, enqueue background processing, and return lecture_id."""
    app_settings = get_settings()
    app_settings.ensure_data_dirs()
    assert app_settings.uploads_dir is not None

    original_name = Path(file.filename or "lecture.mp4").name
    suffix = Path(original_name).suffix.lower()
    if suffix not in media.ALLOWED_MEDIA_EXTENSIONS:
        allowed = ", ".join(sorted(media.ALLOWED_MEDIA_EXTENSIONS))
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file extension '{suffix or '<none>'}'. Allowed: {allowed}",
        )

    lecture_id = str(uuid.uuid4())
    dest_path = app_settings.uploads_dir / f"{lecture_id}{suffix}"
    max_bytes = app_settings.max_upload_mb * 1024 * 1024
    total_bytes = 0

    try:
        with dest_path.open("wb") as out_file:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise HTTPException(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        detail=(
                            f"Uploaded file exceeds MAX_UPLOAD_MB ({app_settings.max_upload_mb} MB)."
                        ),
                    )
                out_file.write(chunk)
    except HTTPException:
        dest_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to store uploaded file: {exc}",
        ) from exc
    finally:
        await file.close()

    if total_bytes <= 0:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty (0 bytes).",
        )

    lecture_title = (title or "").strip() or Path(original_name).stem or "Untitled Lecture"
    clean_language = language.strip() if language and language.strip() else None
    if clean_language is None and current_user and current_user.get("default_language"):
        clean_language = current_user["default_language"] or None

    create_lecture(
        lecture_id=lecture_id,
        title=lecture_title,
        original_filename=original_name,
        file_path=str(dest_path),
        user_id=current_user["id"] if current_user else None,
        file_size_bytes=total_bytes,
        stt_engine=app_settings.default_stt_engine,
    )

    background_tasks.add_task(
        process_lecture_pipeline,
        lecture_id,
        str(dest_path),
        clean_language,
    )

    return {
        "lecture_id": lecture_id,
        "title": lecture_title,
        "status": "uploaded",
        "progress": 0,
    }


@app.post("/lectures/ingest-url", status_code=status.HTTP_202_ACCEPTED)
async def ingest_lecture_url(
    payload: IngestUrlRequest,
    background_tasks: BackgroundTasks,
    current_user: dict[str, Any] | None = Depends(get_optional_user),
) -> dict[str, Any]:
    """Validate an external lecture/document URL, create a lecture job, and process in background."""
    app_settings = get_settings()
    try:
        clean_url = media.validate_safe_url(payload.url)
    except media.UrlAccessError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    source_type = media.classify_url(clean_url)
    lecture_id = str(uuid.uuid4())
    user_title = (payload.title or "").strip()
    from urllib.parse import urlparse

    parsed = urlparse(clean_url)
    fallback_title = parsed.netloc or "Imported Lecture URL"
    initial_title = (user_title or fallback_title)[:255]

    language = (payload.language or "").strip() or None
    if language is None and current_user and current_user.get("default_language"):
        language = str(current_user["default_language"]).strip() or None

    create_lecture(
        lecture_id=lecture_id,
        user_id=current_user["id"] if current_user else None,
        title=initial_title,
        original_filename=clean_url[:255],
        file_path="",
        file_size_bytes=None,
        stt_engine=(
            f"url_{source_type}"
            if source_type in {"webpage", "document"}
            else app_settings.default_stt_engine
        ),
    )

    background_tasks.add_task(
        process_url_ingestion_pipeline,
        lecture_id,
        clean_url,
        user_title or None,
        language,
    )

    return {
        "lecture_id": lecture_id,
        "title": initial_title,
        "status": "uploaded",
        "progress": 0,
        "source_type": source_type,
    }


@app.get("/lectures/{lecture_id}/status", response_model=JobStatus)
def get_lecture_status(
    lecture_id: str,
    current_user: dict[str, Any] | None = Depends(get_optional_user),
) -> JobStatus:
    """Return current processing status and progress percentage for a lecture."""
    _authorize_lecture_access(lecture_id, current_user)
    job = get_job_status(lecture_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Lecture '{lecture_id}' not found.",
        )
    return job


@app.get("/lectures")
def get_lecture_history(
    limit: int = 50,
    offset: int = 0,
    current_user: dict[str, Any] | None = Depends(get_optional_user),
) -> dict[str, Any]:
    """List lectures strictly scoped to user_id = current_user['id']."""
    if current_user is None:
        return {"lectures": []}
    lectures = list_lectures(user_id=current_user["id"], limit=limit, offset=offset)
    return {"lectures": lectures}


@app.get("/lectures/{lecture_id}")
def get_lecture_detail(
    lecture_id: str,
    current_user: dict[str, Any] | None = Depends(get_optional_user),
) -> dict[str, Any]:
    """Return lecture metadata, transcript, study pack, and quiz attempt history."""
    lecture = _authorize_lecture_access(lecture_id, current_user)

    transcript = get_transcript(lecture_id)
    pack = get_lecture_output(lecture_id)
    quiz_results = list_quiz_results(
        lecture_id,
        user_id=current_user["id"] if current_user else None,
    )

    return {
        "lecture": lecture,
        "transcript": transcript.model_dump() if transcript is not None else None,
        "pack": pack.model_dump() if pack is not None else None,
        "quiz_results": quiz_results,
    }


@app.patch("/lectures/{lecture_id}/transcript")
def update_lecture_transcript(
    lecture_id: str,
    payload: TranscriptUpdateRequest,
    current_user: dict[str, Any] | None = Depends(get_optional_user),
) -> dict[str, Any]:
    """Save reviewed/edited transcript segments or full_text and refresh RAG index."""
    _authorize_lecture_access(lecture_id, current_user)
    existing = get_transcript(lecture_id)
    if existing is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Transcript not found for lecture '{lecture_id}'.",
        )

    next_segments = payload.segments if payload.segments is not None else existing.segments
    if payload.full_text is not None:
        next_full_text = payload.full_text.strip()
    elif payload.segments is not None:
        next_full_text = " ".join(seg.text.strip() for seg in next_segments if seg.text.strip())
    else:
        next_full_text = existing.full_text

    updated = TranscriptResult(
        language=existing.language,
        engine=existing.engine,
        duration=existing.duration,
        segments=next_segments,
        full_text=next_full_text,
    )
    save_transcript(lecture_id, updated)

    if updated.segments:
        try:
            rag.build_lecture_index(lecture_id, updated)
        except Exception as exc:
            logger.warning("Failed to rebuild RAG index after transcript edit: %s", exc)

    return {"transcript": updated.model_dump()}


@app.patch("/lectures/{lecture_id}/outputs")
def update_lecture_outputs(
    lecture_id: str,
    payload: OutputsUpdateRequest,
    current_user: dict[str, Any] | None = Depends(get_optional_user),
) -> dict[str, Any]:
    """Save reviewed/edited title, summaries, or structured study notes."""
    lecture = _authorize_lecture_access(lecture_id, current_user)
    pack = get_lecture_output(lecture_id)
    if pack is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Study pack is not ready for lecture '{lecture_id}'.",
        )

    if payload.title is not None:
        cleaned_title = payload.title.strip()
        if cleaned_title:
            updated_lec = update_lecture(lecture_id, title=cleaned_title)
            if updated_lec is not None:
                lecture = updated_lec

    updated_pack = LecturePack(
        short_summary=(
            payload.short_summary.strip()
            if payload.short_summary is not None
            else pack.short_summary
        ),
        detailed_summary=(
            payload.detailed_summary.strip()
            if payload.detailed_summary is not None
            else pack.detailed_summary
        ),
        structured_notes_markdown=(
            payload.structured_notes_markdown
            if payload.structured_notes_markdown is not None
            else pack.structured_notes_markdown
        ),
        exam_questions=pack.exam_questions,
        quiz=pack.quiz,
    )
    save_lecture_output(lecture_id, updated_pack)

    # Invalidate cached summary MP3 if summaries changed
    if payload.short_summary is not None or payload.detailed_summary is not None or payload.title is not None:
        audio_dir = get_settings().audio_dir
        if audio_dir is not None:
            (audio_dir / f"{lecture_id}_summary.mp3").unlink(missing_ok=True)

    return {
        "lecture": lecture,
        "pack": updated_pack.model_dump(),
    }


@app.delete("/lectures/{lecture_id}")
def remove_lecture(
    lecture_id: str,
    current_user: dict[str, Any] | None = Depends(get_optional_user),
) -> dict[str, str]:
    """Delete a lecture, its database records, isolated FAISS index, and cached files."""
    lecture = _authorize_lecture_access(lecture_id, current_user)

    app_settings = get_settings()
    if app_settings.faiss_indexes_dir is not None:
        try:
            index_dir = rag.get_lecture_index_dir(
                lecture_id, index_root=app_settings.faiss_indexes_dir
            )
            if index_dir.exists():
                shutil.rmtree(index_dir, ignore_errors=True)
        except ValueError:
            pass

    if app_settings.audio_dir is not None:
        (app_settings.audio_dir / f"{lecture_id}_summary.mp3").unlink(missing_ok=True)
    if lecture.get("file_path"):
        media.cleanup_files([lecture["file_path"]])
    if lecture.get("audio_path"):
        media.cleanup_files([lecture["audio_path"]])

    delete_lecture(lecture_id)
    return {"status": "deleted", "lecture_id": lecture_id}


@app.post("/lectures/{lecture_id}/doubt")
def ask_lecture_doubt(
    lecture_id: str,
    payload: DoubtRequest,
    current_user: dict[str, Any] | None = Depends(get_optional_user),
) -> dict[str, Any]:
    """Answer a student doubt strictly from the isolated lecture RAG index."""
    lecture = _authorize_lecture_access(lecture_id, current_user)
    if lecture["status"] != "ready":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Lecture '{lecture_id}' is not ready yet (current status: {lecture['status']}).",
        )

    try:
        answer = rag.answer_doubt(
            lecture_id=lecture_id,
            question=payload.question,
            top_k=payload.top_k,
        )
    except FileNotFoundError as exc:
        # Ephemeral container storage may wipe FAISS files on restart; rebuild lazily from DB transcript
        transcript = get_transcript(lecture_id)
        if transcript is not None and transcript.segments:
            rag.build_lecture_index(lecture_id, transcript)
            answer = rag.answer_doubt(
                lecture_id=lecture_id,
                question=payload.question,
                top_k=payload.top_k,
            )
        else:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc
    return answer.model_dump()


@app.post("/lectures/{lecture_id}/quiz/submit")
def submit_quiz(
    lecture_id: str,
    payload: QuizSubmitRequest,
    current_user: dict[str, Any] | None = Depends(get_optional_user),
) -> dict[str, Any]:
    """Grade MCQ answers against stored LecturePack quiz and persist attempt."""
    lecture = _authorize_lecture_access(lecture_id, current_user)

    pack = get_lecture_output(lecture_id)
    if pack is None or not pack.quiz:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Quiz is not available for lecture '{lecture_id}'.",
        )

    if len(payload.answers) != len(pack.quiz):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Expected {len(pack.quiz)} answers, received {len(payload.answers)}.",
        )

    for idx, selected in enumerate(payload.answers):
        if selected < 0 or selected > 3:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Answer index at position {idx} must be between 0 and 3.",
            )

    breakdown: list[dict[str, Any]] = []
    score = 0
    for idx, (mcq, selected) in enumerate(zip(pack.quiz, payload.answers)):
        is_correct = selected == mcq.correct_index
        if is_correct:
            score += 1
        breakdown.append(
            {
                "question_index": idx,
                "question": mcq.question,
                "selected_index": selected,
                "correct_index": mcq.correct_index,
                "is_correct": is_correct,
                "explanation": mcq.explanation,
            }
        )

    percentage = round((score / len(pack.quiz)) * 100, 1)
    saved = save_quiz_result(
        lecture_id=lecture_id,
        score=score,
        total_questions=len(pack.quiz),
        answers=breakdown,
        percentage=percentage,
        user_id=current_user["id"] if current_user else None,
    )

    if current_user is not None:
        try:
            upsert_lecture_topic(
                user_id=current_user["id"],
                lecture_id=lecture_id,
                title=lecture["title"],
                completed=True,
                source="quiz",
            )
        except Exception as topic_exc:
            logger.warning("Failed to auto-complete topic on quiz submit: %s", topic_exc)

    return {
        "result_id": saved["id"],
        "lecture_id": lecture_id,
        "score": score,
        "total_questions": len(pack.quiz),
        "percentage": percentage,
        "breakdown": breakdown,
    }


# ---------------------------------------------------------------------------
# Per-User Dashboard Study Widgets (Quiz Analytics, Completed Topics, To-Do)
# ---------------------------------------------------------------------------


def _require_owned_topic(topic_id: str, user_id: str) -> dict[str, Any]:
    topic = get_completed_topic(topic_id)
    if topic is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Topic '{topic_id}' not found.",
        )
    if topic["user_id"] != user_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to access this topic.",
        )
    return topic


def _require_owned_todo(todo_id: str, user_id: str) -> dict[str, Any]:
    todo = get_study_todo(todo_id)
    if todo is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"To-do item '{todo_id}' not found.",
        )
    if todo["user_id"] != user_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to access this to-do item.",
        )
    return todo


@app.get("/dashboard/analytics")
def get_dashboard_analytics(
    lecture_id: str | None = None,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """Return strictly per-user quiz attempt progression and summary KPIs."""
    cleaned_lecture_id = (lecture_id or "").strip() or None
    if cleaned_lecture_id is not None:
        _authorize_lecture_access(cleaned_lecture_id, current_user)
    return get_user_quiz_analytics(
        user_id=current_user["id"],
        lecture_id=cleaned_lecture_id,
    )


@app.get("/dashboard/topics")
def get_dashboard_topics(
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """List completed/pending study topics and completion ratio for current_user."""
    topics = list_completed_topics(current_user["id"])
    total = len(topics)
    completed_count = sum(1 for t in topics if t["completed"])
    rate = round((completed_count / total) * 100, 1) if total > 0 else 0.0
    return {
        "total": total,
        "completed_count": completed_count,
        "completion_rate": rate,
        "topics": topics,
    }


@app.post("/dashboard/topics", status_code=status.HTTP_201_CREATED)
def add_dashboard_topic(
    payload: TopicCreateRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """Create a manual topic checklist item scoped to current_user."""
    cleaned_title = payload.title.strip()
    if not cleaned_title:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Topic title must not be empty.",
        )
    lecture_id = (payload.lecture_id or "").strip() or None
    if lecture_id is not None:
        _authorize_lecture_access(lecture_id, current_user)
    topic = create_completed_topic(
        user_id=current_user["id"],
        title=cleaned_title,
        completed=payload.completed,
        lecture_id=lecture_id,
        source="manual",
    )
    return {"topic": topic}


@app.patch("/dashboard/topics/{topic_id}")
def edit_dashboard_topic(
    topic_id: str,
    payload: TopicUpdateRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """Update title or completion flag on a topic owned by current_user."""
    _require_owned_topic(topic_id, current_user["id"])
    try:
        updated = update_completed_topic(
            topic_id,
            current_user["id"],
            title=payload.title,
            completed=payload.completed,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    if updated is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Topic '{topic_id}' not found.",
        )
    return {"topic": updated}


@app.delete("/dashboard/topics/{topic_id}")
def remove_dashboard_topic(
    topic_id: str,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, str]:
    """Delete a topic checklist item owned by current_user."""
    _require_owned_topic(topic_id, current_user["id"])
    delete_completed_topic(topic_id, current_user["id"])
    return {"status": "deleted", "id": topic_id}


@app.get("/dashboard/todos")
def get_dashboard_todos(
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """List study to-do tasks and short notes strictly scoped to current_user."""
    return {"todos": list_study_todos(current_user["id"])}


@app.post("/dashboard/todos", status_code=status.HTTP_201_CREATED)
def add_dashboard_todo(
    payload: TodoCreateRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """Create a study to-do task + short note scoped to current_user."""
    cleaned_title = payload.title.strip()
    if not cleaned_title:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Task title must not be empty.",
        )
    todo = create_study_todo(
        user_id=current_user["id"],
        title=cleaned_title,
        note=payload.note,
        completed=payload.completed,
    )
    return {"todo": todo}


@app.patch("/dashboard/todos/{todo_id}")
def edit_dashboard_todo(
    todo_id: str,
    payload: TodoUpdateRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """Update a study to-do task or short note owned by current_user."""
    _require_owned_todo(todo_id, current_user["id"])
    try:
        updated = update_study_todo(
            todo_id,
            current_user["id"],
            title=payload.title,
            note=payload.note,
            completed=payload.completed,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    if updated is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"To-do item '{todo_id}' not found.",
        )
    return {"todo": updated}


@app.delete("/dashboard/todos/{todo_id}")
def remove_dashboard_todo(
    todo_id: str,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, str]:
    """Delete a study to-do item owned by current_user."""
    _require_owned_todo(todo_id, current_user["id"])
    delete_study_todo(todo_id, current_user["id"])
    return {"status": "deleted", "id": todo_id}


@app.get("/dashboard/todos/export")
def export_dashboard_todos(
    current_user: dict[str, Any] = Depends(get_current_user),
) -> Response:
    """Export all study to-dos and short notes for current_user as UTF-8 plain text."""
    todos = list_study_todos(current_user["id"])
    lines = [f"# {current_user['name']} - Study To-Do & Short Notes", ""]
    if not todos:
        lines.append("No tasks or notes saved yet.")
    else:
        for item in todos:
            mark = "[x]" if item["completed"] else "[ ]"
            lines.append(f"{mark} {item['title']}")
            if item["note"]:
                lines.append(f"    Note: {item['note']}")
    text = "\n".join(lines) + "\n"
    return Response(
        content=text.encode("utf-8"),
        media_type="text/plain; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="study_todos_notes.txt"'},
    )


@app.get("/lectures/{lecture_id}/export/{fmt}")
async def export_lecture(
    lecture_id: str,
    fmt: str,
    current_user: dict[str, Any] | None = Depends(get_optional_user),
) -> Response:
    """Export lecture notes/summaries as downloadable PDF, UTF-8 TXT, or MP3 audio."""
    lecture = _authorize_lecture_access(lecture_id, current_user)

    pack = get_lecture_output(lecture_id)
    if pack is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Study pack is not ready for lecture '{lecture_id}'.",
        )

    fmt_lower = fmt.strip().lower()
    title = lecture["title"]
    slug = _safe_slug(title, fallback=lecture_id)
    markdown_content = _build_export_markdown(title, pack)

    if fmt_lower == "pdf":
        pdf_bytes = export.export_pdf(title, markdown_content)
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="{slug}.pdf"'},
        )

    if fmt_lower == "txt":
        txt_str = export.export_txt(title, markdown_content)
        return Response(
            content=txt_str.encode("utf-8"),
            media_type="text/plain; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{slug}.txt"'},
        )

    if fmt_lower == "audio":
        app_settings = get_settings()
        app_settings.ensure_data_dirs()
        assert app_settings.audio_dir is not None
        summary_audio_path = app_settings.audio_dir / f"{lecture_id}_summary.mp3"
        if not summary_audio_path.is_file() or summary_audio_path.stat().st_size == 0:
            spoken_text = f"{title}. {pack.short_summary}\n\n{pack.detailed_summary}"
            await export.generate_audio_summary_async(spoken_text, summary_audio_path)
        audio_bytes = summary_audio_path.read_bytes()
        return Response(
            content=audio_bytes,
            media_type="audio/mpeg",
            headers={
                "Content-Disposition": f'attachment; filename="{slug}_summary.mp3"'
            },
        )

    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail=f"Unsupported export format '{fmt}'. Choose from: pdf, txt, audio.",
    )
