"""Phase 8 tests for LectureLens authentication, user isolation, profile settings, and edit/review flows."""

import subprocess
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from app.db import create_lecture, get_user_by_email
from app.main import app
from app.schemas import (
    ExamQuestion,
    LecturePack,
    MCQItem,
    TranscriptResult,
    TranscriptSegment,
)
from app.services.media import _resolve_binary


def _make_wav_bytes(tmp_path: Path) -> bytes:
    """Create a synthetic 2-second silent WAV file using FFmpeg."""
    wav_path = tmp_path / "auth_fixture.wav"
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
                text="Deadlock requires mutual exclusion, hold and wait, no preemption, and circular wait.",
            )
        ],
        full_text="Deadlock requires mutual exclusion, hold and wait, no preemption, and circular wait.",
    )


def _sample_pack() -> LecturePack:
    return LecturePack(
        short_summary="Covers the four Coffman conditions for deadlock.",
        detailed_summary="Explains mutual exclusion, hold and wait, no preemption, and circular wait.",
        structured_notes_markdown="# Deadlock\n- Four Coffman conditions.",
        exam_questions=[
            ExamQuestion(
                marks=5,
                question="List and explain the four Coffman conditions for deadlock.",
                answer="Mutual exclusion, hold and wait, no preemption, circular wait.",
            )
        ],
        quiz=[
            MCQItem(
                question="How many Coffman conditions must hold simultaneously for deadlock?",
                options=["1", "2", "3", "4"],
                correct_index=3,
                explanation="All 4 Coffman conditions must hold simultaneously.",
            )
        ],
    )


def test_register_login_profile_and_logout_flow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify bcrypt registration, login, profile updates, and session revocation on logout."""
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    get_settings.cache_clear()

    try:
        with TestClient(app) as client:
            # Register user
            reg_res = client.post(
                "/auth/register",
                json={
                    "name": "Ada Lovelace",
                    "email": "Ada@Example.edu",
                    "password": "StrongPassword123!",
                },
            )
            assert reg_res.status_code == 201
            reg_body = reg_res.json()
            token = reg_body["access_token"]
            assert reg_body["token_type"] == "bearer"
            assert reg_body["user"]["email"] == "ada@example.edu"
            assert "hashed_password" not in reg_body["user"]

            # Stored password must be bcrypt-hashed, never plaintext
            db_user = get_user_by_email("ada@example.edu")
            assert db_user is not None
            assert db_user["hashed_password"] != "StrongPassword123!"
            assert db_user["hashed_password"].startswith("$2")

            # Duplicate registration rejected
            dup_res = client.post(
                "/auth/register",
                json={
                    "name": "Duplicate",
                    "email": "ada@example.edu",
                    "password": "StrongPassword123!",
                },
            )
            assert dup_res.status_code == 409

            # Bad password rejected
            bad_login = client.post(
                "/auth/login",
                json={"email": "ada@example.edu", "password": "wrong"},
            )
            assert bad_login.status_code == 401

            # Valid login returns token
            login_res = client.post(
                "/auth/login",
                json={"email": "ada@example.edu", "password": "StrongPassword123!"},
            )
            assert login_res.status_code == 200
            login_token = login_res.json()["access_token"]

            # Update profile preferences
            patch_res = client.patch(
                "/auth/me",
                headers={"Authorization": f"Bearer {login_token}"},
                json={
                    "name": "Ada L.",
                    "default_language": "en",
                    "theme": "light",
                },
            )
            assert patch_res.status_code == 200
            assert patch_res.json()["user"]["name"] == "Ada L."
            assert patch_res.json()["user"]["default_language"] == "en"
            assert patch_res.json()["user"]["theme"] == "light"

            # Logout revokes the token server-side
            logout_res = client.post(
                "/auth/logout",
                headers={"Authorization": f"Bearer {login_token}"},
            )
            assert logout_res.status_code == 200

            me_after_logout = client.get(
                "/auth/me",
                headers={"Authorization": f"Bearer {login_token}"},
            )
            assert me_after_logout.status_code == 401

            # Initial registration token remains valid until revoked
            me_ok = client.get(
                "/auth/me",
                headers={"Authorization": f"Bearer {token}"},
            )
            assert me_ok.status_code == 200
    finally:
        get_settings.cache_clear()


def test_user_data_isolation_and_review_edit_delete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify User B cannot access User A's lectures and User A can edit/delete them."""
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    get_settings.cache_clear()

    wav_bytes = _make_wav_bytes(tmp_path)
    fake_embed = lambda texts: np.ones((len(texts), 8), dtype=np.float32) / np.sqrt(8.0)

    try:
        with (
            patch("app.main.stt.transcribe_chunks", return_value=_sample_transcript()),
            patch("app.main.generator.generate_lecture_pack", return_value=_sample_pack()),
            patch("app.services.rag.embed_texts", side_effect=fake_embed),
            TestClient(app) as client,
        ):
            user_a = client.post(
                "/auth/register",
                json={
                    "name": "Alice",
                    "email": "alice@example.com",
                    "password": "PasswordAlice123!",
                },
            ).json()
            user_b = client.post(
                "/auth/register",
                json={
                    "name": "Bob",
                    "email": "bob@example.com",
                    "password": "PasswordBob123!",
                },
            ).json()

            headers_a = {"Authorization": f"Bearer {user_a['access_token']}"}
            headers_b = {"Authorization": f"Bearer {user_b['access_token']}"}

            # User A uploads a lecture
            up_res = client.post(
                "/lectures/upload",
                headers=headers_a,
                files={"file": ("os_deadlock.wav", wav_bytes, "audio/wav")},
                data={"title": "Deadlock Lecture"},
            )
            assert up_res.status_code == 202
            lecture_id = up_res.json()["lecture_id"]

            # User A sees it in history; User B does NOT
            hist_a = client.get("/lectures", headers=headers_a).json()["lectures"]
            hist_b = client.get("/lectures", headers=headers_b).json()["lectures"]
            assert len(hist_a) == 1
            assert hist_a[0]["id"] == lecture_id
            assert hist_b == []

            # Unauthenticated access to User A's lecture returns 401
            assert client.get(f"/lectures/{lecture_id}").status_code == 401

            # User B attempting any read/write/export/delete on User A's lecture returns 403
            assert client.get(f"/lectures/{lecture_id}", headers=headers_b).status_code == 403
            assert client.get(f"/lectures/{lecture_id}/status", headers=headers_b).status_code == 403
            assert client.get(f"/lectures/{lecture_id}/export/pdf", headers=headers_b).status_code == 403
            assert (
                client.post(
                    f"/lectures/{lecture_id}/quiz/submit",
                    headers=headers_b,
                    json={"answers": [3]},
                ).status_code
                == 403
            )
            assert (
                client.patch(
                    f"/lectures/{lecture_id}/outputs",
                    headers=headers_b,
                    json={"title": "Hijacked"},
                ).status_code
                == 403
            )
            assert client.delete(f"/lectures/{lecture_id}", headers=headers_b).status_code == 403

            # User A reviews & edits transcript and study outputs
            edit_tr = client.patch(
                f"/lectures/{lecture_id}/transcript",
                headers=headers_a,
                json={
                    "segments": [
                        {
                            "start": 0.0,
                            "end": 2.0,
                            "text": "Deadlock prevention breaks at least one Coffman condition.",
                        }
                    ]
                },
            )
            assert edit_tr.status_code == 200
            assert "Coffman condition" in edit_tr.json()["transcript"]["full_text"]

            edit_out = client.patch(
                f"/lectures/{lecture_id}/outputs",
                headers=headers_a,
                json={
                    "title": "OS Deadlock (Reviewed)",
                    "short_summary": "Reviewed summary of Coffman conditions.",
                    "structured_notes_markdown": "# Deadlock Reviewed\n- Break circular wait.",
                },
            )
            assert edit_out.status_code == 200
            assert edit_out.json()["lecture"]["title"] == "OS Deadlock (Reviewed)"
            assert "Deadlock Reviewed" in edit_out.json()["pack"]["structured_notes_markdown"]

            # User A deletes lecture and its FAISS directory
            index_dir = tmp_path / "data" / "faiss_indexes" / lecture_id
            assert index_dir.is_dir()
            del_res = client.delete(f"/lectures/{lecture_id}", headers=headers_a)
            assert del_res.status_code == 200
            assert not index_dir.exists()
            assert client.get(f"/lectures/{lecture_id}", headers=headers_a).status_code == 404
    finally:
        get_settings.cache_clear()


def test_auth_required_flag_blocks_anonymous_requests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When AUTH_REQUIRED=true, unauthenticated lecture API calls return 401."""
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("AUTH_REQUIRED", "true")
    get_settings.cache_clear()

    try:
        with TestClient(app) as client:
            assert client.get("/health").status_code == 200
            assert client.get("/lectures").status_code == 401
            assert (
                client.post(
                    "/lectures/upload",
                    files={"file": ("lecture.mp3", b"fake", "audio/mpeg")},
                ).status_code
                == 401
            )
    finally:
        get_settings.cache_clear()


def test_signout_and_new_user_signup_login_upload_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify full sign-out -> new user registration -> login -> upload -> isolation lifecycle."""
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    get_settings.cache_clear()

    wav_bytes = _make_wav_bytes(tmp_path)
    fake_embed = lambda texts: np.ones((len(texts), 8), dtype=np.float32) / np.sqrt(8.0)

    try:
        with (
            patch("app.main.stt.transcribe_chunks", return_value=_sample_transcript()),
            patch("app.main.generator.generate_lecture_pack", return_value=_sample_pack()),
            patch("app.services.rag.embed_texts", side_effect=fake_embed),
            TestClient(app) as client,
        ):
            # 1. User A registers and uploads Lecture A
            reg_a = client.post(
                "/auth/register",
                json={
                    "name": "User Alpha",
                    "email": "alpha@example.com",
                    "password": "AlphaPassword123!",
                },
            ).json()
            token_a = reg_a["access_token"]
            user_a_id = reg_a["user"]["id"]

            up_a = client.post(
                "/lectures/upload",
                headers={"Authorization": f"Bearer {token_a}"},
                files={"file": ("alpha.wav", wav_bytes, "audio/wav")},
                data={"title": "Alpha Lecture"},
            )
            assert up_a.status_code == 202
            lec_a_id = up_a.json()["lecture_id"]

            # Verify Lecture A is owned by User Alpha
            detail_a = client.get(
                f"/lectures/{lec_a_id}",
                headers={"Authorization": f"Bearer {token_a}"},
            ).json()
            assert detail_a["lecture"]["user_id"] == user_a_id

            # 2. User Alpha signs out
            assert (
                client.post(
                    "/auth/logout",
                    headers={"Authorization": f"Bearer {token_a}"},
                ).status_code
                == 200
            )
            # Revoked token cannot hit /auth/me or /lectures/upload
            assert (
                client.get(
                    "/auth/me",
                    headers={"Authorization": f"Bearer {token_a}"},
                ).status_code
                == 401
            )
            assert (
                client.post(
                    "/lectures/upload",
                    headers={"Authorization": f"Bearer {token_a}"},
                    files={"file": ("stale.wav", wav_bytes, "audio/wav")},
                ).status_code
                == 401
            )

            # 3. New User Beta registers, signs in, checks /auth/me, and uploads Lecture B
            reg_b = client.post(
                "/auth/register",
                json={
                    "name": "User Beta",
                    "email": "beta@example.com",
                    "password": "BetaPassword123!",
                },
            )
            assert reg_b.status_code == 201
            login_b = client.post(
                "/auth/login",
                json={
                    "email": "beta@example.com",
                    "password": "BetaPassword123!",
                },
            )
            assert login_b.status_code == 200
            token_b = login_b.json()["access_token"]
            user_b_id = login_b.json()["user"]["id"]

            me_b = client.get(
                "/auth/me",
                headers={"Authorization": f"Bearer {token_b}"},
            )
            assert me_b.status_code == 200
            assert me_b.json()["user"]["id"] == user_b_id
            assert me_b.json()["user"]["email"] == "beta@example.com"

            # User Beta has empty lecture history initially
            assert (
                client.get(
                    "/lectures",
                    headers={"Authorization": f"Bearer {token_b}"},
                ).json()["lectures"]
                == []
            )

            # User Beta uploads Lecture B
            up_b = client.post(
                "/lectures/upload",
                headers={"Authorization": f"Bearer {token_b}"},
                files={"file": ("beta.wav", wav_bytes, "audio/wav")},
                data={"title": "Beta Lecture"},
            )
            assert up_b.status_code == 202
            lec_b_id = up_b.json()["lecture_id"]

            hist_b = client.get(
                "/lectures",
                headers={"Authorization": f"Bearer {token_b}"},
            ).json()["lectures"]
            assert [lec["id"] for lec in hist_b] == [lec_b_id]
            assert hist_b[0]["user_id"] == user_b_id

            # Cross-user access remains blocked (403)
            assert (
                client.get(
                    f"/lectures/{lec_a_id}",
                    headers={"Authorization": f"Bearer {token_b}"},
                ).status_code
                == 403
            )
    finally:
        get_settings.cache_clear()


def test_legacy_unassigned_lectures_never_leak_to_guests_or_users(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unassigned legacy lectures (user_id IS NULL) are never exposed on Dashboard or direct routes."""
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("AUTH_REQUIRED", "false")
    get_settings.cache_clear()

    try:
        with TestClient(app) as client:
            # Simulate an unassigned legacy lecture row in SQLite
            legacy = create_lecture(
                title="Legacy Unassigned AI 101",
                original_filename="legacy.mp4",
                file_path="data/uploads/legacy.mp4",
                user_id=None,
            )

            # Even when AUTH_REQUIRED=false, unauthenticated GET /lectures returns []
            guest_hist = client.get("/lectures")
            assert guest_hist.status_code == 200
            assert guest_hist.json()["lectures"] == []

            # Authenticated user also never sees unassigned legacy records
            reg = client.post(
                "/auth/register",
                json={
                    "name": "New Student",
                    "email": "newstudent@example.com",
                    "password": "StudentPassword123!",
                },
            )
            token = reg.json()["access_token"]
            user_headers = {"Authorization": f"Bearer {token}"}

            user_hist = client.get("/lectures", headers=user_headers)
            assert user_hist.status_code == 200
            assert user_hist.json()["lectures"] == []

            # Direct access to unassigned legacy lecture is forbidden (403)
            assert (
                client.get(f"/lectures/{legacy['id']}", headers=user_headers).status_code
                == 403
            )
    finally:
        get_settings.cache_clear()


def test_dashboard_widgets_persistence_and_user_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify per-user isolation and CRUD across quiz analytics, completed topics, and study to-dos."""
    from app.db import save_lecture_output, update_job_status

    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("AUTH_REQUIRED", "true")
    get_settings.cache_clear()

    try:
        with TestClient(app) as client:
            # 1. Unauthenticated access rejected with 401
            assert client.get("/dashboard/analytics").status_code == 401
            assert client.get("/dashboard/topics").status_code == 401
            assert client.get("/dashboard/todos").status_code == 401

            # Register User A and User B
            reg_a = client.post(
                "/auth/register",
                json={
                    "name": "Alice Dashboard",
                    "email": "alice_dash@example.com",
                    "password": "Password123!",
                },
            )
            assert reg_a.status_code == 201
            headers_a = {"Authorization": f"Bearer {reg_a.json()['access_token']}"}
            uid_a = reg_a.json()["user"]["id"]

            reg_b = client.post(
                "/auth/register",
                json={
                    "name": "Bob Dashboard",
                    "email": "bob_dash@example.com",
                    "password": "Password123!",
                },
            )
            assert reg_b.status_code == 201
            headers_b = {"Authorization": f"Bearer {reg_b.json()['access_token']}"}

            # Seed a ready lecture for User A and submit two quiz attempts (0% then 100%)
            lec_a = create_lecture(
                title="Operating Systems - Scheduling",
                original_filename="sched.mp3",
                file_path="",
                user_id=uid_a,
            )
            save_lecture_output(lec_a["id"], _sample_pack())
            update_job_status(lec_a["id"], "ready", 100)

            res_wrong = client.post(
                f"/lectures/{lec_a['id']}/quiz/submit",
                headers=headers_a,
                json={"answers": [0]},
            )
            assert res_wrong.status_code == 200
            assert res_wrong.json()["percentage"] == 0.0

            res_right = client.post(
                f"/lectures/{lec_a['id']}/quiz/submit",
                headers=headers_a,
                json={"answers": [3]},
            )
            assert res_right.status_code == 200
            assert res_right.json()["percentage"] == 100.0

            # 2. Quiz analytics widget aggregates strictly User A's attempts
            analytics_a = client.get("/dashboard/analytics", headers=headers_a)
            assert analytics_a.status_code == 200
            data_a = analytics_a.json()
            assert data_a["attempts_count"] == 2
            assert data_a["average_score"] == 50.0
            assert data_a["best_score"] == 100.0
            assert [a["percentage"] for a in data_a["attempts"]] == [0.0, 100.0]

            filtered_a = client.get(
                f"/dashboard/analytics?lecture_id={lec_a['id']}",
                headers=headers_a,
            )
            assert filtered_a.status_code == 200
            assert filtered_a.json()["attempts_count"] == 2

            # 3. Completed Topics auto-marked on quiz submit + manual CRUD
            topics_a = client.get("/dashboard/topics", headers=headers_a).json()
            assert topics_a["total"] == 1
            assert topics_a["completed_count"] == 1
            assert topics_a["topics"][0]["title"] == "Operating Systems - Scheduling"

            new_topic_res = client.post(
                "/dashboard/topics",
                headers=headers_a,
                json={"title": "Page Replacement Algorithms", "completed": False},
            )
            assert new_topic_res.status_code == 201
            topic_a_id = new_topic_res.json()["topic"]["id"]

            toggle_topic = client.patch(
                f"/dashboard/topics/{topic_a_id}",
                headers=headers_a,
                json={"completed": True},
            )
            assert toggle_topic.status_code == 200
            assert toggle_topic.json()["topic"]["completed"] is True

            # 4. Study To-Do & Short Notes CRUD + TXT export
            todo_res = client.post(
                "/dashboard/todos",
                headers=headers_a,
                json={"title": "Review Deadlock Conditions", "note": "4 Coffman rules"},
            )
            assert todo_res.status_code == 201
            todo_a_id = todo_res.json()["todo"]["id"]

            edit_todo = client.patch(
                f"/dashboard/todos/{todo_a_id}",
                headers=headers_a,
                json={"completed": True, "note": "Mutual exclusion + circular wait"},
            )
            assert edit_todo.status_code == 200
            assert edit_todo.json()["todo"]["completed"] is True
            assert "circular wait" in edit_todo.json()["todo"]["note"]

            export_res = client.get("/dashboard/todos/export", headers=headers_a)
            assert export_res.status_code == 200
            assert "[x] Review Deadlock Conditions" in export_res.text

            # 5. Strict User Isolation: User B cannot read or mutate User A's widget data
            analytics_b = client.get("/dashboard/analytics", headers=headers_b).json()
            assert analytics_b["attempts_count"] == 0
            assert analytics_b["attempts"] == []

            topics_b = client.get("/dashboard/topics", headers=headers_b).json()
            assert topics_b["total"] == 0
            assert topics_b["topics"] == []

            todos_b = client.get("/dashboard/todos", headers=headers_b).json()
            assert todos_b["todos"] == []

            assert (
                client.get(
                    f"/dashboard/analytics?lecture_id={lec_a['id']}",
                    headers=headers_b,
                ).status_code
                == 403
            )
            assert (
                client.patch(
                    f"/dashboard/topics/{topic_a_id}",
                    headers=headers_b,
                    json={"completed": False},
                ).status_code
                == 403
            )
            assert (
                client.delete(
                    f"/dashboard/topics/{topic_a_id}",
                    headers=headers_b,
                ).status_code
                == 403
            )
            assert (
                client.patch(
                    f"/dashboard/todos/{todo_a_id}",
                    headers=headers_b,
                    json={"title": "Hacked"},
                ).status_code
                == 403
            )
            assert (
                client.delete(
                    f"/dashboard/todos/{todo_a_id}",
                    headers=headers_b,
                ).status_code
                == 403
            )

            # User A deletes their own topic & todo cleanly
            assert (
                client.delete(f"/dashboard/topics/{topic_a_id}", headers=headers_a).status_code
                == 200
            )
            assert (
                client.delete(f"/dashboard/todos/{todo_a_id}", headers=headers_a).status_code
                == 200
            )
    finally:
        get_settings.cache_clear()
