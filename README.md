# LectureLens

LectureLens converts recorded lecture audio and video into timestamped transcripts, structured study notes, exam prep questions (2M / 5M / 10M), interactive MCQ quizzes, downloadable PDF/TXT/audio summaries, and a per-lecture grounded Q&A assistant.

> **AI Content Notice:** AI-generated transcripts, summaries, study notes, exam answers, and quiz explanations may contain errors and should always be reviewed against official course materials.

---

## Architecture Overview

- **Backend:** Python 3.12, FastAPI, Uvicorn, Pydantic v2, SQLite (`WAL` mode), `bcrypt` + revocable bearer sessions
- **Media Processing:** FFmpeg & FFprobe (local file uploads up to 500 MB, mono 16kHz 48kbps MP3 extraction, overlapping 12-minute chunking, and temp file cleanup)
- **Speech-to-Text:** Groq Whisper (`whisper-large-v3-turbo`) with hallucination filtering, chunk stitching, and pluggable local Indic ASR hooks (`shruti`, `indic_conformer`)
- **Generation:** Google Gemini (`gemini-3.5-flash-lite`) structured output with automatic Groq (`openai/gpt-oss-20b`) fallback and Map-Reduce chunking for long lectures (>6,000 words)
- **RAG Q&A:** `sentence-transformers` (`all-MiniLM-L6-v2`) + isolated per-lecture FAISS indexes (`data/faiss_indexes/{lecture_id}`) with `[MM:SS - MM:SS]` citations
- **Exports:** `fpdf2` PDF, UTF-8 TXT, and `edge-tts` MP3 audio summaries
- **Frontend:** React + TypeScript + Vite + Tailwind CSS (`frontend/`) with Auth, Dashboard, Real Upload Progress, Review/Edit mode, and Profile/Settings

---

## Prerequisites

### 1. Python 3.12
Verify Python 3.12 is available:
```bash
python --version
```

### 2. FFmpeg & FFprobe (Required)
LectureLens invokes `ffmpeg` and `ffprobe` for audio extraction, duration probing, and chunking.

- **Windows (WinGet):**
  ```powershell
  winget install --id Gyan.FFmpeg -e
  ```
- **macOS (Homebrew):**
  ```bash
  brew install ffmpeg
  ```
- **Ubuntu / Debian:**
  ```bash
  sudo apt update && sudo apt install -y ffmpeg
  ```

Verify both binaries are accessible:
```bash
ffmpeg -version
ffprobe -version
```

### 3. Node.js 20+ (for React Frontend)
Verify Node.js and npm are installed:
```bash
node --version
npm --version
```

---

## Setup Instructions

1. **Navigate to the project directory:**
   ```bash
   cd lecturelens
   ```

2. **Create and activate a Python virtual environment & install backend dependencies:**
   - Windows PowerShell:
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     pip install -r requirements.txt
     ```
   - macOS / Linux:
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     pip install -r requirements.txt
     ```

3. **Install frontend dependencies:**
   ```bash
   cd frontend
   npm install
   cd ..
   ```

4. **Configure environment variables:**
   Copy `.env.example` to `.env` and add your API keys:
   - Windows PowerShell:
     ```powershell
     Copy-Item .env.example .env
     ```
   - macOS / Linux:
     ```bash
     cp .env.example .env
     ```
   Required & recommended keys in `.env`:
   ```dotenv
   GEMINI_API_KEY=your_gemini_api_key
   GROQ_API_KEY=your_groq_api_key
   DEFAULT_STT_ENGINE=groq_whisper
   MAX_UPLOAD_MB=500
   CHUNK_MINUTES=12
   AUTH_REQUIRED=true
   CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173
   ```

---

## Running the Application

Run the FastAPI backend and React frontend in two terminals from inside `lecturelens/`:

### Terminal 1 — FastAPI Backend
```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```
API docs are available at `http://127.0.0.1:8000/docs`.

### Terminal 2 — React + Vite Frontend
```bash
cd frontend; npm run dev
```
Open `http://localhost:5173` in your browser. (Set `VITE_API_URL` in `frontend/.env` if the backend runs on a different host/port; see `frontend/.env.example`.)

---

## Running Tests & Frontend Build

Run the backend test suite inside `lecturelens/`:
```bash
pytest -v
```

Verify the React TypeScript production build inside `lecturelens/frontend/`:
```bash
npm run build
```

---

## Production Deployment Guide

### 1. Required Production Environment Variables
Configure these in your backend `.env` or host secret manager:
```dotenv
GEMINI_API_KEY=<your-google-ai-studio-key>
GROQ_API_KEY=<your-groq-api-key>
DEFAULT_STT_ENGINE=groq_whisper
MAX_UPLOAD_MB=500
CHUNK_MINUTES=12
AUTH_REQUIRED=true
CORS_ORIGINS=https://your-frontend-domain.com
DATA_DIR=/var/lib/lecturelens/data
```
- Set `AUTH_REQUIRED=true` in production so all lecture uploads, history, study outputs, exports, and RAG queries require an authenticated user session.
- Set `CORS_ORIGINS` to a comma-separated list of your exact production frontend origins (no wildcards).
- In `frontend/.env.production` (or build environment), set:
  ```dotenv
  VITE_API_URL=https://api.your-domain.com
  ```

### 2. Database & Persistent Storage Setup
- Mount a **persistent disk/volume** at `DATA_DIR` (e.g., `/var/lib/lecturelens/data`) containing:
  - `lecturelens.db` (SQLite with `PRAGMA journal_mode=WAL` enabled automatically on startup)
  - `faiss_indexes/{lecture_id}/` (per-lecture FAISS vector indexes and chunk metadata)
  - `uploads/` and `audio/` (ephemeral scratch space; raw videos and temp chunks are deleted immediately after transcription)
- **Important for SQLite WAL:** Run a **single** FastAPI worker process (or use external Postgres if scaling horizontally across multiple nodes) because SQLite WAL locks are local to a single host filesystem.
- Ensure `ffmpeg` and `ffprobe` are installed on the container/server image (`apt-get install -y ffmpeg`).

### 3. Production Build & Start Commands
- **Backend (inside `lecturelens/`):**
  ```bash
  uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
  ```
- **Frontend (inside `lecturelens/frontend/`):**
  ```bash
  npm ci
  npm run build
  ```
  Serve the generated `frontend/dist/` folder via Nginx, Caddy, Cloudflare Pages, or Vercel, and terminate HTTPS/TLS at your reverse proxy or load balancer.

### 4. Production Hosting Checklist
- [ ] HTTPS enabled on both frontend and backend origins (`VITE_API_URL` uses `https://`).
- [ ] `AUTH_REQUIRED=true` and `CORS_ORIGINS` locked to the deployed frontend domain.
- [ ] `GEMINI_API_KEY` and `GROQ_API_KEY` stored as platform secrets (never committed to Git).
- [ ] Reverse proxy upload limit (`client_max_body_size` in Nginx) set to at least `500M` to match `MAX_UPLOAD_MB=500`.
- [ ] Proxy read timeout set to `>= 120s` for large file uploads and audio summary generation.
- [ ] Persistent volume mounted for `DATA_DIR` with regular backups of `lecturelens.db` and `faiss_indexes/`.
- [ ] Health probe configured against `GET /health` (expects HTTP `200` and `"database": "ok"`).
