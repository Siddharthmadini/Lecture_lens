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

## Production Deployment Guide (Render)

LectureLens includes a Render Blueprint (`render.yaml`) and backend container definition (`Dockerfile`) configured exclusively for Render (`Web Service` + `Static Site` + `Persistent Disk`).

### 1. Deploy via Render Blueprint (`render.yaml`)
1. Push the repository root (`lecturelens/`) containing `render.yaml`, `Dockerfile`, and `frontend/` to GitHub.
2. In Render Dashboard, select **New +** -> **Blueprint** and connect your GitHub repository.
3. Render provisions two services:
   - **`lecturelens-api`** (`Web Service`, Docker runtime, `Dockerfile`, Persistent Disk `/var/data/lecturelens`, Health Check `/health`)
   - **`lecturelens-web`** (`Static Site`, `rootDir: frontend`, `npm ci && npm run build`, publish dir `dist`, SPA rewrite `/* -> /index.html`, auto-injected `VITE_API_URL`)
4. Enter the prompted `sync: false` secrets on **`lecturelens-api`**:
   - `GEMINI_API_KEY`
   - `GROQ_API_KEY`
   - `CORS_ORIGINS`: set to your deployed static site origin (e.g. `https://lecturelens-web.onrender.com`)

> Note: Render Persistent Disks require a paid Web Service plan (`starter` or higher). Free Render Web Services use ephemeral storage, so SQLite and FAISS indexes would reset on restart without a mounted disk.

### 2. Backend Web Service (`lecturelens-api`) Settings
- **Runtime:** Docker (`./Dockerfile`, context `.`) — bundles Python 3.12, `ffmpeg`, `ffprobe`, and DejaVu fonts
- **Start Command:** `uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1`
  - **Single worker (`--workers 1`) is mandatory** so SQLite WAL writes, background pipeline tasks, and local FAISS indexes remain consistent in-process.
- **Persistent Disk Mount:** `/var/data/lecturelens` (`10 GB`+)
- **Health Check Path:** `/health`
- **Environment Variables:**
  ```dotenv
  DATA_DIR=/var/data/lecturelens
  AUTH_REQUIRED=true
  CORS_ORIGINS=https://lecturelens-web.onrender.com
  MAX_UPLOAD_MB=500
  CHUNK_MINUTES=12
  DEFAULT_STT_ENGINE=groq_whisper
  GEMINI_API_KEY=<your-google-ai-studio-key>
  GROQ_API_KEY=<your-groq-api-key>
  ```

### 3. Frontend Static Site (`lecturelens-web`) Settings
- **Root Directory:** `frontend`
- **Build Command:** `npm ci && npm run build`
- **Publish Directory:** `dist`
- **Rewrite / Redirect Rule:** Source `/*` -> Destination `/index.html` -> Action `Rewrite` (status `200`, prevents 404s on SPA refreshes)
- **Environment Variables:**
  ```dotenv
  VITE_API_URL=https://lecturelens-api.onrender.com
  ```
  (Set before build so Vite embeds the HTTPS backend URL into `dist/` with no `localhost` fallback.)

### 4. Post-Deploy Smoke-Test Checklist
- [ ] `GET https://<backend>.onrender.com/health` returns `200` with `"database": "ok"` and `"journal_mode": "wal"`.
- [ ] Register User A on `https://<frontend>.onrender.com`, sign out, register User B, and verify User B's Dashboard does not see User A's lectures.
- [ ] Sign back in as User A, upload a media file or submit a lecture URL, and confirm live 6-stage polling reaches `Ready`.
- [ ] Verify Overview, Study Notes, 2M/5M/10M Exam Questions (>=5 each), Interactive Quiz (>=10 MCQs), RAG Doubt Chat (`[MM:SS - MM:SS]` citations), and PDF/TXT/Audio exports all succeed.
