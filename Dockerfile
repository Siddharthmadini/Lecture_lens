FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DATA_DIR=/var/data/lecturelens

WORKDIR /app

# Install FFmpeg/FFprobe (media extraction & chunking) and DejaVu fonts (Unicode PDF export)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    fonts-dejavu-core \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --upgrade pip && pip install --no-cache-dir -r requirements.txt

COPY .env.example ./
COPY app ./app

# Ensure local fallback directory exists before persistent disk mount
RUN mkdir -p /var/data/lecturelens/uploads /var/data/lecturelens/audio /var/data/lecturelens/faiss_indexes

EXPOSE 8000

# Single worker is mandatory for SQLite WAL locks, BackgroundTasks, and local FAISS indexes
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
