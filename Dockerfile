FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    TOKENIZERS_PARALLELISM=false \
    RAG_LIGHTWEIGHT_EMBEDDINGS=true \
    DATA_DIR=/tmp/lecturelens

WORKDIR /app

# Install FFmpeg/FFprobe (media extraction & chunking) and DejaVu fonts (Unicode PDF export)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    fonts-dejavu-core \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
# Install slim CPU-only PyTorch wheel before sentence-transformers to avoid ~2GB CUDA wheels
RUN pip install --upgrade pip && \
    pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch && \
    pip install --no-cache-dir -r requirements.txt

COPY .env.example ./
COPY app ./app

RUN mkdir -p /tmp/lecturelens/uploads /tmp/lecturelens/audio /tmp/lecturelens/faiss_indexes

EXPOSE 8000

# Single worker keeps SQLite WAL locks, BackgroundTasks, and local FAISS indexes consistent
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
