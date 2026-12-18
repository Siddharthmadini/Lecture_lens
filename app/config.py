"""Application configuration for LectureLens using pydantic-settings."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Typed application settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "LectureLens"
    gemini_api_key: str = ""
    groq_api_key: str = ""
    default_stt_engine: str = "groq_whisper"
    max_upload_mb: int = Field(default=500, gt=0)
    chunk_minutes: int = Field(default=12, gt=0)
    auth_required: bool = True
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    session_ttl_hours: int = Field(default=168, gt=0)
    rag_lightweight_embeddings: bool = False
    database_url: str = ""

    data_dir: Path = BASE_DIR / "data"
    uploads_dir: Path | None = None
    audio_dir: Path | None = None
    faiss_indexes_dir: Path | None = None
    db_path: Path | None = None

    @model_validator(mode="after")
    def _resolve_paths(self) -> "Settings":
        """Derive storage sub-paths from data_dir and create directories."""
        if self.uploads_dir is None:
            self.uploads_dir = self.data_dir / "uploads"
        if self.audio_dir is None:
            self.audio_dir = self.data_dir / "audio"
        if self.faiss_indexes_dir is None:
            self.faiss_indexes_dir = self.data_dir / "faiss_indexes"
        if self.db_path is None:
            self.db_path = self.data_dir / "lecturelens.db"
        self.ensure_data_dirs()
        return self

    def ensure_data_dirs(self) -> None:
        """Create data/ and its subdirectories if they do not exist."""
        for directory in (
            self.data_dir,
            self.uploads_dir,
            self.audio_dir,
            self.faiss_indexes_dir,
        ):
            if directory is not None:
                directory.mkdir(parents=True, exist_ok=True)

    def parsed_cors_origins(self) -> list[str]:
        """Parse comma-separated CORS_ORIGINS, normalizing Render hosts and trailing slashes."""
        origins: list[str] = []
        for raw in self.cors_origins.split(","):
            item = raw.strip().rstrip("/")
            if not item:
                continue
            if item != "*" and not item.startswith(("http://", "https://")):
                item = f"https://{item}"
            if item not in origins:
                origins.append(item)
        return origins or ["http://localhost:5173", "http://127.0.0.1:5173"]

    def resolved_database_url(self) -> str:
        """Return normalized PostgreSQL DATABASE_URL if configured, else empty string."""
        raw = self.database_url.strip().strip('"').strip("'")
        if raw.startswith("postgres://"):
            return "postgresql://" + raw[len("postgres://") :]
        return raw


@lru_cache
def get_settings() -> Settings:
    """Return the cached application Settings instance."""
    return Settings()


settings = get_settings()
