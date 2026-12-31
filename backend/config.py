"""Configuration management for BlueprintQA backend."""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env from project root or backend directory
BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
load_dotenv(PROJECT_ROOT / ".env")
load_dotenv(BASE_DIR / ".env")


class Settings:
    """Application settings loaded from environment variables."""

    # VLM Provider ("gemini" or "groq")
    VLM_PROVIDER: str = os.getenv("VLM_PROVIDER", "gemini").lower()

    # Gemini
    GOOGLE_API_KEY: str = os.getenv("GOOGLE_API_KEY", "")
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

    # Groq
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
    GROQ_MODEL: str = os.getenv(
        "GROQ_MODEL", "qwen/qwen3.8-27b"
    )

    # Local Hugging Face Models
    CLIP_MODEL_NAME: str = os.getenv("CLIP_MODEL_NAME", "clip-ViT-B-32")
    ENABLE_VISUAL_CLIP: bool = (
        os.getenv("ENABLE_VISUAL_CLIP", "true").lower() == "true"
    )
    CROSS_ENCODER_MODEL_NAME: str = os.getenv(
        "CROSS_ENCODER_MODEL_NAME", "cross-encoder/ms-marco-MiniLM-L-6-v2"
    )
    ENABLE_CROSS_ENCODER: bool = (
        os.getenv("ENABLE_CROSS_ENCODER", "true").lower() == "true"
    )

    # Storage paths
    DATA_DIR: Path = Path(os.getenv("DATA_DIR", str(BASE_DIR / "data"))).resolve()
    PAGES_DIR: Path = DATA_DIR / "pages"
    INDEX_DIR: Path = DATA_DIR / "indexes"
    UPLOADS_DIR: Path = DATA_DIR / "uploads"

    # Ingestion & Retrieval parameters
    PDF_RENDER_DPI: int = int(os.getenv("PDF_RENDER_DPI", "150"))
    TOP_K_RETRIEVAL: int = int(os.getenv("TOP_K_RETRIEVAL", "5"))
    MAX_CRAG_RETRIES: int = int(os.getenv("MAX_CRAG_RETRIES", "2"))

    # Server
    BACKEND_HOST: str = os.getenv("BACKEND_HOST", "0.0.0.0")
    BACKEND_PORT: int = int(os.getenv("BACKEND_PORT", "8001"))
    CORS_ORIGINS: list[str] = [
        origin.strip()
        for origin in os.getenv(
            "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
        ).split(",")
        if origin.strip()
    ]

    def ensure_dirs(self) -> None:
        """Create required storage directories if they do not exist."""
        self.DATA_DIR.mkdir(parents=True, exist_ok=True)
        self.PAGES_DIR.mkdir(parents=True, exist_ok=True)
        self.INDEX_DIR.mkdir(parents=True, exist_ok=True)
        self.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_dirs()
