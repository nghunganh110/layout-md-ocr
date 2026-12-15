"""Application settings loaded from environment variables and `.env`."""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    host: str = Field(default="0.0.0.0", description="API server host")
    port: int = Field(default=8000, description="API server port")

    # OpenAI-compatible VLM endpoint configuration
    openai_api_key: str = Field(default="", description="OpenAI-compatible API key")
    openai_base_url: str = Field(
        default="http://localhost:11434/v1",
        description="OpenAI-compatible VLM base URL",
    )
    openai_api_model: str = Field(default="qwen2.5vl:7b", description="Default VLM model name")
    openai_proxy: str | None = Field(default=None, description="Optional HTTP/HTTPS proxy URL")

    # VLM runtime tuning & resilience
    vlm_timeout_seconds: float = Field(
        default=60.0, gt=0.0, description="Per-request timeout for VLM API calls (seconds)"
    )
    vlm_max_retries: int = Field(
        default=3, ge=0, description="Max retries for transient 429/5xx/network VLM errors"
    )
    vlm_retry_base_delay: float = Field(
        default=0.5, ge=0.0, description="Initial exponential backoff delay (seconds)"
    )
    vlm_retry_max_delay: float = Field(
        default=10.0, ge=0.0, description="Maximum exponential backoff delay (seconds)"
    )
    vlm_temperature: float = Field(
        default=0.0, ge=0.0, le=2.0, description="Sampling temperature for VLM calls"
    )
    vlm_max_tokens: int = Field(
        default=4096, gt=0, description="Max completion tokens per VLM call"
    )
    max_vlm_concurrency: int = Field(
        default=8, ge=1, description="Maximum concurrent VLM requests across blocks/pages"
    )

    # YOLOv8 DocLayNet layout segmentator configuration
    segmentator_repo: str = Field(
        default="DILHTWD/documentlayoutsegmentation_YOLOv8_ondoclaynet",
        description="Hugging Face repo hosting YOLOv8 DocLayNet weights",
    )
    segmentator_filename: str = Field(
        default="yolov8x-doclaynet-epoch64-imgsz640-initiallr1e-4-finallr1e-5.pt",
        description="YOLO weight filename inside the Hugging Face repo",
    )
    segmentator_models_dir: str = Field(
        default="models",
        description="Local directory for cached layout model weights",
    )
    segmentator_conf: float = Field(
        default=0.25, ge=0.0, le=1.0, description="YOLO confidence threshold"
    )
    segmentator_iou: float = Field(
        default=0.45, ge=0.0, le=1.0, description="YOLO / post-NMS IoU suppression threshold"
    )
    segmentator_preload: bool = Field(
        default=True, description="Preload YOLO weights during FastAPI lifespan startup"
    )

    # CORS configuration
    cors_allow_origins: str = Field(
        default="*",
        description="Comma-separated list of allowed CORS origins (e.g. 'http://localhost:3000')",
    )
    cors_allow_credentials: bool = Field(
        default=False,
        description="Whether to allow credentials in CORS responses (ignored when origins='*')",
    )

    # Upload & PDF processing limits
    max_image_size_mb: int = Field(default=25, ge=1, description="Max image upload size in MB")
    max_pdf_size_mb: int = Field(default=50, ge=1, description="Max PDF upload size in MB")
    max_pdf_pages: int = Field(default=20, ge=1, description="Max number of PDF pages per request")
    pdf_dpi: int = Field(default=150, ge=72, le=300, description="Default PDF rendering DPI")
    max_page_concurrency: int = Field(
        default=4, ge=1, description="Max concurrent PDF pages processed in parallel"
    )

    # Observability
    log_level: str = Field(default="INFO", description="Logging level (DEBUG, INFO, WARNING, ERROR)")
    log_json: bool = Field(default=True, description="Emit structured JSON log lines")

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="allow",
    )

    def get_cors_origins(self) -> list[str]:
        raw = self.cors_allow_origins.strip()
        if not raw or raw == "*":
            return ["*"]
        return [origin.strip() for origin in raw.split(",") if origin.strip()]


settings = Settings()
