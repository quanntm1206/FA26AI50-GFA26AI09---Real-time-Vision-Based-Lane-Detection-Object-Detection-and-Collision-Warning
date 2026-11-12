"""Gateway settings, all from the environment (B1/B5 boundaries: hosts, paths, limits are never source literals)."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PRODUCT_ROOT = Path(os.environ.get("PRODUCT_ROOT") or Path(__file__).resolve().parents[2])


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=None, extra="ignore")

    database_url: str = f"sqlite:///{(PRODUCT_ROOT / 'gateway.db').as_posix()}"
    inference_url: str = "http://localhost:9000"
    inference_timeout_s: float = 30.0  # one frame
    job_timeout_s: float = 3600.0  # one whole video
    progress_poll_s: float = 1.0
    shared_dir: Path = PRODUCT_ROOT / "shared"  # volume shared with the inference service (same path in both)
    max_image_mb: float = 10.0
    max_video_mb: float = 500.0
    max_queue: int = 8  # queued jobs beyond this -> 503 + Retry-After
    job_workers: int = 1
    retry_after_s: int = 30
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000"
    history_max: int = 500
    frames_page_max: int = 1000

    @property
    def cors_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
