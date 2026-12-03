import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _read_env_file() -> dict[str, str]:
    """Read simple KEY=value entries without requiring a settings package."""
    path = ROOT / ".env"
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip("'").strip('"')
    return values


@dataclass(frozen=True)
class Settings:
    model_path: str = "models/best.pt"
    confidence_threshold: float = 0.35
    max_upload_mb: int = 12
    image_size: int = 960

    @property
    def resolved_model_path(self) -> Path:
        path = Path(self.model_path).expanduser()
        return path if path.is_absolute() else ROOT / path


@lru_cache
def get_settings() -> Settings:
    file_values = _read_env_file()

    def value(name: str, default: str) -> str:
        return os.environ.get(name, file_values.get(name, default))

    return Settings(
        model_path=value("MODEL_PATH", "models/best.pt"),
        confidence_threshold=float(value("CONFIDENCE_THRESHOLD", "0.35")),
        max_upload_mb=int(value("MAX_UPLOAD_MB", "12")),
        image_size=int(value("IMAGE_SIZE", "960")),
    )
