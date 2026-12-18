"""Environment-driven configuration for the Food Recognition & Calorie Estimation app."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _default_base_dir() -> Path:
    return Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class AppConfig:
    """Central configuration loaded from environment variables with sensible defaults."""

    base_dir: Path
    data_dir: Path
    model_dir: Path
    nutrition_csv: Path
    density_csv: Path
    db_path: Path
    classifier_path: Path
    class_names_path: Path
    portion_model_path: Path
    max_upload_mb: int
    confidence_threshold: float
    segmentation_backend: str
    depth_backend: str
    portion_mode: str
    default_plate_cm: float
    host: str
    port: int

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @classmethod
    def from_env(cls, base_dir: Path | None = None) -> "AppConfig":
        """Build an AppConfig instance from environment variables."""
        root = Path(os.getenv("FOOD_APP_BASE_DIR", base_dir or _default_base_dir())).resolve()
        model_dir = Path(os.getenv("FOOD_APP_MODEL_DIR", root / "model")).resolve()
        return cls(
            base_dir=root,
            data_dir=Path(os.getenv("FOOD_APP_DATA_DIR", root / "data")).resolve(),
            model_dir=model_dir,
            nutrition_csv=Path(
                os.getenv("FOOD_APP_NUTRITION_CSV", root / "nutrition" / "nutrition_per_100g.csv")
            ).resolve(),
            density_csv=Path(
                os.getenv("FOOD_APP_DENSITY_CSV", root / "nutrition" / "food_density.csv")
            ).resolve(),
            db_path=Path(os.getenv("FOOD_APP_DB_PATH", root / "food_log.db")).resolve(),
            classifier_path=Path(
                os.getenv("FOOD_APP_CLASSIFIER_PATH", model_dir / "food101_efficientnetb0.keras")
            ).resolve(),
            class_names_path=Path(
                os.getenv("FOOD_APP_CLASS_NAMES_PATH", model_dir / "class_names.json")
            ).resolve(),
            portion_model_path=Path(
                os.getenv("FOOD_APP_PORTION_MODEL_PATH", model_dir / "portion_head.pt")
            ).resolve(),
            max_upload_mb=int(os.getenv("FOOD_APP_MAX_UPLOAD_MB", "10")),
            confidence_threshold=float(os.getenv("FOOD_APP_CONFIDENCE_THRESHOLD", "0.5")),
            segmentation_backend=os.getenv("FOOD_APP_SEGMENTATION_BACKEND", "yolov8").lower(),
            depth_backend=os.getenv("FOOD_APP_DEPTH_BACKEND", "depth_anything").lower(),
            portion_mode=os.getenv("FOOD_APP_PORTION_MODE", "auto").lower(),
            default_plate_cm=float(os.getenv("FOOD_APP_DEFAULT_PLATE_CM", "26.0")),
            host=os.getenv("FOOD_APP_HOST", "127.0.0.1"),
            port=int(os.getenv("FOOD_APP_PORT", "5000")),
        )
