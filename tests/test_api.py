"""Integration tests for Flask REST API endpoints using a lightweight fake pipeline."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from PIL import Image

from app import create_app
from src.config import AppConfig
from src.nutrition import NutritionCatalog


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class _StubClassifier:
    is_ready = True
    open_vocab_ready = False
    trained_food_head_ready = False
    class_names = ["pizza", "samosa", "caesar_salad"]


class _StubPortionMLP:
    is_ready = False


class _StubPipeline:
    def __init__(self, cfg: AppConfig) -> None:
        self.config = cfg
        self.catalog = NutritionCatalog(cfg.nutrition_csv, cfg.density_csv)
        self.classifier = _StubClassifier()
        self.portion_mlp = _StubPortionMLP()

    def predict_food(self, image: Image.Image, top_k: int = 3) -> dict:
        self.last_image_size = image.size
        return {
            "predictions": [
                {"food": "pizza", "display_name": "Pizza", "confidence": 0.87},
                {"food": "garlic_bread", "display_name": "Garlic Bread", "confidence": 0.08},
                {"food": "bruschetta", "display_name": "Bruschetta", "confidence": 0.05},
            ],
            "low_confidence": False,
            "confidence_threshold": self.config.confidence_threshold,
        }

    def estimate_portion(
        self,
        image: Image.Image,
        selection_polygons: list[list[tuple[float, float]]] | None = None,
    ) -> dict:
        self.last_selection_polygons = selection_polygons
        nutr = self.catalog.calculate("pizza", 220.3, 180.0, 260.0, confidence=0.87)
        return {
            "items": [
                {
                    "item_index": 0,
                    "food": "pizza",
                    "display_name": "Pizza",
                    "confidence": 0.87,
                    "low_confidence": False,
                    "top_predictions": self.predict_food(image)["predictions"],
                    "grams": 220.3,
                    "grams_low": 180.0,
                    "grams_high": 260.0,
                    "calibrated": True,
                    "portion_confidence": "high",
                    "portion_method": "geometric",
                    "area_cm2": 180.0,
                    "estimated_height_cm": 1.8,
                    "volume_cm3": 324.0,
                    "density_g_per_cm3": 0.68,
                    "mask_overlay": "data:image/png;base64,iVBORw0KGgo=",
                    "nutrition": nutr,
                }
            ],
            "combined_mask_overlay": "data:image/png;base64,iVBORw0KGgo=",
            "calibration": {
                "calibrated": True,
                "px_per_cm": 15.2,
                "reference_type": "credit_card",
                "confidence_label": "high",
                "notes": "Test calibration",
            },
            "estimated": True,
        }


@pytest.fixture
def client(tmp_path: Path):
    cfg = AppConfig(
        base_dir=PROJECT_ROOT,
        data_dir=PROJECT_ROOT / "data",
        model_dir=PROJECT_ROOT / "model",
        nutrition_csv=PROJECT_ROOT / "nutrition" / "nutrition_per_100g.csv",
        density_csv=PROJECT_ROOT / "nutrition" / "food_density.csv",
        db_path=tmp_path / "api_test.db",
        classifier_path=PROJECT_ROOT / "model" / "food101_efficientnetb0.keras",
        class_names_path=PROJECT_ROOT / "model" / "class_names.json",
        portion_model_path=PROJECT_ROOT / "model" / "portion_head.pt",
        max_upload_mb=2,
        confidence_threshold=0.5,
        segmentation_backend="grabcut",
        depth_backend="heuristic",
        portion_mode="geometric",
        default_plate_cm=26.0,
        host="127.0.0.1",
        port=5000,
    )
    app = create_app(config=cfg, pipeline=_StubPipeline(cfg))
    app.config["TESTING"] = True
    return app.test_client()


def _make_png_bytes() -> io.BytesIO:
    buf = io.BytesIO()
    Image.new("RGB", (200, 200), color=(210, 120, 80)).save(buf, format="PNG")
    buf.seek(0)
    return buf


def test_health_and_classes(client) -> None:
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.get_json()["num_nutrition_classes"] == 103
    assert r_health.get_json()["trained_food_head_ready"] is False

    r_cls = client.get("/api/classes")
    assert r_cls.status_code == 200
    classes = r_cls.get_json()["classes"]
    assert len(classes) > 101
    assert any(item["class_name"] == "jalebi" for item in classes)
    assert all(item["density_g_per_cm3"] > 0 for item in classes)
    assert all(item["density_profile"] for item in classes)


def test_predict_and_estimate_portion(client) -> None:
    r_pred = client.post(
        "/api/predict",
        data={"image": (_make_png_bytes(), "meal.png")},
        content_type="multipart/form-data",
    )
    assert r_pred.status_code == 200
    assert r_pred.get_json()["predictions"][0]["food"] == "pizza"

    r_est = client.post(
        "/api/estimate_portion",
        data={"image": (_make_png_bytes(), "meal.png")},
        content_type="multipart/form-data",
    )
    assert r_est.status_code == 200
    body = r_est.get_json()
    assert body["items"][0]["grams"] == 220.3
    assert body["items"][0]["calibrated"] is True


def test_manual_selection_is_validated_and_passed_to_pipeline(client) -> None:
    dense_outline = [[0.1 + 0.8 * idx / 299, 0.1] for idx in range(300)]
    dense_outline.extend([[0.9, 0.9], [0.1, 0.9]])
    response = client.post(
        "/api/estimate_portion",
        data={
            "image": (_make_png_bytes(), "meal.png"),
            "selection": json.dumps(
                [
                    dense_outline,
                    [[0.2, 0.2], [0.4, 0.2], [0.4, 0.4], [0.2, 0.4]],
                ]
            ),
        },
        content_type="multipart/form-data",
    )

    assert response.status_code == 200
    pipeline = client.application.config["PIPELINE"]
    assert len(pipeline.last_selection_polygons) == 2
    assert len(pipeline.last_selection_polygons[0]) == 302
    assert pipeline.last_selection_polygons[1] == [
        (0.2, 0.2),
        (0.4, 0.2),
        (0.4, 0.4),
        (0.2, 0.4),
    ]

    invalid = client.post(
        "/api/estimate_portion",
        data={
            "image": (_make_png_bytes(), "meal.png"),
            "selection": "[[[2,0],[0,1],[1,1]]]",
        },
        content_type="multipart/form-data",
    )
    assert invalid.status_code == 400


def test_indian_food_calculation_reports_nearest_profile(client) -> None:
    response = client.post("/api/calculate", json={"food": "jalebi", "grams": 100})

    assert response.status_code == 200
    assert response.get_json()["nutrition_match"]["food"] == "churros"


def test_upload_validation_errors(client) -> None:
    r_missing = client.post("/api/predict")
    assert r_missing.status_code == 400

    r_bad_ext = client.post(
        "/api/predict",
        data={"image": (io.BytesIO(b"hello"), "notes.txt")},
        content_type="multipart/form-data",
    )
    assert r_bad_ext.status_code == 400


def test_calculate_log_history_summary_delete(client) -> None:
    r_calc = client.post("/api/calculate", json={"food": "samosa", "grams": 150})
    assert r_calc.status_code == 200
    nutr = r_calc.get_json()
    assert nutr["kcal"] == 393.0
    assert nutr["estimated"] is True

    r_log = client.post(
        "/api/log",
        json={
            "food": "samosa",
            "grams": 150,
            "nutrition": {"kcal": 0, "carbs_g": 0, "protein_g": 0, "fat_g": 0},
            "confidence": 0.9,
            "calibrated": True,
            "measurement_source": "measured",
            "timestamp": "2026-12-15T13:00:00",
        },
    )
    assert r_log.status_code == 201
    logged = r_log.get_json()["entry"]
    entry_id = logged["id"]
    assert logged["kcal"] == nutr["kcal"]
    assert logged["measurement_source"] == "measured"

    r_hist = client.get("/api/history?date=2026-12-15")
    assert r_hist.status_code == 200
    assert len(r_hist.get_json()["entries"]) == 1
    assert r_hist.get_json()["entries"][0]["measurement_source"] == "measured"

    r_sum = client.get("/api/summary?date=2026-12-15")
    assert r_sum.status_code == 200
    assert r_sum.get_json()["totals"]["kcal"] == 393.0

    r_del = client.delete(f"/api/log/{entry_id}")
    assert r_del.status_code == 200
    assert client.get("/api/history?date=2026-12-15").get_json()["entries"] == []


def test_api_input_validation_and_exif_transpose(client, tmp_path: Path) -> None:
    # Non-scalar grams should return 400 (not 500 TypeError)
    r_type = client.post("/api/calculate", json={"food": "pizza", "grams": [100]})
    assert r_type.status_code == 400

    # NaN / negative values should return 400
    r_nan = client.post("/api/calculate", json={"food": "pizza", "grams": "nan"})
    assert r_nan.status_code == 400
    r_bad_conf = client.post(
        "/api/calculate",
        json={"food": "pizza", "grams": 100, "confidence": 2},
    )
    assert r_bad_conf.status_code == 400
    r_log_nan = client.post(
        "/api/log",
        json={"food": "pizza", "grams": "nan"},
    )
    assert r_log_nan.status_code == 400

    # String "false" for calibrated must store False
    r_cal_str = client.post(
        "/api/log",
        json={"food": "pizza", "grams": 100, "calibrated": "false", "timestamp": "2026-12-15T12:00:00"},
    )
    assert r_cal_str.status_code == 201
    assert r_cal_str.get_json()["entry"]["calibrated"] is False

    # EXIF orientation 6 (90 deg CW rotation) on a 40x20 image should transpose to 20x40
    exif = Image.Exif()
    exif[274] = 6  # Orientation = Rotate 90 CW
    buf = io.BytesIO()
    Image.new("RGB", (40, 20), color=(100, 150, 200)).save(buf, format="JPEG", exif=exif.tobytes())
    buf.seek(0)
    r_exif = client.post(
        "/api/predict",
        data={"image": (buf, "rotated.jpg")},
        content_type="multipart/form-data",
    )
    assert r_exif.status_code == 200
    assert client.application.config["PIPELINE"].last_image_size == (20, 40)


def test_class_names_roundtrip(tmp_path: Path) -> None:
    from src.data_utils import load_class_names, save_class_names

    out = tmp_path / "class_names.json"
    save_class_names(["pizza", "ramen"], out)
    assert load_class_names(out) == ["pizza", "ramen"]
