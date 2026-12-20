from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from src.calibrate import CalibrationResult
from src.depth import DepthStats
from src.nutrition import NutritionCatalog
from src.portion import InferencePipeline, NonFinitePortionPrediction
from src.segment import SegmentedRegion


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class _Classifier:
    class_names = ["pizza"]

    def predict_topk(self, _image, k=3):
        return (
            [{"food": "pizza", "display_name": "Pizza", "confidence": 0.91}],
            np.ones(1280, dtype=np.float32),
        )


class _Segmenter:
    def __init__(self) -> None:
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[20:40, 30:80] = 1
        self.region = SegmentedRegion(
            mask=mask,
            bbox=(30, 20, 80, 40),
            area_px=9999,
            crop=Image.new("RGB", (50, 20), color=(200, 80, 40)),
            method="test",
        )

    def segment(self, _image):
        return [self.region]


class _DepthEstimator:
    def estimate_depth_map(self, image):
        return np.full((image.height, image.width), 0.5, dtype=np.float32), "test_depth"

    def compute_food_height_stats(self, **_kwargs):
        return DepthStats(0.2, 0.3, 0.05, 2.4, "test_depth")


class _PortionHead:
    is_ready = True
    preferred_mode = "learned"
    residual_rel_std = 0.30

    def predict_grams(self, *_args):
        return 273.0


class _NonFinitePortionHead(_PortionHead):
    def __init__(self, error_type: type[RuntimeError], message: str) -> None:
        self.error_type = error_type
        self.message = message

    def predict_grams(self, *_args):
        raise self.error_type(self.message)


def _pipeline(mode: str) -> InferencePipeline:
    pipeline = object.__new__(InferencePipeline)
    pipeline.config = SimpleNamespace(
        confidence_threshold=0.5,
        portion_mode=mode,
        default_plate_cm=26.0,
    )
    pipeline.catalog = NutritionCatalog(
        PROJECT_ROOT / "nutrition" / "nutrition_per_100g.csv",
        PROJECT_ROOT / "nutrition" / "food_density.csv",
    )
    pipeline.classifier = _Classifier()
    pipeline.segmenter = _Segmenter()
    pipeline.depth_estimator = _DepthEstimator()
    pipeline.portion_mlp = _PortionHead()
    pipeline._class_to_idx = {"pizza": 0}
    return pipeline


def _fixed_calibration(*_args, **_kwargs):
    return CalibrationResult(
        px_per_cm=2.0,
        calibrated=True,
        reference_type="credit_card",
        confidence_label="high",
        reference_px_size=17.12,
        notes="Test scale",
    )


def test_learned_weight_volume_height_and_nutrition_are_consistent(monkeypatch) -> None:
    monkeypatch.setattr("src.portion.calibrate_scale", _fixed_calibration)
    image = Image.new("RGB", (100, 100), color=(100, 100, 100))

    result = _pipeline("auto").estimate_portion(image)
    item = result["items"][0]
    density = item["density_g_per_cm3"]
    catalog = _pipeline("auto").catalog

    assert item["area_px"] == 1000
    assert item["area_cm2"] == pytest.approx(250.0)
    assert item["grams"] == 273.0
    assert item["volume_cm3"] * density == pytest.approx(item["grams"], abs=0.0001)
    assert item["area_cm2"] * item["estimated_height_cm"] == pytest.approx(
        item["volume_cm3"], abs=0.0001
    )
    assert item["volume_range_cm3"][0] == pytest.approx(item["grams_low"] / density, abs=0.0001)
    assert item["volume_range_cm3"][1] == pytest.approx(item["grams_high"] / density, abs=0.0001)
    expected_nutrition = catalog.calculate(
        "pizza",
        item["grams"],
        item["grams_low"],
        item["grams_high"],
        confidence=item["confidence"],
    )
    assert item["nutrition"] == expected_nutrition


def test_geometric_mode_uses_mask_area_times_height_without_hidden_factor(monkeypatch) -> None:
    monkeypatch.setattr("src.portion.calibrate_scale", _fixed_calibration)
    image = Image.new("RGB", (100, 100), color=(100, 100, 100))

    item = _pipeline("geometric").estimate_portion(image)["items"][0]
    expected_volume = item["area_cm2"] * 2.4
    expected_weight = expected_volume * item["density_g_per_cm3"]

    assert item["geometric_volume_cm3"] == pytest.approx(expected_volume)
    assert item["grams_geometric"] == pytest.approx(expected_weight, abs=0.1)
    assert item["grams"] == pytest.approx(expected_weight, abs=0.1)
    assert item["volume_cm3"] * item["density_g_per_cm3"] == pytest.approx(
        item["grams"], abs=0.0001
    )


@pytest.mark.parametrize(
    ("error_type", "message"),
    [
        (NonFinitePortionPrediction, "Portion model returned a non-finite weight."),
        (RuntimeError, "Portion model returned a non-finite weight."),
        (RuntimeError, "Portion model inputs contain non-finite values."),
    ],
)
def test_non_finite_learned_prediction_falls_back_to_geometry(
    monkeypatch, error_type: type[RuntimeError], message: str
) -> None:
    monkeypatch.setattr("src.portion.calibrate_scale", _fixed_calibration)
    pipeline = _pipeline("auto")
    pipeline.portion_mlp = _NonFinitePortionHead(error_type, message)
    image = Image.new("RGB", (100, 100), color=(100, 100, 100))

    item = pipeline.estimate_portion(image)["items"][0]

    assert item["portion_method"] == "geometric"
    assert item["grams_learned"] is None
    assert item["grams"] == item["grams_geometric"]
    assert "non-finite" in item["portion_warning"]


def test_unrelated_portion_runtime_error_is_not_swallowed(monkeypatch) -> None:
    monkeypatch.setattr("src.portion.calibrate_scale", _fixed_calibration)

    class _BrokenPortionHead(_PortionHead):
        def predict_grams(self, *_args):
            raise RuntimeError("Unexpected checkpoint error.")

    pipeline = _pipeline("auto")
    pipeline.portion_mlp = _BrokenPortionHead()
    image = Image.new("RGB", (100, 100), color=(100, 100, 100))

    with pytest.raises(RuntimeError, match="Unexpected checkpoint error"):
        pipeline.estimate_portion(image)
