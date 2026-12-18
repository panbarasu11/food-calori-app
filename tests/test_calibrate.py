"""Unit tests for reference-object scale calibration."""

import cv2
import numpy as np
from PIL import Image

from src.calibrate import CREDIT_CARD_WIDTH_CM, DINNER_PLATE_DIAMETER_CM, calibrate_scale


def test_calibrate_detects_credit_card() -> None:
    # 600x400 white canvas with a high-contrast dark credit-card rectangle (171 x 108 px -> aspect 1.583)
    img = np.full((400, 600, 3), 245, dtype=np.uint8)
    cv2.rectangle(img, (40, 220), (211, 328), (25, 45, 90), -1)
    pil_img = Image.fromarray(img)

    res = calibrate_scale(pil_img)
    assert res.calibrated is True
    assert res.reference_type == "credit_card"
    expected_px_per_cm = 171.0 / CREDIT_CARD_WIDTH_CM
    assert abs(res.px_per_cm - expected_px_per_cm) < 1.5


def test_calibrate_detects_dinner_plate() -> None:
    # 500x500 canvas with a prominent circular dinner plate rim (radius 150 px -> diameter 300 px)
    img = np.full((500, 500, 3), 235, dtype=np.uint8)
    cv2.circle(img, (250, 250), 150, (80, 95, 115), thickness=6)
    pil_img = Image.fromarray(img)

    res = calibrate_scale(pil_img)
    assert res.calibrated is True
    assert res.reference_type in {"dinner_plate", "coin_rs10", "coin_rs5"}
    if res.reference_type in {"coin_rs10", "coin_rs5"}:
        assert res.confidence_label == "medium"
    if res.reference_type == "dinner_plate":
        expected = 300.0 / DINNER_PLATE_DIAMETER_CM
        assert abs(res.px_per_cm - expected) < 1.5


def test_calibrate_fallback_on_blank_image() -> None:
    img = np.full((400, 500, 3), 220, dtype=np.uint8)
    res = calibrate_scale(Image.fromarray(img))
    assert res.calibrated is False
    assert res.reference_type == "fallback_assumed_plate"
    assert res.confidence_label == "low"
    assert res.px_per_cm > 0
