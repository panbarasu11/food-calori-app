"""Reference-object scale calibration (plate, Rs 10/5 coin, or credit card -> px/cm)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image


# Known physical dimensions in centimeters
DINNER_PLATE_DIAMETER_CM = 26.0
COIN_RS10_DIAMETER_CM = 2.7
COIN_RS5_DIAMETER_CM = 2.3
CREDIT_CARD_WIDTH_CM = 8.56
CREDIT_CARD_HEIGHT_CM = 5.40
CREDIT_CARD_ASPECT = CREDIT_CARD_WIDTH_CM / CREDIT_CARD_HEIGHT_CM  # ~1.585


@dataclass(frozen=True)
class CalibrationResult:
    """Scale calibration outcome."""

    px_per_cm: float
    calibrated: bool
    reference_type: str  # "coin_rs10" | "coin_rs5" | "credit_card" | "dinner_plate" | "fallback_assumed_plate"
    confidence_label: str  # "high" | "medium" | "low"
    reference_px_size: float
    notes: str


def _detect_credit_card(gray: np.ndarray) -> CalibrationResult | None:
    """Detect a rectangular card matching ISO/IEC 7810 ID-1 aspect ratio (~1.585)."""
    h, w = gray.shape
    img_area = float(h * w)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best_score = float("inf")
    best_long_px = 0.0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 0.005 * img_area or area > 0.18 * img_area:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
        if len(approx) != 4:
            continue
        rect = cv2.minAreaRect(cnt)
        rw, rh = rect[1]
        if rw < 20 or rh < 20:
            continue
        long_side = max(rw, rh)
        short_side = min(rw, rh)
        aspect = long_side / short_side
        aspect_err = abs(aspect - CREDIT_CARD_ASPECT)
        if aspect_err <= 0.14:
            rect_area = rw * rh
            rectangularity = area / max(rect_area, 1.0)
            if rectangularity >= 0.72 and aspect_err < best_score:
                best_score = aspect_err
                best_long_px = long_side

    if best_long_px > 0:
        px_per_cm = best_long_px / CREDIT_CARD_WIDTH_CM
        return CalibrationResult(
            px_per_cm=round(float(px_per_cm), 3),
            calibrated=True,
            reference_type="credit_card",
            confidence_label="high",
            reference_px_size=round(float(best_long_px), 1),
            notes="Calibrated from detected credit/ID card (85.6 x 54.0 mm).",
        )
    return None


def _detect_coin(gray: np.ndarray) -> CalibrationResult | None:
    """Detect a small circular coin (Rs 10 ~27 mm or Rs 5 ~23 mm) near plate/edges."""
    h, w = gray.shape
    min_dim = min(h, w)
    min_r = max(10, int(min_dim * 0.018))
    max_r = max(min_r + 6, int(min_dim * 0.075))
    blurred = cv2.GaussianBlur(gray, (7, 7), 1.5)

    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(20, min_dim // 10),
        param1=120,
        param2=38,
        minRadius=min_r,
        maxRadius=max_r,
    )
    if circles is None:
        return None

    # Prefer circles positioned away from the exact center (typically beside the plate)
    candidates = np.round(circles[0, :]).astype(int)
    best = None
    best_dist = -1.0
    for cx, cy, r in candidates:
        if cx - r < 0 or cy - r < 0 or cx + r >= w or cy + r >= h:
            continue
        dist_center = np.hypot(cx - w / 2.0, cy - h / 2.0)
        if dist_center > best_dist:
            best_dist = dist_center
            best = (cx, cy, r)

    if best is None:
        return None

    cx, cy, r = best
    diameter_px = float(2 * r)
    # Heuristic: larger coins / bimetallic inner ring hint Rs 10 (2.7 cm) vs Rs 5 (2.3 cm)
    patch = gray[max(0, cy - r) : cy + r, max(0, cx - r) : cx + r]
    center_std = float(np.std(patch)) if patch.size > 0 else 0.0
    if center_std > 28.0:
        ref_type = "coin_rs10"
        coin_cm = COIN_RS10_DIAMETER_CM
        note = "Calibrated from detected coin (~Rs 10, 27 mm)."
    else:
        ref_type = "coin_rs5"
        coin_cm = COIN_RS5_DIAMETER_CM
        note = "Calibrated from detected coin (~Rs 5, 23 mm)."

    px_per_cm = diameter_px / coin_cm
    return CalibrationResult(
        px_per_cm=round(float(px_per_cm), 3),
        calibrated=True,
        reference_type=ref_type,
        confidence_label="medium",
        reference_px_size=round(diameter_px, 1),
        notes=note,
    )


def _detect_dinner_plate(gray: np.ndarray) -> CalibrationResult | None:
    """Detect a standard ~26 cm circular dinner plate via HoughCircles."""
    h, w = gray.shape
    min_dim = min(h, w)
    min_r = max(40, int(min_dim * 0.22))
    max_r = max(min_r + 10, int(min_dim * 0.48))
    blurred = cv2.GaussianBlur(gray, (9, 9), 2.0)

    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(40, min_dim // 2),
        param1=100,
        param2=45,
        minRadius=min_r,
        maxRadius=max_r,
    )
    if circles is None:
        return None

    candidates = np.round(circles[0, :]).astype(int)
    # Pick the largest prominent circle near the middle
    cx, cy, r = max(candidates, key=lambda c: int(c[2]))
    diameter_px = float(2 * r)
    px_per_cm = diameter_px / DINNER_PLATE_DIAMETER_CM
    return CalibrationResult(
        px_per_cm=round(float(px_per_cm), 3),
        calibrated=True,
        reference_type="dinner_plate",
        confidence_label="medium",
        reference_px_size=round(diameter_px, 1),
        notes="Calibrated from detected dinner plate (~26 cm).",
    )


def calibrate_scale(
    image: Image.Image,
    default_plate_cm: float = DINNER_PLATE_DIAMETER_CM,
) -> CalibrationResult:
    """
    Detect a reference object in priority order:
      1) Credit/ID card (85.6 x 54 mm)
      2) Coin (Rs 10 / Rs 5)
      3) Standard dinner plate (~26 cm)
      4) Fallback assumed plate diameter (low confidence)
    """
    if not math.isfinite(default_plate_cm) or default_plate_cm <= 0:
        raise ValueError("default_plate_cm must be a finite positive number.")
    rgb = np.asarray(image.convert("RGB"))
    # Downscale very large images for consistent edge/Hough thresholds, then scale px_per_cm back
    h, w = rgb.shape[:2]
    if h <= 0 or w <= 0:
        raise ValueError("Cannot calibrate scale for an empty image.")
    target_max = 640.0
    scale = min(1.0, target_max / max(h, w))
    if scale < 1.0:
        resized = cv2.resize(rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    else:
        resized = rgb
    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)

    # Try reference objects: coin, credit card, or dinner plate
    coin_res = _detect_coin(gray)
    card_res = _detect_credit_card(gray)
    plate_res = _detect_dinner_plate(gray)

    chosen = card_res or coin_res or plate_res
    if chosen is not None:
        if scale < 1.0:
            return CalibrationResult(
                px_per_cm=round(chosen.px_per_cm / scale, 3),
                calibrated=chosen.calibrated,
                reference_type=chosen.reference_type,
                confidence_label=chosen.confidence_label,
                reference_px_size=round(chosen.reference_px_size / scale, 1),
                notes=chosen.notes,
            )
        return chosen

    # Fallback: assume a 26 cm plate occupies ~68% of the smaller image dimension
    plate_cm = default_plate_cm
    assumed_plate_px = float(min(h, w)) * 0.68
    px_per_cm = assumed_plate_px / plate_cm
    return CalibrationResult(
        px_per_cm=round(px_per_cm, 3),
        calibrated=False,
        reference_type="fallback_assumed_plate",
        confidence_label="low",
        reference_px_size=round(assumed_plate_px, 1),
        notes=(
            f"No coin, card, or clear plate rim found; assumed a {plate_cm:g} cm plate "
            "(low confidence)."
        ),
    )
