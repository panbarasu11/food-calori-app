"""Monocular depth estimation using Depth Anything V2 or MiDaS (with lightweight fallback)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from PIL import Image


@dataclass
class DepthStats:
    """Relative depth metrics plus a non-metric height prior from a single RGB image."""

    mean_rel_height: float
    p90_rel_height: float
    std_rel_height: float
    estimated_height_cm: float
    method: str


class DepthEstimator:
    """Predicts a normalized relative height map where larger values indicate closer/taller food."""

    def __init__(self, backend: str = "depth_anything", device: str | None = None) -> None:
        self.backend = backend.lower()
        self.device = device
        self._processor: Any = None
        self._model: Any = None
        self._midas_transform: Any = None

    def _resolve_device(self) -> str:
        if self.device:
            return self.device
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    def _load_depth_anything(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        model_id = "depth-anything/Depth-Anything-V2-Small-hf"
        dev = self._resolve_device()
        self._processor = AutoImageProcessor.from_pretrained(model_id)
        self._model = AutoModelForDepthEstimation.from_pretrained(model_id).to(dev)
        self._model.eval()
        self.device = dev

    def _load_midas(self) -> None:
        if self._model is not None:
            return
        import torch

        dev = self._resolve_device()
        self._model = torch.hub.load("intel-isl/MiDaS", "MiDaS_small")
        self._model.to(dev)
        self._model.eval()
        midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
        self._midas_transform = midas_transforms.small_transform
        self.device = dev

    def estimate_depth_map(self, image: Image.Image) -> tuple[np.ndarray, str]:
        """
        Return (normalized_depth_map [0..1], method_name) resized to original image dimensions.
        Higher values correspond to surfaces closer to the camera (taller food above the plate).
        """
        rgb = image.convert("RGB")
        w, h = rgb.size

        if self.backend == "depth_anything":
            try:
                import torch

                self._load_depth_anything()
                inputs = self._processor(images=rgb, return_tensors="pt").to(self.device)
                with torch.no_grad():
                    outputs = self._model(**inputs)
                    pred = outputs.predicted_depth
                    pred_resized = torch.nn.functional.interpolate(
                        pred.unsqueeze(1),
                        size=(h, w),
                        mode="bicubic",
                        align_corners=False,
                    ).squeeze(0).squeeze(0)
                    depth_np = pred_resized.cpu().numpy().astype(np.float32)
                return self._normalize(depth_np), "depth_anything_v2_small"
            except Exception as exc:
                print(f"[depth] Depth Anything fallback triggered ({exc})")

        if self.backend == "midas":
            try:
                import torch

                self._load_midas()
                np_img = np.asarray(rgb)
                input_batch = self._midas_transform(np_img).to(self.device)
                with torch.no_grad():
                    pred = self._model(input_batch)
                    pred = torch.nn.functional.interpolate(
                        pred.unsqueeze(1),
                        size=(h, w),
                        mode="bicubic",
                        align_corners=False,
                    ).squeeze(0).squeeze(0)
                    depth_np = pred.cpu().numpy().astype(np.float32)
                return self._normalize(depth_np), "midas_small"
            except Exception as exc:
                print(f"[depth] MiDaS fallback triggered ({exc})")

        return self._heuristic_depth(np.asarray(rgb)), "heuristic_gradient_fallback"

    @staticmethod
    def _normalize(arr: np.ndarray) -> np.ndarray:
        d_min = float(np.percentile(arr, 1))
        d_max = float(np.percentile(arr, 99))
        if d_max - d_min < 1e-6:
            return np.zeros_like(arr, dtype=np.float32)
        norm = (arr - d_min) / (d_max - d_min)
        return np.clip(norm, 0.0, 1.0).astype(np.float32)

    @staticmethod
    def _heuristic_depth(rgb: np.ndarray) -> np.ndarray:
        """Lightweight CPU fallback when pretrained depth models are unavailable."""
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        blur = cv2.GaussianBlur(gray, (21, 21), 0)
        h, w = gray.shape
        yy, xx = np.mgrid[0:h, 0:w]
        cy, cx = h / 2.0, w / 2.0
        dist = np.sqrt(((yy - cy) / (h * 0.5)) ** 2 + ((xx - cx) / (w * 0.5)) ** 2)
        radial = np.clip(1.0 - 0.6 * dist, 0.0, 1.0)
        combined = 0.65 * radial + 0.35 * (1.0 - np.abs(gray - blur))
        return np.clip(combined, 0.0, 1.0).astype(np.float32)

    @staticmethod
    def compute_food_height_stats(
        depth_map: np.ndarray,
        food_mask: np.ndarray,
        px_per_cm: float,
        method_name: str,
    ) -> DepthStats:
        """
        Estimate a relative height prior above the surrounding plate surface.

        Monocular RGB depth is not metric; `estimated_height_cm` is only a geometric fallback
        prior. The learned portion model is preferred when available.
        """
        mask_bool = food_mask.astype(bool)
        if mask_bool.sum() == 0:
            return DepthStats(0.15, 0.25, 0.05, 1.5, method_name)

        kernel = np.ones((25, 25), np.uint8)
        dilated = cv2.dilate(food_mask.astype(np.uint8), kernel, iterations=2).astype(bool)
        ring = dilated & (~mask_bool)

        if ring.sum() >= 30:
            plate_baseline = float(np.percentile(depth_map[ring], 35))
        else:
            plate_baseline = float(np.percentile(depth_map[~mask_bool], 40)) if (~mask_bool).sum() > 0 else 0.3

        food_vals = depth_map[mask_bool]
        rel_heights = np.maximum(0.0, food_vals - plate_baseline)
        # Fallback if camera angle causes inverted relative sign
        if float(np.mean(rel_heights)) < 0.02:
            rel_heights = np.abs(food_vals - plate_baseline) * 0.6

        mean_rel = float(np.mean(rel_heights))
        p90_rel = float(np.percentile(rel_heights, 90))
        std_rel = float(np.std(rel_heights))

        # Scale relative normalized depth height into physical cm.
        # Typical plated food mean height above the plate surface is ~0.9–3.8 cm.
        est_height_cm = float(np.clip(0.75 + mean_rel * 5.2, 0.8, 4.5))

        return DepthStats(
            mean_rel_height=round(mean_rel, 4),
            p90_rel_height=round(p90_rel, 4),
            std_rel_height=round(std_rel, 4),
            estimated_height_cm=round(est_height_cm, 2),
            method=method_name,
        )
