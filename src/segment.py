"""Food item segmentation using YOLOv8-seg (with optional SAM or OpenCV GrabCut fallback)."""

from __future__ import annotations

import base64
import io
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image


# COCO class IDs relevant to food & tableware in YOLOv8 pretrained on COCO
COCO_FOOD_IDS = {46, 47, 48, 49, 50, 51, 52, 53, 54, 55}  # banana..cake
COCO_BOWL_ID = 45


@dataclass
class SegmentedRegion:
    """Represents one detected food region on the plate."""

    mask: np.ndarray  # uint8 HxW binary mask (0 or 1)
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    area_px: int
    crop: Image.Image
    method: str
    yolo_label: str | None = None
    det_confidence: float | None = None


def encode_mask_overlay(image: Image.Image, masks: list[np.ndarray], colors: list[tuple[int, int, int]] | None = None) -> str:
    """Render semi-transparent colored mask overlays onto `image` and return data-URI base64 PNG."""
    rgb = np.asarray(image.convert("RGB")).copy()
    palette = colors or [
        (255, 107, 107),  # coral
        (29, 53, 87),     # navy
        (42, 157, 143),   # teal
        (244, 162, 97),   # amber
    ]

    overlay = rgb.copy()
    for idx, mask in enumerate(masks):
        if mask is None or mask.sum() == 0:
            continue
        color = palette[idx % len(palette)]
        m_bool = mask.astype(bool)
        overlay[m_bool] = color
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(rgb, contours, -1, color, thickness=3)

    blended = cv2.addWeighted(overlay, 0.35, rgb, 0.65, 0)
    pil_out = Image.fromarray(blended)
    buf = io.BytesIO()
    pil_out.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


class FoodSegmenter:
    """Extract per-item food masks using a trained segmenter or classical fallbacks."""

    def __init__(
        self,
        backend: str = "yolov8",
        model_name: str = "yolov8n-seg.pt",
        model_dir: Path | None = None,
    ) -> None:
        self.backend = backend.lower()
        self.model_name = model_name
        self.model_dir = Path(
            model_dir or Path(__file__).resolve().parent.parent / "model"
        )
        self._yolo = None
        self._sam = None
        self._uec_model = None
        self._uec_categories: list[str] | None = None
        self._uec_device = None

    def _load_yolo(self) -> Any:
        if self._yolo is None:
            os.environ.setdefault(
                "YOLO_CONFIG_DIR",
                str(Path(__file__).resolve().parent.parent / "model" / ".ultralytics"),
            )
            from ultralytics import YOLO

            weights_path = Path(__file__).resolve().parent.parent / self.model_name
            target = str(weights_path) if weights_path.exists() else self.model_name
            self._yolo = YOLO(target)
        return self._yolo

    def _load_sam(self) -> Any:
        if self._sam is None:
            from ultralytics import SAM

            self._sam = SAM("sam_b.pt")
        return self._sam

    def _load_uec_model(self) -> tuple[Any, list[str], Any]:
        if self._uec_model is not None and self._uec_categories is not None:
            return self._uec_model, self._uec_categories, self._uec_device

        import torch

        from src.uec_segmentation import UEC_CLASS_COUNT, create_uec_deeplab_model

        checkpoint_path = self.model_dir / "uec_deeplabv3.pt"
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"UECFoodPix segmenter checkpoint is missing: {checkpoint_path}. "
                "Train it with `python -m src.train_uec_segmenter` first."
            )
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        categories = checkpoint.get("class_names")
        if (
            checkpoint.get("num_classes") != UEC_CLASS_COUNT
            or not isinstance(categories, list)
            or len(categories) != UEC_CLASS_COUNT
        ):
            raise RuntimeError(f"Invalid UEC segmentation checkpoint: {checkpoint_path}")
        model = create_uec_deeplab_model(pretrained_backbone=False)
        model.load_state_dict(checkpoint["state_dict"])
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._uec_model = model.to(device).eval()
        self._uec_categories = categories
        self._uec_device = device
        return self._uec_model, categories, device

    def _segment_uec(
        self,
        pil_img: Image.Image,
        max_items: int | None,
    ) -> list[SegmentedRegion]:
        import torch
        import torch.nn.functional as functional

        from src.uec_segmentation import IMAGE_MEAN, IMAGE_STD, UEC_INPUT_SIZE, semantic_mask_to_regions

        model, categories, device = self._load_uec_model()
        resized = pil_img.convert("RGB").resize(UEC_INPUT_SIZE, Image.Resampling.BILINEAR)
        image_array = np.asarray(resized, dtype=np.float32) / 255.0
        image_array = (image_array - IMAGE_MEAN) / IMAGE_STD
        tensor = torch.from_numpy(image_array.transpose(2, 0, 1).copy()).unsqueeze(0).to(device)
        with torch.inference_mode():
            logits = model(tensor)["out"]
            logits = functional.interpolate(
                logits,
                size=(pil_img.height, pil_img.width),
                mode="bilinear",
                align_corners=False,
            )
            probabilities = torch.softmax(logits, dim=1)
            confidence, class_ids = probabilities.max(dim=1)
        class_map = class_ids[0].cpu().numpy()
        confidence_map = confidence[0].cpu().numpy()
        return semantic_mask_to_regions(
            pil_img,
            class_map,
            categories,
            confidence_map=confidence_map,
            max_items=max_items,
        )

    def segment(
        self,
        image: Image.Image,
        max_items: int | None = None,
        selection_polygons: list[list[tuple[float, float]]] | None = None,
    ) -> list[SegmentedRegion]:
        """Segment food items in `image`. Always returns at least 1 region via fallback."""
        rgb = np.asarray(image.convert("RGB"))
        h, w = rgb.shape[:2]

        if selection_polygons is not None:
            return [
                self._region_from_selection(image, polygon)
                for polygon in selection_polygons
            ]

        regions: list[SegmentedRegion] = []
        if self.backend == "yolov8":
            try:
                regions = self._segment_yolo(rgb, image, max_items=max_items)
            except Exception as exc:
                print(f"[segment] YOLOv8-seg fallback triggered ({exc})")
        elif self.backend == "sam":
            try:
                regions = self._segment_sam(rgb, image, max_items=max_items)
            except Exception as exc:
                print(f"[segment] SAM fallback triggered ({exc})")
        elif self.backend == "uec_deeplab":
            regions = self._segment_uec(image, max_items=max_items)

        if not regions:
            fallback_region = self._segment_grabcut(rgb, image)
            regions = self._split_connected_regions(fallback_region, image, max_items=max_items)

        # Ensure sane minimum area
        valid = [r for r in regions if r.area_px >= max(64, int(0.005 * h * w))]
        return valid if valid else [self._segment_center_fallback(rgb, image)]

    @staticmethod
    def _region_from_selection(
        image: Image.Image,
        selection_polygon: list[tuple[float, float]],
    ) -> SegmentedRegion:
        width, height = image.size
        polygon = np.asarray(
            [
                (round(x * (width - 1)), round(y * (height - 1)))
                for x, y in selection_polygon
            ],
            dtype=np.int32,
        )
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(mask, [polygon], 1)
        area = int(mask.sum())
        if area < 64:
            raise ValueError("Manual selection is too small. Outline the whole food item.")

        ys, xs = np.where(mask > 0)
        x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        crop = image.convert("RGB").crop((x1, y1, x2, y2))
        crop_mask = Image.fromarray(mask[y1:y2, x1:x2] * 255)
        white_background = Image.new("RGB", crop.size, (255, 255, 255))
        food_crop = Image.composite(crop, white_background, crop_mask)
        return SegmentedRegion(
            mask=mask,
            bbox=(x1, y1, x2, y2),
            area_px=area,
            crop=food_crop,
            method="manual-selection",
        )

    def _split_connected_regions(
        self,
        region: SegmentedRegion,
        pil_img: Image.Image,
        max_items: int | None,
    ) -> list[SegmentedRegion]:
        """Return separate connected foreground components as individual regions."""
        h, w = region.mask.shape
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            region.mask.astype(np.uint8),
            connectivity=8,
        )
        min_area = max(64, int(0.005 * h * w))
        components = [
            idx
            for idx in range(1, count)
            if int(stats[idx, cv2.CC_STAT_AREA]) >= min_area
        ]
        if len(components) <= 1:
            return [region]

        components.sort(
            key=lambda idx: int(stats[idx, cv2.CC_STAT_AREA]),
            reverse=True,
        )
        regions: list[SegmentedRegion] = []
        for idx in components[:max_items]:
            x = int(stats[idx, cv2.CC_STAT_LEFT])
            y = int(stats[idx, cv2.CC_STAT_TOP])
            width = int(stats[idx, cv2.CC_STAT_WIDTH])
            height = int(stats[idx, cv2.CC_STAT_HEIGHT])
            mask = (labels == idx).astype(np.uint8)
            regions.append(
                SegmentedRegion(
                    mask=mask,
                    bbox=(x, y, x + width, y + height),
                    area_px=int(stats[idx, cv2.CC_STAT_AREA]),
                    crop=pil_img.crop((x, y, x + width, y + height)),
                    method="grabcut-component",
                )
            )
        return regions

    def _segment_yolo(
        self,
        rgb: np.ndarray,
        pil_img: Image.Image,
        max_items: int | None,
    ) -> list[SegmentedRegion]:
        h, w = rgb.shape[:2]
        model = self._load_yolo()
        results = model.predict(rgb, verbose=False, conf=0.25)
        if not results:
            return []
        res = results[0]
        if res.masks is None or res.boxes is None:
            return []

        raw_masks = res.masks.data.cpu().numpy()
        cls_ids = res.boxes.cls.cpu().numpy().astype(int)
        confs = res.boxes.conf.cpu().numpy()
        names = res.names or {}

        food_regions: list[SegmentedRegion] = []
        bowl_regions: list[SegmentedRegion] = []

        for idx, cid in enumerate(cls_ids):
            mask_resized = cv2.resize(raw_masks[idx], (w, h), interpolation=cv2.INTER_NEAREST)
            binary = (mask_resized > 0.5).astype(np.uint8)
            area = int(binary.sum())
            if area < max(1, int(0.008 * h * w)):
                continue

            ys, xs = np.where(binary > 0)
            x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
            crop = pil_img.crop((x1, y1, x2, y2))

            reg = SegmentedRegion(
                mask=binary,
                bbox=(x1, y1, x2, y2),
                area_px=area,
                crop=crop,
                method="yolov8-seg",
                yolo_label=str(names.get(int(cid), cid)),
                det_confidence=float(confs[idx]),
            )
            if int(cid) in COCO_FOOD_IDS:
                food_regions.append(reg)
            elif int(cid) == COCO_BOWL_ID:
                bowl_regions.append(reg)

        selected = food_regions if food_regions else bowl_regions
        selected.sort(key=lambda r: r.area_px, reverse=True)
        return selected[:max_items]

    def _segment_sam(
        self,
        rgb: np.ndarray,
        pil_img: Image.Image,
        max_items: int | None,
    ) -> list[SegmentedRegion]:
        h, w = rgb.shape[:2]
        sam = self._load_sam()
        # Prompt SAM around central plate region
        box = [int(w * 0.15), int(h * 0.15), int(w * 0.85), int(h * 0.85)]
        results = sam.predict(rgb, bboxes=[box], verbose=False)
        if not results or results[0].masks is None:
            return []

        raw_masks = results[0].masks.data.cpu().numpy()
        regions: list[SegmentedRegion] = []
        for m in raw_masks:
            mask_resized = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
            binary = (mask_resized > 0.5).astype(np.uint8)
            area = int(binary.sum())
            if area < max(1, int(0.01 * h * w)):
                continue
            ys, xs = np.where(binary > 0)
            x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
            regions.append(
                SegmentedRegion(
                    mask=binary,
                    bbox=(x1, y1, x2, y2),
                    area_px=area,
                    crop=pil_img.crop((x1, y1, x2, y2)),
                    method="sam",
                )
            )
        regions.sort(key=lambda r: r.area_px, reverse=True)
        return regions[:max_items]

    def _segment_grabcut(self, rgb: np.ndarray, pil_img: Image.Image) -> SegmentedRegion:
        """Plate-centered GrabCut segmentation for general food classes not in COCO."""
        h, w = rgb.shape[:2]
        scale = min(1.0, 320.0 / max(h, w))
        small_w, small_h = max(32, int(w * scale)), max(32, int(h * scale))
        small = cv2.resize(rgb, (small_w, small_h), interpolation=cv2.INTER_AREA)

        mask = np.zeros((small_h, small_w), np.uint8)
        rect = (
            max(1, int(small_w * 0.02)),
            max(1, int(small_h * 0.02)),
            max(10, int(small_w * 0.96)),
            max(10, int(small_h * 0.96)),
        )
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(small, mask, rect, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_RECT)
            fg_small = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1, 0).astype(np.uint8)
        except cv2.error:
            return self._segment_center_fallback(rgb, pil_img)

        fg_full = cv2.resize(fg_small, (w, h), interpolation=cv2.INTER_NEAREST)
        kernel = np.ones((5, 5), np.uint8)
        fg_full = cv2.morphologyEx(fg_full, cv2.MORPH_CLOSE, kernel)
        fg_full = cv2.morphologyEx(fg_full, cv2.MORPH_OPEN, kernel)

        area = int(fg_full.sum())
        if area == 0 or area < int(0.03 * h * w) or area > int(0.92 * h * w):
            return self._segment_center_fallback(rgb, pil_img)

        ys, xs = np.where(fg_full > 0)
        x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        return SegmentedRegion(
            mask=fg_full,
            bbox=(x1, y1, x2, y2),
            area_px=area,
            crop=pil_img.crop((x1, y1, x2, y2)),
            method="grabcut",
        )

    def _segment_center_fallback(self, rgb: np.ndarray, pil_img: Image.Image) -> SegmentedRegion:
        h, w = rgb.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        center = (w // 2, h // 2)
        axes = (max(10, int(w * 0.30)), max(10, int(h * 0.30)))
        cv2.ellipse(mask, center, axes, 0, 0, 360, 1, -1)
        x1, y1 = max(0, center[0] - axes[0]), max(0, center[1] - axes[1])
        x2, y2 = min(w, center[0] + axes[0]), min(h, center[1] + axes[1])
        return SegmentedRegion(
            mask=mask,
            bbox=(x1, y1, x2, y2),
            area_px=int(mask.sum()),
            crop=pil_img.crop((x1, y1, x2, y2)),
            method="center_ellipse_fallback",
        )
