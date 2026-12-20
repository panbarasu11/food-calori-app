"""End-to-end automatic portion-size (grams) and nutrition estimation pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.calibrate import CalibrationResult, calibrate_scale
from src.config import AppConfig
from src.depth import DepthEstimator, DepthStats
from src.nutrition import NutritionCatalog, format_display_name
from src.predict import FoodClassifier
from src.segment import FoodSegmenter, encode_mask_overlay

_NON_FINITE_PORTION_WEIGHT_ERROR = "Portion model returned a non-finite weight."
_NON_FINITE_PORTION_INPUT_ERROR = "Portion model inputs contain non-finite values."
_NON_FINITE_PORTION_ERRORS = {
    _NON_FINITE_PORTION_WEIGHT_ERROR,
    _NON_FINITE_PORTION_INPUT_ERROR,
}


class NonFinitePortionPrediction(RuntimeError):
    """Raised when the learned portion model cannot produce a finite estimate."""


class PortionMLP:
    """PyTorch MLP wrapper loaded from `portion_head.pt` trained on Nutrition5k."""

    def __init__(self, checkpoint_path: Path) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.model = None
        self.num_classes = 101
        self.feature_dim = 1280
        self.extra_dim = 5
        self.preferred_mode = "blend"
        self.residual_rel_std = 0.22
        self._load()

    def _load(self) -> None:
        if not self.checkpoint_path.exists():
            return
        try:
            import torch
            import torch.nn as nn

            ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
            self.num_classes = int(ckpt.get("num_classes", 101))
            self.feature_dim = int(ckpt.get("feature_dim", 1280))
            self.extra_dim = int(ckpt.get("extra_dim", 5))
            emb_dim = int(ckpt.get("emb_dim", 16))
            self.preferred_mode = str(ckpt.get("preferred_mode", "blend"))
            self.residual_rel_std = float(ckpt.get("residual_rel_std", 0.22))

            class _Net(nn.Module):
                def __init__(self, fdim: int, edim: int, ncls: int, cemb: int) -> None:
                    super().__init__()
                    self.cls_emb = nn.Embedding(ncls + 1, cemb)
                    in_dim = fdim + edim + cemb
                    self.net = nn.Sequential(
                        nn.Linear(in_dim, 256),
                        nn.ReLU(),
                        nn.Dropout(0.2),
                        nn.Linear(256, 64),
                        nn.ReLU(),
                        nn.Linear(64, 1),
                    )

                def forward(self, feats: torch.Tensor, extras: torch.Tensor, cls_idx: torch.Tensor) -> torch.Tensor:
                    emb = self.cls_emb(cls_idx)
                    x = torch.cat([feats, extras, emb], dim=-1)
                    return self.net(x).squeeze(-1)

            net = _Net(self.feature_dim, self.extra_dim, self.num_classes, emb_dim)
            net.load_state_dict(ckpt["state_dict"])
            net.eval()
            self.model = net
        except Exception as exc:
            print(f"[portion] Could not load learned portion model ({exc}); using geometric estimation.")
            self.model = None

    @property
    def is_ready(self) -> bool:
        return self.model is not None

    def predict_grams(
        self,
        features: np.ndarray,
        extras: np.ndarray,
        class_idx: int,
    ) -> float:
        import torch

        if self.model is None:
            raise RuntimeError("PortionMLP is not loaded.")
        if not np.isfinite(features).all() or not np.isfinite(extras).all():
            raise NonFinitePortionPrediction(_NON_FINITE_PORTION_INPUT_ERROR)
        safe_idx = min(max(0, class_idx), self.num_classes)
        with torch.no_grad():
            f_t = torch.from_numpy(features.astype(np.float32)).unsqueeze(0)
            e_t = torch.from_numpy(extras.astype(np.float32)).unsqueeze(0)
            c_t = torch.tensor([safe_idx], dtype=torch.long)
            out = float(self.model(f_t, e_t, c_t).item())
        if not np.isfinite(out):
            raise NonFinitePortionPrediction(_NON_FINITE_PORTION_WEIGHT_ERROR)
        return float(np.clip(out, 10.0, 2000.0))


class InferencePipeline:
    """Unified service used by both Flask API and Streamlit UI."""

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or AppConfig.from_env()
        self.catalog = NutritionCatalog(self.config.nutrition_csv, self.config.density_csv)
        self.classifier = FoodClassifier(
            self.config.classifier_path,
            self.config.class_names_path,
            candidate_names=[item["class_name"] for item in self.catalog.list_classes()],
        )
        self.segmenter = FoodSegmenter(
            backend=self.config.segmentation_backend,
            model_dir=self.config.model_dir,
        )
        self.depth_estimator = DepthEstimator(backend=self.config.depth_backend)
        self.portion_mlp = PortionMLP(self.config.portion_model_path)
        self._class_to_idx = {c: i for i, c in enumerate(self.classifier.class_names)}

    def predict_food(self, image: Image.Image, top_k: int = 3) -> dict[str, Any]:
        """Classify a food photo into top-k predictions."""
        preds, _ = self.classifier.predict_topk(image, k=top_k)
        top_conf = preds[0]["confidence"] if preds else 0.0
        return {
            "predictions": preds,
            "low_confidence": top_conf < self.config.confidence_threshold,
            "confidence_threshold": self.config.confidence_threshold,
        }

    def estimate_portion(
        self,
        image: Image.Image,
        selection_polygons: list[list[tuple[float, float]]] | None = None,
    ) -> dict[str, Any]:
        """
        Full pipeline:
          Image -> segmentation -> depth map -> scale calibration ->
          per-item classification + geometric/learned grams -> nutrition ranges.
        """
        cal: CalibrationResult = calibrate_scale(
            image, default_plate_cm=self.config.default_plate_cm
        )
        if not np.isfinite(cal.px_per_cm) or cal.px_per_cm <= 0:
            raise RuntimeError("Scale calibration returned an invalid pixel-to-centimeter scale.")
        if selection_polygons is None:
            regions = self.segmenter.segment(image)
        else:
            regions = self.segmenter.segment(image, selection_polygons=selection_polygons)
        depth_map, depth_method = self.depth_estimator.estimate_depth_map(image)

        img_w, img_h = image.size
        img_area_px = float(max(1, img_w * img_h))
        items_out: list[dict[str, Any]] = []
        masks_for_overlay: list[np.ndarray] = []

        for idx, region in enumerate(regions):
            mask = (np.asarray(region.mask) > 0).astype(np.uint8)
            if mask.shape != (img_h, img_w):
                raise RuntimeError(
                    f"Segmentation mask has shape {mask.shape}; expected {(img_h, img_w)}."
                )
            area_px = int(np.count_nonzero(mask))
            if area_px <= 0:
                raise RuntimeError("Segmentation returned an empty food mask.")

            preds, effnet_feats = self.classifier.predict_topk(region.crop, k=3)
            if not preds:
                raise RuntimeError("Food classifier returned no predictions for a segmented region.")
            top = preds[0]
            food_cls = top["food"]
            conf = float(top["confidence"])

            area_cm2 = float(area_px) / (cal.px_per_cm ** 2)
            dstats: DepthStats = self.depth_estimator.compute_food_height_stats(
                depth_map=depth_map,
                food_mask=mask,
                px_per_cm=cal.px_per_cm,
                method_name=depth_method,
            )

            density_info = self.catalog.get_density(food_cls)
            density = float(density_info.density_g_per_cm3)
            if not np.isfinite(density) or density <= 0:
                raise RuntimeError(f"No valid density profile is available for '{food_cls}'.")

            depth_height_cm = float(dstats.estimated_height_cm)
            if not np.isfinite(depth_height_cm) or depth_height_cm <= 0:
                raise RuntimeError("Depth estimator returned an invalid height estimate.")
            geometric_volume_cm3 = area_cm2 * depth_height_cm
            grams_geo = geometric_volume_cm3 * density

            grams_learned = None
            portion_warning = None
            method_used = "geometric"
            if self.portion_mlp.is_ready:
                if effnet_feats is None:
                    portion_warning = (
                        "EfficientNet features are unavailable for this image; "
                        "using geometric portion estimation."
                    )
                else:
                    norm_area = float(area_px) / img_area_px
                    extras = np.array(
                        [
                            norm_area,
                            area_cm2 / 400.0,
                            dstats.mean_rel_height,
                            dstats.p90_rel_height,
                            dstats.std_rel_height,
                        ],
                        dtype=np.float32,
                    )
                    cls_idx = self._class_to_idx.get(food_cls, len(self._class_to_idx))
                    try:
                        grams_learned = self.portion_mlp.predict_grams(
                            effnet_feats, extras, cls_idx
                        )
                    except RuntimeError as exc:
                        if str(exc) not in _NON_FINITE_PORTION_ERRORS:
                            raise
                        portion_warning = (
                            "The learned portion estimate was non-finite for this image; "
                            "using geometric portion estimation."
                        )

            mode = self.config.portion_mode
            if mode == "auto":
                mode = self.portion_mlp.preferred_mode if grams_learned is not None else "geometric"
            if mode not in {"learned", "geometric", "blend"}:
                raise RuntimeError(f"Unsupported portion estimation mode '{mode}'.")

            if grams_learned is not None and mode == "learned":
                grams_est = grams_learned
                method_used = "learned"
            elif grams_learned is not None and mode == "blend":
                grams_est = 0.65 * grams_learned + 0.35 * grams_geo
                method_used = "learned_geometric_blend"
            else:
                grams_est = grams_geo
                method_used = "geometric"

            if not np.isfinite(grams_est) or grams_est <= 0:
                raise RuntimeError("Portion estimation returned an invalid weight.")
            grams_est = round(float(grams_est), 1)

            # Use held-out portion-model residuals where available and widen for uncertain scale/labels.
            calibration_margin = {
                "high": 0.18,
                "medium": 0.25,
                "low": 0.35,
            }.get(cal.confidence_label, 0.35)
            model_margin = (
                self.portion_mlp.residual_rel_std
                if grams_learned is not None and mode in {"learned", "blend"}
                else 0.0
            )
            rel_margin = max(
                calibration_margin,
                model_margin,
            )
            if conf < self.config.confidence_threshold:
                rel_margin += 0.08
            rel_margin = min(0.75, rel_margin)
            grams_low = max(5.0, round(grams_est * (1.0 - rel_margin), 1))
            grams_high = round(grams_est * (1.0 + rel_margin), 1)

            # Make the reported volume and effective height consistent with the final selected weight.
            volume_cm3 = grams_est / density
            estimated_height_cm = volume_cm3 / area_cm2
            volume_low_cm3 = grams_low / density
            volume_high_cm3 = grams_high / density
            estimated_height_low_cm = volume_low_cm3 / area_cm2
            estimated_height_high_cm = volume_high_cm3 / area_cm2

            try:
                nutrition = self.catalog.calculate(
                    food_name=food_cls,
                    grams=grams_est,
                    grams_low=grams_low,
                    grams_high=grams_high,
                    confidence=conf,
                )
            except KeyError:
                nutrition = None

            item_overlay = encode_mask_overlay(image, [mask])
            masks_for_overlay.append(mask)

            # Determine item-level portion confidence label
            if not cal.calibrated or conf < self.config.confidence_threshold:
                portion_conf = "low"
            elif cal.confidence_label == "high" and conf >= 0.7 and rel_margin <= 0.2:
                portion_conf = "high"
            else:
                portion_conf = "medium"

            items_out.append(
                {
                    "item_index": idx,
                    "food": food_cls,
                    "display_name": format_display_name(food_cls),
                    "confidence": conf,
                    "low_confidence": conf < self.config.confidence_threshold,
                    "top_predictions": preds,
                    "grams": grams_est,
                    "grams_low": grams_low,
                    "grams_high": grams_high,
                    "grams_geometric": round(grams_geo, 1),
                    "grams_learned": round(grams_learned, 1) if grams_learned is not None else None,
                    "portion_method": method_used,
                    "portion_warning": portion_warning,
                    "portion_confidence": portion_conf,
                    "measurement_source": "estimated",
                    "volume_basis": (
                        "derived_from_selected_weight_and_density"
                        if method_used in {"learned", "learned_geometric_blend"}
                        else "area_times_depth_height_prior"
                    ),
                    "height_basis": (
                        "equivalent_height_derived_from_volume_and_area"
                        if method_used in {"learned", "learned_geometric_blend"}
                        else "relative_depth_prior"
                    ),
                    "calibrated": cal.calibrated,
                    "calibration_reference": cal.reference_type,
                    "area_px": area_px,
                    "area_cm2": round(area_cm2, 6),
                    "depth_height_prior_cm": round(depth_height_cm, 3),
                    "estimated_height_cm": round(estimated_height_cm, 8),
                    "estimated_height_range_cm": [
                        round(estimated_height_low_cm, 8),
                        round(estimated_height_high_cm, 8),
                    ],
                    "geometric_volume_cm3": round(geometric_volume_cm3, 6),
                    "volume_cm3": round(volume_cm3, 6),
                    "volume_range_cm3": [
                        round(volume_low_cm3, 6),
                        round(volume_high_cm3, 6),
                    ],
                    "density_g_per_cm3": density,
                    "density_profile": density_info.class_name,
                    "density_source": density_info.source,
                    "bbox": list(region.bbox),
                    "segmentation_method": region.method,
                    "depth_method": depth_method,
                    "mask_overlay": item_overlay,
                    "nutrition": nutrition,
                }
            )

        combined_overlay = encode_mask_overlay(image, masks_for_overlay)
        return {
            "items": items_out,
            "combined_mask_overlay": combined_overlay,
            "manual_selection": selection_polygons is not None,
            "calibration": {
                "calibrated": cal.calibrated,
                "px_per_cm": cal.px_per_cm,
                "reference_type": cal.reference_type,
                "confidence_label": cal.confidence_label,
                "notes": cal.notes,
            },
            "estimated": True,
        }
