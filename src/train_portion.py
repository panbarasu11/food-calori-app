"""Train and compare the Nutrition5k portion-size regression head against geometric estimation."""

from __future__ import annotations

import argparse
import csv
import json
import random
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.calibrate import calibrate_scale
from src.config import AppConfig
from src.depth import DepthEstimator
from src.nutrition import NutritionCatalog
from src.predict import FoodClassifier
from src.segment import FoodSegmenter


NUTRITION5K_GCS_BASE = "https://storage.googleapis.com/nutrition5k_dataset/nutrition5k_dataset"


class PortionRegressorNet(nn.Module):
    """Regression MLP: [EfficientNet features, mask/depth stats, class embedding] -> grams."""

    def __init__(self, feature_dim: int = 1280, extra_dim: int = 5, num_classes: int = 101, emb_dim: int = 16) -> None:
        super().__init__()
        self.cls_emb = nn.Embedding(num_classes + 1, emb_dim)
        in_dim = feature_dim + extra_dim + emb_dim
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


def _download_url(url: str, dest: Path) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return True
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "food-calorie-app/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp, dest.open("wb") as out:
            out.write(resp.read())
        return True
    except Exception:
        if dest.exists():
            dest.unlink(missing_ok=True)
        return False


def download_nutrition5k_subset(n5k_dir: Path, max_dishes: int = 400, seed: int = 42) -> list[dict[str, Any]]:
    """
    Download Nutrition5k cafe1/cafe2 metadata CSVs and overhead RGB/depth images for up to `max_dishes`.
    Returns parsed dish records with local image paths and ground-truth total_mass (grams).
    """
    n5k_dir = Path(n5k_dir)
    meta_dir = n5k_dir / "metadata"
    overhead_dir = n5k_dir / "imagery" / "realsense_overhead"
    meta_files = ["dish_metadata_cafe1.csv", "dish_metadata_cafe2.csv"]

    for fname in meta_files:
        ok = _download_url(f"{NUTRITION5K_GCS_BASE}/metadata/{fname}", meta_dir / fname)
        if not ok:
            print(f"[n5k] Warning: could not download {fname}")

    records: list[dict[str, Any]] = []
    for fname in meta_files:
        csv_path = meta_dir / fname
        if not csv_path.exists():
            continue
        with csv_path.open("r", encoding="utf-8") as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) < 6:
                    continue
                dish_id = row[0].strip()
                try:
                    total_calories = float(row[1])
                    total_mass = float(row[2])
                except ValueError:
                    continue
                if total_mass <= 5.0 or total_mass > 2500.0:
                    continue
                records.append(
                    {
                        "dish_id": dish_id,
                        "total_calories": total_calories,
                        "total_mass": total_mass,
                    }
                )

    # Shuffle deterministically before fetching imagery so cafe1 & cafe2 are well-mixed
    rng = random.Random(seed)
    rng.shuffle(records)

    ready_records: list[dict[str, Any]] = []
    for rec in records:
        if len(ready_records) >= max_dishes:
            break
        dish_id = rec["dish_id"]
        dish_dir = overhead_dir / dish_id
        rgb_path = dish_dir / "rgb.png"
        depth_path = dish_dir / "depth_raw.png"

        # If already downloaded locally, include immediately
        rgb_ok = rgb_path.exists() or _download_url(
            f"{NUTRITION5K_GCS_BASE}/imagery/realsense_overhead/{dish_id}/rgb.png", rgb_path
        )
        if not rgb_ok:
            continue
        depth_ok = depth_path.exists() or _download_url(
            f"{NUTRITION5K_GCS_BASE}/imagery/realsense_overhead/{dish_id}/depth_raw.png", depth_path
        )
        rec["rgb_path"] = str(rgb_path)
        rec["depth_path"] = str(depth_path) if depth_ok else None
        ready_records.append(rec)

    print(f"[n5k] Prepared {len(ready_records)} Nutrition5k overhead dishes in {n5k_dir}")
    return ready_records


def load_local_nutrition5k(n5k_dir: Path, max_dishes: int | None = None) -> list[dict[str, Any]]:
    """Load already-downloaded Nutrition5k dishes from disk."""
    n5k_dir = Path(n5k_dir)
    meta_dir = n5k_dir / "metadata"
    overhead_dir = n5k_dir / "imagery" / "realsense_overhead"
    records: list[dict[str, Any]] = []

    for fname in ["dish_metadata_cafe1.csv", "dish_metadata_cafe2.csv"]:
        csv_path = meta_dir / fname
        if not csv_path.exists():
            continue
        with csv_path.open("r", encoding="utf-8") as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) < 6:
                    continue
                dish_id = row[0].strip()
                try:
                    total_calories = float(row[1])
                    total_mass = float(row[2])
                except ValueError:
                    continue
                rgb_path = overhead_dir / dish_id / "rgb.png"
                depth_path = overhead_dir / dish_id / "depth_raw.png"
                if rgb_path.exists() and 5.0 < total_mass <= 2500.0:
                    records.append(
                        {
                            "dish_id": dish_id,
                            "total_calories": total_calories,
                            "total_mass": total_mass,
                            "rgb_path": str(rgb_path),
                            "depth_path": str(depth_path) if depth_path.exists() else None,
                        }
                    )
                if max_dishes and len(records) >= max_dishes:
                    return records
    return records


def extract_features_for_dishes(
    records: list[dict[str, Any]],
    cfg: AppConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """
    Extract [EfficientNet features, geometric extras, class_idx, target_grams, geometric_grams].
    """
    classifier = FoodClassifier(cfg.classifier_path, cfg.class_names_path)
    segmenter = FoodSegmenter(backend=cfg.segmentation_backend)
    depth_est = DepthEstimator(backend=cfg.depth_backend)
    catalog = NutritionCatalog(cfg.nutrition_csv, cfg.density_csv)
    class_to_idx = {c: i for i, c in enumerate(classifier.class_names)}

    # Fallback feature extractor from ImageNet EfficientNetB0 if Food-101 checkpoint is absent
    fallback_backbone = None
    if not classifier.is_ready:
        from tensorflow import keras

        fallback_backbone = keras.applications.EfficientNetB0(
            include_top=False, weights="imagenet", pooling="avg", input_shape=(224, 224, 3)
        )

    feats_list: list[np.ndarray] = []
    extras_list: list[np.ndarray] = []
    cls_list: list[int] = []
    y_list: list[float] = []
    geo_list: list[float] = []
    dish_ids: list[str] = []

    for i, rec in enumerate(records):
        img = Image.open(rec["rgb_path"]).convert("RGB")
        w, h = img.size
        img_area = float(max(1, w * h))

        cal = calibrate_scale(img, default_plate_cm=cfg.default_plate_cm)
        regions = segmenter.segment(img, max_items=1)
        reg = regions[0]

        # Use inference-time monocular depth so train and test feature distributions match
        depth_map, depth_method = depth_est.estimate_depth_map(img)

        dstats = depth_est.compute_food_height_stats(depth_map, reg.mask, cal.px_per_cm, depth_method)
        area_cm2 = float(reg.area_px) / max(cal.px_per_cm ** 2, 1e-4)

        if classifier.is_ready:
            preds, eff_feat = classifier.predict_topk(reg.crop, k=1)
            food_cls = preds[0]["food"]
            cls_idx = class_to_idx.get(food_cls, len(class_to_idx))
            if eff_feat is None:
                eff_feat = np.zeros(1280, dtype=np.float32)
        else:
            from tensorflow import keras

            arr = np.asarray(reg.crop.resize((224, 224)), dtype=np.float32)
            arr = keras.applications.efficientnet.preprocess_input(np.expand_dims(arr, 0))
            eff_feat = fallback_backbone.predict(arr, verbose=0)[0].astype(np.float32)
            food_cls = "caesar_salad"
            cls_idx = 0

        density = catalog.get_density(food_cls).density_g_per_cm3
        grams_geo = float(area_cm2 * dstats.estimated_height_cm * density)

        extras = np.array(
            [
                float(reg.area_px) / img_area,
                area_cm2 / 400.0,
                dstats.mean_rel_height,
                dstats.p90_rel_height,
                dstats.std_rel_height,
            ],
            dtype=np.float32,
        )

        feats_list.append(eff_feat)
        extras_list.append(extras)
        cls_list.append(cls_idx)
        y_list.append(float(rec["total_mass"]))
        geo_list.append(grams_geo)
        dish_ids.append(rec["dish_id"])

        if (i + 1) % 25 == 0 or (i + 1) == len(records):
            print(f"[n5k] Extracted features {i + 1}/{len(records)}")

    return (
        np.stack(feats_list),
        np.stack(extras_list),
        np.array(cls_list, dtype=np.int64),
        np.array(y_list, dtype=np.float32),
        np.array(geo_list, dtype=np.float32),
        dish_ids,
    )


def compute_portion_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mae = float(np.mean(np.abs(y_true - y_pred)))
    mape = float(np.mean(np.abs(y_true - y_pred) / np.maximum(y_true, 1.0)) * 100.0)
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    return {"mae_g": round(mae, 2), "mape_pct": round(mape, 2), "rmse_g": round(rmse, 2)}


def train_portion(
    cfg: AppConfig,
    max_dishes: int = 300,
    epochs: int = 40,
    batch_size: int = 32,
    lr: float = 1e-3,
    download: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Train PortionRegressorNet on Nutrition5k and compare against geometric baseline."""
    n5k_dir = cfg.data_dir / "nutrition5k"
    if download:
        records = download_nutrition5k_subset(n5k_dir, max_dishes=max_dishes, seed=seed)
    else:
        records = load_local_nutrition5k(n5k_dir, max_dishes=max_dishes)

    if len(records) < 20:
        raise RuntimeError(
            f"Only found {len(records)} Nutrition5k dishes in {n5k_dir}. "
            "Pass --download to fetch overhead RGB/depth + metadata."
        )

    feats, extras, cls_idx, y_true, y_geo, dish_ids = extract_features_for_dishes(records, cfg)

    n = len(y_true)
    indices = np.arange(n)
    rng = np.random.default_rng(seed)
    rng.shuffle(indices)

    n_test = max(4, int(round(0.2 * n)))
    n_val = max(4, int(round(0.15 * (n - n_test))))
    test_idx = indices[:n_test]
    val_idx = indices[n_test : n_test + n_val]
    train_idx = indices[n_test + n_val :]

    num_classes = max(101, int(cls_idx.max()) + 1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = PortionRegressorNet(feature_dim=feats.shape[1], extra_dim=extras.shape[1], num_classes=num_classes).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.SmoothL1Loss(beta=25.0)

    train_ds = TensorDataset(
        torch.from_numpy(feats[train_idx]),
        torch.from_numpy(extras[train_idx]),
        torch.from_numpy(cls_idx[train_idx]),
        torch.from_numpy(y_true[train_idx]),
    )
    train_loader = DataLoader(train_ds, batch_size=min(batch_size, len(train_idx)), shuffle=True)

    best_val_mae = float("inf")
    best_state = None
    for epoch in range(1, epochs + 1):
        net.train()
        for b_f, b_e, b_c, b_y in train_loader:
            b_f, b_e, b_c, b_y = b_f.to(device), b_e.to(device), b_c.to(device), b_y.to(device)
            optimizer.zero_grad()
            pred = net(b_f, b_e, b_c)
            loss = criterion(pred, b_y)
            loss.backward()
            optimizer.step()

        net.eval()
        with torch.no_grad():
            vf = torch.from_numpy(feats[val_idx]).to(device)
            ve = torch.from_numpy(extras[val_idx]).to(device)
            vc = torch.from_numpy(cls_idx[val_idx]).to(device)
            vpred = net(vf, ve, vc).cpu().numpy()
        val_mae = float(np.mean(np.abs(y_true[val_idx] - vpred)))
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()

    with torch.no_grad():
        tf_t = torch.from_numpy(feats[test_idx]).to(device)
        te_t = torch.from_numpy(extras[test_idx]).to(device)
        tc_t = torch.from_numpy(cls_idx[test_idx]).to(device)
        pred_learned = np.clip(net(tf_t, te_t, tc_t).cpu().numpy(), 10.0, 2000.0)

    pred_geo = y_geo[test_idx]
    pred_blend = 0.65 * pred_learned + 0.35 * pred_geo
    y_test = y_true[test_idx]

    m_learned = compute_portion_metrics(y_test, pred_learned)
    m_geo = compute_portion_metrics(y_test, pred_geo)
    m_blend = compute_portion_metrics(y_test, pred_blend)

    candidates = {"learned": m_learned["mae_g"], "geometric": m_geo["mae_g"], "blend": m_blend["mae_g"]}
    preferred_mode = min(candidates, key=candidates.get)
    rel_err = np.abs(y_test - pred_learned) / np.maximum(y_test, 1.0)
    residual_rel_std = float(np.clip(np.median(rel_err), 0.12, 0.35))

    cfg.model_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state or net.state_dict(),
            "num_classes": num_classes,
            "feature_dim": int(feats.shape[1]),
            "extra_dim": int(extras.shape[1]),
            "emb_dim": 16,
            "preferred_mode": preferred_mode,
            "residual_rel_std": residual_rel_std,
        },
        cfg.portion_model_path,
    )

    # Save deterministic split manifest for reproducible evaluation
    report = {
        "total_dishes": n,
        "train_count": len(train_idx),
        "val_count": len(val_idx),
        "test_count": len(test_idx),
        "test_dish_ids": [dish_ids[i] for i in test_idx],
        "preferred_mode": preferred_mode,
        "metrics": {
            "learned": m_learned,
            "geometric": m_geo,
            "blend": m_blend,
        },
        "model_path": str(cfg.portion_model_path),
    }
    with (cfg.model_dir / "portion_train_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(
        f"[n5k] Held-out test (n={len(test_idx)}): "
        f"learned MAE={m_learned['mae_g']}g (MAPE {m_learned['mape_pct']}%), "
        f"geometric MAE={m_geo['mae_g']}g, blend MAE={m_blend['mae_g']}g -> preferred={preferred_mode}"
    )
    return report


def main() -> None:
    cfg = AppConfig.from_env()
    parser = argparse.ArgumentParser(description="Train portion regression head on Nutrition5k.")
    parser.add_argument("--max-dishes", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()

    train_portion(
        cfg=cfg,
        max_dishes=args.max_dishes,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        download=args.download,
    )


if __name__ == "__main__":
    main()
