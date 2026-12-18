"""Evaluate portion estimation on Nutrition5k held-out split and optional self-collected weighed meals."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.config import AppConfig
from src.portion import InferencePipeline
from src.train_portion import compute_portion_metrics, load_local_nutrition5k


def evaluate_nutrition5k(cfg: AppConfig, max_dishes: int = 200) -> dict[str, Any]:
    """Evaluate the InferencePipeline on Nutrition5k dishes (using held-out test IDs if present)."""
    report_path = cfg.model_dir / "portion_train_report.json"
    all_dishes = load_local_nutrition5k(cfg.data_dir / "nutrition5k", max_dishes=None)
    if not all_dishes:
        raise FileNotFoundError("No local Nutrition5k dishes found. Run train_portion.py --download first.")

    if report_path.exists():
        with report_path.open("r", encoding="utf-8") as f:
            train_report = json.load(f)
        test_ids = set(train_report.get("test_dish_ids", []))
        if test_ids:
            dishes = [d for d in all_dishes if d["dish_id"] in test_ids]
            if not dishes:
                raise RuntimeError(
                    "None of the held-out test_dish_ids in portion_train_report.json were found locally."
                )
        else:
            dishes = all_dishes[:max_dishes]
    else:
        dishes = all_dishes[:max_dishes]

    pipeline = InferencePipeline(cfg)
    y_true: list[float] = []
    y_pred: list[float] = []
    y_geo: list[float] = []

    for dish in dishes:
        img = Image.open(dish["rgb_path"]).convert("RGB")
        res = pipeline.estimate_portion(img)
        total_est = sum(item["grams"] for item in res["items"])
        total_geo = sum(item["grams_geometric"] for item in res["items"])
        y_true.append(float(dish["total_mass"]))
        y_pred.append(float(total_est))
        y_geo.append(float(total_geo))

    y_true_arr = np.array(y_true, dtype=np.float32)
    y_pred_arr = np.array(y_pred, dtype=np.float32)
    y_geo_arr = np.array(y_geo, dtype=np.float32)

    metrics = {
        "n_dishes": len(dishes),
        "pipeline_metrics": compute_portion_metrics(y_true_arr, y_pred_arr),
        "geometric_metrics": compute_portion_metrics(y_true_arr, y_geo_arr),
    }

    cfg.model_dir.mkdir(parents=True, exist_ok=True)
    with (cfg.model_dir / "portion_eval_report.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(y_true_arr, y_pred_arr, alpha=0.65, label="Pipeline Estimate")
    lim = float(max(y_true_arr.max(), y_pred_arr.max(), 100.0))
    ax.plot([0, lim], [0, lim], "r--", label="Ideal (y = x)")
    ax.set_xlabel("Actual Weight (g)")
    ax.set_ylabel("Estimated Weight (g)")
    ax.set_title("Nutrition5k Held-Out Portion Evaluation")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(cfg.model_dir / "portion_eval_scatter.png", dpi=150)
    plt.close(fig)

    print(f"Nutrition5k Eval (n={len(dishes)}): {metrics['pipeline_metrics']}")
    return metrics


def evaluate_self_collected(cfg: AppConfig, csv_path: Path) -> dict[str, Any]:
    """
    Evaluate a self-collected kitchen-scale dataset CSV.

    Expected CSV columns:
      image_path, food_class, actual_grams, angle (overhead|45deg), reference_present (true|false)
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Self-collected CSV not found: {csv_path}")

    pipeline = InferencePipeline(cfg)
    rows_out: list[dict[str, Any]] = []
    per_class_gram_err: dict[str, list[float]] = defaultdict(list)
    per_class_kcal_err: dict[str, list[float]] = defaultdict(list)

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            img_path = Path(row["image_path"])
            if not img_path.is_absolute():
                img_path = csv_path.parent / img_path
            food_cls = row["food_class"].strip()
            actual_g = float(row["actual_grams"])

            img = Image.open(img_path).convert("RGB")
            res = pipeline.estimate_portion(img)
            est_g = float(sum(item["grams"] for item in res["items"]))

            actual_nutr = pipeline.catalog.calculate(food_cls, actual_g)
            est_nutr = pipeline.catalog.calculate(food_cls, est_g)

            g_err = abs(actual_g - est_g)
            kcal_err = abs(actual_nutr["kcal"] - est_nutr["kcal"])
            per_class_gram_err[food_cls].append(g_err)
            per_class_kcal_err[food_cls].append(kcal_err)

            rows_out.append(
                {
                    "image": str(img_path),
                    "food_class": food_cls,
                    "angle": row.get("angle", "unknown"),
                    "actual_grams": actual_g,
                    "estimated_grams": round(est_g, 1),
                    "gram_abs_error": round(g_err, 1),
                    "kcal_abs_error": round(kcal_err, 1),
                    "calibrated": res["calibration"]["calibrated"],
                }
            )

    per_class_summary = {
        cls_name: {
            "count": len(per_class_gram_err[cls_name]),
            "mae_grams": round(float(np.mean(per_class_gram_err[cls_name])), 2),
            "mae_kcal": round(float(np.mean(per_class_kcal_err[cls_name])), 2),
        }
        for cls_name in sorted(per_class_gram_err.keys())
    }
    overall_mae_g = round(float(np.mean([r["gram_abs_error"] for r in rows_out])), 2) if rows_out else 0.0
    overall_mae_kcal = round(float(np.mean([r["kcal_abs_error"] for r in rows_out])), 2) if rows_out else 0.0

    summary = {
        "count": len(rows_out),
        "overall_mae_grams": overall_mae_g,
        "overall_mae_kcal": overall_mae_kcal,
        "per_class": per_class_summary,
        "items": rows_out,
    }
    out_file = cfg.model_dir / "self_collected_eval_report.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Self-collected Eval (n={len(rows_out)}): MAE={overall_mae_g} g, {overall_mae_kcal} kcal")
    return summary


def main() -> None:
    cfg = AppConfig.from_env()
    parser = argparse.ArgumentParser(description="Evaluate portion estimation pipeline.")
    parser.add_argument("--max-dishes", type=int, default=200)
    parser.add_argument("--self-collected-csv", type=Path, default=None)
    args = parser.parse_args()

    if args.self_collected_csv:
        evaluate_self_collected(cfg, args.self_collected_csv)
    else:
        evaluate_nutrition5k(cfg, max_dishes=args.max_dishes)


if __name__ == "__main__":
    main()
