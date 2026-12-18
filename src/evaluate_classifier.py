"""Evaluate the trained EfficientNetB0 Food-101 classifier on the official test split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow import keras

from src.config import AppConfig
from src.data_utils import (
    ensure_food101,
    load_class_names,
    load_food101_splits,
    load_indian_food_splits,
)
from src.train_classifier import build_tf_dataset


def plot_confusion_matrix(cm: np.ndarray, class_names: list[str], output_path: Path) -> None:
    """Save a legible confusion matrix plot (full or compact heatmap)."""
    n = len(class_names)
    fig_size = max(8, min(24, n * 0.25 + 4))
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(f"Food Classifier Confusion Matrix ({n} classes)")
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")

    if n <= 20:
        ticks = np.arange(n)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(class_names, fontsize=8)
    else:
        step = max(1, n // 15)
        ticks = np.arange(0, n, step)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels([class_names[i] for i in ticks], rotation=45, ha="right", fontsize=7)
        ax.set_yticklabels([class_names[i] for i in ticks], fontsize=7)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def evaluate(
    data_dir: Path,
    model_path: Path,
    class_names_path: Path,
    output_dir: Path,
    batch_size: int = 32,
    max_per_class: int | None = None,
) -> dict:
    """Evaluate Top-1, Top-5, confusion matrix, and classification report on test split."""
    food101_dir = ensure_food101(data_dir, download=False)
    class_names = load_class_names(class_names_path)

    _, _, test_items, loaded_classes = load_food101_splits(
        food101_dir=food101_dir,
        max_per_class=max_per_class,
        class_names=class_names,
    )
    if loaded_classes != class_names:
        # Remap indices to match saved class_names ordering
        cls_map = {c: i for i, c in enumerate(class_names)}
        remapped = []
        for path_str, old_idx in test_items:
            cname = loaded_classes[old_idx]
            if cname in cls_map:
                remapped.append((path_str, cls_map[cname]))
        test_items = remapped

    classes_file = food101_dir / "meta" / "classes.txt"
    food101_classes = {
        line.strip()
        for line in classes_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    indian_classes = set(class_names) - food101_classes
    if indian_classes:
        indian_food_dir = Path(data_dir) / "indian-food-43"
        manifest_path = indian_food_dir / "dataset_manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"Indian-food test split is missing. Expected dataset manifest: {manifest_path}"
            )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_classes = set(manifest.get("class_names", []))
        if not indian_classes.issubset(manifest_classes):
            raise ValueError("The classifier's Indian-food classes do not match the local test dataset.")
        _, _, indian_test_items = load_indian_food_splits(
            indian_food_dir,
            {name: index for index, name in enumerate(class_names)},
            max_per_class=max_per_class,
        )
        test_items.extend(indian_test_items)

    test_ds = build_tf_dataset(test_items, batch_size=batch_size, training=False, cache=False)
    model = keras.models.load_model(model_path)

    probs = model.predict(test_ds, verbose=1)
    y_true = np.array([lbl for _, lbl in test_items], dtype=np.int64)
    y_pred_top1 = np.argmax(probs, axis=1)

    top1_acc = float(np.mean(y_pred_top1 == y_true))
    k = min(5, probs.shape[1])
    top5_preds = np.argsort(probs, axis=1)[:, -k:]
    top5_acc = float(np.mean([y_true[i] in top5_preds[i] for i in range(len(y_true))]))

    cm = confusion_matrix(y_true, y_pred_top1, labels=list(range(len(class_names))))
    report_txt = classification_report(
        y_true,
        y_pred_top1,
        labels=list(range(len(class_names))),
        target_names=class_names,
        zero_division=0,
    )
    report_dict = classification_report(
        y_true,
        y_pred_top1,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_confusion_matrix(cm, class_names, output_dir / "confusion_matrix.png")

    with (output_dir / "classification_report.txt").open("w", encoding="utf-8") as f:
        f.write(f"Top-1 Accuracy: {top1_acc:.4f}\n")
        f.write(f"Top-{k} Accuracy: {top5_acc:.4f}\n")
        f.write(f"Test Samples: {len(y_true)}\n\n")
        f.write(report_txt)

    metrics = {
        "top1_accuracy": round(top1_acc, 4),
        "top5_accuracy": round(top5_acc, 4),
        "top_k": k,
        "num_classes": len(class_names),
        "test_samples": int(len(y_true)),
        "per_class": report_dict,
    }
    with (output_dir / "eval_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"Test Evaluation -> Top-1: {top1_acc:.4f}, Top-{k}: {top5_acc:.4f} (n={len(y_true)})")
    return metrics


def main() -> None:
    cfg = AppConfig.from_env()
    parser = argparse.ArgumentParser(description="Evaluate Food-101 classifier on test split.")
    parser.add_argument("--data-dir", type=Path, default=cfg.data_dir)
    parser.add_argument("--model-path", type=Path, default=cfg.classifier_path)
    parser.add_argument("--class-names", type=Path, default=cfg.class_names_path)
    parser.add_argument("--output-dir", type=Path, default=cfg.model_dir)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-per-class", type=int, default=None)
    args = parser.parse_args()

    evaluate(
        data_dir=args.data_dir,
        model_path=args.model_path,
        class_names_path=args.class_names,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        max_per_class=args.max_per_class,
    )


if __name__ == "__main__":
    main()
