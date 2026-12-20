"""Train and evaluate a separate UECFoodPixComplete semantic segmenter."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as functional
from PIL import Image
from torch.utils.data import DataLoader

from src.config import AppConfig
from src.external_datasets import FoodImageRecord, deduplicate_records, ensure_uecfoodpix_dataset
from src.uec_segmentation import (
    UEC_CLASS_COUNT,
    UECFoodPixDataset,
    create_uec_deeplab_model,
    decode_uec_mask,
    list_uec_ids,
    load_uec_categories,
    uec_metadata_root,
)


def _split_train_ids(ids: list[str], val_fraction: float, seed: int) -> tuple[list[str], list[str]]:
    if not 0.05 <= val_fraction <= 0.3:
        raise ValueError("Validation fraction must be between 0.05 and 0.30.")
    shuffled = list(ids)
    random.Random(seed).shuffle(shuffled)
    validation_count = max(1, int(round(len(shuffled) * val_fraction)))
    validation = shuffled[:validation_count]
    training = shuffled[validation_count:]
    if not training:
        raise ValueError("UECFoodPix training split is empty after validation separation.")
    return training, validation


def _load_resume_checkpoint(model: Any, model_dir: Path) -> None:
    checkpoint_path = Path(model_dir) / "uec_deeplabv3.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Cannot resume UEC training; checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("dataset") != "UECFoodPixComplete":
        raise ValueError(f"Checkpoint is not a UECFoodPixComplete model: {checkpoint_path}")
    if checkpoint.get("num_classes") != UEC_CLASS_COUNT or "state_dict" not in checkpoint:
        raise ValueError(f"UEC checkpoint is missing compatible model weights: {checkpoint_path}")
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    print(f"[uec-seg] Resuming weights from {checkpoint_path}.")


def _validate_uec_pairs(
    dataset_root: Path,
    train_ids: list[str],
    test_ids: list[str],
) -> tuple[list[FoodImageRecord], int]:
    records: list[FoodImageRecord] = []
    invalid_pairs = 0
    for split, ids in (("train", train_ids), ("test", test_ids)):
        for item_id in ids:
            image_path = dataset_root / split / "img" / f"{item_id}.jpg"
            mask_path = dataset_root / split / "mask" / f"{item_id}.png"
            try:
                with Image.open(image_path) as source:
                    image = source.convert("RGB")
                    image_size = image.size
                mask = decode_uec_mask(mask_path)
                if image_size != (mask.shape[1], mask.shape[0]):
                    raise ValueError(f"Image and mask dimensions do not match for UEC item {item_id}.")
                records.append(
                    FoodImageRecord(
                        path=str(image_path.resolve()),
                        label="uec_food",
                        source="UECFoodPixComplete",
                        source_split=split,
                    )
                )
            except (OSError, ValueError):
                invalid_pairs += 1
    return records, invalid_pairs


def _class_weights(dataset_root: Path, train_ids: list[str]) -> torch.Tensor:
    counts = np.zeros(UEC_CLASS_COUNT, dtype=np.float64)
    for index, item_id in enumerate(train_ids, start=1):
        labels = decode_uec_mask(dataset_root / "train" / "mask" / f"{item_id}.png")
        resized = Image.fromarray(labels).resize((80, 80), Image.Resampling.NEAREST)
        counts += np.bincount(np.asarray(resized).reshape(-1), minlength=UEC_CLASS_COUNT)
        if index % 1000 == 0:
            print(f"[uec-seg] counted mask pixels for {index}/{len(train_ids)} training images.")
    present = counts > 0
    frequency = counts / max(1.0, counts.sum())
    weights = np.zeros(UEC_CLASS_COUNT, dtype=np.float32)
    weights[present] = 1.0 / np.log(1.02 + frequency[present])
    weights[present] /= float(weights[present].mean())
    return torch.from_numpy(weights)


def _confusion_matrix(
    model: Any,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
) -> np.ndarray:
    matrix = np.zeros((UEC_CLASS_COUNT, UEC_CLASS_COUNT), dtype=np.int64)
    model.eval()
    with torch.inference_mode():
        for images, masks in loader:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=use_amp,
            ):
                logits = model(images)["out"]
            predictions = logits.argmax(dim=1)
            encoded = (masks * UEC_CLASS_COUNT + predictions).reshape(-1)
            matrix += torch.bincount(
                encoded,
                minlength=UEC_CLASS_COUNT * UEC_CLASS_COUNT,
            ).reshape(UEC_CLASS_COUNT, UEC_CLASS_COUNT).cpu().numpy()
    return matrix


def _metrics(matrix: np.ndarray, categories: list[str]) -> dict[str, Any]:
    true_count = matrix.sum(axis=1)
    predicted_count = matrix.sum(axis=0)
    true_positive = np.diag(matrix)
    union = true_count + predicted_count - true_positive
    iou = np.divide(true_positive, union, out=np.zeros_like(true_positive, dtype=float), where=union > 0)
    precision = np.divide(
        true_positive,
        predicted_count,
        out=np.zeros_like(true_positive, dtype=float),
        where=predicted_count > 0,
    )
    recall = np.divide(
        true_positive,
        true_count,
        out=np.zeros_like(true_positive, dtype=float),
        where=true_count > 0,
    )
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) > 0,
    )
    present = union > 0
    foreground_present = present.copy()
    foreground_present[0] = False
    per_class = {
        categories[index]: {
            "iou": float(iou[index]),
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "pixels": int(true_count[index]),
        }
        for index in range(UEC_CLASS_COUNT)
    }
    return {
        "pixel_accuracy": float(true_positive.sum() / max(1, matrix.sum())),
        "mean_iou": float(iou[present].mean()) if np.any(present) else 0.0,
        "foreground_mean_iou": (
            float(iou[foreground_present].mean()) if np.any(foreground_present) else 0.0
        ),
        "macro_precision": (
            float(precision[foreground_present].mean()) if np.any(foreground_present) else 0.0
        ),
        "macro_recall": float(recall[foreground_present].mean()) if np.any(foreground_present) else 0.0,
        "macro_f1": float(f1[foreground_present].mean()) if np.any(foreground_present) else 0.0,
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
        "evaluated_pixels": int(true_count.sum()),
    }


def _plot_confusion_matrix(matrix: np.ndarray, output_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(16, 14))
    axis.imshow(matrix, interpolation="nearest", cmap="Blues", norm="log")
    axis.set_title("UECFoodPixComplete Pixel Confusion Matrix (log scale)")
    axis.set_xlabel("Predicted class ID")
    axis.set_ylabel("True class ID")
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def train(
    data_dir: Path,
    model_dir: Path,
    dataset_root: Path | None = None,
    epochs: int = 12,
    batch_size: int = 2,
    learning_rate: float = 1e-4,
    accumulation_steps: int = 2,
    val_fraction: float = 0.1,
    seed: int = 42,
    download: bool = False,
    resume: bool = False,
) -> dict[str, Any]:
    if epochs < 1 or batch_size < 2 or accumulation_steps < 1:
        raise ValueError("epochs and accumulation_steps must be positive, and batch_size must be at least 2.")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    dataset_root = Path(dataset_root or ensure_uecfoodpix_dataset(data_dir, download=download))
    categories = load_uec_categories(uec_metadata_root(dataset_root) / "category.txt")
    official_train_ids = list_uec_ids(dataset_root, "train")
    official_test_ids = list_uec_ids(dataset_root, "test")
    records, invalid_pairs = _validate_uec_pairs(
        dataset_root,
        official_train_ids,
        official_test_ids,
    )
    unique_records, deduplication = deduplicate_records(records)
    train_ids = sorted(
        Path(record.path).stem for record in unique_records if record.source_split == "train"
    )
    test_ids = sorted(
        Path(record.path).stem for record in unique_records if record.source_split == "test"
    )
    if not train_ids or not test_ids:
        raise ValueError("UECFoodPix has no usable train/test pairs after integrity and duplicate checks.")
    train_ids, validation_ids = _split_train_ids(train_ids, val_fraction, seed)
    if set(train_ids).intersection(test_ids):
        raise RuntimeError("UECFoodPix image IDs leaked across the final train/test split.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    train_loader = DataLoader(
        UECFoodPixDataset(dataset_root, train_ids, split="train", training=True),
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=0,
        pin_memory=True,
    )
    validation_loader = DataLoader(
        UECFoodPixDataset(dataset_root, validation_ids, split="train", training=False),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )
    test_loader = DataLoader(
        UECFoodPixDataset(dataset_root, test_ids, split="test", training=False),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )
    class_weights = _class_weights(dataset_root, train_ids).to(device)
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    model = create_uec_deeplab_model(pretrained_backbone=True).to(device)
    if resume:
        _load_resume_checkpoint(model, model_dir)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    candidate_path = model_dir / "uec_deeplabv3.candidate.pt"
    if candidate_path.exists():
        raise FileExistsError(f"Candidate checkpoint already exists: {candidate_path}")
    best_val_iou = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float]] = []
    stale_epochs = 0
    patience = 3

    print(
        f"[uec-seg] {len(train_ids)} train, {len(validation_ids)} validation, "
        f"{len(test_ids)} official test images; training on {device}."
    )
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        sample_count = 0
        for batch_index, (images, masks) in enumerate(train_loader, start=1):
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=use_amp,
            ):
                logits = model(images)["out"]
                loss = functional.cross_entropy(logits, masks, weight=class_weights)
                scaled_loss = loss / accumulation_steps
            scaler.scale(scaled_loss).backward()
            if batch_index % accumulation_steps == 0 or batch_index == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            loss_sum += float(loss.item()) * len(images)
            sample_count += len(images)
            if batch_index % 500 == 0:
                print(f"[uec-seg] epoch {epoch}/{epochs}, batch {batch_index}/{len(train_loader)}")

        validation_matrix = _confusion_matrix(model, validation_loader, device, use_amp)
        validation_metrics = _metrics(validation_matrix, categories)
        epoch_metrics = {
            "epoch": epoch,
            "train_loss": loss_sum / max(1, sample_count),
            "validation_pixel_accuracy": validation_metrics["pixel_accuracy"],
            "validation_mean_iou": validation_metrics["mean_iou"],
            "validation_foreground_mean_iou": validation_metrics["foreground_mean_iou"],
        }
        history.append(epoch_metrics)
        print(
            f"[uec-seg] epoch {epoch}/{epochs}: loss={epoch_metrics['train_loss']:.4f}, "
            f"val_mIoU={epoch_metrics['validation_mean_iou']:.4f}, "
            f"val_food_mIoU={epoch_metrics['validation_foreground_mean_iou']:.4f}"
        )
        score = validation_metrics["foreground_mean_iou"]
        if score > best_val_iou:
            best_val_iou = score
            best_state = {
                name: value.detach().cpu().clone() for name, value in model.state_dict().items()
            }
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                print(f"[uec-seg] Early stopping at epoch {epoch}.")
                break

    if best_state is None:
        raise RuntimeError("Segmentation training did not produce a validated model.")
    model.load_state_dict(best_state)
    test_matrix = _confusion_matrix(model, test_loader, device, use_amp)
    test_metrics = _metrics(test_matrix, categories)
    torch.save(
        {
            "state_dict": best_state,
            "class_names": categories,
            "num_classes": UEC_CLASS_COUNT,
            "input_size": list((320, 320)),
            "dataset": "UECFoodPixComplete",
            "dataset_license": "Non-commercial research only.",
            "validation_foreground_mean_iou": best_val_iou,
            "test_metrics_summary": {
                key: value
                for key, value in test_metrics.items()
                if key not in {"per_class", "confusion_matrix"}
            },
        },
        candidate_path,
    )
    final_path = model_dir / "uec_deeplabv3.pt"
    previous_validation_iou = None
    promote = True
    if final_path.exists():
        existing = torch.load(final_path, map_location="cpu", weights_only=True)
        previous_validation_iou = existing.get("validation_foreground_mean_iou")
        if previous_validation_iou is None:
            promote = False
        else:
            promote = best_val_iou > float(previous_validation_iou)
    if promote and final_path.exists():
        backup_path = model_dir / "uec_deeplabv3.previous.pt"
        if backup_path.exists():
            raise FileExistsError(f"Refusing to overwrite previous UEC checkpoint {backup_path}.")
        final_path.replace(backup_path)
    if promote:
        candidate_path.replace(final_path)
    else:
        final_path = candidate_path

    matrix_path = model_dir / "uec_segmentation_confusion_matrix.npy"
    np.save(matrix_path, test_matrix)
    confusion_plot_path = model_dir / "uec_segmentation_confusion_matrix.png"
    _plot_confusion_matrix(test_matrix, confusion_plot_path)
    report = {
        "dataset": "UECFoodPixComplete",
        "dataset_license": "Non-commercial research only.",
        "split": {
            "official_train": len(official_train_ids),
            "official_test": len(official_test_ids),
            "train": len(train_ids),
            "validation": len(validation_ids),
            "test": len(test_ids),
            "official_test_not_moved": True,
            "seed": seed,
        },
        "data_quality": {
            "corrupt_image_mask_pairs_excluded": invalid_pairs,
            **deduplication,
        },
        "class_count": UEC_CLASS_COUNT,
        "history": history,
        "best_validation_foreground_mean_iou": best_val_iou,
        "previous_validation_foreground_mean_iou": previous_validation_iou,
        "promoted": promote,
        "test": test_metrics,
        "artifacts": {
            "checkpoint": str(final_path),
            "confusion_matrix": str(matrix_path),
            "confusion_matrix_plot": str(confusion_plot_path),
        },
        "evaluation_note": "The official test split was used only for the final evaluation.",
    }
    report_path = model_dir / "uec_segmentation_training_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[uec-seg] held-out test: pixel accuracy={test_metrics['pixel_accuracy']:.4f}, "
        f"mIoU={test_metrics['mean_iou']:.4f}, "
        f"food mIoU={test_metrics['foreground_mean_iou']:.4f}"
    )
    print(f"[uec-seg] Report: {report_path}")
    return report


def main() -> None:
    config = AppConfig.from_env()
    parser = argparse.ArgumentParser(description="Train a separate UECFoodPixComplete segmenter.")
    parser.add_argument("--data-dir", type=Path, default=config.data_dir)
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--model-dir", type=Path, default=config.model_dir)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--accumulation-steps", type=int, default=2)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true", help="Continue from model-dir/uec_deeplabv3.pt.")
    args = parser.parse_args()
    train(
        args.data_dir,
        args.model_dir,
        dataset_root=args.dataset_root,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        accumulation_steps=args.accumulation_steps,
        val_fraction=args.val_fraction,
        seed=args.seed,
        download=args.download,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
