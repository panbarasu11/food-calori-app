"""Train a food-specific linear head over frozen CLIP image embeddings."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from src.config import AppConfig
from src.data_utils import (
    HF_INDIAN_FOOD_DATASET,
    HF_INDIAN_FOOD_REVISION,
    ensure_food101,
    ensure_indian_food_dataset,
    load_class_names,
    load_food101_splits,
    load_indian_food_splits,
)
from src.predict import FoodClassifier


class _ImageDataset:
    def __init__(self, items: list[tuple[str, int]]) -> None:
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> tuple[Image.Image, int]:
        path, label = self.items[index]
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        return image, label


def _combined_splits(
    data_dir: Path,
    model_dir: Path,
    max_per_class: int | None,
    seed: int,
) -> tuple[
    list[tuple[str, int]],
    list[tuple[str, int]],
    list[tuple[str, int]],
    list[str],
]:
    food101_dir = ensure_food101(data_dir, download=False)
    indian_food_dir = ensure_indian_food_dataset(data_dir, download=False)
    classes_file = food101_dir / "meta" / "classes.txt"
    if not classes_file.exists():
        raise FileNotFoundError(f"Food-101 class list not found: {classes_file}")
    food101_classes = [
        line.strip()
        for line in classes_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    current_class_names_path = model_dir / "class_names.json"
    current_names = (
        load_class_names(current_class_names_path)
        if current_class_names_path.exists()
        else []
    )
    international_classes = [name for name in current_names if name in food101_classes]
    if not international_classes:
        international_classes = food101_classes
    international_classes = [
        name
        for name in international_classes
        if any((food101_dir / "images" / name).glob("*.jpg"))
    ]
    if not international_classes:
        raise ValueError("No current Food-101 classes have local images to preserve.")

    food_train, food_val, food_test, _ = load_food101_splits(
        food101_dir,
        max_per_class=max_per_class,
        seed=seed,
        class_names=international_classes,
    )
    manifest_path = indian_food_dir / "dataset_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    indian_classes = list(manifest.get("class_names", []))
    if len(indian_classes) != 43:
        raise ValueError(f"Expected 43 Indian-food labels in {manifest_path}.")

    class_names = international_classes + [
        name for name in sorted(indian_classes) if name not in international_classes
    ]
    class_to_idx = {name: index for index, name in enumerate(class_names)}
    indian_train, indian_val, indian_test = load_indian_food_splits(
        indian_food_dir,
        class_to_idx,
        max_per_class=max_per_class,
        seed=seed,
    )
    train_items = food_train + indian_train
    val_items = food_val + indian_val
    test_items = food_test + indian_test
    if not train_items or not val_items or not test_items:
        raise ValueError("Combined train, validation, and test splits must all contain images.")
    return train_items, val_items, test_items, class_names


def _collate(processor: Any, batch: list[tuple[Image.Image, int]]) -> tuple[Any, Any]:
    images, labels = zip(*batch)
    inputs = processor(images=list(images), return_tensors="pt")
    return inputs["pixel_values"], np.asarray(labels, dtype=np.int64)


def _extract_features(
    items: list[tuple[str, int]],
    processor: Any,
    encoder: Any,
    device: Any,
    batch_size: int,
    split_name: str,
) -> tuple[Any, Any]:
    import torch
    from torch.utils.data import DataLoader

    loader = DataLoader(
        _ImageDataset(items),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=lambda batch: _collate(processor, batch),
    )
    feature_batches = []
    label_batches = []
    with torch.inference_mode():
        for batch_idx, (pixels, labels) in enumerate(loader, start=1):
            outputs = encoder.vision_model(pixel_values=pixels.to(device))
            features = encoder.visual_projection(outputs.pooler_output)
            features = torch.nn.functional.normalize(features, dim=-1)
            feature_batches.append(features.cpu())
            label_batches.append(torch.as_tensor(labels, dtype=torch.long))
            if batch_idx % 100 == 0:
                print(f"[indian-food] Encoded {split_name}: {batch_idx * batch_size}/{len(items)}")
    return torch.cat(feature_batches), torch.cat(label_batches)


def _accuracy(logits: Any, labels: Any, top_k: int = 1) -> float:
    import torch

    k = min(top_k, logits.shape[1])
    predictions = torch.topk(logits, k=k, dim=1).indices
    return float((predictions == labels.unsqueeze(1)).any(dim=1).float().mean().item())


def train(
    data_dir: Path,
    model_dir: Path,
    epochs: int = 40,
    batch_size: int = 256,
    image_batch_size: int = 32,
    learning_rate: float = 1e-2,
    max_per_class: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Train and evaluate a supervised 53-class linear head using the local GPU when available."""
    import torch
    import torch.nn as nn
    from transformers import CLIPModel, CLIPProcessor

    if epochs < 1 or batch_size < 1 or image_batch_size < 1:
        raise ValueError("epochs and batch sizes must be positive.")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    train_items, val_items, test_items, class_names = _combined_splits(
        data_dir,
        model_dir,
        max_per_class,
        seed,
    )
    model_id = FoodClassifier.CLIP_MODEL_ID
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"[indian-food] Encoding {len(train_items)} train, {len(val_items)} validation, "
        f"{len(test_items)} test images for {len(class_names)} labels on {device}."
    )

    processor = CLIPProcessor.from_pretrained(model_id)
    encoder = CLIPModel.from_pretrained(model_id).to(device)
    encoder.eval()
    train_x, train_y = _extract_features(
        train_items, processor, encoder, device, image_batch_size, "train"
    )
    val_x, val_y = _extract_features(
        val_items, processor, encoder, device, image_batch_size, "validation"
    )
    test_x, test_y = _extract_features(
        test_items, processor, encoder, device, image_batch_size, "test"
    )
    del encoder
    if device.type == "cuda":
        torch.cuda.empty_cache()

    train_x, train_y = train_x.to(device), train_y.to(device)
    val_x, val_y = val_x.to(device), val_y.to(device)
    test_x, test_y = test_x.to(device), test_y.to(device)
    num_classes = len(class_names)
    counts = torch.bincount(train_y, minlength=num_classes).float()
    if torch.any(counts == 0):
        raise ValueError("Every output class must have at least one training image.")
    class_weights = len(train_y) / (num_classes * counts)
    head = nn.Linear(train_x.shape[1], num_classes).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=learning_rate, weight_decay=1e-3)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    best_val_accuracy = -1.0
    best_state: dict[str, Any] | None = None
    patience = 6
    epochs_without_improvement = 0
    history: list[dict[str, float]] = []
    for epoch in range(1, epochs + 1):
        head.train()
        indices = torch.randperm(len(train_y), device=device)
        total_loss = 0.0
        for start in range(0, len(indices), batch_size):
            batch_indices = indices[start : start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            logits = head(train_x[batch_indices])
            loss = criterion(logits, train_y[batch_indices])
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(batch_indices)

        head.eval()
        with torch.no_grad():
            val_logits = head(val_x)
            val_accuracy = _accuracy(val_logits, val_y)
            val_top5_accuracy = _accuracy(val_logits, val_y, top_k=5)
        epoch_metrics = {
            "epoch": float(epoch),
            "train_loss": total_loss / len(train_y),
            "val_accuracy": val_accuracy,
            "val_top5_accuracy": val_top5_accuracy,
        }
        history.append(epoch_metrics)
        print(
            f"[indian-food] Epoch {epoch}/{epochs}: "
            f"loss={epoch_metrics['train_loss']:.4f}, "
            f"val_top1={val_accuracy:.4f}, val_top5={val_top5_accuracy:.4f}"
        )

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_state = {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"[indian-food] Early stopping after {epoch} epochs.")
                break

    if best_state is None:
        raise RuntimeError("Training did not produce a valid classifier checkpoint.")
    head.load_state_dict(best_state)
    head.eval()
    with torch.no_grad():
        test_logits = head(test_x)
        test_accuracy = _accuracy(test_logits, test_y)
        test_top5_accuracy = _accuracy(test_logits, test_y, top_k=5)

    counts_by_class = {
        name: int(count.item()) for name, count in zip(class_names, counts, strict=True)
    }
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = model_dir / "clip_food_classifier.pt"
    candidate_path = checkpoint_path.with_name(f"{checkpoint_path.stem}.candidate{checkpoint_path.suffix}")
    checkpoint = {
        "state_dict": best_state,
        "class_names": class_names,
        "embedding_dim": int(train_x.shape[1]),
        "model_id": model_id,
        "dataset": HF_INDIAN_FOOD_DATASET,
        "dataset_revision": HF_INDIAN_FOOD_REVISION,
        "dataset_license": "CC-BY-4.0",
        "food101_classes": [name for name in class_names if name not in set(
            json.loads((Path(data_dir) / "indian-food-43" / "dataset_manifest.json").read_text(
                encoding="utf-8"
            ))["class_names"]
        )],
        "class_sample_counts": counts_by_class,
        "validation_accuracy": best_val_accuracy,
        "test_accuracy": test_accuracy,
        "test_top5_accuracy": test_top5_accuracy,
    }
    try:
        torch.save(checkpoint, candidate_path)
        candidate_path.replace(checkpoint_path)
    except Exception:
        if candidate_path.exists():
            candidate_path.unlink()
        raise

    report = {
        "num_classes": num_classes,
        "class_names": class_names,
        "class_sample_counts": counts_by_class,
        "dataset_sources": ["Food-101 current classes", HF_INDIAN_FOOD_DATASET],
        "dataset_revision": HF_INDIAN_FOOD_REVISION,
        "license": "CC-BY-4.0",
        "train_samples": len(train_items),
        "validation_samples": len(val_items),
        "test_samples": len(test_items),
        "best_validation_accuracy": best_val_accuracy,
        "test_accuracy": test_accuracy,
        "test_top5_accuracy": test_top5_accuracy,
        "history": history,
        "checkpoint_path": str(checkpoint_path),
    }
    report_path = model_dir / "indian_food_training_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[indian-food] Held-out test: top1={test_accuracy:.4f}, "
        f"top5={test_top5_accuracy:.4f} (n={len(test_items)})."
    )
    print(f"[indian-food] Saved trained food head to {checkpoint_path}")
    return report


def main() -> None:
    cfg = AppConfig.from_env()
    parser = argparse.ArgumentParser(
        description="Train a CLIP food-classification head on 43 Indian foods and current Food-101 classes."
    )
    parser.add_argument("--data-dir", type=Path, default=cfg.data_dir)
    parser.add_argument("--model-dir", type=Path, default=cfg.model_dir)
    parser.add_argument("--download", action="store_true", help="Download the 43-class dataset if needed.")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=256, help="Classifier-head batch size.")
    parser.add_argument("--image-batch-size", type=int, default=32, help="CLIP image encoding batch size.")
    parser.add_argument("--learning-rate", type=float, default=1e-2)
    parser.add_argument("--max-per-class", type=int, default=None, help="Cap each class in every data split.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.download:
        ensure_indian_food_dataset(args.data_dir, download=True)
    train(
        data_dir=args.data_dir,
        model_dir=args.model_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        image_batch_size=args.image_batch_size,
        learning_rate=args.learning_rate,
        max_per_class=args.max_per_class,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
