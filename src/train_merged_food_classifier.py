"""Fine-tune the existing CLIP pipeline on the leakage-safe merged dataset."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageEnhance, ImageOps
from sklearn.metrics import classification_report, confusion_matrix

from src.config import AppConfig
from src.external_datasets import load_manifest_items
from src.labels import canonicalize_label
from src.predict import FoodClassifier


class _FoodImageDataset:
    def __init__(self, items: list[tuple[str, int]], training: bool = False) -> None:
        self.items = items
        self.training = training

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> tuple[Image.Image, int]:
        path, label = self.items[index]
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        if self.training:
            if random.random() < 0.5:
                image = ImageOps.mirror(image)
            if random.random() < 0.3:
                image = ImageEnhance.Color(image).enhance(random.uniform(0.85, 1.15))
            if random.random() < 0.3:
                image = ImageEnhance.Contrast(image).enhance(random.uniform(0.9, 1.1))
        return image, label


def _collate(processor: Any, batch: list[tuple[Image.Image, int]]) -> tuple[Any, Any]:
    import torch

    images, labels = zip(*batch)
    pixels = processor(images=list(images), return_tensors="pt")["pixel_values"]
    return pixels, torch.tensor(labels, dtype=torch.long)


def _loader(
    items: list[tuple[str, int]],
    processor: Any,
    batch_size: int,
    training: bool,
    sampler: Any = None,
) -> Any:
    from torch.utils.data import DataLoader

    return DataLoader(
        _FoodImageDataset(items, training=training),
        batch_size=batch_size,
        shuffle=training and sampler is None,
        sampler=sampler,
        num_workers=0,
        pin_memory=True,
        collate_fn=lambda batch: _collate(processor, batch),
    )


def _set_fine_tuning_layers(model: Any, fine_tune_layers: int) -> list[Any]:
    if fine_tune_layers < 1:
        raise ValueError("At least one CLIP vision-transformer block must be fine-tuned.")
    layers = model.vision_model.encoder.layers
    if fine_tune_layers > len(layers):
        raise ValueError(f"fine_tune_layers cannot exceed the {len(layers)} CLIP vision blocks.")
    for parameter in model.parameters():
        parameter.requires_grad = False
    selected = list(layers[-fine_tune_layers:])
    for layer in selected:
        for parameter in layer.parameters():
            parameter.requires_grad = True
    for module in (model.vision_model.post_layernorm, model.visual_projection):
        for parameter in module.parameters():
            parameter.requires_grad = True
    return selected


def _image_features(model: Any, pixel_values: Any) -> Any:
    outputs = model.vision_model(pixel_values=pixel_values)
    features = model.visual_projection(outputs.pooler_output)
    return features / features.norm(dim=-1, keepdim=True).clamp(min=1e-12)


def _text_features(model: Any, processor: Any, class_names: list[str], device: Any) -> Any:
    import torch
    import torch.nn.functional as functional

    prompts = [f"a photo of {name.replace('_', ' ')} food" for name in class_names]
    feature_batches = []
    with torch.inference_mode():
        for start in range(0, len(prompts), 64):
            batch = processor(
                text=prompts[start : start + 64],
                padding=True,
                truncation=True,
                return_tensors="pt",
            )
            text_output = model.text_model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch.get("attention_mask", None).to(device)
                if batch.get("attention_mask") is not None
                else None,
            )
            feature_batches.append(model.text_projection(text_output.pooler_output))
    return functional.normalize(torch.cat(feature_batches, dim=0), dim=-1)


def _load_old_head(model_dir: Path, device: Any) -> tuple[Any | None, list[str]]:
    import torch
    import torch.nn as nn

    checkpoint_path = Path(model_dir) / "clip_food_classifier.pt"
    if not checkpoint_path.exists():
        return None, []
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("model_id") != FoodClassifier.CLIP_MODEL_ID:
        raise RuntimeError(f"Existing classifier head has an unsupported model id: {checkpoint_path}")
    class_names = checkpoint.get("class_names")
    embedding_dim = int(checkpoint.get("embedding_dim", 0))
    if not isinstance(class_names, list) or not class_names or embedding_dim <= 0:
        raise RuntimeError(f"Existing classifier head is invalid: {checkpoint_path}")
    head = nn.Linear(embedding_dim, len(class_names))
    head.load_state_dict(checkpoint["state_dict"])
    head = head.to(device).eval()
    return head, class_names


def _predict_split(
    model: Any,
    head: Any | None,
    head_class_names: list[str],
    class_names: list[str],
    items: list[tuple[str, int]],
    processor: Any,
    text_features: Any,
    device: Any,
    batch_size: int,
    split_name: str = "evaluation",
) -> tuple[np.ndarray, np.ndarray]:
    import torch

    model.eval()
    if head is not None:
        head.eval()
    loader = _loader(items, processor, batch_size, training=False)
    target_batches: list[np.ndarray] = []
    predicted_batches: list[np.ndarray] = []
    label_indices = {name: index for index, name in enumerate(class_names)}
    head_to_class = [
        label_indices.get(canonicalize_label(name)) for name in head_class_names
    ]
    logit_scale = model.logit_scale.exp().detach()
    with torch.inference_mode():
        for batch_index, (pixels, labels) in enumerate(loader, start=1):
            features = _image_features(model, pixels.to(device, non_blocking=True))
            clip_logits = (features @ text_features.T) * logit_scale
            clip_probs = torch.softmax(clip_logits, dim=-1)
            if head is not None:
                head_probs = torch.softmax(head(features), dim=-1)
                aligned = torch.zeros_like(clip_probs)
                for index, target in enumerate(head_to_class):
                    if target is not None:
                        aligned[:, target] += head_probs[:, index]
                probabilities = 0.5 * clip_probs + 0.5 * aligned
                probabilities = probabilities / probabilities.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            else:
                probabilities = clip_probs
            target_batches.append(labels.numpy())
            predicted_batches.append(probabilities.argmax(dim=-1).cpu().numpy())
            if batch_index % 250 == 0:
                print(f"[merged-food] {split_name}: {batch_index}/{len(loader)} batches")
    return np.concatenate(target_batches), np.concatenate(predicted_batches)


def _metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
) -> dict[str, Any]:
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    return {
        "top1_accuracy": float(np.mean(y_true == y_pred)),
        "macro_precision": float(report["macro avg"]["precision"]),
        "macro_recall": float(report["macro avg"]["recall"]),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "weighted_f1": float(report["weighted avg"]["f1-score"]),
        "per_class": report,
        "confusion_matrix": matrix.tolist(),
        "samples": int(len(y_true)),
    }


def _evaluate(
    model: Any,
    head: Any | None,
    head_class_names: list[str],
    class_names: list[str],
    items: list[tuple[str, int]],
    processor: Any,
    device: Any,
    batch_size: int,
    include_confusion_matrix: bool = False,
    split_name: str = "evaluation",
) -> dict[str, Any]:
    text_features = _text_features(model, processor, class_names, device)
    y_true, y_pred = _predict_split(
        model,
        head,
        head_class_names,
        class_names,
        items,
        processor,
        text_features,
        device,
        batch_size,
        split_name,
    )
    result = _metrics(y_true, y_pred, class_names)
    if not include_confusion_matrix:
        result.pop("confusion_matrix")
    return result


def _plot_confusion_matrix(matrix: list[list[int]], class_names: list[str], output_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    values = np.asarray(matrix)
    figure_size = max(10, min(30, len(class_names) * 0.2 + 5))
    figure, axis = plt.subplots(figsize=(figure_size, figure_size))
    axis.imshow(values, interpolation="nearest", cmap="Blues")
    axis.set_title("Merged Food Classifier - Held-out Confusion Matrix")
    axis.set_xlabel("Predicted class")
    axis.set_ylabel("True class")
    if len(class_names) <= 40:
        ticks = np.arange(len(class_names))
        axis.set_xticks(ticks)
        axis.set_yticks(ticks)
        axis.set_xticklabels(class_names, rotation=90, fontsize=6)
        axis.set_yticklabels(class_names, fontsize=6)
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def _promote_candidate(
    candidate_encoder: Path,
    candidate_head: Path,
    model_dir: Path,
) -> None:
    final_encoder = model_dir / "clip_food_encoder"
    final_head = model_dir / "clip_food_classifier.pt"
    previous_encoder = model_dir / "clip_food_encoder.previous"
    previous_head = model_dir / "clip_food_classifier.previous.pt"
    moved_old_encoder = False
    moved_old_head = False
    moved_new_encoder = False
    try:
        if final_encoder.exists():
            if previous_encoder.exists():
                raise FileExistsError(f"Refusing to overwrite rollback checkpoint {previous_encoder}.")
            final_encoder.replace(previous_encoder)
            moved_old_encoder = True
        if final_head.exists():
            if previous_head.exists():
                raise FileExistsError(f"Refusing to overwrite rollback checkpoint {previous_head}.")
            final_head.replace(previous_head)
            moved_old_head = True
        candidate_encoder.replace(final_encoder)
        moved_new_encoder = True
        candidate_head.replace(final_head)
    except Exception:
        if moved_new_encoder and final_encoder.exists():
            final_encoder.replace(candidate_encoder)
        if moved_old_encoder and previous_encoder.exists():
            previous_encoder.replace(final_encoder)
        if moved_old_head and previous_head.exists():
            previous_head.replace(final_head)
        raise


def train(
    data_dir: Path,
    model_dir: Path,
    manifest_path: Path | None = None,
    epochs: int = 5,
    batch_size: int = 8,
    max_per_class: int | None = 1000,
    fine_tune_layers: int = 2,
    backbone_learning_rate: float = 1e-5,
    head_learning_rate: float = 5e-4,
    accumulation_steps: int = 2,
    seed: int = 42,
) -> dict[str, Any]:
    import torch
    import torch.nn as nn
    from torch.utils.data import WeightedRandomSampler
    from transformers import CLIPModel, CLIPProcessor

    if epochs < 1 or batch_size < 1 or accumulation_steps < 1:
        raise ValueError("epochs, batch_size, and accumulation_steps must be positive.")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    data_dir = Path(data_dir)
    model_dir = Path(model_dir)
    manifest_path = Path(manifest_path or data_dir / "merged_food_manifest.csv")
    train_items, class_names = load_manifest_items(
        manifest_path, "train", max_per_class=max_per_class, seed=seed
    )
    val_items, val_class_names = load_manifest_items(manifest_path, "validation", seed=seed)
    test_items, test_class_names = load_manifest_items(manifest_path, "test", seed=seed)
    if class_names != val_class_names or class_names != test_class_names:
        raise ValueError("Dataset split class ordering differs; regenerate the merged manifest.")
    class_count = np.bincount([label for _, label in train_items], minlength=len(class_names))
    if np.any(class_count == 0):
        missing = [class_names[i] for i, count in enumerate(class_count) if count == 0]
        raise ValueError(f"Training split is missing classes: {missing}")
    if len(train_items) < len(class_names):
        raise ValueError("Training split must contain at least one image per class.")

    model_dir.mkdir(parents=True, exist_ok=True)
    candidate_encoder_path = model_dir / "clip_food_encoder.candidate"
    candidate_head_path = model_dir / "clip_food_classifier.candidate.pt"
    if candidate_encoder_path.exists() or candidate_head_path.exists():
        raise FileExistsError("A previous candidate exists; preserve or move it before training again.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = CLIPProcessor.from_pretrained(FoodClassifier.CLIP_MODEL_ID)
    deployed_encoder_path = model_dir / "clip_food_encoder"
    deployed_model_source = (
        str(deployed_encoder_path) if deployed_encoder_path.is_dir() else FoodClassifier.CLIP_MODEL_ID
    )
    baseline_model = CLIPModel.from_pretrained(deployed_model_source).to(device).eval()
    baseline_head, baseline_head_names = _load_old_head(model_dir, device)
    print(
        f"[merged-food] Baseline evaluation: {len(val_items)} validation and "
        f"{len(test_items)} test images, {len(class_names)} labels on {device}."
    )
    baseline_validation = _evaluate(
        baseline_model,
        baseline_head,
        baseline_head_names,
        class_names,
        val_items,
        processor,
        device,
        batch_size,
        split_name="baseline-validation",
    )
    baseline_test = _evaluate(
        baseline_model,
        baseline_head,
        baseline_head_names,
        class_names,
        test_items,
        processor,
        device,
        batch_size,
        include_confusion_matrix=True,
        split_name="baseline-test",
    )
    del baseline_model, baseline_head
    if device.type == "cuda":
        torch.cuda.empty_cache()

    model = CLIPModel.from_pretrained(deployed_model_source).to(device)
    _set_fine_tuning_layers(model, fine_tune_layers)
    encoder_params = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    head = nn.Linear(model.config.projection_dim, len(class_names)).to(device)
    optimizer = torch.optim.AdamW(
        [
            {"params": encoder_params, "lr": backbone_learning_rate},
            {"params": head.parameters(), "lr": head_learning_rate},
        ],
        weight_decay=0.01,
    )
    criterion = nn.CrossEntropyLoss()
    counts = np.bincount([label for _, label in train_items], minlength=len(class_names))
    sample_weights = [1.0 / float(counts[label]) for _, label in train_items]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_items), replacement=True)
    train_loader = _loader(train_items, processor, batch_size, training=True, sampler=sampler)
    best_val_f1 = -1.0
    best_model_state: dict[str, Any] | None = None
    best_head_state: dict[str, Any] | None = None
    history: list[dict[str, float]] = []
    patience = 2
    stale_epochs = 0
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    for epoch in range(1, epochs + 1):
        model.train()
        head.train()
        optimizer.zero_grad(set_to_none=True)
        loss_total = 0.0
        sample_total = 0
        for batch_index, (pixels, labels) in enumerate(train_loader, start=1):
            pixels = pixels.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            group_start = ((batch_index - 1) // accumulation_steps) * accumulation_steps
            group_size = min(accumulation_steps, len(train_loader) - group_start)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                features = _image_features(model, pixels)
                logits = head(features)
                loss = criterion(logits, labels) / group_size
            scaler.scale(loss).backward()
            if batch_index % accumulation_steps == 0 or batch_index == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [*encoder_params, *head.parameters()],
                    max_norm=1.0,
                )
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            loss_total += float(loss.item()) * group_size * len(labels)
            sample_total += len(labels)
            if batch_index % 200 == 0:
                print(
                    f"[merged-food] epoch {epoch}/{epochs}, "
                    f"batch {batch_index}/{len(train_loader)}"
                )

        model.eval()
        head.eval()
        val_features = _text_features(model, processor, class_names, device)
        val_true, val_pred = _predict_split(
            model,
            head,
            class_names,
            class_names,
            val_items,
            processor,
            val_features,
            device,
            batch_size,
            split_name="candidate-validation",
        )
        val_metrics = _metrics(val_true, val_pred, class_names)
        epoch_metrics = {
            "epoch": epoch,
            "train_loss": loss_total / max(1, sample_total),
            "validation_accuracy": val_metrics["top1_accuracy"],
            "validation_macro_f1": val_metrics["macro_f1"],
        }
        history.append(epoch_metrics)
        print(
            f"[merged-food] epoch {epoch}/{epochs}: "
            f"loss={epoch_metrics['train_loss']:.4f}, "
            f"val_top1={epoch_metrics['validation_accuracy']:.4f}, "
            f"val_macro_f1={epoch_metrics['validation_macro_f1']:.4f}"
        )
        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            best_model_state = {
                name: value.detach().cpu().clone() for name, value in model.state_dict().items()
            }
            best_head_state = {
                name: value.detach().cpu().clone() for name, value in head.state_dict().items()
            }
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                print(f"[merged-food] Early stopping at epoch {epoch}.")
                break

    if best_model_state is None or best_head_state is None:
        raise RuntimeError("CLIP fine-tuning did not produce a validated candidate checkpoint.")
    model.load_state_dict(best_model_state)
    head.load_state_dict(best_head_state)
    model.eval()
    head.eval()

    candidate_validation = _evaluate(
        model,
        head,
        class_names,
        class_names,
        val_items,
        processor,
        device,
        batch_size,
        split_name="candidate-validation-final",
    )
    test_text_features = _text_features(model, processor, class_names, device)
    y_test, y_test_pred = _predict_split(
        model,
        head,
        class_names,
        class_names,
        test_items,
        processor,
        test_text_features,
        device,
        batch_size,
        split_name="candidate-test",
    )
    candidate_test = _metrics(y_test, y_test_pred, class_names)
    torch.save(
        {
            "state_dict": best_head_state,
            "class_names": class_names,
            "embedding_dim": int(model.config.projection_dim),
            "model_id": FoodClassifier.CLIP_MODEL_ID,
            "encoder_path": "clip_food_encoder",
            "dataset_manifest": str(manifest_path.resolve()),
            "class_sample_counts": {
                name: int(count) for name, count in zip(class_names, counts, strict=True)
            },
            "validation_macro_f1": candidate_validation["macro_f1"],
            "test_macro_f1": candidate_test["macro_f1"],
        },
        candidate_head_path,
    )
    model.save_pretrained(candidate_encoder_path)
    report = {
        "model_id": FoodClassifier.CLIP_MODEL_ID,
        "dataset_manifest": str(manifest_path.resolve()),
        "classes": class_names,
        "class_count": len(class_names),
        "samples": {
            "train": len(train_items),
            "validation": len(val_items),
            "test": len(test_items),
        },
        "balanced_sampling": "WeightedRandomSampler with equal expected class probability",
        "baseline": {"validation": baseline_validation, "test": baseline_test},
        "candidate": {"validation": candidate_validation, "test": candidate_test},
        "history": history,
        "promoted": candidate_validation["macro_f1"] > baseline_validation["macro_f1"],
        "artifacts": {
            "encoder": str(candidate_encoder_path),
            "head": str(candidate_head_path),
        },
        "evaluation_note": (
            "The held-out test split is reported once and is not used for checkpoint selection; "
            "the best epoch and promotion decision use validation macro-F1."
        ),
    }
    if report["promoted"]:
        _promote_candidate(candidate_encoder_path, candidate_head_path, model_dir)
        report["artifacts"]["encoder"] = str(model_dir / "clip_food_encoder")
        report["artifacts"]["head"] = str(model_dir / "clip_food_classifier.pt")
        report["promotion_reason"] = "Candidate validation macro-F1 exceeded the deployed baseline."
    else:
        report["promotion_reason"] = "Candidate did not improve validation macro-F1; deployed model retained."
    _plot_confusion_matrix(
        candidate_test["confusion_matrix"],
        class_names,
        model_dir / "merged_food_candidate_confusion_matrix.png",
    )
    _plot_confusion_matrix(
        baseline_test["confusion_matrix"],
        class_names,
        model_dir / "merged_food_baseline_confusion_matrix.png",
    )
    report_path = model_dir / "merged_food_training_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[merged-food] baseline test macro-F1={baseline_test['macro_f1']:.4f}, "
        f"candidate test macro-F1={candidate_test['macro_f1']:.4f}; "
        f"promoted={report['promoted']}"
    )
    print(f"[merged-food] Report: {report_path}")
    return report


def main() -> None:
    config = AppConfig.from_env()
    parser = argparse.ArgumentParser(description="Fine-tune CLIP on the prepared merged food datasets.")
    parser.add_argument("--data-dir", type=Path, default=config.data_dir)
    parser.add_argument("--model-dir", type=Path, default=config.model_dir)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-per-class", type=int, default=1000)
    parser.add_argument("--fine-tune-layers", type=int, default=2)
    parser.add_argument("--backbone-learning-rate", type=float, default=1e-5)
    parser.add_argument("--head-learning-rate", type=float, default=5e-4)
    parser.add_argument("--accumulation-steps", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train(
        args.data_dir,
        args.model_dir,
        manifest_path=args.manifest,
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_per_class=args.max_per_class,
        fine_tune_layers=args.fine_tune_layers,
        backbone_learning_rate=args.backbone_learning_rate,
        head_learning_rate=args.head_learning_rate,
        accumulation_steps=args.accumulation_steps,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
