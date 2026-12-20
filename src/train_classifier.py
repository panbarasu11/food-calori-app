"""Two-stage transfer learning trainer for Food-101 using EfficientNetB0."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from src.config import AppConfig
from src.data_utils import (
    HF_INDIAN_FOOD_DATASET,
    ensure_food101,
    ensure_food101_hf_subset,
    ensure_indian_food_dataset,
    load_class_names,
    load_food101_splits,
    load_indian_food_splits,
    save_class_names,
)


IMG_SIZE = (224, 224)


def _make_backbone_config_json_safe(backbone: keras.Model) -> None:
    for layer in backbone.layers:
        if not isinstance(layer, layers.Rescaling):
            continue
        for attribute in ("scale", "offset"):
            value = getattr(layer, attribute)
            if tf.is_tensor(value):
                setattr(layer, attribute, value.numpy().tolist())


def build_tf_dataset(
    items: list[tuple[str, int]],
    batch_size: int,
    training: bool,
    cache: bool = False,
    class_weights: np.ndarray | None = None,
) -> tf.data.Dataset:
    """Create an optimized tf.data.Dataset from (path, label) pairs."""
    if not items:
        raise ValueError("Cannot build tf.data.Dataset from an empty item list.")
    paths = [p for p, _ in items]
    labels = [lbl for _, lbl in items]
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))

    if training:
        ds = ds.shuffle(buffer_size=min(len(items), 10000), reshuffle_each_iteration=True)

    def _load_image(path: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        raw = tf.io.read_file(path)
        img = tf.io.decode_image(raw, channels=3, expand_animations=False)
        img.set_shape([None, None, 3])
        img = tf.image.resize(img, IMG_SIZE)
        img = tf.cast(img, tf.float32)
        return img, label

    ds = ds.map(_load_image, num_parallel_calls=tf.data.AUTOTUNE)
    if cache:
        ds = ds.cache()
    if class_weights is not None:
        weights = tf.convert_to_tensor(class_weights, dtype=tf.float32)
        ds = ds.map(
            lambda image, label: (image, label, tf.gather(weights, label)),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
    ds = ds.batch(batch_size)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds


def build_model(num_classes: int) -> tuple[keras.Model, keras.Model]:
    """
    Build EfficientNetB0 classifier with built-in augmentation and preprocessing.

    Architecture:
      Input(224,224,3) -> Augmentation -> EfficientNet preprocess_input ->
      EfficientNetB0(include_top=False) -> GlobalAveragePooling2D -> Dropout(0.3) -> Dense(num_classes, softmax)
    """
    data_augmentation = keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.12),
            layers.RandomZoom(0.15),
        ],
        name="augmentation",
    )

    inputs = keras.Input(shape=(224, 224, 3), name="image_input")
    x = data_augmentation(inputs)
    x = keras.applications.efficientnet.preprocess_input(x)

    backbone = keras.applications.EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_shape=(224, 224, 3),
    )
    _make_backbone_config_json_safe(backbone)
    backbone.trainable = False

    x = backbone(x, training=False)
    x = layers.GlobalAveragePooling2D(name="avg_pool")(x)
    x = layers.Dropout(0.3, name="head_dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", dtype="float32", name="predictions")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="food101_efficientnetb0")
    return model, backbone


def plot_training_curves(
    hist1: dict[str, list[float]],
    hist2: dict[str, list[float]] | None,
    output_path: Path,
) -> None:
    """Save accuracy and loss training curves across Stage 1 and Stage 2."""
    acc = list(hist1.get("accuracy", []))
    val_acc = list(hist1.get("val_accuracy", []))
    loss = list(hist1.get("loss", []))
    val_loss = list(hist1.get("val_loss", []))
    stage1_epochs = len(acc)

    if hist2:
        acc.extend(hist2.get("accuracy", []))
        val_acc.extend(hist2.get("val_accuracy", []))
        loss.extend(hist2.get("loss", []))
        val_loss.extend(hist2.get("val_loss", []))

    epochs = range(1, len(acc) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, acc, label="Train Top-1")
    axes[0].plot(epochs, val_acc, label="Val Top-1")
    if hist2 and stage1_epochs > 0:
        axes[0].axvline(stage1_epochs + 0.5, color="gray", linestyle="--", label="Fine-tune start")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, loss, label="Train Loss")
    axes[1].plot(epochs, val_loss, label="Val Loss")
    if hist2 and stage1_epochs > 0:
        axes[1].axvline(stage1_epochs + 0.5, color="gray", linestyle="--", label="Fine-tune start")
    axes[1].set_title("Sparse Categorical Crossentropy Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def train(
    data_dir: Path,
    model_dir: Path,
    epochs_stage1: int = 10,
    epochs_stage2: int = 10,
    batch_size: int = 32,
    val_fraction: float = 0.12,
    subset_classes: int | None = None,
    max_per_class: int | None = None,
    unfreeze_layers: int = 25,
    fine_tune_lr: float = 3e-5,
    download: bool = False,
    hf_subset: bool = False,
    cache_data: bool = False,
    include_indian: bool = False,
    download_indian: bool = False,
) -> dict:
    """Execute Stage 1 head training + Stage 2 top-layer fine-tuning."""
    if hf_subset:
        n_cls = subset_classes or 10
        tr_n = max_per_class or 80
        food101_dir = ensure_food101_hf_subset(
            data_dir,
            num_classes=n_cls,
            train_per_class=tr_n,
            test_per_class=max(15, tr_n // 3),
        )
    else:
        food101_dir = ensure_food101(data_dir, download=download)
    dataset_sources = ["Food-101"]
    if include_indian or download_indian:
        indian_food_dir = ensure_indian_food_dataset(data_dir, download=download_indian)
        classes_file = food101_dir / "meta" / "classes.txt"
        if not classes_file.exists():
            raise FileNotFoundError(f"Food-101 class list not found: {classes_file}")
        available_international_classes = [
            line.strip()
            for line in classes_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        previous_names_path = Path(model_dir) / "class_names.json"
        previous_class_names = (
            load_class_names(previous_names_path) if previous_names_path.exists() else []
        )
        international_classes = [
            name for name in previous_class_names if name in available_international_classes
        ] or available_international_classes
        international_classes = [
            name
            for name in international_classes
            if any((food101_dir / "images" / name).glob("*.jpg"))
        ]
        if not international_classes:
            raise ValueError("No current Food-101 classes have local training images.")

        train_items, val_items, test_items, _ = load_food101_splits(
            food101_dir=food101_dir,
            val_fraction=val_fraction,
            max_per_class=max_per_class,
            class_names=international_classes,
        )
        manifest_path = indian_food_dir / "dataset_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        indian_class_names = list(manifest.get("class_names", []))
        if len(indian_class_names) != 43:
            raise ValueError(
                f"Expected 43 Indian-food classes in {manifest_path}; "
                f"found {len(indian_class_names)}."
            )
        class_names = international_classes + [
            name for name in sorted(indian_class_names) if name not in international_classes
        ]
        class_to_idx = {name: index for index, name in enumerate(class_names)}
        indian_train, indian_val, indian_test = load_indian_food_splits(
            indian_food_dir,
            class_to_idx,
            max_per_class=max_per_class,
        )
        train_items.extend(indian_train)
        val_items.extend(indian_val)
        test_items.extend(indian_test)
        dataset_sources.append(HF_INDIAN_FOOD_DATASET)
    else:
        train_items, val_items, test_items, class_names = load_food101_splits(
            food101_dir=food101_dir,
            val_fraction=val_fraction,
            subset_classes=subset_classes,
            max_per_class=max_per_class,
        )

    if not train_items or not val_items or not test_items:
        raise ValueError("Training, validation, and test splits must all contain labeled images.")
    class_counts = np.bincount(
        np.array([label for _, label in train_items], dtype=np.int64),
        minlength=len(class_names),
    )
    if np.any(class_counts == 0):
        missing_classes = [class_names[i] for i, count in enumerate(class_counts) if count == 0]
        raise ValueError(f"No training images found for classes: {missing_classes}")
    class_weights = len(train_items) / (len(class_names) * class_counts.astype(np.float32))

    print(
        f"Loaded Food-101: classes={len(class_names)}, "
        f"train={len(train_items)}, val={len(val_items)}, test={len(test_items)} "
        f"from {', '.join(dataset_sources)}"
    )

    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    candidate_names_path = model_dir / "class_names.candidate.json"
    save_class_names(class_names, candidate_names_path)

    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    if gpus:
        keras.mixed_precision.set_global_policy("mixed_float16")

    train_ds = build_tf_dataset(
        train_items,
        batch_size=batch_size,
        training=True,
        cache=cache_data,
        class_weights=class_weights,
    )
    val_ds = build_tf_dataset(val_items, batch_size=batch_size, training=False, cache=cache_data)
    test_ds = build_tf_dataset(test_items, batch_size=batch_size, training=False, cache=False)

    model, backbone = build_model(num_classes=len(class_names))
    candidate_model_path = model_dir / "food101_efficientnetb0.candidate.keras"
    if candidate_model_path.exists():
        candidate_model_path.unlink()

    # Stage 1: Train classification head with frozen backbone
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=[
            "accuracy",
            keras.metrics.SparseTopKCategoricalAccuracy(k=min(5, len(class_names)), name="top5_accuracy"),
        ],
    )

    callbacks_stage1 = [
        keras.callbacks.ModelCheckpoint(
            filepath=str(candidate_model_path),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=4,
            restore_best_weights=True,
        ),
    ]

    print(f"--- Stage 1: Training head ({epochs_stage1} epochs, backbone frozen) ---")
    history1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs_stage1,
        callbacks=callbacks_stage1,
    )

    history2_dict = None
    if epochs_stage2 > 0:
        # Stage 2: Unfreeze top ~20-30 layers, keeping BatchNormalization frozen
        backbone.trainable = True
        total_layers = len(backbone.layers)
        freeze_until = max(0, total_layers - unfreeze_layers)
        for i, layer in enumerate(backbone.layers):
            if i < freeze_until or isinstance(layer, layers.BatchNormalization):
                layer.trainable = False
            else:
                layer.trainable = True

        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=fine_tune_lr),
            loss="sparse_categorical_crossentropy",
            metrics=[
                "accuracy",
                keras.metrics.SparseTopKCategoricalAccuracy(k=min(5, len(class_names)), name="top5_accuracy"),
            ],
        )

        stage1_vals = history1.history.get("val_accuracy") or []
        stage1_best = max(stage1_vals) if stage1_vals else None

        callbacks_stage2 = [
            keras.callbacks.ModelCheckpoint(
                filepath=str(candidate_model_path),
                monitor="val_accuracy",
                save_best_only=True,
                initial_value_threshold=stage1_best,
                verbose=1,
            ),
            keras.callbacks.EarlyStopping(
                monitor="val_accuracy",
                patience=5,
                restore_best_weights=True,
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.3,
                patience=2,
                min_lr=1e-6,
                verbose=1,
            ),
        ]

        print(f"--- Stage 2: Fine-tuning top {unfreeze_layers} layers ({epochs_stage2} epochs, LR={fine_tune_lr}) ---")
        history2 = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=epochs_stage2,
            callbacks=callbacks_stage2,
        )
        history2_dict = {k: [float(v) for v in vals] for k, vals in history2.history.items()}

    history1_dict = {k: [float(v) for v in vals] for k, vals in history1.history.items()}
    plot_training_curves(history1_dict, history2_dict, model_dir / "training_curves.png")

    # Ensure final best model is saved
    if not candidate_model_path.exists():
        model.save(candidate_model_path)

    best_model = keras.models.load_model(candidate_model_path)
    test_metrics = best_model.evaluate(test_ds, verbose=1, return_dict=True)
    final_model_path = model_dir / "food101_efficientnetb0.keras"
    os.replace(candidate_model_path, final_model_path)
    os.replace(candidate_names_path, model_dir / "class_names.json")
    summary = {
        "num_classes": len(class_names),
        "dataset_sources": dataset_sources,
        "class_sample_counts": {
            class_names[index]: int(count) for index, count in enumerate(class_counts)
        },
        "train_samples": len(train_items),
        "val_samples": len(val_items),
        "test_samples": len(test_items),
        "test_metrics": {key: float(value) for key, value in test_metrics.items()},
        "stage1": history1_dict,
        "stage2": history2_dict,
        "model_path": str(final_model_path),
    }
    with (model_dir / "training_history.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved model and training artifacts to {model_dir}")
    return summary


def main() -> None:
    cfg = AppConfig.from_env()
    parser = argparse.ArgumentParser(description="Train EfficientNetB0 on Food-101.")
    parser.add_argument("--data-dir", type=Path, default=cfg.data_dir)
    parser.add_argument("--model-dir", type=Path, default=cfg.model_dir)
    parser.add_argument("--epochs", type=int, default=10, help="Epochs for Stage 1 (and default for Stage 2).")
    parser.add_argument("--stage2-epochs", type=int, default=None, help="Optional override for Stage 2 epochs.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--val-fraction", type=float, default=0.12)
    parser.add_argument("--subset", type=int, default=None, help="Use only first N classes for smoke testing.")
    parser.add_argument("--max-per-class", type=int, default=None, help="Cap samples per class for quick runs.")
    parser.add_argument("--unfreeze-layers", type=int, default=25)
    parser.add_argument("--fine-tune-lr", type=float, default=3e-5)
    parser.add_argument("--download", action="store_true", help="Download Food-101 tarball if missing.")
    parser.add_argument("--hf-subset", action="store_true", help="Download fast Food-101 subset via Hugging Face API.")
    parser.add_argument(
        "--include-indian",
        action="store_true",
        help="Train jointly on current Food-101 classes and the public 43-class Indian-food dataset.",
    )
    parser.add_argument(
        "--download-indian",
        action="store_true",
        help="Download the public 43-class Indian-food dataset and include it in training.",
    )
    parser.add_argument("--cache", action="store_true", help="Enable tf.data in-memory caching.")
    args = parser.parse_args()

    stage2_epochs = args.stage2_epochs if args.stage2_epochs is not None else args.epochs
    train(
        data_dir=args.data_dir,
        model_dir=args.model_dir,
        epochs_stage1=args.epochs,
        epochs_stage2=stage2_epochs,
        batch_size=args.batch_size,
        val_fraction=args.val_fraction,
        subset_classes=args.subset,
        max_per_class=args.max_per_class,
        unfreeze_layers=args.unfreeze_layers,
        fine_tune_lr=args.fine_tune_lr,
        download=args.download,
        hf_subset=args.hf_subset,
        cache_data=args.cache,
        include_indian=args.include_indian or args.download_indian,
        download_indian=args.download_indian,
    )


if __name__ == "__main__":
    main()
