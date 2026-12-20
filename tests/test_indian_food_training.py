from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.data_utils import load_indian_food_splits
from src.predict import FoodClassifier


def test_load_indian_food_splits_uses_explicit_label_mapping(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "indian-food-43"
    class_to_idx = {"idli": 0, "jalebi": 1}
    for split in ("train", "validation", "test"):
        for class_name in class_to_idx:
            class_dir = dataset_dir / split / class_name
            class_dir.mkdir(parents=True)
            (class_dir / "sample.jpg").write_bytes(b"test")

    train_items, val_items, test_items = load_indian_food_splits(dataset_dir, class_to_idx)

    assert len(train_items) == len(val_items) == len(test_items) == 2
    assert {label for _, label in train_items} == {0, 1}
    assert {Path(path).parent.name for path, _ in test_items} == {"idli", "jalebi"}


def test_trained_food_head_scores_are_aligned_to_open_vocabulary_labels() -> None:
    combined, source = FoodClassifier._combine_probabilities(
        np.array([0.2, 0.3, 0.5], dtype=np.float32),
        np.array([0.8, 0.2], dtype=np.float32),
        ["idli", "jalebi", "pizza"],
        ["jalebi", "idli"],
    )

    assert source == "clip+trained_head"
    assert combined.tolist() == pytest.approx([0.2, 0.55, 0.25], abs=1e-6)
    assert float(combined.sum()) == pytest.approx(1.0, abs=1e-6)


def test_predictions_remain_clip_only_without_a_trained_food_head() -> None:
    clip_scores = np.array([0.4, 0.6], dtype=np.float32)

    combined, source = FoodClassifier._combine_probabilities(
        clip_scores,
        None,
        ["idli", "pizza"],
        [],
    )

    assert source == "clip"
    np.testing.assert_array_equal(combined, clip_scores)


def test_clip_encoder_prefers_a_promoted_local_finetuned_model(tmp_path: Path) -> None:
    local_encoder = tmp_path / "clip_food_encoder"
    local_encoder.mkdir()

    source = FoodClassifier._clip_encoder_source(
        tmp_path,
        FoodClassifier.CLIP_MODEL_ID,
    )

    assert source == str(local_encoder)


def test_hdf5_classifier_uses_legacy_keras_api(tmp_path: Path) -> None:
    model_path = tmp_path / "legacy.keras"
    model_path.write_bytes(b"\x89HDF\r\n\x1a\n")

    keras_api = FoodClassifier._keras_api_for_model(model_path)

    assert keras_api.__name__ == "tf_keras"


def test_prediction_candidates_include_every_finetuned_head_class() -> None:
    names = FoodClassifier._prediction_candidates(
        ["idli", "pizza"],
        ["pizza", "samosa"],
        ["idli", "paniyaram"],
    )

    assert names == ["idli", "pizza", "samosa", "paniyaram"]
    assert FoodClassifier._prediction_candidates(["burger", "hamburger"], [], []) == [
        "hamburger"
    ]


def test_legacy_synonym_head_scores_merge_into_the_canonical_food_label() -> None:
    combined, source = FoodClassifier._combine_probabilities(
        np.array([0.2, 0.8], dtype=np.float32),
        np.array([0.25, 0.25, 0.5], dtype=np.float32),
        ["hamburger", "pizza"],
        ["burger", "hamburger", "pizza"],
    )

    assert source == "clip+trained_head"
    np.testing.assert_allclose(combined, [0.35, 0.65], atol=1e-6)


def test_classifier_loads_the_trained_clip_food_head(tmp_path: Path) -> None:
    checkpoint_path = tmp_path / "clip_food_classifier.pt"
    expected_head = nn.Linear(512, 2)
    torch.save(
        {
            "model_id": FoodClassifier.CLIP_MODEL_ID,
            "embedding_dim": 512,
            "class_names": ["idli", "jalebi"],
            "state_dict": expected_head.state_dict(),
        },
        checkpoint_path,
    )
    classifier = FoodClassifier.__new__(FoodClassifier)
    classifier.model_path = tmp_path / "food101_efficientnetb0.keras"
    classifier._clip_device = torch.device("cpu")
    classifier._food_head = None
    classifier._food_head_class_names = []

    classifier._load_trained_food_head()

    assert classifier.trained_food_head_ready
    assert classifier._food_head_class_names == ["idli", "jalebi"]
