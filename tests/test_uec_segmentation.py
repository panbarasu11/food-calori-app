from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from src.uec_segmentation import (
    UEC_CLASS_COUNT,
    decode_uec_mask,
    load_uec_categories,
    semantic_mask_to_regions,
)
from src.train_uec_segmenter import _load_resume_checkpoint, _metrics
from src.train_uec_segmenter import _validate_uec_pairs
from src.external_datasets import deduplicate_records


def test_uec_mask_decoder_reads_class_ids_from_red_channel(tmp_path: Path) -> None:
    pixels = np.zeros((8, 8, 3), dtype=np.uint8)
    pixels[2:6, 2:6, 0] = 17
    pixels[2:6, 2:6, 1] = 90
    mask_path = tmp_path / "mask.png"
    Image.fromarray(pixels).save(mask_path)

    decoded = decode_uec_mask(mask_path)

    assert decoded.shape == (8, 8)
    assert np.all(decoded[2:6, 2:6] == 17)
    assert int(decoded.sum()) == 17 * 16


def test_uec_category_parser_requires_all_class_ids(tmp_path: Path) -> None:
    category_path = tmp_path / "category.txt"
    category_path.write_text("id name\n0 background\n1 rice\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Incomplete"):
        load_uec_categories(category_path)


def test_semantic_mask_to_regions_separates_food_classes_and_ignores_nonfood() -> None:
    image = Image.new("RGB", (100, 100), color=(200, 80, 40))
    class_map = np.zeros((100, 100), dtype=np.uint8)
    class_map[10:40, 10:40] = 1
    class_map[55:85, 55:85] = 2
    class_map[10:40, 55:85] = 101
    class_map[55:85, 10:40] = 102
    categories = [f"class_{index}" for index in range(UEC_CLASS_COUNT)]
    categories[1] = "rice"
    categories[2] = "sushi"

    regions = semantic_mask_to_regions(image, class_map, categories, max_items=2)

    assert len(regions) == 2
    assert {region.yolo_label for region in regions} == {"rice", "sushi"}
    assert all(region.method == "uec-deeplab" for region in regions)
    assert all(region.area_px == 900 for region in regions)


def test_segmentation_mean_iou_counts_classes_predicted_without_true_pixels() -> None:
    matrix = np.zeros((UEC_CLASS_COUNT, UEC_CLASS_COUNT), dtype=np.int64)
    matrix[1, 1] = 9
    matrix[1, 2] = 1
    categories = [f"class_{index}" for index in range(UEC_CLASS_COUNT)]

    metrics = _metrics(matrix, categories)

    assert metrics["mean_iou"] == pytest.approx(0.45)
    assert metrics["foreground_mean_iou"] == pytest.approx(0.45)
    assert metrics["per_class"]["class_2"]["iou"] == 0.0


def test_uec_split_deduplication_keeps_test_copy_and_excludes_train_copy(tmp_path: Path) -> None:
    image = np.random.default_rng(42).integers(0, 256, size=(96, 96, 3), dtype=np.uint8)
    mask = np.zeros((96, 96, 3), dtype=np.uint8)
    for split in ("train", "test"):
        image_dir = tmp_path / split / "img"
        mask_dir = tmp_path / split / "mask"
        image_dir.mkdir(parents=True)
        mask_dir.mkdir(parents=True)
        Image.fromarray(image).save(image_dir / "1.jpg")
        Image.fromarray(mask).save(mask_dir / "1.png")

    records, invalid = _validate_uec_pairs(tmp_path, ["1"], ["1"])
    unique, stats = deduplicate_records(records)

    assert invalid == 0
    assert len(unique) == 1
    assert unique[0].source_split == "test"
    assert stats["duplicate_images_removed"] == 1


def test_resume_loads_existing_uec_checkpoint_weights(tmp_path: Path) -> None:
    model = torch.nn.Linear(2, 1)
    expected = torch.nn.Linear(2, 1)
    checkpoint = {
        "dataset": "UECFoodPixComplete",
        "num_classes": UEC_CLASS_COUNT,
        "state_dict": expected.state_dict(),
    }
    torch.save(checkpoint, tmp_path / "uec_deeplabv3.pt")

    _load_resume_checkpoint(model, tmp_path)

    for actual, expected_param in zip(model.parameters(), expected.parameters()):
        assert torch.equal(actual, expected_param)


def test_resume_rejects_checkpoint_from_another_dataset(tmp_path: Path) -> None:
    model = torch.nn.Linear(2, 1)
    torch.save(
        {
            "dataset": "other",
            "num_classes": UEC_CLASS_COUNT,
            "state_dict": model.state_dict(),
        },
        tmp_path / "uec_deeplabv3.pt",
    )

    with pytest.raises(ValueError, match="not a UECFoodPixComplete"):
        _load_resume_checkpoint(model, tmp_path)
