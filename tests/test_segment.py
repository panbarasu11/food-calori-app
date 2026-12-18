from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from src.segment import FoodSegmenter, SegmentedRegion


def test_grabcut_fallback_splits_disconnected_food_regions(monkeypatch) -> None:
    image = Image.new("RGB", (100, 100), color=(120, 80, 40))
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[10:40, 10:40] = 1
    mask[10:40, 60:90] = 1
    mask[55:85, 10:40] = 1
    mask[55:85, 60:90] = 1
    mask[90:100, 90:100] = 1
    fallback = SegmentedRegion(
        mask=mask,
        bbox=(10, 10, 90, 85),
        area_px=int(mask.sum()),
        crop=image.crop((10, 10, 90, 85)),
        method="grabcut",
    )
    segmenter = FoodSegmenter(backend="grabcut")
    monkeypatch.setattr(segmenter, "_segment_grabcut", lambda _rgb, _image: fallback)

    regions = segmenter.segment(image)

    assert len(regions) == 5
    assert {region.bbox for region in regions} == {
        (10, 10, 40, 40),
        (60, 10, 90, 40),
        (10, 55, 40, 85),
        (60, 55, 90, 85),
        (90, 90, 100, 100),
    }
    assert all(region.method == "grabcut-component" for region in regions)
    assert all(
        region.crop.size == (region.bbox[2] - region.bbox[0], region.bbox[3] - region.bbox[1])
        for region in regions
    )


def test_grabcut_fallback_keeps_single_connected_region(monkeypatch) -> None:
    image = Image.new("RGB", (100, 100), color=(120, 80, 40))
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[10:70, 20:80] = 1
    fallback = SegmentedRegion(
        mask=mask,
        bbox=(20, 10, 80, 70),
        area_px=int(mask.sum()),
        crop=image.crop((20, 10, 80, 70)),
        method="grabcut",
    )
    segmenter = FoodSegmenter(backend="grabcut")
    monkeypatch.setattr(segmenter, "_segment_grabcut", lambda _rgb, _image: fallback)

    regions = segmenter.segment(image)

    assert len(regions) == 1
    assert regions[0] is fallback


def test_manual_selection_returns_exact_user_drawn_region() -> None:
    image = Image.new("RGB", (100, 100), color=(200, 80, 40))
    segmenter = FoodSegmenter(backend="yolov8")

    regions = segmenter.segment(
        image,
        selection_polygons=[[(0.5, 0.2), (0.8, 0.5), (0.5, 0.8), (0.2, 0.5)]],
    )

    assert len(regions) == 1
    region = regions[0]
    assert region.method == "manual-selection"
    assert region.bbox == (20, 20, 80, 80)
    assert region.area_px == int(region.mask.sum())
    assert region.crop.getpixel((30, 30)) == (200, 80, 40)
    assert region.crop.getpixel((0, 0)) == (255, 255, 255)


def test_manual_selection_rejects_tiny_regions() -> None:
    image = Image.new("RGB", (100, 100), color=(200, 80, 40))

    with pytest.raises(ValueError, match="too small"):
        FoodSegmenter().segment(
            image,
            selection_polygons=[[(0.1, 0.1), (0.11, 0.1), (0.11, 0.11), (0.1, 0.11)]],
        )


def test_manual_selection_returns_each_selected_food_as_its_own_region() -> None:
    image = Image.new("RGB", (100, 100), color=(200, 80, 40))
    segmenter = FoodSegmenter()

    regions = segmenter.segment(
        image,
        selection_polygons=[
            [(0.1, 0.1), (0.4, 0.1), (0.4, 0.4), (0.1, 0.4)],
            [(0.6, 0.6), (0.9, 0.6), (0.9, 0.9), (0.6, 0.9)],
        ],
    )

    assert len(regions) == 2
    assert all(region.method == "manual-selection" for region in regions)
    assert regions[0].bbox == (10, 10, 41, 41)
    assert regions[1].bbox == (59, 59, 90, 90)


def test_uec_backend_uses_the_trained_semantic_segmenter(monkeypatch) -> None:
    image = Image.new("RGB", (100, 100), color=(120, 80, 40))
    expected = SegmentedRegion(
        mask=np.ones((100, 100), dtype=np.uint8),
        bbox=(0, 0, 100, 100),
        area_px=10_000,
        crop=image,
        method="uec-deeplab",
    )
    segmenter = FoodSegmenter(backend="uec_deeplab")
    monkeypatch.setattr(segmenter, "_segment_uec", lambda _image, max_items: [expected])

    regions = segmenter.segment(image)

    assert len(regions) == 1
    assert regions[0] is expected


def test_uec_backend_reports_missing_checkpoint_in_configured_model_directory(tmp_path) -> None:
    segmenter = FoodSegmenter(backend="uec_deeplab", model_dir=tmp_path)

    with pytest.raises(FileNotFoundError) as exc:
        segmenter._load_uec_model()
    assert str(tmp_path) in str(exc.value)
