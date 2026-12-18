"""UECFoodPixComplete semantic-mask decoding and DeepLabV3 training helpers."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset


UEC_CLASS_COUNT = 103
UEC_INPUT_SIZE = (320, 320)
IMAGE_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
IMAGE_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)


def decode_uec_mask(mask_path: Path) -> np.ndarray:
    """Decode UEC's class IDs from the red channel, using nearest-neighbor labels."""
    with Image.open(mask_path) as source:
        rgb = np.asarray(source.convert("RGB"))
    labels = rgb[:, :, 0].astype(np.uint8)
    if labels.size == 0 or int(labels.max()) >= UEC_CLASS_COUNT:
        raise ValueError(f"UEC mask contains invalid class IDs: {mask_path}")
    return labels


def load_uec_categories(category_path: Path) -> list[str]:
    categories: list[str | None] = [None] * UEC_CLASS_COUNT
    categories[0] = "background"
    for line in Path(category_path).read_text(encoding="utf-8").splitlines():
        parts = line.strip().split(maxsplit=1)
        if not parts or not parts[0].isdigit():
            continue
        class_id = int(parts[0])
        if class_id < 0 or class_id >= UEC_CLASS_COUNT or len(parts) != 2:
            raise ValueError(f"Invalid UEC category row: {line!r}")
        categories[class_id] = parts[1].strip()
    if any(name is None for name in categories):
        raise ValueError(f"Incomplete UEC category map in {category_path}.")
    return [str(name) for name in categories]


def uec_metadata_root(dataset_root: Path) -> Path:
    root = Path(dataset_root)
    if (root / "category.txt").is_file():
        return root
    if (root.parent / "category.txt").is_file():
        return root.parent
    raise FileNotFoundError(f"UECFoodPix category metadata is missing under {root}.")


def list_uec_ids(dataset_root: Path, split: str) -> list[str]:
    if split not in {"train", "test"}:
        raise ValueError("UECFoodPix split must be 'train' or 'test'.")
    root = Path(dataset_root)
    list_path = root / f"{split}.txt"
    if not list_path.exists():
        metadata_root = uec_metadata_root(root)
        list_name = {"train": "train9000.txt", "test": "test1000.txt"}[split]
        list_path = metadata_root / list_name
    if not list_path.exists():
        raise FileNotFoundError(f"UECFoodPix split list is missing: {list_path}")
    ids = [line.strip() for line in list_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not ids:
        raise ValueError(f"UECFoodPix split '{split}' is empty.")
    return ids


class UECFoodPixDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(
        self,
        dataset_root: Path,
        ids: list[str],
        split: str,
        training: bool = False,
    ) -> None:
        if split not in {"train", "test"}:
            raise ValueError("UECFoodPix split must be 'train' or 'test'.")
        self.dataset_root = Path(dataset_root)
        self.ids = ids
        self.split = split
        self.training = training

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        item_id = self.ids[index]
        image_path = self.dataset_root / self.split / "img" / f"{item_id}.jpg"
        mask_path = self.dataset_root / self.split / "mask" / f"{item_id}.png"
        with Image.open(image_path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        mask = Image.fromarray(decode_uec_mask(mask_path))

        if self.training and random.random() < 0.5:
            image = ImageOps.mirror(image)
            mask = ImageOps.mirror(mask)
        image = image.resize(UEC_INPUT_SIZE, Image.Resampling.BILINEAR)
        mask = mask.resize(UEC_INPUT_SIZE, Image.Resampling.NEAREST)
        image_array = np.asarray(image, dtype=np.float32) / 255.0
        image_array = (image_array - IMAGE_MEAN) / IMAGE_STD
        image_tensor = torch.from_numpy(image_array.transpose(2, 0, 1).copy())
        mask_tensor = torch.from_numpy(np.asarray(mask, dtype=np.int64).copy())
        return image_tensor, mask_tensor


def create_uec_deeplab_model(pretrained_backbone: bool = False) -> Any:
    import torch

    from torchvision.models import ResNet50_Weights
    from torchvision.models.segmentation import deeplabv3_resnet50

    model = deeplabv3_resnet50(
        weights=None,
        weights_backbone=None,
        num_classes=UEC_CLASS_COUNT,
        aux_loss=False,
    )
    if pretrained_backbone:
        weights = ResNet50_Weights.DEFAULT
        checkpoint_dir = Path(torch.hub.get_dir()) / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = checkpoint_dir / Path(weights.url).name
        if not checkpoint_path.exists():
            import requests

            partial_path = checkpoint_path.with_name(checkpoint_path.name + ".part")
            with requests.get(weights.url, stream=True, timeout=(30, 120)) as response:
                response.raise_for_status()
                downloaded = 0
                with partial_path.open("wb") as output:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            output.write(chunk)
                            downloaded += len(chunk)
                expected = response.headers.get("Content-Length")
            if expected and downloaded != int(expected):
                raise OSError(
                    f"Incomplete ResNet-50 weights download: {downloaded} of {expected} bytes."
                )
            partial_path.replace(checkpoint_path)
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        backbone_state = {key: value for key, value in state.items() if not key.startswith("fc.")}
        model.backbone.load_state_dict(backbone_state, strict=True)
    return model


def semantic_mask_to_regions(
    image: Image.Image,
    class_map: np.ndarray,
    categories: list[str],
    confidence_map: np.ndarray | None = None,
    max_items: int | None = None,
) -> list[Any]:
    """Convert class-labelled semantic pixels into connected food regions."""
    from src.segment import SegmentedRegion

    height, width = class_map.shape
    if (height, width) != (image.height, image.width):
        raise ValueError("Semantic class map must match the input image size.")
    if len(categories) != UEC_CLASS_COUNT:
        raise ValueError(f"Expected {UEC_CLASS_COUNT} UEC category names.")
    regions: list[SegmentedRegion] = []
    min_area = max(64, int(0.005 * height * width))
    for class_id in range(1, UEC_CLASS_COUNT):
        if class_id in {101, 102}:
            continue
        binary = (class_map == class_id).astype(np.uint8)
        component_count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        for component_id in range(1, component_count):
            area = int(stats[component_id, cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            x = int(stats[component_id, cv2.CC_STAT_LEFT])
            y = int(stats[component_id, cv2.CC_STAT_TOP])
            component_width = int(stats[component_id, cv2.CC_STAT_WIDTH])
            component_height = int(stats[component_id, cv2.CC_STAT_HEIGHT])
            mask = (labels == component_id).astype(np.uint8)
            bbox = (x, y, x + component_width, y + component_height)
            crop = image.convert("RGB").crop(bbox)
            crop_mask = Image.fromarray(mask[y : y + component_height, x : x + component_width] * 255)
            food_crop = Image.composite(crop, Image.new("RGB", crop.size, "white"), crop_mask)
            confidence = None
            if confidence_map is not None:
                confidence = float(confidence_map[mask.astype(bool)].mean())
            regions.append(
                SegmentedRegion(
                    mask=mask,
                    bbox=bbox,
                    area_px=area,
                    crop=food_crop,
                    method="uec-deeplab",
                    yolo_label=categories[class_id],
                    det_confidence=confidence,
                )
            )
    regions.sort(key=lambda region: region.area_px, reverse=True)
    return regions if max_items is None else regions[:max_items]

