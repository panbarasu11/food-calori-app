"""Dataset download and split loaders for Food-101 and Nutrition5k."""

from __future__ import annotations

import io
import json
import random
import re
import tarfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable, Sequence
from urllib.parse import urlencode


FOOD101_URL = "http://data.vision.ee.ethz.ch/cvl/food-101.tar.gz"
HF_FOOD101_ROWS_API = "https://datasets-server.huggingface.co/rows"
HF_INDIAN_FOOD_DATASET = "SohlHealth/enhanced-indian-food-classification"
HF_INDIAN_FOOD_REVISION = "f2dd4e889747daaa49d95f74beb9b94b75a77161"
HF_INDIAN_FOOD_ROWS_API = "https://datasets-server.huggingface.co/rows"
HF_INDIAN_FOOD_SPLITS = ("train", "validation", "test")


def _request_json(url: str) -> dict:
    """Fetch JSON from a public dataset endpoint with a few bounded retries."""
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "food-calorie-app/1.0"})
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.loads(response.read().decode("utf-8"))
        except Exception as exc:
            last_error = exc
            if attempt < 2:
                time.sleep(2**attempt)
    raise RuntimeError(f"Could not fetch public dataset metadata from {url}: {last_error}") from last_error


def _download_indian_food_image(url: str, dest: Path) -> None:
    """Download, validate, and atomically store one dataset image as RGB JPEG."""
    from PIL import Image, ImageOps

    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return

    partial_path = dest.with_name(f"{dest.name}.part")
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "food-calorie-app/1.0"})
            with urllib.request.urlopen(request, timeout=60) as response:
                image_bytes = response.read()
            with Image.open(io.BytesIO(image_bytes)) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
                if image.width < 1 or image.height < 1:
                    raise ValueError("Dataset image has an empty dimension.")
                image.save(partial_path, format="JPEG", quality=95)
            partial_path.replace(dest)
            return
        except Exception as exc:
            last_error = exc
            if partial_path.exists():
                partial_path.unlink()
            if attempt < 2:
                time.sleep(2**attempt)
    raise RuntimeError(f"Could not download valid dataset image to {dest}: {last_error}") from last_error


def ensure_indian_food_dataset(data_dir: Path, download: bool = False) -> Path:
    """
    Download the public 43-class Indian-food dataset into a resumable local layout.

    The dataset is distributed as CC BY 4.0 and contains official train, validation,
    and test splits. Images are fetched from the Hugging Face Datasets Server in batches.
    """
    dataset_dir = Path(data_dir) / "indian-food-43"
    manifest_path = dataset_dir / "dataset_manifest.json"
    dataset_dir.mkdir(parents=True, exist_ok=True)

    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        complete = manifest.get("revision") == HF_INDIAN_FOOD_REVISION
        for split in HF_INDIAN_FOOD_SPLITS:
            expected = int(manifest.get("split_counts", {}).get(split, -1))
            found = sum(1 for _ in (dataset_dir / split).rglob("*.jpg")) if (dataset_dir / split).exists() else 0
            complete = complete and expected > 0 and found == expected
        if complete:
            return dataset_dir

    if not download:
        raise FileNotFoundError(
            f"Indian-food dataset not found at {dataset_dir}. "
            "Pass --download-indian to fetch the public 43-class dataset."
        )

    split_counts: dict[str, int] = {}
    all_classes: set[str] = set()
    completed_images = 0
    for split in HF_INDIAN_FOOD_SPLITS:
        offset = 0
        total_rows: int | None = None
        while total_rows is None or offset < total_rows:
            query = urlencode(
                {
                    "dataset": HF_INDIAN_FOOD_DATASET,
                    "config": "default",
                    "split": split,
                    "offset": offset,
                    "length": 100,
                }
            )
            response = _request_json(f"{HF_INDIAN_FOOD_ROWS_API}?{query}")
            rows = response.get("rows", [])
            if total_rows is None:
                total_rows = int(response.get("num_rows_total", 0))
                split_counts[split] = total_rows
            if not rows:
                raise RuntimeError(
                    f"Dataset server returned no rows for {split} at offset {offset} of {total_rows}."
                )

            jobs: list[tuple[str, Path]] = []
            for record in rows:
                row = record.get("row", {})
                label = row.get("label")
                image_url = row.get("image", {}).get("src")
                if (
                    not isinstance(label, str)
                    or not re.fullmatch(r"[a-z0-9_]+", label)
                    or not isinstance(image_url, str)
                ):
                    raise ValueError(f"Invalid dataset row at {split}:{record.get('row_idx')}.")
                all_classes.add(label)
                image_index = int(record["row_idx"])
                image_path = dataset_dir / split / label / f"{image_index:06d}.jpg"
                jobs.append((image_url, image_path))

            with ThreadPoolExecutor(max_workers=8) as executor:
                futures = [executor.submit(_download_indian_food_image, url, path) for url, path in jobs]
                for future in as_completed(futures):
                    future.result()
                    completed_images += 1
                    if completed_images % 500 == 0:
                        print(f"[indian-food] Downloaded/verified {completed_images} images...")

            offset += len(rows)

    expected_total = sum(split_counts.values())
    actual_total = sum(
        1
        for split in HF_INDIAN_FOOD_SPLITS
        for _ in (dataset_dir / split).rglob("*.jpg")
    )
    if actual_total != expected_total or len(all_classes) != 43:
        raise RuntimeError(
            f"Indian-food dataset verification failed: {actual_total}/{expected_total} images, "
            f"{len(all_classes)}/43 classes."
        )

    manifest = {
        "dataset": HF_INDIAN_FOOD_DATASET,
        "revision": HF_INDIAN_FOOD_REVISION,
        "license": "CC-BY-4.0",
        "class_names": sorted(all_classes),
        "split_counts": split_counts,
        "total_images": expected_total,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"[indian-food] Ready: {expected_total} images across {len(all_classes)} classes "
        f"at {dataset_dir}"
    )
    return dataset_dir


def load_indian_food_splits(
    dataset_dir: Path,
    class_to_idx: dict[str, int],
    max_per_class: int | None = None,
    seed: int = 42,
) -> tuple[list[tuple[str, int]], list[tuple[str, int]], list[tuple[str, int]]]:
    """Load image paths and labels from the Indian dataset's official splits."""
    dataset_dir = Path(dataset_dir)
    rng = random.Random(seed)
    split_items: dict[str, list[tuple[str, int]]] = {split: [] for split in HF_INDIAN_FOOD_SPLITS}
    for split in HF_INDIAN_FOOD_SPLITS:
        split_dir = dataset_dir / split
        if not split_dir.exists():
            raise FileNotFoundError(f"Indian-food split is missing: {split_dir}")
        for class_name in sorted(p.name for p in split_dir.iterdir() if p.is_dir()):
            if class_name not in class_to_idx:
                raise ValueError(f"Indian-food class '{class_name}' is not in the model label list.")
            image_paths = sorted(split_dir.joinpath(class_name).glob("*.jpg"))
            if max_per_class is not None and max_per_class > 0:
                limit = max_per_class if split == "train" else max(1, max_per_class // 3)
                image_paths = image_paths[:limit]
            split_items[split].extend(
                (str(image_path), class_to_idx[class_name]) for image_path in image_paths
            )
    for split, items in split_items.items():
        if not items:
            raise ValueError(f"Indian-food split '{split}' contains no usable images.")
        rng.shuffle(items)
    return (
        split_items["train"],
        split_items["validation"],
        split_items["test"],
    )


def ensure_food101_hf_subset(
    data_dir: Path,
    num_classes: int = 10,
    train_per_class: int = 80,
    test_per_class: int = 25,
) -> Path:
    """
    Download a fast subset of real Food-101 train/test images via Hugging Face Datasets Server
    into the standard `data_dir/food-101/{images,meta}` layout.
    """
    import concurrent.futures

    data_dir = Path(data_dir)
    food101_dir = data_dir / "food-101"
    meta_dir = food101_dir / "meta"
    images_dir = food101_dir / "images"
    meta_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)

    # Probe class list from HF feature metadata
    probe_url = f"{HF_FOOD101_ROWS_API}?dataset=ethz%2Ffood101&config=default&split=train&offset=0&length=1"
    with urllib.request.urlopen(probe_url, timeout=30) as resp:
        probe = json.loads(resp.read().decode("utf-8"))
    all_names: list[str] = probe["features"][1]["type"]["names"]

    selected_classes: list[str] = []
    train_ids: list[str] = []
    test_ids: list[str] = []

    def _fetch_img(url: str, dest: Path) -> bool:
        if dest.exists() and dest.stat().st_size > 0:
            return True
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "food-calorie-app/1.0"})
            with urllib.request.urlopen(req, timeout=30) as r, dest.open("wb") as out:
                out.write(r.read())
            return True
        except Exception:
            if dest.exists():
                dest.unlink(missing_ok=True)
            return False

    def _fetch_hf_rows(split: str, start_offset: int, count: int) -> list[dict]:
        rows_out: list[dict] = []
        fetched = 0
        while fetched < count:
            batch_len = min(100, count - fetched)
            url = (
                f"{HF_FOOD101_ROWS_API}?dataset=ethz%2Ffood101&config=default"
                f"&split={split}&offset={start_offset + fetched}&length={batch_len}"
            )
            with urllib.request.urlopen(url, timeout=30) as resp:
                batch_rows = json.loads(resp.read().decode("utf-8")).get("rows", [])
            if not batch_rows:
                break
            rows_out.extend(batch_rows)
            fetched += len(batch_rows)
            if len(batch_rows) < batch_len:
                break
        return rows_out

    download_jobs: list[tuple[str, Path, str, bool]] = []
    for block_idx in range(num_classes):
        tr_offset = block_idx * 750
        te_offset = block_idx * 250
        tr_rows = _fetch_hf_rows("train", tr_offset, train_per_class)
        te_rows = _fetch_hf_rows("validation", te_offset, test_per_class)
        if not tr_rows:
            continue

        cls_idx = tr_rows[0]["row"]["label"]
        cls_name = all_names[cls_idx]
        selected_classes.append(cls_name)

        for j, item in enumerate(tr_rows[:train_per_class]):
            rel_id = f"{cls_name}/train_{j:04d}"
            download_jobs.append((item["row"]["image"]["src"], images_dir / f"{rel_id}.jpg", rel_id, True))

        for j, item in enumerate(te_rows[:test_per_class]):
            rel_id = f"{cls_name}/test_{j:04d}"
            download_jobs.append((item["row"]["image"]["src"], images_dir / f"{rel_id}.jpg", rel_id, False))

    print(f"[hf-food101] Downloading {len(download_jobs)} images across {len(selected_classes)} classes...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futures = {ex.submit(_fetch_img, u, p): (rel_id, is_tr) for u, p, rel_id, is_tr in download_jobs}
        for fut in concurrent.futures.as_completed(futures):
            rel_id, is_tr = futures[fut]
            if fut.result():
                if is_tr:
                    train_ids.append(rel_id)
                else:
                    test_ids.append(rel_id)

    (meta_dir / "classes.txt").write_text("\n".join(sorted(selected_classes)) + "\n", encoding="utf-8")
    (meta_dir / "train.txt").write_text("\n".join(sorted(train_ids)) + "\n", encoding="utf-8")
    (meta_dir / "test.txt").write_text("\n".join(sorted(test_ids)) + "\n", encoding="utf-8")
    print(f"[hf-food101] Ready: {len(selected_classes)} classes, train={len(train_ids)}, test={len(test_ids)}")
    return food101_dir


def download_file(url: str, dest_path: Path, chunk_size: int = 1024 * 1024) -> Path:
    """Download a file to `dest_path` with simple progress logging."""
    dest_path = Path(dest_path)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and dest_path.stat().st_size > 0:
        print(f"Archive already present: {dest_path}")
        return dest_path

    partial_path = dest_path.with_name(f"{dest_path.name}.part")
    print(f"Downloading {url} -> {dest_path} ...")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "food-calorie-app/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp, partial_path.open("wb") as out:
            total = int(resp.headers.get("Content-Length", "0") or 0)
            downloaded = 0
            next_report = 50 * 1024 * 1024
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                out.write(chunk)
                downloaded += len(chunk)
                if total > 0 and downloaded >= next_report:
                    pct = (downloaded / total) * 100.0
                    print(
                        f"  Downloaded {downloaded / (1024 ** 2):.1f} / "
                        f"{total / (1024 ** 2):.1f} MB ({pct:.1f}%)"
                    )
                    next_report += 50 * 1024 * 1024
        if total > 0 and downloaded != total:
            raise OSError(f"Incomplete download: received {downloaded} of {total} bytes.")
        partial_path.replace(dest_path)
    except Exception:
        if partial_path.exists():
            partial_path.unlink()
        raise
    print(f"Download complete: {dest_path}")
    return dest_path


def ensure_food101(data_dir: Path, download: bool = False) -> Path:
    """Ensure Food-101 directory exists under `data_dir/food-101`."""
    data_dir = Path(data_dir)
    food101_dir = data_dir / "food-101"
    meta_dir = food101_dir / "meta"
    images_dir = food101_dir / "images"

    if (meta_dir / "train.txt").exists() and (meta_dir / "test.txt").exists() and images_dir.exists():
        return food101_dir

    if not download:
        raise FileNotFoundError(
            f"Food-101 not found at {food101_dir}. Pass --download to fetch it."
        )

    archive_path = data_dir / "food-101.tar.gz"
    download_file(FOOD101_URL, archive_path)
    print(f"Extracting {archive_path} into {data_dir} ...")
    with tarfile.open(archive_path, "r:gz") as tar:
        tar.extractall(path=data_dir)
    print(f"Extracted Food-101 to {food101_dir}")
    return food101_dir


def _read_split_ids(txt_path: Path) -> list[str]:
    with txt_path.open("r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def load_food101_splits(
    food101_dir: Path,
    val_fraction: float = 0.12,
    subset_classes: int | None = None,
    max_per_class: int | None = None,
    seed: int = 42,
    class_names: Sequence[str] | None = None,
) -> tuple[list[tuple[str, int]], list[tuple[str, int]], list[tuple[str, int]], list[str]]:
    """
    Load official Food-101 train/test splits and carve validation strictly from train.

    Returns:
        (train_items, val_items, test_items, class_names)
        where each item is (image_path_str, class_idx).
    """
    if not (0.05 <= val_fraction <= 0.3):
        raise ValueError("val_fraction should be between 0.05 and 0.30 (recommended 0.10-0.15).")

    food101_dir = Path(food101_dir)
    meta_dir = food101_dir / "meta"
    images_dir = food101_dir / "images"

    classes_file = meta_dir / "classes.txt"
    if classes_file.exists():
        all_classes = _read_split_ids(classes_file)
    else:
        all_classes = sorted(p.name for p in images_dir.iterdir() if p.is_dir())

    if class_names is not None:
        selected_classes = list(class_names)
    elif subset_classes is not None and subset_classes > 0:
        selected_classes = all_classes[:subset_classes]
    else:
        selected_classes = all_classes

    class_to_idx = {cls_name: idx for idx, cls_name in enumerate(selected_classes)}
    selected_set = set(selected_classes)

    train_ids = _read_split_ids(meta_dir / "train.txt")
    test_ids = _read_split_ids(meta_dir / "test.txt")

    rng = random.Random(seed)
    by_class_train: dict[str, list[str]] = {c: [] for c in selected_classes}
    for rel_id in train_ids:
        cls_name = rel_id.split("/", 1)[0]
        if cls_name in selected_set:
            img_path = images_dir / f"{rel_id}.jpg"
            if img_path.exists():
                by_class_train[cls_name].append(str(img_path))

    train_items: list[tuple[str, int]] = []
    val_items: list[tuple[str, int]] = []
    for cls_name, paths in by_class_train.items():
        rng.shuffle(paths)
        if max_per_class is not None and max_per_class > 0:
            paths = paths[:max_per_class]
        n_val = max(1, int(round(len(paths) * val_fraction))) if len(paths) > 1 else 0
        cls_idx = class_to_idx[cls_name]
        for p in paths[:n_val]:
            val_items.append((p, cls_idx))
        for p in paths[n_val:]:
            train_items.append((p, cls_idx))

    test_by_class: dict[str, list[str]] = {c: [] for c in selected_classes}
    for rel_id in test_ids:
        cls_name = rel_id.split("/", 1)[0]
        if cls_name in selected_set:
            img_path = images_dir / f"{rel_id}.jpg"
            if img_path.exists():
                test_by_class[cls_name].append(str(img_path))

    test_items: list[tuple[str, int]] = []
    for cls_name, paths in test_by_class.items():
        if max_per_class is not None and max_per_class > 0:
            paths = paths[: max(1, max_per_class // 3)]
        cls_idx = class_to_idx[cls_name]
        for p in paths:
            test_items.append((p, cls_idx))

    rng.shuffle(train_items)
    rng.shuffle(val_items)
    return train_items, val_items, test_items, selected_classes


def save_class_names(class_names: Iterable[str], output_path: Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(list(class_names), f, indent=2)


def load_class_names(input_path: Path) -> list[str]:
    """Load saved JSON list of class names."""
    input_path = Path(input_path)
    with input_path.open("r", encoding="utf-8") as f:
        return list(json.load(f))


def load_class_names(path: Path) -> list[str]:
    with Path(path).open("r", encoding="utf-8") as f:
        return list(json.load(f))
