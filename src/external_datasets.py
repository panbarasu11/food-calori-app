"""Download, validate, deduplicate, and split the external food datasets."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import random
import shutil
import subprocess
import tarfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlencode

import cv2
import numpy as np
import pyarrow.parquet as parquet
import requests
from PIL import Image, ImageOps

from src.data_utils import ensure_indian_food_dataset
from src.labels import canonicalize_label


HF_ROWS_API = "https://datasets-server.huggingface.co/rows"
HF_PARQUET_API = "https://datasets-server.huggingface.co/parquet"
HF_DATASETS = {
    "indian_food_images": {
        "id": "baira/indian_food_images",
        "splits": ("train", "test"),
        "expected_classes": 20,
        "license": "OpenRAIL license tag; review the dataset card before redistribution.",
    },
    "massive_indian_foods": {
        "id": "shardulkamde/indian-foods-dataset",
        "splits": ("train", "test"),
        "expected_classes": 15,
        "license": "CC0 dataset-card tag; image-level rights are not independently verified.",
    },
}
FOOD101_URL = "https://data.vision.ee.ethz.ch/cvl/food-101.tar.gz"
KHANA_FOLDER_URL = "https://drive.google.com/drive/folders/1PWyJdkizw5ABBd8BIAnr_FZq91YZ2Uo0?usp=sharing"
KHANA_LABELS_URL = (
    "https://cdn.jsdelivr.net/gh/prabhuomkar/Khana@"
    "b1266e84910b6ede59a053ecfa085f3fec086c30/docs/files/labels.txt"
)
UECFOODPIX_URL = "https://mm.cs.uec.ac.jp/uecfoodpix/UECFOODPIXCOMPLETE.tar"
UEC_LICENSE = "Non-commercial research only."

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SPLIT_PRIORITY = {"train": 0, "validation": 1, "test": 2}


@dataclass
class FoodImageRecord:
    path: str
    label: str
    source: str
    source_split: str
    sha256: str = ""
    phash: int = 0
    width: int = 0
    height: int = 0


def _request_response(url: str) -> requests.Response:
    last_error: Exception | None = None
    for attempt in range(5):
        try:
            response = requests.get(
                url,
                headers={"User-Agent": "PlateScaleAI/1.0"},
                timeout=60,
            )
            response.raise_for_status()
            return response
        except requests.HTTPError as error:
            status = error.response.status_code if error.response is not None else 0
            if status != 429 and status < 500:
                raise
            last_error = error
        except (requests.ConnectionError, requests.Timeout) as error:
            last_error = error

        if attempt == 4:
            raise last_error
        delay = min(2**attempt, 8)
        print(f"[datasets] Temporary request failure; retrying in {delay}s.")
        time.sleep(delay)
    raise RuntimeError(f"Unable to request {url}.")


def _request_json(url: str) -> dict[str, Any]:
    response = _request_response(url)
    payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object from {url}.")
    return payload


def _request_text(url: str) -> str:
    return _request_response(url).text


def download_file(url: str, destination: Path, chunk_size: int = 1024 * 1024) -> Path:
    """Download a large public archive, resuming a valid partial file when supported."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        return destination
    partial = destination.with_name(destination.name + ".part")
    offset = partial.stat().st_size if partial.exists() else 0
    headers = {"User-Agent": "PlateScaleAI/1.0"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    total = 0
    downloaded = offset
    try:
        with requests.get(url, headers=headers, stream=True, timeout=(30, 120)) as response:
            response.raise_for_status()
            status = response.status_code
            append = offset > 0 and status == 206
            if offset and not append:
                offset = 0
            total_header = response.headers.get("Content-Length")
            total = offset + int(total_header) if total_header else 0
            mode = "ab" if append else "wb"
            downloaded = offset
            next_report = downloaded + 100 * 1024 * 1024
            with partial.open(mode) as output:
                for chunk in response.iter_content(chunk_size=chunk_size):
                    if not chunk:
                        continue
                    output.write(chunk)
                    downloaded += len(chunk)
                    if downloaded >= next_report:
                        if total:
                            print(
                                f"[download] {destination.name}: "
                                f"{downloaded / 1024**3:.2f}/{total / 1024**3:.2f} GiB"
                            )
                        else:
                            print(f"[download] {destination.name}: {downloaded / 1024**3:.2f} GiB")
                        next_report = downloaded + 100 * 1024 * 1024
    except requests.exceptions.SSLError:
        curl = shutil.which("curl.exe") or shutil.which("curl")
        if curl is None:
            raise
        print(f"[download] Using system curl for TLS trust on {destination.name}.")
        subprocess.run(
            [
                curl,
                "--fail",
                "--location",
                "--retry",
                "5",
                "--retry-delay",
                "2",
                "--continue-at",
                "-",
                "--output",
                str(partial),
                url,
            ],
            check=True,
        )
        downloaded = partial.stat().st_size if partial.exists() else 0
    if total and downloaded != total:
        raise OSError(f"Incomplete download of {destination}: {downloaded} of {total} bytes.")
    if not partial.exists() or partial.stat().st_size == 0:
        raise OSError(f"Download produced an empty archive: {destination}.")
    partial.replace(destination)
    return destination


def _safe_extract_tar(archive_path: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with tarfile.open(archive_path, "r:*") as archive:
        for member in archive.getmembers():
            resolved = (destination / member.name).resolve()
            if not resolved.is_relative_to(root) or member.issym() or member.islnk():
                raise ValueError(f"Unsafe archive member: {member.name}")
        archive.extractall(destination)


def _safe_extract_zip(archive_path: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            resolved = (destination / member.filename).resolve()
            unix_mode = member.external_attr >> 16
            is_symlink = (unix_mode & 0o170000) == 0o120000
            if not resolved.is_relative_to(root) or is_symlink:
                raise ValueError(f"Unsafe archive member: {member.filename}")
        archive.extractall(destination)


def ensure_food101_full(data_dir: Path, download: bool = False) -> Path:
    """Ensure the complete official Food-101 dataset is available in its own directory."""
    data_dir = Path(data_dir)
    dataset_dir = data_dir / "food-101-full" / "food-101"
    metadata = dataset_dir / "meta"
    if _food101_is_complete(dataset_dir):
        return dataset_dir
    if not download:
        raise FileNotFoundError(
            f"The complete Food-101 dataset is missing at {dataset_dir}; use --download."
        )

    archive_path = data_dir / "archives" / "food-101.tar.gz"
    if not archive_path.exists():
        download_file(FOOD101_URL, archive_path)
    _safe_extract_tar(archive_path, data_dir / "food-101-full")
    if not _food101_is_complete(dataset_dir):
        raise RuntimeError("Food-101 archive is missing official split entries or images.")
    return dataset_dir


def _food101_is_complete(dataset_dir: Path) -> bool:
    metadata = Path(dataset_dir) / "meta"
    train_file = metadata / "train.txt"
    test_file = metadata / "test.txt"
    classes_file = metadata / "classes.txt"
    if not all(path.exists() for path in (train_file, test_file, classes_file)):
        return False
    train_ids = [line.strip() for line in train_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    test_ids = [line.strip() for line in test_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    classes = [line.strip() for line in classes_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(train_ids) != 75_750 or len(test_ids) != 25_250 or len(classes) != 101:
        return False
    images_dir = Path(dataset_dir) / "images"
    return all((images_dir / f"{item_id}.jpg").is_file() for item_id in (*train_ids, *test_ids))


def _download_image(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        try:
            with Image.open(destination) as image:
                image.verify()
            return
        except (OSError, ValueError):
            destination.unlink()

    last_error: Exception | None = None
    partial = destination.with_name(destination.name + ".part")
    for attempt in range(3):
        try:
            response = requests.get(
                url,
                headers={"User-Agent": "PlateScaleAI/1.0"},
                timeout=(20, 90),
            )
            response.raise_for_status()
            _save_image_bytes(response.content, destination)
            return
        except Exception as exc:
            last_error = exc
            if partial.exists():
                partial.unlink()
            if attempt < 2:
                time.sleep(2**attempt)
    raise RuntimeError(f"Could not download a valid image to {destination}: {last_error}") from last_error


def _save_image_bytes(content: bytes, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        try:
            with Image.open(destination) as image:
                image.verify()
            return
        except (OSError, ValueError):
            destination.unlink()
    partial = destination.with_name(destination.name + ".part")
    try:
        with Image.open(io.BytesIO(content)) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            if image.width < 32 or image.height < 32:
                raise ValueError("Image is smaller than 32 pixels on one side.")
            image.save(partial, format="JPEG", quality=95)
        partial.replace(destination)
    except Exception:
        if partial.exists():
            partial.unlink()
        raise


def _download_hf_parquet_split(
    data_dir: Path,
    dataset_key: str,
    dataset_id: str,
    split: str,
    revision: str,
    label_names: list[str] | None,
) -> tuple[int, set[str]]:
    query = urlencode({"dataset": dataset_id, "revision": revision})
    payload = _request_json(f"{HF_PARQUET_API}?{query}")
    files = sorted(
        (
            item
            for item in payload.get("parquet_files", [])
            if item.get("split") == split
        ),
        key=lambda item: str(item.get("filename", "")),
    )
    if not files:
        raise RuntimeError(f"Hugging Face returned no Parquet files for {dataset_id}:{split}.")

    cache_dir = Path(data_dir) / "archives" / "hf-parquet" / dataset_key / split
    row_index = 0
    class_names: set[str] = set()
    for item in files:
        url = item.get("url")
        filename = Path(str(item.get("filename", ""))).name
        if not isinstance(url, str) or not url.startswith("https://huggingface.co/") or not filename:
            raise ValueError(f"Invalid Parquet file metadata for {dataset_id}:{split}.")
        parquet_path = download_file(url, cache_dir / filename)
        reader = parquet.ParquetFile(parquet_path)
        if not {"image", "label"}.issubset(reader.schema_arrow.names):
            raise ValueError(f"Parquet file for {dataset_id}:{split} has no image/label columns.")
        for batch in reader.iter_batches(batch_size=64, columns=["image", "label"]):
            for row in batch.to_pylist():
                label_value = row["label"]
                if isinstance(label_value, int) and isinstance(label_names, list):
                    if label_value < 0 or label_value >= len(label_names):
                        raise ValueError(f"Invalid label index {label_value} in {dataset_id}.")
                    label = label_names[label_value]
                elif isinstance(label_value, str):
                    label = label_value
                else:
                    raise ValueError(f"Invalid Parquet label in {dataset_id}:{split}:{row_index}.")
                label = canonicalize_label(label)
                image_value = row["image"]
                image_bytes = (
                    image_value.get("bytes")
                    if isinstance(image_value, dict)
                    else image_value
                )
                if not isinstance(image_bytes, (bytes, bytearray, memoryview)):
                    raise ValueError(
                        f"Missing image bytes in {dataset_id}:{split}:{row_index}."
                    )
                target = (
                    Path(data_dir)
                    / dataset_key
                    / split
                    / label
                    / f"{row_index:06d}.jpg"
                )
                _save_image_bytes(bytes(image_bytes), target)
                class_names.add(label)
                row_index += 1
    return row_index, class_names


def ensure_hf_image_dataset(data_dir: Path, dataset_key: str, download: bool) -> Path:
    """Download a pinned Hugging Face image dataset into a resumable class-folder layout."""
    if dataset_key not in HF_DATASETS:
        raise ValueError(f"Unknown Hugging Face dataset key: {dataset_key}")
    info = HF_DATASETS[dataset_key]
    dataset_id = str(info["id"])
    dataset_dir = Path(data_dir) / dataset_key
    manifest_path = dataset_dir / "dataset_manifest.json"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("dataset_id") == dataset_id and manifest.get("complete") is True:
            expected_counts = manifest.get("split_counts", {})
            if all(
                sum(1 for _ in (dataset_dir / split).rglob("*.jpg")) == int(expected_counts[split])
                for split in info["splits"]
            ):
                return dataset_dir
    if not download:
        raise FileNotFoundError(
            f"Dataset {dataset_id} is missing/incomplete at {dataset_dir}; use --download."
        )

    dataset_info = _request_json(f"https://huggingface.co/api/datasets/{quote(dataset_id, safe='/')}")
    revision = str(dataset_info.get("sha", ""))
    if not revision:
        raise RuntimeError(f"Could not resolve a pinned revision for {dataset_id}.")
    state_path = dataset_dir / "download_state.json"
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("revision") != revision:
            raise RuntimeError(
                f"Dataset {dataset_id} changed while an incomplete download exists. "
                f"Preserve {dataset_dir} and choose a new data directory for revision {revision}."
            )
    else:
        state_path.write_text(
            json.dumps({"dataset_id": dataset_id, "revision": revision}, indent=2),
            encoding="utf-8",
        )
    split_counts: dict[str, int] = {}
    class_names: set[str] = set()
    for split in info["splits"]:
        offset = 0
        total = None
        label_names: list[str] | None = None
        while total is None or offset < total:
            query = urlencode(
                {
                    "dataset": dataset_id,
                    "config": "default",
                    "split": split,
                    "offset": offset,
                    "length": 100,
                    "revision": revision,
                }
            )
            try:
                response = _request_json(f"{HF_ROWS_API}?{query}")
            except requests.HTTPError as error:
                if error.response is None or error.response.status_code != 422:
                    raise
                if label_names is None:
                    first_query = urlencode(
                        {
                            "dataset": dataset_id,
                            "config": "default",
                            "split": split,
                            "offset": 0,
                            "length": 1,
                            "revision": revision,
                        }
                    )
                    first_rows = _request_json(f"{HF_ROWS_API}?{first_query}")
                    label_feature = next(
                        (
                            feature
                            for feature in first_rows.get("features", [])
                            if feature.get("name") == "label"
                        ),
                        None,
                    )
                    if label_feature:
                        names = label_feature.get("type", {}).get("names")
                        label_names = names if isinstance(names, list) else None
                parquet_count, parquet_classes = _download_hf_parquet_split(
                    data_dir,
                    dataset_key,
                    dataset_id,
                    split,
                    revision,
                    label_names,
                )
                if total is not None and parquet_count != total:
                    raise RuntimeError(
                        f"Downloaded {dataset_id}:{split} has {parquet_count} Parquet rows; "
                        f"expected {total}."
                    )
                split_counts[split] = parquet_count
                class_names.update(parquet_classes)
                break
            rows = response.get("rows", [])
            features = response.get("features", [])
            if total is None:
                total = int(response.get("num_rows_total", 0))
                split_counts[split] = total
            if not rows:
                raise RuntimeError(f"Dataset server returned no rows at {split}:{offset}/{total}.")
            label_feature = next(
                (feature for feature in features if feature.get("name") == "label"),
                None,
            )
            if not label_feature:
                raise ValueError(f"Dataset {dataset_id} has no 'label' feature.")
            label_names = label_feature.get("type", {}).get("names")
            jobs: list[tuple[str, Path]] = []
            for record in rows:
                row = record.get("row", {})
                label_value = row.get("label")
                if isinstance(label_value, int) and isinstance(label_names, list):
                    if label_value < 0 or label_value >= len(label_names):
                        raise ValueError(f"Invalid label index {label_value} in {dataset_id}.")
                    label = str(label_names[label_value])
                elif isinstance(label_value, str):
                    label = label_value
                else:
                    raise ValueError(f"Invalid label value in {dataset_id} row {record.get('row_idx')}.")
                image_url = row.get("image", {}).get("src")
                if not isinstance(image_url, str):
                    raise ValueError(f"Missing image URL in {dataset_id} row {record.get('row_idx')}.")
                label = canonicalize_label(label)
                class_names.add(label)
                row_idx = int(record["row_idx"])
                target = dataset_dir / split / label / f"{row_idx:06d}.jpg"
                jobs.append((image_url, target))
            with ThreadPoolExecutor(max_workers=8) as executor:
                futures = [executor.submit(_download_image, url, path) for url, path in jobs]
                for future in as_completed(futures):
                    future.result()
            offset += len(rows)
            print(f"[{dataset_key}] downloaded/verified {min(offset, total)} of {total} {split} images.")

    manifest = {
        "dataset_id": dataset_id,
        "revision": revision,
        "license": info["license"],
        "class_names": sorted(class_names),
        "split_counts": split_counts,
        "complete": True,
    }
    if len(class_names) != int(info["expected_classes"]):
        raise RuntimeError(
            f"{dataset_id} produced {len(class_names)} observed labels; "
            f"expected {info['expected_classes']}."
        )
    for split, expected in split_counts.items():
        actual = sum(1 for _ in (dataset_dir / split).rglob("*.jpg"))
        if actual != expected:
            raise RuntimeError(
                f"Downloaded {dataset_id} split '{split}' has {actual} images; expected {expected}."
            )
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return dataset_dir


def ensure_khana_dataset(data_dir: Path, download: bool) -> Path:
    """Download and extract Khana when requested; its images remain local and unredistributed."""
    data_dir = Path(data_dir)
    khana_dir = data_dir / "khana"
    extracted_dir = khana_dir / "extracted"
    raw_dir = khana_dir / "raw"
    labels_path = khana_dir / "labels.txt"
    has_images = extracted_dir.exists() and any(
        path.suffix.lower() in IMAGE_SUFFIXES for path in extracted_dir.rglob("*")
    )
    if has_images:
        if not labels_path.exists():
            if not download:
                raise FileNotFoundError(f"Khana label file is missing: {labels_path}")
            labels_path.write_text(_request_text(KHANA_LABELS_URL), encoding="utf-8")
        _write_khana_manifest(extracted_dir, labels_path, khana_dir / "dataset_manifest.json")
        return extracted_dir
    if not download:
        raise FileNotFoundError(f"Khana images or labels are missing under {khana_dir}; use --download.")

    khana_dir.mkdir(parents=True, exist_ok=True)
    labels_path.write_text(_request_text(KHANA_LABELS_URL), encoding="utf-8")
    archives = list(raw_dir.rglob("*.zip")) if raw_dir.exists() else []
    if not archives:
        try:
            import gdown
        except ImportError as exc:
            raise RuntimeError("Khana downloads require gdown; install project requirements first.") from exc
        result = gdown.download_folder(
            url=KHANA_FOLDER_URL,
            output=str(raw_dir),
            quiet=False,
            remaining_ok=True,
        )
        if not result:
            raise RuntimeError("Google Drive returned no Khana dataset files.")
        archives = list(raw_dir.rglob("*.zip"))

    if archives:
        if len(archives) != 1:
            raise RuntimeError(f"Expected one Khana archive, found {len(archives)}.")
        _safe_extract_zip(archives[0], extracted_dir)
    else:
        extracted_dir.mkdir(parents=True, exist_ok=True)
    image_count = sum(path.suffix.lower() in IMAGE_SUFFIXES for path in extracted_dir.rglob("*"))
    if image_count == 0:
        raise RuntimeError(f"No Khana images were found after download/extraction in {extracted_dir}.")
    _write_khana_manifest(extracted_dir, labels_path, khana_dir / "dataset_manifest.json")
    print(f"[khana] Ready: {image_count} local images. Use is restricted to non-commercial research/education.")
    return extracted_dir


def _write_khana_manifest(dataset_dir: Path, labels_path: Path, manifest_path: Path) -> None:
    labels = [line.strip() for line in labels_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    image_count = sum(path.suffix.lower() in IMAGE_SUFFIXES for path in dataset_dir.rglob("*"))
    if len(labels) != 80 or image_count == 0:
        raise RuntimeError(
            f"Khana labels/images are incomplete: {len(labels)} labels, {image_count} images."
        )
    manifest_path.write_text(
        json.dumps(
            {
                "dataset": "Khana",
                "source": "https://khana.omkarprabhu.in/",
                "labels_source": KHANA_LABELS_URL,
                "labels": labels,
                "label_count": len(labels),
                "image_count": image_count,
                "license": "Non-commercial research and educational use only.",
                "copyright_notice": "The dataset authors do not own image copyrights.",
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def ensure_uecfoodpix_dataset(data_dir: Path, download: bool = False) -> Path:
    """Download and safely extract UECFoodPixComplete's official train/test masks."""
    data_dir = Path(data_dir)
    dataset_dir = data_dir / "UECFoodPixComplete"
    expected_root = _find_uec_root(dataset_dir)
    if expected_root is not None:
        _verify_uec_splits(expected_root)
        return expected_root
    if not download:
        raise FileNotFoundError(f"UECFoodPixComplete is missing under {dataset_dir}; use --download.")
    archive = download_file(UECFOODPIX_URL, data_dir / "archives" / "UECFOODPIXCOMPLETE.tar")
    _safe_extract_tar(archive, dataset_dir)
    expected_root = _find_uec_root(dataset_dir)
    if expected_root is None:
        raise RuntimeError("UECFoodPixComplete extraction is missing its train image directory.")
    _verify_uec_splits(expected_root)
    return expected_root


def _verify_uec_splits(dataset_root: Path) -> None:
    expected_counts = {"train": 9000, "test": 1000}
    metadata_root = dataset_root if (dataset_root / "category.txt").is_file() else dataset_root.parent
    split_files = {"train": "train9000.txt", "test": "test1000.txt"}
    for split, expected_count in expected_counts.items():
        ids_path = dataset_root / f"{split}.txt"
        if not ids_path.is_file():
            ids_path = metadata_root / split_files[split]
        image_dir = dataset_root / split / "img"
        mask_dir = dataset_root / split / "mask"
        if not ids_path.is_file() or not image_dir.is_dir() or not mask_dir.is_dir():
            raise RuntimeError(f"UECFoodPixComplete has an incomplete '{split}' split.")
        ids = [line.strip() for line in ids_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(ids) != expected_count:
            raise RuntimeError(
                f"UECFoodPixComplete {split} split has {len(ids)} IDs; expected {expected_count}."
            )
        missing = [
            item_id
            for item_id in ids
            if not (image_dir / f"{item_id}.jpg").is_file()
            or not (mask_dir / f"{item_id}.png").is_file()
        ]
        if missing:
            raise RuntimeError(
                f"UECFoodPixComplete {split} split is missing {len(missing)} image/mask pairs."
            )


def _find_uec_root(dataset_dir: Path) -> Path | None:
    if not dataset_dir.exists():
        return None
    for category_file in dataset_dir.rglob("category.txt"):
        metadata_root = category_file.parent
        roots = [metadata_root]
        roots.extend(path for path in metadata_root.iterdir() if path.is_dir())
        for root in roots:
            if all(
                (root / split / folder).is_dir()
                for split in ("train", "test")
                for folder in ("img", "mask")
            ):
                return root
    return None


def download_requested_datasets(data_dir: Path, include_khana: bool = True) -> dict[str, str]:
    """Download all requested sources and the project's existing 43-class Indian dataset."""
    data_dir = Path(data_dir)
    paths = {
        "food101": ensure_food101_full(data_dir, download=True),
        "existing_indian_43": ensure_indian_food_dataset(data_dir, download=True),
        "indian_food_images": ensure_hf_image_dataset(data_dir, "indian_food_images", download=True),
        "massive_indian_foods": ensure_hf_image_dataset(data_dir, "massive_indian_foods", download=True),
        "uecfoodpix": ensure_uecfoodpix_dataset(data_dir, download=True),
    }
    if include_khana:
        paths["khana"] = ensure_khana_dataset(data_dir, download=True)
    return {name: str(path) for name, path in paths.items()}


def _image_record(path: Path, label: str, source: str, split: str) -> FoodImageRecord:
    return FoodImageRecord(
        path=str(path.resolve()),
        label=canonicalize_label(label),
        source=source,
        source_split=split,
    )


def _records_from_food101(dataset_dir: Path) -> list[FoodImageRecord]:
    if not _food101_is_complete(dataset_dir):
        raise RuntimeError(f"Food-101 data is incomplete: {dataset_dir}")
    records: list[FoodImageRecord] = []
    metadata = dataset_dir / "meta"
    for filename, split in (("train.txt", "train"), ("test.txt", "test")):
        for rel_path in (metadata / filename).read_text(encoding="utf-8").splitlines():
            rel_path = rel_path.strip()
            if not rel_path:
                continue
            image_path = dataset_dir / "images" / f"{rel_path}.jpg"
            if image_path.is_file():
                records.append(_image_record(image_path, rel_path.split("/", 1)[0], "Food-101", split))
    return records


def _records_from_split_folders(dataset_dir: Path, source: str) -> list[FoodImageRecord]:
    records: list[FoodImageRecord] = []
    for split_dir in sorted(path for path in dataset_dir.iterdir() if path.is_dir()):
        if split_dir.name not in {"train", "validation", "test"}:
            continue
        for image_path in split_dir.rglob("*"):
            if image_path.is_file() and image_path.suffix.lower() in IMAGE_SUFFIXES:
                try:
                    label = image_path.relative_to(split_dir).parts[0]
                except IndexError:
                    continue
                records.append(_image_record(image_path, label, source, split_dir.name))
    return records


def _records_from_khana(dataset_dir: Path, labels_path: Path) -> list[FoodImageRecord]:
    labels = {
        canonicalize_label(line.strip())
        for line in labels_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    records: list[FoodImageRecord] = []
    for image_path in dataset_dir.rglob("*"):
        if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        relative = image_path.relative_to(dataset_dir)
        candidates = [canonicalize_label(part) for part in relative.parts[:-1]]
        matching = [candidate for candidate in candidates if candidate in labels]
        if not matching:
            continue
        records.append(_image_record(image_path, matching[-1], "Khana", "unsplit"))
    observed_labels = {record.label for record in records}
    missing_labels = sorted(labels - observed_labels)
    if missing_labels:
        raise ValueError(f"Khana is missing image folders for these labels: {missing_labels}")
    return records


def collect_classification_records(data_dir: Path) -> list[FoodImageRecord]:
    """Collect all locally available classification sources without altering their files."""
    data_dir = Path(data_dir)
    sources: list[FoodImageRecord] = []
    food101_dir = data_dir / "food-101-full" / "food-101"
    sources.extend(_records_from_food101(food101_dir))

    existing_indian = data_dir / "indian-food-43"
    if existing_indian.exists():
        manifest_path = existing_indian / "dataset_manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Existing Indian dataset manifest is missing: {manifest_path}")
        indian_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        indian_labels = set(indian_manifest.get("class_names", []))
        if len(indian_labels) != 43:
            raise ValueError(f"Expected 43 SohlHealth labels in {manifest_path}.")
        indian_records = _records_from_split_folders(existing_indian, "SohlHealth Indian Food 43")
        if {record.label for record in indian_records} != {
            canonicalize_label(label) for label in indian_labels
        }:
            raise ValueError("SohlHealth image folders do not match its saved 43-class label manifest.")
        sources.extend(indian_records)

    for key, info in HF_DATASETS.items():
        dataset_dir = data_dir / key
        if dataset_dir.exists():
            manifest_path = dataset_dir / "dataset_manifest.json"
            if not manifest_path.is_file():
                raise FileNotFoundError(f"Hugging Face dataset manifest is missing: {manifest_path}")
            dataset_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (
                dataset_manifest.get("dataset_id") != info["id"]
                or len(dataset_manifest.get("class_names", [])) != int(info["expected_classes"])
            ):
                raise ValueError(f"Saved dataset labels do not match {info['id']}.")
            sources.extend(_records_from_split_folders(dataset_dir, str(info["id"])))

    khana_dir = data_dir / "khana" / "extracted"
    labels_path = data_dir / "khana" / "labels.txt"
    if khana_dir.exists() and labels_path.exists():
        dataset_manifest_path = data_dir / "khana" / "dataset_manifest.json"
        if not dataset_manifest_path.is_file():
            raise FileNotFoundError(f"Khana dataset manifest is missing: {dataset_manifest_path}")
        khana_manifest = json.loads(dataset_manifest_path.read_text(encoding="utf-8"))
        if khana_manifest.get("label_count") != 80:
            raise ValueError(f"Khana manifest does not contain 80 verified labels: {dataset_manifest_path}")
        sources.extend(_records_from_khana(khana_dir, labels_path))

    if not sources:
        raise FileNotFoundError("No classification dataset images were found; run with --download first.")
    return sources


def _phash(gray: np.ndarray) -> int:
    resized = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(resized)
    low = dct[:8, :8].copy()
    median = float(np.median(low.reshape(-1)[1:]))
    bits = low >= median
    value = 0
    for bit in bits.reshape(-1):
        value = (value << 1) | int(bit)
    return value


def _validate_and_fingerprint(records: list[FoodImageRecord]) -> tuple[list[FoodImageRecord], int]:
    valid: list[FoodImageRecord] = []
    invalid = 0
    for index, record in enumerate(records, start=1):
        image_path = Path(record.path)
        try:
            digest = hashlib.sha256()
            with image_path.open("rb") as file:
                for chunk in iter(lambda: file.read(1024 * 1024), b""):
                    digest.update(chunk)
            with Image.open(image_path) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
                width, height = image.size
                if width < 32 or height < 32 or width * height > 120_000_000:
                    raise ValueError("Image dimensions are outside the accepted range.")
                gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
            record.sha256 = digest.hexdigest()
            record.phash = _phash(gray)
            record.width = width
            record.height = height
            valid.append(record)
        except (OSError, ValueError, cv2.error, Image.DecompressionBombError):
            invalid += 1
        if index % 20_000 == 0:
            print(f"[prepare] validated {index}/{len(records)} images.")
    return valid, invalid


def _band_value(value: int, band: int, band_width: int = 13) -> int:
    shift = band * band_width
    width = 64 - shift if band == 4 else band_width
    return (value >> shift) & ((1 << width) - 1)


def _find(parent: list[int], value: int) -> int:
    while parent[value] != value:
        parent[value] = parent[parent[value]]
        value = parent[value]
    return value


def _union(parent: list[int], left: int, right: int) -> None:
    left_root = _find(parent, left)
    right_root = _find(parent, right)
    if left_root != right_root:
        parent[right_root] = left_root


def _assign_unsplit(records: list[FoodImageRecord], seed: int) -> None:
    rng = random.Random(seed)
    by_label: dict[str, list[FoodImageRecord]] = {}
    for record in records:
        if record.source_split == "unsplit":
            by_label.setdefault(record.label, []).append(record)
    for label_records in by_label.values():
        label_records.sort(key=lambda item: item.path)
        rng.shuffle(label_records)
        test_count = max(1, round(len(label_records) * 0.1)) if len(label_records) >= 10 else 1
        val_count = max(1, round(len(label_records) * 0.1)) if len(label_records) >= 10 else 0
        for index, record in enumerate(label_records):
            if index < test_count:
                record.source_split = "test"
            elif index < test_count + val_count:
                record.source_split = "validation"
            else:
                record.source_split = "train"


def deduplicate_records(
    records: list[FoodImageRecord],
) -> tuple[list[FoodImageRecord], dict[str, int]]:
    """Remove exact/near duplicates and conflicting labels before final split assignment."""
    valid, invalid_count = _validate_and_fingerprint(records)
    parent = list(range(len(valid)))
    buckets: list[dict[int, list[int]]] = [dict() for _ in range(5)]
    near_duplicate_pairs = 0
    for index, record in enumerate(valid):
        candidates: set[int] = set()
        for band in range(5):
            candidates.update(buckets[band].get(_band_value(record.phash, band), []))
        for other in candidates:
            if (record.phash ^ valid[other].phash).bit_count() <= 4:
                _union(parent, index, other)
                near_duplicate_pairs += 1
        for band in range(5):
            buckets[band].setdefault(_band_value(record.phash, band), []).append(index)
        if (index + 1) % 20_000 == 0:
            print(f"[prepare] perceptual duplicate scan: {index + 1}/{len(valid)}.")

    clusters: dict[int, list[FoodImageRecord]] = {}
    for index, record in enumerate(valid):
        clusters.setdefault(_find(parent, index), []).append(record)
    kept: list[FoodImageRecord] = []
    conflicting_images = 0
    removed_duplicates = 0
    for cluster in clusters.values():
        labels = {record.label for record in cluster}
        if len(labels) != 1:
            conflicting_images += len(cluster)
            continue
        split = max((record.source_split for record in cluster), key=lambda name: SPLIT_PRIORITY[name])
        selected = max(
            (record for record in cluster if record.source_split == split),
            key=lambda record: (record.width * record.height, record.source, record.path),
        )
        selected.source_split = split
        kept.append(selected)
        removed_duplicates += len(cluster) - 1

    stats = {
        "invalid_images": invalid_count,
        "duplicate_images_removed": removed_duplicates,
        "near_duplicate_pairs": near_duplicate_pairs,
        "conflicting_label_images_removed": conflicting_images,
    }
    return kept, stats


def _assign_validation(records: list[FoodImageRecord], val_fraction: float, seed: int) -> None:
    if not 0.05 <= val_fraction <= 0.3:
        raise ValueError("Validation fraction must be between 0.05 and 0.30.")
    rng = random.Random(seed)
    by_label: dict[str, list[FoodImageRecord]] = {}
    for record in records:
        if record.source_split == "train" and record.source != "Khana":
            by_label.setdefault(record.label, []).append(record)
    for label_records in by_label.values():
        rng.shuffle(label_records)
        if len(label_records) < 2:
            continue
        count = max(1, int(round(len(label_records) * val_fraction)))
        for record in label_records[:count]:
            record.source_split = "validation"


def prepare_classification_manifest(
    data_dir: Path,
    output_path: Path | None = None,
    val_fraction: float = 0.1,
    seed: int = 42,
) -> dict[str, Any]:
    """Create a leakage-safe CSV manifest after canonicalizing labels and removing duplicates."""
    records = collect_classification_records(data_dir)
    _assign_unsplit(records, seed)
    deduplicated, stats = deduplicate_records(records)
    _assign_validation(deduplicated, val_fraction, seed)
    split_counts: dict[str, dict[str, int]] = {}
    source_counts: dict[str, int] = {}
    for record in deduplicated:
        if record.source_split not in {"train", "validation", "test"}:
            raise ValueError(f"Unexpected split after preparation: {record.source_split}")
        split_counts.setdefault(record.source_split, {})
        split_counts[record.source_split][record.label] = (
            split_counts[record.source_split].get(record.label, 0) + 1
        )
        source_counts[record.source] = source_counts.get(record.source, 0) + 1
    if any(not split_counts.get(split) for split in ("train", "validation", "test")):
        raise ValueError("Prepared dataset must contain non-empty train, validation, and test splits.")

    manifest_path = Path(output_path or Path(data_dir) / "merged_food_manifest.csv")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ("path", "label", "source", "split", "sha256", "phash", "width", "height")
    with manifest_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for record in sorted(deduplicated, key=lambda item: (item.source_split, item.label, item.path)):
            writer.writerow(
                {
                    "path": record.path,
                    "label": record.label,
                    "source": record.source,
                    "split": record.source_split,
                    "sha256": record.sha256,
                    "phash": f"{record.phash:016x}",
                    "width": record.width,
                    "height": record.height,
                }
            )

    report = {
        "manifest_path": str(manifest_path.resolve()),
        "records_before_validation": len(records),
        "records_after_deduplication": len(deduplicated),
        "classes": sorted({record.label for record in deduplicated}),
        "split_counts": split_counts,
        "source_counts": source_counts,
        "deduplication": stats,
        "seed": seed,
        "validation_fraction": val_fraction,
        "license_notes": {
            "SohlHealth/enhanced-indian-food-classification": "CC BY 4.0.",
            "baira/indian_food_images": (
                "OpenRAIL license tag; follow the pinned dataset card and review image-level rights."
            ),
            "shardulkamde/indian-foods-dataset": (
                "CC0 dataset-card tag; image-level rights are not independently verified."
            ),
            "Khana": "Non-commercial research and educational use only; Khana does not own image copyrights.",
            "UECFoodPixComplete": UEC_LICENSE,
            "Food-101": "Use under the dataset authors' research terms; no blanket redistribution right is assumed.",
        },
    }
    report_path = manifest_path.with_suffix(".json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[prepare] {len(deduplicated)} images, {len(report['classes'])} classes; "
        f"train={sum(split_counts.get('train', {}).values())}, "
        f"validation={sum(split_counts.get('validation', {}).values())}, "
        f"test={sum(split_counts.get('test', {}).values())}"
    )
    return report


def load_manifest_items(
    manifest_path: Path,
    split: str,
    max_per_class: int | None = None,
    seed: int = 42,
) -> tuple[list[tuple[str, int]], list[str]]:
    """Load a single prepared split; optional caps are applied only to its records."""
    if split not in {"train", "validation", "test"}:
        raise ValueError("Split must be 'train', 'validation', or 'test'.")
    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Prepared data manifest not found: {manifest_path}")
    with manifest_path.open(newline="", encoding="utf-8") as file:
        rows = [row for row in csv.DictReader(file) if row["split"] == split]
    with manifest_path.open(newline="", encoding="utf-8") as file:
        class_names = sorted({row["label"] for row in csv.DictReader(file)})
    if not rows:
        raise ValueError(f"Prepared manifest has no records for split '{split}'.")
    by_label: dict[str, list[str]] = {}
    for row in rows:
        path = Path(row["path"])
        if not path.is_file():
            raise FileNotFoundError(f"Manifest image is missing: {path}")
        by_label.setdefault(row["label"], []).append(str(path))
    rng = random.Random(seed)
    class_to_idx = {name: index for index, name in enumerate(class_names)}
    items: list[tuple[str, int]] = []
    for label, paths in sorted(by_label.items()):
        rng.shuffle(paths)
        if max_per_class is not None and max_per_class > 0:
            paths = paths[:max_per_class]
        items.extend((path, class_to_idx[label]) for path in paths)
    rng.shuffle(items)
    return items, class_names
