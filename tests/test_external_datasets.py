from __future__ import annotations

import csv
import io
import shutil
import sys
import tarfile
from types import SimpleNamespace
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pyarrow as pa
import pyarrow.parquet as parquet
from PIL import Image
import pytest

import src.external_datasets as external_datasets
import src.prepare_external_datasets as prepare_external_datasets
from src.external_datasets import (
    FoodImageRecord,
    _safe_extract_tar,
    canonicalize_label,
    deduplicate_records,
    download_file,
    ensure_hf_image_dataset,
    load_manifest_items,
)


def _write_pattern(path: Path, seed: int) -> None:
    rng = np.random.default_rng(seed)
    pixels = rng.integers(0, 256, size=(96, 96, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(path)


def test_canonicalize_label_merges_only_known_synonyms() -> None:
    assert canonicalize_label("Chole Bhature") == "chole_bhature"
    assert canonicalize_label("cholebhature") == "chole_bhature"
    assert canonicalize_label("Masala Dosa") == "masala_dosa"
    assert canonicalize_label("Dosa") == "dosa"


def test_deduplicate_records_keeps_duplicate_in_highest_priority_split(tmp_path: Path) -> None:
    train_image = tmp_path / "train.png"
    test_image = tmp_path / "test.png"
    _write_pattern(train_image, 1)
    shutil.copyfile(train_image, test_image)
    records = [
        FoodImageRecord(str(train_image), "idli", "source-a", "train"),
        FoodImageRecord(str(test_image), "idli", "source-b", "test"),
    ]

    kept, stats = deduplicate_records(records)

    assert len(kept) == 1
    assert kept[0].path == str(test_image.resolve())
    assert kept[0].source_split == "test"
    assert stats["duplicate_images_removed"] == 1


def test_deduplicate_records_detects_near_duplicate_across_splits(tmp_path: Path) -> None:
    pixels = np.random.default_rng(16).integers(0, 256, size=(128, 128, 3), dtype=np.uint8)
    train_image = tmp_path / "train.jpg"
    test_image = tmp_path / "test.jpg"
    Image.fromarray(pixels).save(train_image, quality=95)
    Image.fromarray(pixels).save(test_image, quality=85)
    assert train_image.read_bytes() != test_image.read_bytes()

    kept, _ = deduplicate_records(
        [
            FoodImageRecord(str(train_image), "idli", "source-a", "train"),
            FoodImageRecord(str(test_image), "idli", "source-b", "test"),
        ]
    )

    assert len(kept) == 1
    assert kept[0].source_split == "test"


def test_deduplicate_records_drops_identical_images_with_conflicting_labels(
    tmp_path: Path,
) -> None:
    first = tmp_path / "first.png"
    second = tmp_path / "second.png"
    _write_pattern(first, 7)
    shutil.copyfile(first, second)
    records = [
        FoodImageRecord(str(first), "idli", "source-a", "train"),
        FoodImageRecord(str(second), "samosa", "source-b", "test"),
    ]

    kept, stats = deduplicate_records(records)

    assert kept == []
    assert stats["conflicting_label_images_removed"] == 2


def test_deduplicate_records_excludes_corrupt_images(tmp_path: Path) -> None:
    corrupt = tmp_path / "corrupt.jpg"
    corrupt.write_bytes(b"not an image")

    kept, stats = deduplicate_records(
        [FoodImageRecord(str(corrupt), "idli", "source", "train")]
    )

    assert kept == []
    assert stats["invalid_images"] == 1


def test_safe_tar_extraction_rejects_path_traversal(tmp_path: Path) -> None:
    archive_path = tmp_path / "unsafe.tar"
    with tarfile.open(archive_path, "w") as archive:
        payload = tmp_path / "payload.txt"
        payload.write_text("unsafe", encoding="utf-8")
        archive.add(payload, arcname="../outside.txt")

    with pytest.raises(ValueError, match="Unsafe archive member"):
        _safe_extract_tar(archive_path, tmp_path / "extracted")


def test_large_download_resumes_partial_content(tmp_path: Path, monkeypatch) -> None:
    destination = tmp_path / "archive.tar"
    partial = destination.with_name(destination.name + ".part")
    partial.write_bytes(b"first-")

    class _Response:
        status_code = 206
        headers = {"Content-Length": "5"}

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def raise_for_status(self) -> None:
            return None

        def iter_content(self, chunk_size: int):
            assert chunk_size > 0
            yield b"chunk"

    monkeypatch.setattr("src.external_datasets.requests.get", lambda *args, **kwargs: _Response())

    download_file("https://example.test/archive.tar", destination)

    assert destination.read_bytes() == b"first-chunk"
    assert not partial.exists()


def test_large_download_uses_verified_system_curl_after_tls_failure(
    tmp_path: Path,
    monkeypatch,
) -> None:
    destination = tmp_path / "archive.tar"
    commands = []

    def fail_requests(*_args, **_kwargs):
        raise external_datasets.requests.exceptions.SSLError("untrusted CA")

    def fake_curl(arguments, check):
        assert check is True
        assert "--insecure" not in arguments and "-k" not in arguments
        commands.append(arguments)
        partial = Path(arguments[arguments.index("--output") + 1])
        partial.write_bytes(b"verified archive")

    monkeypatch.setattr(external_datasets.requests, "get", fail_requests)
    monkeypatch.setattr(external_datasets.shutil, "which", lambda _name: "curl.exe")
    monkeypatch.setattr(external_datasets.subprocess, "run", fake_curl)

    download_file("https://example.test/archive.tar", destination)

    assert destination.read_bytes() == b"verified archive"
    assert len(commands) == 1


def test_json_request_retries_temporary_connection_errors(monkeypatch) -> None:
    calls = 0

    class _Response:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"ok": True}

    def fake_get(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise external_datasets.requests.ConnectionError("temporary disconnect")
        return _Response()

    monkeypatch.setattr(external_datasets.requests, "get", fake_get)
    monkeypatch.setattr(external_datasets.time, "sleep", lambda _delay: None)

    assert external_datasets._request_json("https://example.test/data") == {"ok": True}
    assert calls == 2


def test_dataset_cli_handles_user_stop_without_traceback(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    monkeypatch.setattr(
        prepare_external_datasets.AppConfig,
        "from_env",
        lambda: SimpleNamespace(data_dir=tmp_path),
    )
    monkeypatch.setattr(sys, "argv", ["prepare_external_datasets"])

    def stop_download(*_args, **_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(prepare_external_datasets, "download_requested_datasets", stop_download)

    prepare_external_datasets.main()

    assert "Stopped by user" in capsys.readouterr().out


def test_incomplete_hugging_face_download_cannot_mix_dataset_revisions(
    tmp_path: Path,
    monkeypatch,
) -> None:
    dataset_dir = tmp_path / "indian_food_images"
    dataset_dir.mkdir()
    (dataset_dir / "download_state.json").write_text(
        '{"revision":"old-revision"}',
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "src.external_datasets._request_json",
        lambda _url: {"sha": "new-revision"},
    )

    with pytest.raises(RuntimeError, match="changed while an incomplete download exists"):
        ensure_hf_image_dataset(tmp_path, "indian_food_images", download=True)


def test_hugging_face_422_falls_back_to_pinned_parquet_files(
    tmp_path: Path,
    monkeypatch,
) -> None:
    parquet_path = tmp_path / "source.parquet"
    rows = []
    for seed, label in ((21, 0), (22, 1)):
        buffer = io.BytesIO()
        pixels = np.random.default_rng(seed).integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(buffer, format="PNG")
        rows.append(
            {
                "label": label,
                "image": {"bytes": buffer.getvalue(), "path": f"{seed}.png"},
            }
        )
    parquet.write_table(pa.Table.from_pylist(rows), parquet_path)
    monkeypatch.setitem(
        external_datasets.HF_DATASETS,
        "tiny_hf",
        {
            "id": "org/tiny",
            "splits": ("train",),
            "expected_classes": 2,
            "license": "test",
        },
    )

    def fake_request_json(url: str) -> dict:
        if "/api/datasets/" in url:
            return {"sha": "pinned-revision"}
        query = parse_qs(urlparse(url).query)
        if "/rows?" in url:
            if query["offset"] == ["0"] and query["length"] == ["100"]:
                return {
                    "num_rows_total": 2,
                    "features": [
                        {"name": "label", "type": {"names": ["idli", "dosa"]}}
                    ],
                    "rows": [
                        {
                            "row_idx": 0,
                            "row": {"label": 0, "image": {"src": "https://example.test/0"}},
                        }
                    ],
                }
            error = external_datasets.requests.HTTPError("422 response")
            error.response = SimpleNamespace(status_code=422)
            raise error
        if "/parquet?" in url:
            return {
                "parquet_files": [
                    {
                        "split": "train",
                        "filename": "0000.parquet",
                        "url": "https://huggingface.co/org/tiny/resolve/pinned/0000.parquet",
                    }
                ]
            }
        raise AssertionError(f"Unexpected URL: {url}")

    def fake_download_image(_url: str, destination: Path) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        _write_pattern(destination, 23)

    monkeypatch.setattr(external_datasets, "_request_json", fake_request_json)
    monkeypatch.setattr(external_datasets, "download_file", lambda _url, _path: parquet_path)
    monkeypatch.setattr(external_datasets, "_download_image", fake_download_image)

    dataset_dir = ensure_hf_image_dataset(tmp_path / "data", "tiny_hf", download=True)

    manifest = (dataset_dir / "dataset_manifest.json").read_text(encoding="utf-8")
    assert '"complete": true' in manifest
    assert len(list((dataset_dir / "train").rglob("*.jpg"))) == 2
    assert (dataset_dir / "train" / "idli" / "000000.jpg").is_file()
    assert (dataset_dir / "train" / "dosa" / "000001.jpg").is_file()


def test_load_manifest_items_uses_global_class_order_and_train_cap(tmp_path: Path) -> None:
    image_a = tmp_path / "a.png"
    image_b = tmp_path / "b.png"
    image_c = tmp_path / "c.png"
    _write_pattern(image_a, 11)
    _write_pattern(image_b, 12)
    _write_pattern(image_c, 13)
    manifest_path = tmp_path / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=("path", "label", "source", "split"))
        writer.writeheader()
        writer.writerows(
            [
                {"path": str(image_a), "label": "idli", "source": "a", "split": "train"},
                {"path": str(image_b), "label": "samosa", "source": "b", "split": "train"},
                {"path": str(image_c), "label": "samosa", "source": "b", "split": "train"},
            ]
        )

    items, names = load_manifest_items(manifest_path, "train", max_per_class=1)

    assert names == ["idli", "samosa"]
    assert len(items) == 2
    assert {label for _, label in items} == {0, 1}
