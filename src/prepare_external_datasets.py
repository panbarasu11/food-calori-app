"""Download and prepare the requested external food datasets."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.config import AppConfig
from src.external_datasets import download_requested_datasets, prepare_classification_manifest


def main() -> None:
    try:
        config = AppConfig.from_env()
        parser = argparse.ArgumentParser(
            description="Download and build a deduplicated, leakage-safe food dataset manifest."
        )
        parser.add_argument("--data-dir", type=Path, default=config.data_dir)
        parser.add_argument("--without-khana", action="store_true")
        parser.add_argument("--val-fraction", type=float, default=0.1)
        parser.add_argument("--seed", type=int, default=42)
        parser.add_argument("--skip-download", action="store_true")
        args = parser.parse_args()

        if not args.skip_download:
            paths = download_requested_datasets(args.data_dir, include_khana=not args.without_khana)
            for source, path in paths.items():
                print(f"[datasets] {source}: {path}")
        report = prepare_classification_manifest(
            args.data_dir,
            val_fraction=args.val_fraction,
            seed=args.seed,
        )
        print(f"[datasets] Manifest: {report['manifest_path']}")
        print(f"[datasets] Report: {Path(report['manifest_path']).with_suffix('.json')}")
    except KeyboardInterrupt:
        print("[datasets] Stopped by user; completed downloads were kept for resuming.")


if __name__ == "__main__":
    main()
