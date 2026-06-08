"""
Populate the dataset release directory from processed task outputs.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
from PIL import Image


def infer_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def resolve_root(repo_root_arg: str | None) -> Path:
    inferred = infer_repo_root()
    if repo_root_arg is None:
        return inferred
    path = Path(repo_root_arg).expanduser()
    return path.resolve() if path.is_absolute() else (inferred / path).resolve()


def resolve_path(value: str | None, repo_root: Path, default: Path) -> Path:
    if value is None:
        return default
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (repo_root / path).resolve()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", help="Repository root. Relative values are resolved from this script.")
    parser.add_argument("--processed-dir", help="Processed data directory. Defaults to <repo-root>/data/processed.")
    parser.add_argument(
        "--release-dir",
        help="Release directory. Defaults to <repo-root>/data/release/M-SWIR-Dataset-v1.0.",
    )
    return parser.parse_args()


def extract_patches(tasks_dir: Path, release_dir: Path, metadata_dir: Path) -> None:
    rgb_out = release_dir / "patches" / "rgb"
    rgb_out.mkdir(parents=True, exist_ok=True)

    print("[1/3] Extracting RGB patches...")
    count = 0
    for split in ["train", "val", "test"]:
        src_dir = tasks_dir / "rgb2swir_5band" / split
        if not src_dir.exists():
            continue
        for file_path in sorted(src_dir.glob("*_rgb.png")):
            name = file_path.name.replace("_rgb.png", ".png")
            shutil.copy2(file_path, rgb_out / name)
            count += 1
    print(f"  RGB patches: {count}")

    print("[2/3] Extracting single-band SWIR patches...")
    for band in [1, 2, 3, 4, 5]:
        swir_out = release_dir / "patches" / f"swir_band{band}"
        swir_out.mkdir(parents=True, exist_ok=True)
        band_dir = tasks_dir / f"rgb2swir_band{band}"
        count = 0

        if band_dir.exists():
            for split in ["train", "val", "test"]:
                split_dir = band_dir / split
                if not split_dir.exists():
                    continue
                for file_path in sorted(split_dir.glob("*.png")):
                    image = Image.open(file_path)
                    w, h = image.size
                    swir_crop = image.crop((w // 2, 0, w, h)).convert("L")
                    swir_crop.save(swir_out / file_path.name)
                    count += 1
        else:
            print(f"  Band {band}: no single-band task dir, extracting from 5-band npy...")
            for split in ["train", "val", "test"]:
                src_dir = tasks_dir / "rgb2swir_5band" / split
                if not src_dir.exists():
                    continue
                for file_path in sorted(src_dir.glob("*_swir5.npy")):
                    arr = np.load(file_path)
                    swir_img = Image.fromarray(arr[:, :, band - 1])
                    name = file_path.name.replace("_swir5.npy", ".png")
                    swir_img.save(swir_out / name)
                    count += 1

        print(f"  SWIR Band {band}: {count} patches")

    print("[3/3] Copying 5-band SWIR data...")
    swir5_out = release_dir / "patches" / "swir_5band"
    swir5_out.mkdir(parents=True, exist_ok=True)
    count = 0
    for split in ["train", "val", "test"]:
        src_dir = tasks_dir / "rgb2swir_5band" / split
        if not src_dir.exists():
            continue
        for file_path in sorted(src_dir.glob("*_swir5.npy")):
            shutil.copy2(file_path, swir5_out / file_path.name)
            count += 1
    print(f"  5-band SWIR (.npy): {count}")

    print("\nCopying metadata...")
    for file_name in ["metadata.csv", "scene_stats.csv", "baseline_metrics.csv"]:
        src = metadata_dir / file_name
        if src.exists():
            shutil.copy2(src, release_dir / "metadata" / file_name)
            print(f"  Copied {file_name}")

    print("\nDone! Release directory populated.")
    print("\n" + "=" * 50)
    for directory in sorted((release_dir / "patches").iterdir()):
        if directory.is_dir():
            print(f"  {directory.name}: {len(list(directory.glob('*')))} files")


def main() -> None:
    args = parse_args()
    repo_root = resolve_root(args.repo_root)
    processed_dir = resolve_path(args.processed_dir, repo_root, repo_root / "data" / "processed")
    release_dir = resolve_path(args.release_dir, repo_root, repo_root / "data" / "release" / "M-SWIR-Dataset-v1.0")
    extract_patches(processed_dir / "tasks", release_dir, processed_dir / "metadata")


if __name__ == "__main__":
    main()
