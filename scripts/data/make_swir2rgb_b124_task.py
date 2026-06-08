"""
Build a B1/B2/B4 three-channel SWIR-to-RGB pix2pix task.

The single-band tasks store SWIR as the left half and RGB as the right half.
This script combines the left halves from B1, B2, and B4 into an RGB-like
three-channel SWIR input and keeps the B1 task's RGB target as the right half.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from PIL import Image


SPLITS = ("train", "val", "test")
PATCH_SIZE = 256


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
    parser.add_argument("--tasks-dir", help="Task directory. Defaults to <repo-root>/data/processed/tasks.")
    parser.add_argument("--metadata-dir", help="Metadata directory. Defaults to <repo-root>/data/processed/metadata.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing B124 samples.")
    return parser.parse_args()


def split_pair(path: Path) -> tuple[Image.Image, Image.Image]:
    image = Image.open(path).convert("RGB")
    width, height = image.size
    if width != PATCH_SIZE * 2 or height != PATCH_SIZE:
        raise ValueError(f"Unexpected pair size for {path}: {width}x{height}")
    return image.crop((0, 0, PATCH_SIZE, PATCH_SIZE)), image.crop((PATCH_SIZE, 0, width, height))


def gray_channel(image: Image.Image) -> Image.Image:
    return image.convert("L")


def build_split(tasks_dir: Path, split: str, overwrite: bool) -> list[dict[str, str]]:
    band_dirs = {band: tasks_dir / f"swir2rgb_band{band}" / split for band in (1, 2, 4)}
    out_dir = tasks_dir / "swir2rgb_b124" / split
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, str]] = []
    for b1_path in sorted(band_dirs[1].glob("*.png")):
        b2_path = band_dirs[2] / b1_path.name
        b4_path = band_dirs[4] / b1_path.name
        if not b2_path.exists() or not b4_path.exists():
            raise FileNotFoundError(f"Missing B2/B4 pair for {b1_path.name} in {split}")

        out_path = out_dir / b1_path.name
        if out_path.exists() and not overwrite:
            pass
        else:
            b1_swir, rgb_target = split_pair(b1_path)
            b2_swir, _ = split_pair(b2_path)
            b4_swir, _ = split_pair(b4_path)
            b124 = Image.merge("RGB", [gray_channel(b1_swir), gray_channel(b2_swir), gray_channel(b4_swir)])
            combined = Image.new("RGB", (PATCH_SIZE * 2, PATCH_SIZE))
            combined.paste(b124, (0, 0))
            combined.paste(rgb_target, (PATCH_SIZE, 0))
            combined.save(out_path)

        rows.append(
            {
                "Patch_ID": b1_path.stem,
                "Task": "swir2rgb_b124",
                "Direction": "SWIR_to_RGB",
                "Band": "B124",
                "Band_Wavelength": "1000-1050nm|1050-1100nm|1525-1575nm",
                "Split": split,
                "File": str(out_path.relative_to(tasks_dir.parents[1])),
            }
        )
    return rows


def main() -> None:
    args = parse_args()
    repo_root = resolve_root(args.repo_root)
    tasks_dir = resolve_path(args.tasks_dir, repo_root, repo_root / "data" / "processed" / "tasks")
    metadata_dir = resolve_path(args.metadata_dir, repo_root, repo_root / "data" / "processed" / "metadata")

    rows: list[dict[str, str]] = []
    for split in SPLITS:
        split_rows = build_split(tasks_dir, split, args.overwrite)
        rows.extend(split_rows)
        print(f"{split}: {len(split_rows)} B124 samples")

    metadata_dir.mkdir(parents=True, exist_ok=True)
    out_csv = metadata_dir / "swir2rgb_b124_metadata.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["Patch_ID", "Task", "Direction", "Band", "Band_Wavelength", "Split", "File"],
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved B124 metadata to {out_csv}")


if __name__ == "__main__":
    main()
