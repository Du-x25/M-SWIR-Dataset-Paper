"""
M-SWIR dataset processing pipeline.

This script:
1. Aligns RGB/SWIR image sizes
2. Crops scene-disjoint 256x256 patches
3. Writes pix2pix single-band tasks
4. Writes a 5-band joint task
5. Exports metadata tables
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image

PATCH_SIZE = 256
DEFAULT_STRIDE = 256
BANDS = [1, 2, 3, 4, 5]
SCENE_INFO = {
    1: {"category": "Urban", "name": "Urban Building"},
    2: {"category": "Urban", "name": "Urban Building"},
    3: {"category": "Industrial", "name": "Industrial Facility"},
    4: {"category": "Industrial", "name": "Industrial Facility"},
    5: {"category": "Road", "name": "Road Traffic"},
    6: {"category": "Road", "name": "Road Traffic"},
    7: {"category": "Road", "name": "Road Traffic"},
}
SPLIT_MAP = {1: "train", 2: "test", 3: "train", 4: "val", 5: "train", 6: "train", 7: "train"}
BAND_WAVELENGTHS = {
    1: "1000-1050nm",
    2: "1050-1100nm",
    3: "1225-1275nm",
    4: "1525-1575nm",
    5: "1575-1625nm",
}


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
    parser.add_argument("--raw-dir", help="Raw data directory. Defaults to <repo-root>/data/raw.")
    parser.add_argument("--processed-dir", help="Processed data directory. Defaults to <repo-root>/data/processed.")
    parser.add_argument("--stride", type=int, default=DEFAULT_STRIDE, help="Patch stride. Defaults to 256.")
    return parser.parse_args()


def load_and_align(raw_dir: Path, scene_id: int) -> tuple[Image.Image, dict[int, Image.Image], tuple[int, int]]:
    scene_dir = raw_dir / f"C{scene_id}"
    rgb = Image.open(scene_dir / f"scene{scene_id}.tif").convert("RGB")

    swir_bands: dict[int, Image.Image] = {}
    for band in BANDS:
        swir = Image.open(scene_dir / f"scene{scene_id}_band{band}.tif")
        swir_bands[band] = swir if swir.mode == "L" else swir.convert("L")

    all_sizes = [rgb.size] + [image.size for image in swir_bands.values()]
    min_w = min(size[0] for size in all_sizes)
    min_h = min(size[1] for size in all_sizes)

    rgb = rgb.crop((0, 0, min_w, min_h))
    for band in BANDS:
        swir_bands[band] = swir_bands[band].crop((0, 0, min_w, min_h))

    print(f"  Scene {scene_id}: aligned to {min_w}x{min_h}")
    return rgb, swir_bands, (min_w, min_h)


def crop_patches(rgb: Image.Image, swir_bands: dict[int, Image.Image], scene_id: int, stride: int) -> list[dict[str, object]]:
    w, h = rgb.size
    patches: list[dict[str, object]] = []
    n_cols = (w - PATCH_SIZE) // stride + 1
    n_rows = (h - PATCH_SIZE) // stride + 1

    patch_idx = 0
    for row in range(n_rows):
        for col in range(n_cols):
            x = col * stride
            y = row * stride
            rgb_patch = rgb.crop((x, y, x + PATCH_SIZE, y + PATCH_SIZE))
            swir_patches = {band: swir_bands[band].crop((x, y, x + PATCH_SIZE, y + PATCH_SIZE)) for band in BANDS}
            patches.append(
                {
                    "rgb": rgb_patch,
                    "swir": swir_patches,
                    "scene_id": scene_id,
                    "patch_idx": patch_idx,
                    "crop_x": x,
                    "crop_y": y,
                }
            )
            patch_idx += 1

    print(f"  Scene {scene_id}: {n_cols}x{n_rows} grid = {len(patches)} patches")
    return patches


def save_pix2pix_format(patches: list[dict[str, object]], band: int, task_dir: Path) -> list[dict[str, object]]:
    metadata_rows = []
    for patch in patches:
        scene_id = int(patch["scene_id"])
        split = SPLIT_MAP[scene_id]
        split_dir = task_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)

        rgb_patch = patch["rgb"]
        swir_patch = patch["swir"][band]
        swir_rgb = Image.merge("RGB", [swir_patch, swir_patch, swir_patch])

        combined = Image.new("RGB", (PATCH_SIZE * 2, PATCH_SIZE))
        combined.paste(rgb_patch, (0, 0))
        combined.paste(swir_rgb, (PATCH_SIZE, 0))

        file_name = f"S{scene_id:02d}_{int(patch['patch_idx']):04d}.png"
        combined.save(split_dir / file_name)
        metadata_rows.append(
            {
                "Patch_ID": file_name.replace(".png", ""),
                "Source_Scene_ID": f"S{scene_id:02d}",
                "Scene_Category": SCENE_INFO[scene_id]["category"],
                "Band": band,
                "Band_Wavelength": BAND_WAVELENGTHS[band],
                "Crop_X": patch["crop_x"],
                "Crop_Y": patch["crop_y"],
                "Split": split,
            }
        )
    return metadata_rows


def save_multiband_format(patches: list[dict[str, object]], task_dir: Path) -> list[dict[str, object]]:
    metadata_rows = []
    for patch in patches:
        scene_id = int(patch["scene_id"])
        split = SPLIT_MAP[scene_id]
        split_dir = task_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)

        file_name = f"S{scene_id:02d}_{int(patch['patch_idx']):04d}"
        patch["rgb"].save(split_dir / f"{file_name}_rgb.png")

        swir_stack = np.stack([np.array(patch["swir"][band]) for band in BANDS], axis=-1)
        np.save(split_dir / f"{file_name}_swir5.npy", swir_stack)

        swir_b1 = patch["swir"][1]
        swir_rgb = Image.merge("RGB", [swir_b1, swir_b1, swir_b1])
        combined = Image.new("RGB", (PATCH_SIZE * 2, PATCH_SIZE))
        combined.paste(patch["rgb"], (0, 0))
        combined.paste(swir_rgb, (PATCH_SIZE, 0))
        combined.save(split_dir / f"{file_name}.png")

        metadata_rows.append(
            {
                "Patch_ID": file_name,
                "Source_Scene_ID": f"S{scene_id:02d}",
                "Scene_Category": SCENE_INFO[scene_id]["category"],
                "Band": "all",
                "Band_Wavelength": "1000-1625nm",
                "Crop_X": patch["crop_x"],
                "Crop_Y": patch["crop_y"],
                "Split": split,
            }
        )
    return metadata_rows


def compute_scene_stats(rgb: Image.Image, swir_bands: dict[int, Image.Image], scene_id: int) -> dict[str, object]:
    stats: dict[str, object] = {
        "scene_id": scene_id,
        "category": SCENE_INFO[scene_id]["category"],
        "rgb_size": f"{rgb.size[0]}x{rgb.size[1]}",
    }
    for band in BANDS:
        arr = np.array(swir_bands[band]).astype(np.float64)
        signal = arr.mean()
        noise = arr.std()
        snr = 20 * np.log10(signal / noise) if noise > 0 else float("inf")

        hist, _ = np.histogram(arr.astype(np.uint8), bins=256, range=(0, 255))
        prob = hist / hist.sum()
        prob = prob[prob > 0]
        entropy = -np.sum(prob * np.log2(prob))

        gx = np.diff(arr, axis=1)
        gy = np.diff(arr, axis=0)
        gx = gx[: gy.shape[0], :]
        gy = gy[:, : gx.shape[1]]
        avg_grad = np.mean(np.sqrt((gx**2 + gy**2) / 2))

        stats[f"B{band}_snr"] = round(snr, 2)
        stats[f"B{band}_entropy"] = round(entropy, 2)
        stats[f"B{band}_avg_grad"] = round(avg_grad, 2)
        stats[f"B{band}_mean"] = round(signal, 2)
        stats[f"B{band}_std"] = round(noise, 2)
    return stats


def main() -> None:
    args = parse_args()
    repo_root = resolve_root(args.repo_root)
    raw_dir = resolve_path(args.raw_dir, repo_root, repo_root / "data" / "raw")
    processed_dir = resolve_path(args.processed_dir, repo_root, repo_root / "data" / "processed")

    print("=" * 60)
    print("M-SWIR Dataset Processing Pipeline")
    print(f"Raw data:      {raw_dir}")
    print(f"Processed dir: {processed_dir}")
    print("=" * 60)

    all_patches: list[dict[str, object]] = []
    all_scene_stats = []

    print("\n[Step 1] Loading, aligning, and cropping patches...")
    for scene_id in range(1, 8):
        print(f"\nProcessing Scene {scene_id} ({SCENE_INFO[scene_id]['category']})...")
        rgb, swir_bands, size = load_and_align(raw_dir, scene_id)
        stats = compute_scene_stats(rgb, swir_bands, scene_id)
        stats["aligned_size"] = f"{size[0]}x{size[1]}"
        patches = crop_patches(rgb, swir_bands, scene_id, args.stride)
        stats["n_patches"] = len(patches)
        all_scene_stats.append(stats)
        all_patches.extend(patches)

    total_patches = len(all_patches)
    split_counts = {"train": 0, "val": 0, "test": 0}
    for patch in all_patches:
        split_counts[SPLIT_MAP[int(patch["scene_id"])]] += 1
    print(f"\nTotal patches: {total_patches}")
    print(f"Split distribution: {split_counts}")

    print("\n[Step 2] Saving single-band pix2pix format...")
    all_metadata: list[dict[str, object]] = []
    tasks_dir = processed_dir / "tasks"
    for band in [1, 3, 5]:
        task_name = f"rgb2swir_band{band}"
        task_dir = tasks_dir / task_name
        print(f"  -> {task_name}...")
        rows = save_pix2pix_format(all_patches, band, task_dir)
        all_metadata.extend(rows)
        for split in ["train", "val", "test"]:
            n_images = len(list((task_dir / split).glob("*.png")))
            print(f"    {split}: {n_images} images")

    print("\n[Step 3] Saving 5-band joint data...")
    task_dir = tasks_dir / "rgb2swir_5band"
    rows = save_multiband_format(all_patches, task_dir)
    all_metadata.extend(rows)
    for split in ["train", "val", "test"]:
        n_images = len(list((task_dir / split).glob("*.png")))
        print(f"    {split}: {n_images} images")

    print("\n[Step 4] Saving metadata...")
    metadata_dir = processed_dir / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    with open(metadata_dir / "metadata.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=all_metadata[0].keys())
        writer.writeheader()
        writer.writerows(all_metadata)
    print(f"  metadata.csv: {len(all_metadata)} rows")

    with open(metadata_dir / "scene_stats.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=all_scene_stats[0].keys())
        writer.writeheader()
        writer.writerows(all_scene_stats)
    print(f"  scene_stats.csv: {len(all_scene_stats)} rows")

    print("\n" + "=" * 60)
    print("Scene Statistics Summary (for Table 1)")
    print("=" * 60)
    print(f"{'Scene':<8} {'Category':<12} {'Size':<15} {'Patches':<8} {'Split':<6}")
    print("-" * 52)
    for stats in all_scene_stats:
        scene_id = int(stats["scene_id"])
        print(f"S{scene_id:<7} {stats['category']:<12} {stats['aligned_size']:<15} {stats['n_patches']:<8} {SPLIT_MAP[scene_id]}")

    print(f"\n{'Total patches:':<30} {total_patches}")
    print(f"{'Train/Val/Test:':<30} {split_counts['train']}/{split_counts['val']}/{split_counts['test']}")

    print("\n" + "=" * 60)
    print("Image Quality Metrics (for Table 2)")
    print("=" * 60)
    print(f"{'Band':<6} {'SNR(dB)':<10} {'Entropy':<10} {'AvgGrad':<10}")
    print("-" * 36)
    for band in BANDS:
        snrs = [stats[f"B{band}_snr"] for stats in all_scene_stats]
        ents = [stats[f"B{band}_entropy"] for stats in all_scene_stats]
        grads = [stats[f"B{band}_avg_grad"] for stats in all_scene_stats]
        print(f"B{band:<5} {np.mean(snrs):<10.2f} {np.mean(ents):<10.2f} {np.mean(grads):<10.2f}")

    print("\nDone! Dataset processing complete.")
    print(f"Output directory: {processed_dir}")


if __name__ == "__main__":
    main()
