"""
Generate paper figures that do not depend on model inference outputs.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

matplotlib.use("Agg")

BANDS = [1, 2, 3, 4, 5]
BAND_CENTERS = [1025, 1075, 1250, 1550, 1600]  # nm
SCENE_INFO = {
    1: ("Urban", "train"),
    2: ("Urban", "test"),
    3: ("Industrial", "train"),
    4: ("Industrial", "val"),
    5: ("Road", "train"),
    6: ("Road", "train"),
    7: ("Road", "train"),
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
    parser.add_argument("--paper-dir", help="Paper directory. Defaults to <repo-root>/paper.")
    return parser.parse_args()


def load_scene(raw_dir: Path, scene_id: int) -> tuple[Image.Image, dict[int, Image.Image]]:
    """Load aligned RGB and all SWIR bands for a scene."""
    scene_dir = raw_dir / f"C{scene_id}"
    rgb = Image.open(scene_dir / f"scene{scene_id}.tif").convert("RGB")
    swir: dict[int, Image.Image] = {}
    for band in BANDS:
        image = Image.open(scene_dir / f"scene{scene_id}_band{band}.tif")
        swir[band] = image if image.mode == "L" else image.convert("L")

    min_w = min(rgb.size[0], min(image.size[0] for image in swir.values()))
    min_h = min(rgb.size[1], min(image.size[1] for image in swir.values()))
    rgb = rgb.crop((0, 0, min_w, min_h))
    for band in BANDS:
        swir[band] = swir[band].crop((0, 0, min_w, min_h))
    return rgb, swir


def generate_fig4(raw_dir: Path, out_dir: Path) -> None:
    print("Generating Fig 4...")
    rgb, swir = load_scene(raw_dir, 1)

    w, h = rgb.size
    cx, cy = w // 3, h // 3
    crop_size = 800
    region = (cx, cy, cx + crop_size, cy + crop_size)

    rgb_crop = rgb.crop(region)
    swir_crop = swir[1].crop(region)

    rgb_gray = rgb_crop.convert("L")
    overlay = Image.merge("RGB", [rgb_gray, swir_crop, Image.new("L", rgb_crop.size, 0)])

    zoom_size = 200
    zx = (crop_size - zoom_size) // 2
    zy = (crop_size - zoom_size) // 2
    zoom_region = (zx, zy, zx + zoom_size, zy + zoom_size)

    rgb_zoom = rgb_crop.crop(zoom_region).resize((crop_size, crop_size), Image.NEAREST)
    swir_zoom = swir_crop.crop(zoom_region).resize((crop_size, crop_size), Image.NEAREST)
    overlay_zoom = overlay.crop(zoom_region).resize((crop_size, crop_size), Image.NEAREST)

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    axes[0, 0].imshow(rgb_crop)
    axes[0, 0].set_title("(a) RGB", fontsize=14)
    axes[0, 1].imshow(swir_crop, cmap="gray")
    axes[0, 1].set_title("(b) SWIR Band 1", fontsize=14)
    axes[0, 2].imshow(overlay)
    axes[0, 2].set_title("(c) Overlay (R=VIS, G=SWIR)", fontsize=14)
    axes[1, 0].imshow(rgb_zoom)
    axes[1, 0].set_title("(d) RGB Zoom-in", fontsize=14)
    axes[1, 1].imshow(swir_zoom, cmap="gray")
    axes[1, 1].set_title("(e) SWIR Zoom-in", fontsize=14)
    axes[1, 2].imshow(overlay_zoom)
    axes[1, 2].set_title("(f) Overlay Zoom-in", fontsize=14)

    for ax in axes[0, :]:
        rect = plt.Rectangle((zx, zy), zoom_size, zoom_size, linewidth=2, edgecolor="red", facecolor="none")
        ax.add_patch(rect)

    for ax in axes.flat:
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(out_dir / "fig4_registration.png", dpi=200, bbox_inches="tight")
    plt.close()
    print("  -> fig4_registration.png")


def generate_fig5(raw_dir: Path, out_dir: Path) -> None:
    print("Generating Fig 5...")
    rgb1, _ = load_scene(raw_dir, 1)
    rgb5, _ = load_scene(raw_dir, 5)

    w1, h1 = rgb1.size
    w5, h5 = rgb5.size
    rois = {
        "Building": (1, w1 // 4, h1 // 4, 100, 100),
        "Road": (5, w5 // 2, h5 - 200, 100, 100),
        "Vegetation": (1, w1 // 2, h1 // 2, 100, 100),
        "Metal/Roof": (1, w1 // 3 * 2, h1 // 3, 100, 100),
    }

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#2196F3", "#4CAF50", "#FF9800", "#E91E63"]
    markers = ["o", "s", "^", "D"]

    for idx, (label, (scene_id, x, y, rw, rh)) in enumerate(rois.items()):
        _, swir = load_scene(raw_dir, scene_id)
        values = []
        for band in BANDS:
            arr = np.array(swir[band])
            roi_patch = arr[y : y + rh, x : x + rw]
            values.append(roi_patch.mean())

        ax.plot(
            BAND_CENTERS,
            values,
            color=colors[idx],
            marker=markers[idx],
            linewidth=2,
            markersize=8,
            label=label,
        )

    ax.set_xlabel("Wavelength (nm)", fontsize=14)
    ax.set_ylabel("Mean Intensity (0-255)", fontsize=14)
    ax.set_title("Multi-band SWIR Response Curves for Different Materials", fontsize=14)
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.set_xticks(BAND_CENTERS)
    ax.set_xticklabels([f"B{i}\n{wl}nm" for i, wl in zip(BANDS, BAND_CENTERS)])

    plt.tight_layout()
    plt.savefig(out_dir / "fig5_spectral_curves.png", dpi=200, bbox_inches="tight")
    plt.close()
    print("  -> fig5_spectral_curves.png")


def generate_appendix_a(raw_dir: Path, out_dir: Path) -> None:
    print("Generating Appendix A...")
    rgb, _ = load_scene(raw_dir, 1)
    w, h = rgb.size

    scale = 0.3
    display = rgb.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    draw = ImageDraw.Draw(display, "RGBA")
    dw, dh = display.size
    patch_display = int(256 * scale)

    for x in range(0, dw, patch_display):
        draw.line([(x, 0), (x, dh)], fill=(0, 255, 0, 100), width=1)
    for y in range(0, dh, patch_display):
        draw.line([(0, y), (dw, y)], fill=(0, 255, 0, 100), width=1)

    fig, axes = plt.subplots(2, 4, figsize=(20, 8))
    split_colors = {"train": (0, 200, 0, 60), "val": (0, 0, 255, 60), "test": (255, 0, 0, 60)}

    for idx, scene_id in enumerate(range(1, 8)):
        row = idx // 4
        col = idx % 4
        ax = axes[row, col]

        rgb_scene, _ = load_scene(raw_dir, scene_id)
        ws, hs = rgb_scene.size
        scale_scene = min(0.15, 400 / ws)
        disp = rgb_scene.resize((int(ws * scale_scene), int(hs * scale_scene)), Image.LANCZOS)
        draw_scene = ImageDraw.Draw(disp, "RGBA")

        patch_scene = int(256 * scale_scene)
        split = SCENE_INFO[scene_id][1]
        color = split_colors[split]

        ddw, ddh = disp.size
        for x in range(0, ddw, patch_scene):
            for y in range(0, ddh, patch_scene):
                if x + patch_scene <= ddw and y + patch_scene <= ddh:
                    draw_scene.rectangle([(x, y), (x + patch_scene, y + patch_scene)], outline=(255, 255, 255, 150), fill=color)

        category, split_name = SCENE_INFO[scene_id]
        ax.imshow(disp)
        ax.set_title(
            f"S{scene_id} ({category}) - {split_name}",
            fontsize=11,
            color={"train": "green", "val": "blue", "test": "red"}[split_name],
        )
        ax.axis("off")

    axes[1, 3].axis("off")
    from matplotlib.patches import Patch

    legend_elements = [
        Patch(facecolor="green", alpha=0.3, label="Train (C1,C3,C5,C6,C7)"),
        Patch(facecolor="blue", alpha=0.3, label="Val (C4)"),
        Patch(facecolor="red", alpha=0.3, label="Test (C2)"),
    ]
    axes[1, 3].legend(handles=legend_elements, loc="center", fontsize=14)

    plt.suptitle("Patch Division and Scene-Disjoint Split Visualization", fontsize=16)
    plt.tight_layout()
    plt.savefig(out_dir / "appendix_a_grid.png", dpi=200, bbox_inches="tight")
    plt.close()
    print("  -> appendix_a_grid.png")


def main() -> None:
    args = parse_args()
    repo_root = resolve_root(args.repo_root)
    raw_dir = resolve_path(args.raw_dir, repo_root, repo_root / "data" / "raw")
    paper_dir = resolve_path(args.paper_dir, repo_root, repo_root / "paper")
    out_dir = paper_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 50)
    print("Generating paper figures")
    print(f"Raw data: {raw_dir}")
    print(f"Output:   {out_dir}")
    print("=" * 50)
    generate_fig4(raw_dir, out_dir)
    generate_fig5(raw_dir, out_dir)
    generate_appendix_a(raw_dir, out_dir)
    print("\nAll figures generated!")


if __name__ == "__main__":
    main()
