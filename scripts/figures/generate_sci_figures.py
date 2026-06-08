"""
Generate draft manuscript-level SCI figure candidates that do not require model inference.

These figures are not referenced by paper/main.tex by default. They are candidate
replacement figures for a later English draft and must be visually checked before
they replace the original Chinese-manuscript figures or TikZ workflow.

Figures generated:
  fig1_physics_chain.png
  fig3_processing_pipeline.png
  fig4_dataset_overview.png
  fig6_benchmark_design.png
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

matplotlib.use("Agg")

PALETTE = {
    "ink": "#1f2933",
    "muted": "#52606d",
    "blue": "#2f80ed",
    "green": "#219653",
    "orange": "#f2994a",
    "red": "#eb5757",
    "gray": "#d9e2ec",
    "light": "#f5f7fa",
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
    parser.add_argument("--paper-dir", help="Paper directory. Defaults to <repo-root>/paper.")
    parser.add_argument("--metadata-dir", help="Metadata directory. Defaults to <repo-root>/data/processed/metadata.")
    return parser.parse_args()


def setup_axes(figsize: tuple[float, float]):
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    return fig, ax


def box(ax, xy, width, height, text, color, fontsize=10):
    patch = FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle="round,pad=0.015,rounding_size=0.02",
        linewidth=1.2,
        edgecolor=color,
        facecolor="white",
    )
    ax.add_patch(patch)
    ax.text(xy[0] + width / 2, xy[1] + height / 2, text, ha="center", va="center", fontsize=fontsize, color=PALETTE["ink"])
    return patch


def arrow(ax, start, end, color=PALETTE["muted"]):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=14, linewidth=1.4, color=color))


def generate_physics_chain(out_dir: Path) -> None:
    fig, ax = setup_axes((11, 5.5))
    ax.text(0.03, 0.93, "Low-visibility optical imaging chain", fontsize=16, fontweight="bold", color=PALETTE["ink"])
    ax.text(0.03, 0.88, "Physics-first rationale for multi-band SWIR-to-RGB colorization", fontsize=10, color=PALETTE["muted"])

    items = [
        ((0.04, 0.58), "Solar\nirradiance", PALETTE["orange"]),
        ((0.22, 0.58), "Atmosphere\nhaze, aerosols,\nwater vapor", PALETTE["blue"]),
        ((0.43, 0.58), "Surface\nreflectance\nmaterials", PALETTE["green"]),
        ((0.64, 0.58), "VIS/SWIR\nsensors\nresponse", PALETTE["red"]),
        ((0.82, 0.58), "Paired\nSWIR -> RGB\nbenchmark", PALETTE["ink"]),
    ]
    for xy, label, color in items:
        box(ax, xy, 0.13, 0.18, label, color, fontsize=10)
    for idx in range(len(items) - 1):
        x0 = items[idx][0][0] + 0.13
        x1 = items[idx + 1][0][0]
        arrow(ax, (x0 + 0.01, 0.67), (x1 - 0.01, 0.67))

    box(ax, (0.07, 0.22), 0.22, 0.16, "Visible RGB\nhigher scattering\ncolor shift\ncontrast loss", PALETTE["red"], fontsize=9)
    box(ax, (0.56, 0.22), 0.24, 0.16, "Multi-band SWIR\nlonger wavelengths\nmaterial response\nstructural cues", PALETTE["blue"], fontsize=9)
    arrow(ax, (0.31, 0.30), (0.54, 0.30), PALETTE["blue"])
    ax.text(0.425, 0.35, "complementary evidence", fontsize=9, ha="center", color=PALETTE["muted"])

    ax.text(0.03, 0.08, "Variables to record: visibility, humidity, temperature, illumination, view geometry, exposure/gain, material and surface moisture", fontsize=9, color=PALETTE["muted"])
    fig.savefig(out_dir / "fig1_physics_chain.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_processing_pipeline(out_dir: Path) -> None:
    fig, ax = setup_axes((12, 4.8))
    ax.text(0.03, 0.91, "Reproducible M-SWIR processing pipeline", fontsize=16, fontweight="bold", color=PALETTE["ink"])

    steps = [
        "Raw scene\nRGB + 5 SWIR",
        "Registration\nVIS -> SWIR",
        "Radiometric\nnormalization",
        "Synchronized\npatching",
        "SWIR->RGB\ntask folders",
        "Metadata +\nrelease manifest",
        "Benchmark\nmetrics",
    ]
    x_positions = np.linspace(0.04, 0.84, len(steps))
    colors = [PALETTE["blue"], PALETTE["green"], PALETTE["orange"], PALETTE["red"], PALETTE["blue"], PALETTE["green"], PALETTE["ink"]]
    for idx, (x, step) in enumerate(zip(x_positions, steps)):
        box(ax, (x, 0.53), 0.11, 0.2, step, colors[idx], fontsize=9)
        if idx < len(steps) - 1:
            arrow(ax, (x + 0.115, 0.63), (x_positions[idx + 1] - 0.005, 0.63))

    checks = [
        "scene-disjoint split",
        "no patch leakage",
        "physical metadata",
        "registration RMSE",
        "source-data CSV",
    ]
    for idx, label in enumerate(checks):
        ax.text(0.08 + idx * 0.18, 0.27, label, fontsize=9, ha="center", color=PALETTE["muted"])
    ax.plot([0.06, 0.93], [0.34, 0.34], color=PALETTE["gray"], linewidth=2)
    ax.text(0.03, 0.14, "Primary output: tasks/swir2rgb_band1-5 and tasks/swir2rgb_5band. RGB->SWIR folders are retained as auxiliary reverse checks.", fontsize=9, color=PALETTE["muted"])
    fig.savefig(out_dir / "fig3_processing_pipeline.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def load_metadata_counts(metadata_dir: Path) -> tuple[dict[str, int], dict[str, int]]:
    metadata_path = metadata_dir / "metadata.csv"
    scene_counts: dict[str, int] = {}
    split_counts: dict[str, int] = {}
    if not metadata_path.exists():
        return scene_counts, split_counts
    with open(metadata_path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if "Task" in row and row.get("Task") != "swir2rgb_band1":
                continue
            if "Task" not in row and str(row.get("Band", "")).lower() not in ("1", "band1", "b1"):
                continue
            scene = row.get("Source_Scene_ID", "unknown")
            split = row.get("Split", "unknown")
            scene_counts[scene] = scene_counts.get(scene, 0) + 1
            split_counts[split] = split_counts.get(split, 0) + 1
    return scene_counts, split_counts


def generate_dataset_overview(metadata_dir: Path, out_dir: Path) -> None:
    scene_counts, split_counts = load_metadata_counts(metadata_dir)
    if not scene_counts:
        scene_counts = {"S01": 286, "S02": 190, "S03": 90, "S04": 84, "S05": 156, "S06": 114, "S07": 210}
        split_counts = {"train": 856, "val": 84, "test": 190}

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    scenes = list(scene_counts.keys())
    values = [scene_counts[key] for key in scenes]
    axes[0].bar(scenes, values, color=PALETTE["blue"])
    axes[0].set_title("Patch count by source scene", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Patches")
    axes[0].spines[["top", "right"]].set_visible(False)

    split_order = ["train", "val", "test"]
    split_values = [split_counts.get(key, 0) for key in split_order]
    axes[1].bar(split_order, split_values, color=[PALETTE["green"], PALETTE["orange"], PALETTE["red"]])
    axes[1].set_title("Scene-disjoint split", fontsize=12, fontweight="bold")
    axes[1].spines[["top", "right"]].set_visible(False)
    for ax in axes:
        ax.grid(axis="y", alpha=0.2)

    fig.suptitle("M-SWIR dataset overview", fontsize=16, fontweight="bold", x=0.08, ha="left")
    fig.text(0.08, 0.02, "Current release: 7 source scenes, 5 SWIR bands, 42 unique raw images, 1130 paired patches. Supplemental haze scenes are planned.", fontsize=9, color=PALETTE["muted"])
    fig.tight_layout(rect=[0, 0.05, 1, 0.92])
    fig.savefig(out_dir / "fig4_dataset_overview.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_benchmark_design(out_dir: Path) -> None:
    fig, ax = setup_axes((11, 5.2))
    ax.text(0.03, 0.92, "SWIR-to-RGB benchmark design", fontsize=16, fontweight="bold", color=PALETTE["ink"])
    ax.text(0.03, 0.86, "The table defines the experiment matrix; numerical cells must be filled after training.", fontsize=9, color=PALETTE["muted"])

    columns = ["Input", "Baseline", "Pixel", "Structure", "Color", "Edge"]
    rows = [
        ["B1", "GrayRep", "PSNR/MAE", "SSIM", "CIEDE2000", "Edge corr."],
        ["B1-B5", "pix2pix", "PSNR/MAE", "SSIM", "CIEDE2000", "Edge corr."],
        ["5 bands", "ResUNet", "PSNR/MAE", "SSIM", "CIEDE2000", "Edge corr."],
        ["Haze scenes", "stress test", "separate", "separate", "separate", "separate"],
    ]

    x0, y0 = 0.06, 0.68
    cell_w, cell_h = 0.145, 0.105
    for j, col in enumerate(columns):
        box(ax, (x0 + j * cell_w, y0), cell_w - 0.01, cell_h, col, PALETTE["ink"], fontsize=9)
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            color = PALETTE["blue"] if j == 0 else PALETTE["gray"]
            box(ax, (x0 + j * cell_w, y0 - (i + 1) * cell_h), cell_w - 0.01, cell_h, value, color, fontsize=8)

    ax.text(0.06, 0.12, "Acceptance rule: report standard scene-disjoint test metrics separately from supplemental low-visibility stress-test metrics.", fontsize=9, color=PALETTE["muted"])
    fig.savefig(out_dir / "fig6_benchmark_design.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    repo_root = resolve_root(args.repo_root)
    paper_dir = resolve_path(args.paper_dir, repo_root, repo_root / "paper")
    metadata_dir = resolve_path(args.metadata_dir, repo_root, repo_root / "data" / "processed" / "metadata")
    out_dir = paper_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    generate_physics_chain(out_dir)
    generate_processing_pipeline(out_dir)
    generate_dataset_overview(metadata_dir, out_dir)
    generate_benchmark_design(out_dir)
    print(f"Generated SCI figures in {out_dir}")


if __name__ == "__main__":
    main()
