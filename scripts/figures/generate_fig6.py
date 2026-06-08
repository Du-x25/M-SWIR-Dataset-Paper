"""
Generate qualitative figure panels from pix2pix inference outputs.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

matplotlib.use("Agg")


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
    parser.add_argument("--pix2pix-root", help="External pix2pix directory. Kept for compatibility and documentation.")
    parser.add_argument("--results-dir", help="Results directory. Defaults to <repo-root>/artifacts/results.")
    parser.add_argument("--model-name", default="mswir_band1_sd", help="Model to visualize.")
    parser.add_argument("--band-label", default="Band 1", help="Label used in the figure title.")
    parser.add_argument("--samples", type=int, default=3, help="Number of samples to visualize.")
    parser.add_argument("--multiband", action="store_true", help="Generate the multi-band comparison layout.")
    return parser.parse_args()


def generate_fig6(results_dir: Path, out_dir: Path, model_name: str, band_label: str, n_samples: int) -> None:
    result_dir = results_dir / model_name / "test_latest" / "images"
    if not result_dir.exists():
        print(f"WARNING: {result_dir} not found! Run scripts/train/test_gpu_full.sh first.")
        return

    real_a_files = sorted(path.name for path in result_dir.glob("*_real_A.png"))
    if not real_a_files:
        print(f"WARNING: No *_real_A.png files found in {result_dir}")
        return

    n_samples = min(n_samples, len(real_a_files))
    indices = np.linspace(0, len(real_a_files) - 1, n_samples, dtype=int)
    selected = [real_a_files[i] for i in indices]

    fig, axes = plt.subplots(n_samples, 4, figsize=(16, 4 * n_samples))
    if n_samples == 1:
        axes = axes.reshape(1, -1)

    col_titles = ["Input RGB", f"Predicted SWIR ({band_label})", f"GT SWIR ({band_label})", "Error Map"]

    for row, real_a_file in enumerate(selected):
        base = real_a_file.replace("_real_A.png", "")
        real_a = np.array(Image.open(result_dir / f"{base}_real_A.png"))
        fake_b = np.array(Image.open(result_dir / f"{base}_fake_B.png").convert("L"))
        real_b = np.array(Image.open(result_dir / f"{base}_real_B.png").convert("L"))
        error = np.abs(real_b.astype(float) - fake_b.astype(float))

        axes[row, 0].imshow(real_a)
        axes[row, 1].imshow(fake_b, cmap="gray", vmin=0, vmax=255)
        axes[row, 2].imshow(real_b, cmap="gray", vmin=0, vmax=255)
        im = axes[row, 3].imshow(error, cmap="jet", vmin=0, vmax=60)

        if row == 0:
            for col, title in enumerate(col_titles):
                axes[row, col].set_title(title, fontsize=13)

        for col in range(4):
            axes[row, col].axis("off")

    cbar_ax = fig.add_axes([0.92, 0.15, 0.015, 0.7])
    plt.colorbar(im, cax=cbar_ax, label="Absolute Error")
    plt.tight_layout(rect=[0, 0, 0.9, 1])
    plt.savefig(out_dir / "fig6_qualitative.png", dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  -> fig6_qualitative.png ({n_samples} samples)")


def generate_fig6_multiband(results_dir: Path, out_dir: Path, n_samples: int) -> None:
    bands = [
        ("mswir_band1_sd", "B1"),
        ("mswir_band3_sd", "B3"),
        ("mswir_band5_sd", "B5"),
    ]

    available = []
    for model_name, label in bands:
        image_dir = results_dir / model_name / "test_latest" / "images"
        files = sorted(path.name for path in image_dir.glob("*_real_A.png")) if image_dir.exists() else []
        if files:
            available.append((model_name, label, image_dir, files))

    if not available:
        print("No results available yet. Run scripts/train/test_gpu_full.sh first.")
        return

    n_bands = len(available)
    fig, axes = plt.subplots(n_samples, 2 + n_bands * 2, figsize=(4 * (2 + n_bands * 2), 4 * n_samples))
    if n_samples == 1:
        axes = axes.reshape(1, -1)

    _, _, _, sample_files = available[0]
    indices = np.linspace(0, len(sample_files) - 1, n_samples, dtype=int)

    for row, idx in enumerate(indices):
        sample_file = sample_files[idx]
        base = sample_file.replace("_real_A.png", "")

        first_dir = available[0][2]
        real_a = np.array(Image.open(first_dir / f"{base}_real_A.png"))
        axes[row, 0].imshow(real_a)
        if row == 0:
            axes[row, 0].set_title("Input RGB", fontsize=12)
        axes[row, 0].axis("off")

        col = 1
        for _, label, image_dir, _ in available:
            fake_b = np.array(Image.open(image_dir / f"{base}_fake_B.png").convert("L"))
            real_b = np.array(Image.open(image_dir / f"{base}_real_B.png").convert("L"))
            error = np.abs(real_b.astype(float) - fake_b.astype(float))

            axes[row, col].imshow(fake_b, cmap="gray", vmin=0, vmax=255)
            if row == 0:
                axes[row, col].set_title(f"Pred {label}", fontsize=12)
            axes[row, col].axis("off")
            col += 1

            axes[row, col].imshow(error, cmap="jet", vmin=0, vmax=60)
            if row == 0:
                axes[row, col].set_title(f"Error {label}", fontsize=12)
            axes[row, col].axis("off")
            col += 1

        real_b0 = np.array(Image.open(first_dir / f"{base}_real_B.png").convert("L"))
        axes[row, col].imshow(real_b0, cmap="gray", vmin=0, vmax=255)
        if row == 0:
            axes[row, col].set_title("GT SWIR", fontsize=12)
        axes[row, col].axis("off")

    plt.tight_layout()
    plt.savefig(out_dir / "fig6_qualitative.png", dpi=200, bbox_inches="tight")
    plt.close()
    print("  -> fig6_qualitative.png (multi-band)")


def main() -> None:
    args = parse_args()
    repo_root = resolve_root(args.repo_root)
    paper_dir = resolve_path(args.paper_dir, repo_root, repo_root / "paper")
    out_dir = paper_dir / "figures"
    results_dir = resolve_path(args.results_dir, repo_root, repo_root / "artifacts" / "results")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Generating Fig 6...")
    print(f"Results: {results_dir}")
    print(f"Output:  {out_dir}")
    if args.multiband:
        generate_fig6_multiband(results_dir, out_dir, args.samples)
    else:
        generate_fig6(results_dir, out_dir, args.model_name, args.band_label, args.samples)


if __name__ == "__main__":
    main()
