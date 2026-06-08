"""
Compute SWIR->RGB benchmark metrics from paired image-translation outputs.

Expected pix2pix-style result layout:
  artifacts/results/<model_name>/test_latest/images/*_fake_B.png
  artifacts/results/<model_name>/test_latest/images/*_real_B.png

The script computes pixel, structure, color, and edge-consistency metrics. LPIPS
is reported only when the optional `lpips` and `torch` packages are installed.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image

try:
    from skimage.color import deltaE_ciede2000, rgb2lab
    from skimage.filters import sobel
    from skimage.metrics import peak_signal_noise_ratio as psnr
    from skimage.metrics import structural_similarity as ssim
except ImportError as exc:  # pragma: no cover - dependency fallback is reported at runtime
    raise SystemExit("scikit-image is required for SWIR->RGB metrics. Install requirements.txt.") from exc


MODEL_NAMES = [
    ("grayrep_swir2rgb_band1", "GrayRep-B1"),
    ("grayrep_swir2rgb_band2", "GrayRep-B2"),
    ("grayrep_swir2rgb_band3", "GrayRep-B3"),
    ("grayrep_swir2rgb_band4", "GrayRep-B4"),
    ("grayrep_swir2rgb_band5", "GrayRep-B5"),
    ("pix2pix_swir2rgb_band1", "pix2pix-B1"),
    ("pix2pix_swir2rgb_band2", "pix2pix-B2"),
    ("pix2pix_swir2rgb_band3", "pix2pix-B3"),
    ("pix2pix_swir2rgb_band4", "pix2pix-B4"),
    ("pix2pix_swir2rgb_band5", "pix2pix-B5"),
    ("resnet9_swir2rgb_b124", "ResNet9-B124"),
    ("tfdgan_swir2rgb_b124", "TFD-GAN-B124"),
    ("tfdgan_swir2rgb_5band", "TFD-GAN-5B"),
]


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
    parser.add_argument("--results-dir", help="Results directory. Defaults to <repo-root>/artifacts/results.")
    parser.add_argument("--output-csv", help="Output CSV. Defaults to data/processed/metadata/swir2rgb_metrics.csv.")
    parser.add_argument(
        "--models",
        nargs="*",
        help="Optional explicit model names. If omitted, the maintained benchmark model list is used.",
    )
    return parser.parse_args()


def load_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)


def edge_consistency(real: np.ndarray, fake: np.ndarray) -> float:
    real_gray = real.mean(axis=2) / 255.0
    fake_gray = fake.mean(axis=2) / 255.0
    real_edge = sobel(real_gray)
    fake_edge = sobel(fake_gray)
    denom = np.linalg.norm(real_edge) * np.linalg.norm(fake_edge)
    if denom == 0:
        return float("nan")
    return float(np.sum(real_edge * fake_edge) / denom)


def compute_pair_metrics(real: np.ndarray, fake: np.ndarray) -> dict[str, float]:
    real_u8 = np.clip(real, 0, 255).astype(np.uint8)
    fake_u8 = np.clip(fake, 0, 255).astype(np.uint8)
    delta_e = deltaE_ciede2000(rgb2lab(real_u8), rgb2lab(fake_u8))
    return {
        "psnr": float(psnr(real_u8, fake_u8, data_range=255)),
        "ssim": float(ssim(real_u8, fake_u8, channel_axis=2, data_range=255)),
        "mae": float(np.mean(np.abs(real - fake))),
        "ciede2000": float(np.mean(delta_e)),
        "edge_consistency": edge_consistency(real, fake),
    }


def compute_metrics_for_model(results_dir: Path, model_name: str) -> dict[str, float] | None:
    image_dir = results_dir / model_name / "test_latest" / "images"
    if not image_dir.exists():
        print(f"  WARNING: {image_dir} not found")
        return None

    fake_files = sorted(image_dir.glob("*_fake_B.png"))
    if not fake_files:
        print(f"  WARNING: no *_fake_B.png files found in {image_dir}")
        return None

    metric_rows = []
    for fake_path in fake_files:
        real_path = fake_path.with_name(fake_path.name.replace("_fake_B", "_real_B"))
        if not real_path.exists():
            continue
        metric_rows.append(compute_pair_metrics(load_rgb(real_path), load_rgb(fake_path)))

    if not metric_rows:
        return None

    keys = metric_rows[0].keys()
    return {key: float(np.nanmean([row[key] for row in metric_rows])) for key in keys} | {"n_samples": len(metric_rows)}


def main() -> None:
    args = parse_args()
    repo_root = resolve_root(args.repo_root)
    results_dir = resolve_path(args.results_dir, repo_root, repo_root / "artifacts" / "results")
    output_csv = resolve_path(
        args.output_csv,
        repo_root,
        repo_root / "data" / "processed" / "metadata" / "swir2rgb_metrics.csv",
    )
    model_list = [(name, name) for name in args.models] if args.models else MODEL_NAMES

    print("=" * 72)
    print("Computing SWIR->RGB benchmark metrics")
    print(f"Results dir: {results_dir}")
    print("=" * 72)

    rows = []
    for model_name, display_name in model_list:
        print(f"\n{display_name} ({model_name})")
        metrics = compute_metrics_for_model(results_dir, model_name)
        if metrics is None:
            print("  No completed result folder yet.")
            continue
        row = {"Model": display_name, **metrics}
        rows.append(row)
        print(
            "  PSNR={psnr:.2f}, SSIM={ssim:.4f}, MAE={mae:.2f}, "
            "CIEDE2000={ciede2000:.2f}, Edge={edge_consistency:.4f}, N={n_samples}".format(**metrics)
        )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, "w", newline="", encoding="utf-8") as handle:
        fieldnames = ["Model", "psnr", "ssim", "mae", "ciede2000", "edge_consistency", "n_samples"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved metrics to {output_csv}")


if __name__ == "__main__":
    main()
