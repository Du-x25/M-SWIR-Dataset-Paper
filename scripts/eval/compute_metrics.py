"""
Compute PSNR, SSIM, and MAE for pix2pix inference outputs.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image

try:
    from skimage.metrics import peak_signal_noise_ratio as psnr
    from skimage.metrics import structural_similarity as ssim
except ImportError:
    def psnr(ref: np.ndarray, pred: np.ndarray, data_range: int = 255) -> float:
        mse = np.mean((ref.astype(float) - pred.astype(float)) ** 2)
        if mse == 0:
            return float("inf")
        return 10 * np.log10(data_range**2 / mse)

    def ssim(ref: np.ndarray, pred: np.ndarray, data_range: int = 255, channel_axis=None) -> float:
        c1 = (0.01 * data_range) ** 2
        c2 = (0.03 * data_range) ** 2
        mu_r = ref.mean()
        mu_p = pred.mean()
        sig_r = ref.std()
        sig_p = pred.std()
        sig_rp = np.mean((ref - mu_r) * (pred - mu_p))
        luminance = (2 * mu_r * mu_p + c1) / (mu_r**2 + mu_p**2 + c1)
        contrast = (2 * sig_r * sig_p + c2) / (sig_r**2 + sig_p**2 + c2)
        structure = (sig_rp + c2 / 2) / (sig_r * sig_p + c2 / 2)
        return luminance * contrast * structure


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
    parser.add_argument("--pix2pix-root", help="External pix2pix directory. Kept for compatibility and documentation.")
    parser.add_argument("--results-dir", help="Results directory. Defaults to <repo-root>/artifacts/results.")
    return parser.parse_args()


def compute_metrics_for_model(results_dir: Path, model_name: str) -> dict[str, float] | None:
    image_dir = results_dir / model_name / "test_latest" / "images"
    if not image_dir.exists():
        print(f"  WARNING: {image_dir} not found!")
        return None

    fake_files = sorted(path.name for path in image_dir.glob("*_fake_B.png"))
    if not fake_files:
        print(f"  WARNING: No result images found in {image_dir}")
        return None

    psnr_list: list[float] = []
    ssim_list: list[float] = []
    mae_list: list[float] = []

    for fake_file in fake_files:
        real_file = fake_file.replace("_fake_B", "_real_B")
        fake_path = image_dir / fake_file
        real_path = image_dir / real_file
        if not real_path.exists():
            continue

        fake = np.array(Image.open(fake_path).convert("L")).astype(float)
        real = np.array(Image.open(real_path).convert("L")).astype(float)
        psnr_list.append(psnr(real, fake, data_range=255))
        ssim_list.append(ssim(real, fake, data_range=255))
        mae_list.append(np.mean(np.abs(real - fake)))

    if not psnr_list:
        return None

    return {
        "psnr": float(np.mean(psnr_list)),
        "ssim": float(np.mean(ssim_list)),
        "mae": float(np.mean(mae_list)),
        "n_samples": len(psnr_list),
    }


def main() -> None:
    args = parse_args()
    repo_root = resolve_root(args.repo_root)
    processed_dir = resolve_path(args.processed_dir, repo_root, repo_root / "data" / "processed")
    results_dir = resolve_path(args.results_dir, repo_root, repo_root / "artifacts" / "results")

    models = [
        ("mswir_band1_sd", "SWIR Band 1"),
        ("mswir_band3_sd", "SWIR Band 3"),
        ("mswir_band5_sd", "SWIR Band 5"),
        ("mswir_5band_sd", "5-Band Joint"),
    ]

    print("=" * 60)
    print("Computing metrics for all models")
    print(f"Results dir: {results_dir}")
    print("=" * 60)

    results = []
    for model_name, display_name in models:
        print(f"\n{display_name} ({model_name}):")
        metrics = compute_metrics_for_model(results_dir, model_name)
        if metrics:
            print(f"  PSNR: {metrics['psnr']:.2f} dB")
            print(f"  SSIM: {metrics['ssim']:.4f}")
            print(f"  MAE:  {metrics['mae']:.2f}")
            print(f"  Samples: {metrics['n_samples']}")
        else:
            print("  No results available yet.")
        results.append((display_name, metrics))

    print("\n" + "=" * 60)
    print("LaTeX Table 3 rows:")
    print("=" * 60)
    for name, metrics in results:
        if metrics:
            print(f"  {name} & {metrics['psnr']:.2f} & {metrics['ssim']:.4f} & {metrics['mae']:.2f} \\\\")
        else:
            print(f"  {name} & -- & -- & -- \\\\")

    csv_path = processed_dir / "metadata" / "baseline_metrics.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Model", "PSNR", "SSIM", "MAE", "N_Samples"])
        for name, metrics in results:
            if metrics:
                writer.writerow([name, f"{metrics['psnr']:.2f}", f"{metrics['ssim']:.4f}", f"{metrics['mae']:.2f}", metrics["n_samples"]])

    print(f"\nSaved to {csv_path}")


if __name__ == "__main__":
    main()
