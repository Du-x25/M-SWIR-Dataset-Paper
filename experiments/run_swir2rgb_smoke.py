"""
Run the first paper-facing SWIR-to-RGB smoke test.

The smoke test is intentionally conservative:
1. Optionally prepares SWIR->RGB task folders from raw scene data.
2. Runs a non-learning gray-replication baseline for Bands 1--5.
3. Computes metrics through the maintained metric script.
4. Exports a LaTeX table and a compact qualitative figure for the paper.

No learned model is trained here. This makes the result reproducible on CPU-only
machines and establishes a lower-bound benchmark before pix2pix/ResNet runs.
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

matplotlib.use("Agg")

BANDS = [1, 2, 3, 4, 5]
BAND_LABELS = {
    1: "B1 (1000-1050 nm)",
    2: "B2 (1050-1100 nm)",
    3: "B3 (1225-1275 nm)",
    4: "B4 (1525-1575 nm)",
    5: "B5 (1575-1625 nm)",
}
SENIOR_TRIPLET = [1, 2, 4]


def infer_repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def run_command(command: list[str], cwd: Path) -> None:
    print("\n$", " ".join(command))
    subprocess.run(command, cwd=cwd, check=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", default=None, help="Repository root. Defaults to the parent of experiments/.")
    parser.add_argument("--prepare-data", action="store_true", help="Generate SWIR->RGB task folders if needed.")
    parser.add_argument("--bands", nargs="*", type=int, default=BANDS, choices=BANDS, help="Bands to evaluate.")
    parser.add_argument("--max-figure-samples", type=int, default=3, help="Number of test samples shown in the figure.")
    return parser.parse_args()


def task_has_test_samples(tasks_dir: Path, band: int) -> bool:
    test_dir = tasks_dir / f"swir2rgb_band{band}" / "test"
    return test_dir.exists() and any(test_dir.glob("*.png"))


def ensure_tasks(repo_root: Path, bands: list[int], prepare_data: bool) -> None:
    tasks_dir = repo_root / "data" / "processed" / "tasks"
    missing = [band for band in bands if not task_has_test_samples(tasks_dir, band)]
    if not missing:
        print(f"SWIR->RGB task folders already exist for bands: {bands}")
        return
    if not prepare_data:
        missing_text = ", ".join(f"B{band}" for band in missing)
        raise SystemExit(
            f"Missing SWIR->RGB task folders for {missing_text}. "
            "Run again with --prepare-data to generate them from data/raw."
        )

    run_command(
        [
            sys.executable,
            "scripts/data/process_dataset.py",
            "--repo-root",
            str(repo_root),
            "--raw-dir",
            "data/raw",
            "--processed-dir",
            "data/processed",
            "--scene-metadata",
            "data/processed/metadata/scene_conditions_template.csv",
        ],
        cwd=repo_root,
    )

    still_missing = [band for band in bands if not task_has_test_samples(tasks_dir, band)]
    if still_missing:
        raise SystemExit(f"Data preparation finished but tasks are still missing for bands: {still_missing}")


def run_grayrep(repo_root: Path, bands: list[int]) -> None:
    for band in bands:
        run_command(
            [
                sys.executable,
                "scripts/baselines/make_grayrep_swir2rgb.py",
                "--repo-root",
                str(repo_root),
                "--tasks-dir",
                "data/processed/tasks",
                "--results-dir",
                "artifacts/results",
                "--band",
                str(band),
                "--split",
                "test",
            ],
            cwd=repo_root,
        )


def compute_metrics(repo_root: Path, bands: list[int]) -> Path:
    output_csv = repo_root / "data" / "processed" / "metadata" / "swir2rgb_grayrep_metrics.csv"
    models = [f"grayrep_swir2rgb_band{band}" for band in bands]
    run_command(
        [
            sys.executable,
            "scripts/eval/compute_swir2rgb_metrics.py",
            "--repo-root",
            str(repo_root),
            "--results-dir",
            "artifacts/results",
            "--output-csv",
            str(output_csv),
            "--models",
            *models,
        ],
        cwd=repo_root,
    )
    return output_csv


def read_metrics(csv_path: Path) -> list[dict[str, str]]:
    with open(csv_path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def band_from_model(model_name: str) -> int:
    return int(model_name.rsplit("band", 1)[1])


def write_latex_table(repo_root: Path, rows: list[dict[str, str]]) -> Path:
    table_dir = repo_root / "paper" / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    out_path = table_dir / "swir2rgb_grayrep_smoke.tex"

    ordered = sorted(rows, key=lambda row: band_from_model(row["Model"]))
    lines = [
        r"\begin{table}[H]",
        r"    \centering",
        r"    \small",
        r"    \caption{SWIR$\rightarrow$RGB 非学习灰度复制基线结果（scene-disjoint test split）}",
        r"    \label{tab:swir2rgb_grayrep_smoke}",
        r"    \begin{tabular}{lccccc}",
        r"        \toprule",
        r"        输入波段 & PSNR (dB) & SSIM & MAE & CIEDE2000 & Edge Consistency \\",
        r"        \midrule",
    ]
    for row in ordered:
        band = band_from_model(row["Model"])
        lines.append(
            "        "
            + f"{BAND_LABELS[band]} & "
            + f"{float(row['psnr']):.2f} & "
            + f"{float(row['ssim']):.4f} & "
            + f"{float(row['mae']):.2f} & "
            + f"{float(row['ciede2000']):.2f} & "
            + f"{float(row['edge_consistency']):.4f} \\\\"
        )
    lines.extend(
        [
            r"        \bottomrule",
            r"    \end{tabular}",
            r"\end{table}",
            "",
        ]
    )
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved LaTeX table to {out_path}")
    return out_path


def split_pix2pix_sample(path: Path) -> tuple[Image.Image, Image.Image]:
    image = Image.open(path).convert("RGB")
    width, height = image.size
    return image.crop((0, 0, width // 2, height)), image.crop((width // 2, 0, width, height))


def make_qualitative_figure(repo_root: Path, max_samples: int) -> Path:
    fig_dir = repo_root / "paper" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    out_path = fig_dir / "fig_swir2rgb_grayrep_smoke.png"

    test_dir = repo_root / "data" / "processed" / "tasks" / "swir2rgb_band1" / "test"
    sample_paths = sorted(test_dir.glob("*.png"))[:max_samples]
    if not sample_paths:
        raise SystemExit(f"No test samples found in {test_dir}")

    columns = ["SWIR B1", "SWIR B2", "SWIR B4", "GrayRep B1", "Target RGB", "Error map"]
    fig, axes = plt.subplots(len(sample_paths), len(columns), figsize=(12, 2.2 * len(sample_paths)))
    if len(sample_paths) == 1:
        axes = np.asarray([axes])

    for row_idx, band1_path in enumerate(sample_paths):
        sample_name = band1_path.name
        band_inputs: dict[int, Image.Image] = {}
        rgb_target: Image.Image | None = None
        for band in SENIOR_TRIPLET:
            sample_path = repo_root / "data" / "processed" / "tasks" / f"swir2rgb_band{band}" / "test" / sample_name
            swir_input, target = split_pix2pix_sample(sample_path)
            band_inputs[band] = swir_input
            if rgb_target is None:
                rgb_target = target

        grayrep = band_inputs[1]
        target_arr = np.asarray(rgb_target, dtype=np.float32)
        pred_arr = np.asarray(grayrep, dtype=np.float32)
        error = np.mean(np.abs(target_arr - pred_arr), axis=2)

        panel_images = [band_inputs[1], band_inputs[2], band_inputs[4], grayrep, rgb_target, error]
        for col_idx, panel in enumerate(panel_images):
            ax = axes[row_idx, col_idx]
            ax.set_xticks([])
            ax.set_yticks([])
            if row_idx == 0:
                ax.set_title(columns[col_idx], fontsize=9)
            if col_idx == len(panel_images) - 1:
                im = ax.imshow(panel, cmap="magma", vmin=0, vmax=80)
            else:
                ax.imshow(panel, cmap="gray" if col_idx < 4 else None)
            if col_idx == 0:
                ax.set_ylabel(band1_path.stem, fontsize=8)

    fig.subplots_adjust(wspace=0.04, hspace=0.08, right=0.92)
    cax = fig.add_axes([0.935, 0.18, 0.012, 0.64])
    fig.colorbar(im, cax=cax, label="MAE")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved qualitative figure to {out_path}")
    return out_path


def main() -> None:
    args = parse_args()
    repo_root = Path(args.repo_root).resolve() if args.repo_root else infer_repo_root()
    bands = sorted(set(args.bands))

    print("=" * 72)
    print("M-SWIR SWIR->RGB smoke test")
    print(f"Repo root: {repo_root}")
    print(f"Bands: {bands}")
    print("Senior-paper triplet retained for figure: B1/B2/B4")
    print("=" * 72)

    ensure_tasks(repo_root, bands, args.prepare_data)
    run_grayrep(repo_root, bands)
    metrics_csv = compute_metrics(repo_root, bands)
    rows = read_metrics(metrics_csv)
    write_latex_table(repo_root, rows)
    make_qualitative_figure(repo_root, args.max_figure_samples)

    print("\nSmoke test complete.")
    print(f"Metrics: {metrics_csv}")


if __name__ == "__main__":
    main()
