"""
Run local, CPU-friendly preparation tasks for the M-SWIR benchmark.

This script avoids model training. It verifies task folders, exports GrayRep
baselines, prepares manuscript candidate figures, and writes server handoff
templates.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

matplotlib.use("Agg")


BANDS = (1, 2, 3, 4, 5)
SPLITS = ("train", "val", "test")
PATCH_SIZE = 256
TASKS = [f"swir2rgb_band{band}" for band in BANDS] + ["swir2rgb_5band", "swir2rgb_b124"]
PALETTE = {
    "ink": "#1f2933",
    "muted": "#52606d",
    "blue": "#2f80ed",
    "green": "#219653",
    "orange": "#f2994a",
    "red": "#eb5757",
    "gray": "#d9e2ec",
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
    parser.add_argument("--tasks-dir", help="Defaults to <repo-root>/data/processed/tasks.")
    parser.add_argument("--metadata-dir", help="Defaults to <repo-root>/data/processed/metadata.")
    parser.add_argument("--figures-dir", help="Defaults to <repo-root>/paper/figures.")
    parser.add_argument("--results-dir", help="Defaults to <repo-root>/artifacts/results.")
    parser.add_argument("--sample-check-count", type=int, default=8)
    parser.add_argument("--skip-grayrep", action="store_true")
    return parser.parse_args()


def paired_pngs(split_dir: Path) -> list[Path]:
    return sorted(path for path in split_dir.glob("*.png") if not path.name.endswith("_rgb.png"))


def channel_diff(image: Image.Image) -> float:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    return float(
        np.mean(np.abs(arr[:, :, 0] - arr[:, :, 1]))
        + np.mean(np.abs(arr[:, :, 1] - arr[:, :, 2]))
        + np.mean(np.abs(arr[:, :, 0] - arr[:, :, 2]))
    ) / 3.0


def inspect_pair(path: Path) -> dict[str, object]:
    image = Image.open(path).convert("RGB")
    width, height = image.size
    if width != PATCH_SIZE * 2 or height != PATCH_SIZE:
        return {"size": f"{width}x{height}", "ab_ok": False, "left_gray_diff": np.nan, "right_color_diff": np.nan}
    left = image.crop((0, 0, PATCH_SIZE, PATCH_SIZE))
    right = image.crop((PATCH_SIZE, 0, width, height))
    left_diff = channel_diff(left)
    right_diff = channel_diff(right)
    return {
        "size": f"{width}x{height}",
        "ab_ok": left_diff <= 1.5,
        "left_gray_diff": left_diff,
        "right_color_diff": right_diff,
    }


def verify_tasks(tasks_dir: Path, metadata_dir: Path, sample_check_count: int) -> None:
    rows: list[dict[str, object]] = []
    for task in TASKS:
        task_dir = tasks_dir / task
        if not task_dir.exists():
            rows.append({"Task": task, "Status": "missing"})
            continue

        split_counts = {split: len(paired_pngs(task_dir / split)) for split in SPLITS if (task_dir / split).exists()}
        sample_pool = paired_pngs(task_dir / "test") or paired_pngs(task_dir / "train")
        checks = [inspect_pair(path) for path in sample_pool[:sample_check_count]]
        size_values = sorted({str(item["size"]) for item in checks}) if checks else []
        if task == "swir2rgb_b124":
            ab_ok = all(str(item["size"]) == f"{PATCH_SIZE * 2}x{PATCH_SIZE}" for item in checks) if checks else False
        else:
            ab_ok = all(bool(item["ab_ok"]) for item in checks) if checks else False
        left_max = max((float(item["left_gray_diff"]) for item in checks), default=float("nan"))
        right_mean = float(np.nanmean([float(item["right_color_diff"]) for item in checks])) if checks else float("nan")

        npy_status = ""
        if task == "swir2rgb_5band":
            npy_files = sorted((task_dir / "test").glob("*_swir5.npy"))
            if npy_files:
                shape = np.load(npy_files[0]).shape
                npy_status = "shape=" + "x".join(str(dim) for dim in shape)

        rows.append(
            {
                "Task": task,
                "Train": split_counts.get("train", 0),
                "Val": split_counts.get("val", 0),
                "Test": split_counts.get("test", 0),
                "Checked_Samples": len(checks),
                "Sample_Size": "|".join(size_values),
                "Left_SWIR_Gray_Diff_Max": f"{left_max:.4f}" if np.isfinite(left_max) else "",
                "Right_RGB_Color_Diff_Mean": f"{right_mean:.4f}" if np.isfinite(right_mean) else "",
                "Extra_Array_Check": npy_status,
                "Status": "pass" if ab_ok and checks else "review",
            }
        )

    out_csv = metadata_dir / "local_task_verification.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as handle:
        fieldnames = [
            "Task",
            "Train",
            "Val",
            "Test",
            "Checked_Samples",
            "Sample_Size",
            "Left_SWIR_Gray_Diff_Max",
            "Right_RGB_Color_Diff_Mean",
            "Extra_Array_Check",
            "Status",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved task verification to {out_csv}")


def export_grayrep(tasks_dir: Path, results_dir: Path, split: str = "test") -> None:
    for band in BANDS:
        src_dir = tasks_dir / f"swir2rgb_band{band}" / split
        out_dir = results_dir / f"grayrep_swir2rgb_band{band}" / f"{split}_latest" / "images"
        out_dir.mkdir(parents=True, exist_ok=True)
        count = 0
        for sample_path in paired_pngs(src_dir):
            image = Image.open(sample_path).convert("RGB")
            width, height = image.size
            swir_input = image.crop((0, 0, width // 2, height)).convert("RGB")
            rgb_target = image.crop((width // 2, 0, width, height)).convert("RGB")
            stem = sample_path.stem
            swir_input.save(out_dir / f"{stem}_real_A.png")
            swir_input.save(out_dir / f"{stem}_fake_B.png")
            rgb_target.save(out_dir / f"{stem}_real_B.png")
            count += 1
        print(f"GrayRep B{band}: exported {count} samples")


def image_panel(image: Image.Image, title: str) -> Image.Image:
    canvas = Image.new("RGB", (PATCH_SIZE, PATCH_SIZE + 28), "white")
    canvas.paste(image.resize((PATCH_SIZE, PATCH_SIZE)), (0, 28))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 8), title, fill=(30, 41, 51))
    return canvas


def generate_grayrep_qualitative(tasks_dir: Path, figures_dir: Path) -> None:
    rows = []
    for band in BANDS:
        sample = paired_pngs(tasks_dir / f"swir2rgb_band{band}" / "test")[0]
        image = Image.open(sample).convert("RGB")
        swir = image.crop((0, 0, PATCH_SIZE, PATCH_SIZE))
        rgb = image.crop((PATCH_SIZE, 0, PATCH_SIZE * 2, PATCH_SIZE))
        rows.append(
            Image.new("RGB", (PATCH_SIZE * 3, PATCH_SIZE + 28), "white")
        )
        panels = [
            image_panel(swir, f"B{band} SWIR input"),
            image_panel(swir, "GrayRep output"),
            image_panel(rgb, "RGB target"),
        ]
        for idx, panel in enumerate(panels):
            rows[-1].paste(panel, (idx * PATCH_SIZE, 0))

    grid = Image.new("RGB", (PATCH_SIZE * 3, (PATCH_SIZE + 28) * len(rows)), "white")
    for idx, row in enumerate(rows):
        grid.paste(row, (0, idx * (PATCH_SIZE + 28)))
    out_path = figures_dir / "fig_grayrep_b1_b5_qualitative.png"
    grid.save(out_path)
    print(f"Saved GrayRep qualitative figure to {out_path}")


def generate_band_quality(metadata_dir: Path, figures_dir: Path) -> None:
    scene_stats = metadata_dir / "scene_stats.csv"
    rows: list[dict[str, str]] = []
    with open(scene_stats, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows.append(row)

    summary_rows = []
    for band in BANDS:
        summary_rows.append(
            {
                "Band": f"B{band}",
                "SNR_dB": np.mean([float(row[f"B{band}_snr"]) for row in rows]),
                "Entropy": np.mean([float(row[f"B{band}_entropy"]) for row in rows]),
                "Avg_Gradient": np.mean([float(row[f"B{band}_avg_grad"]) for row in rows]),
            }
        )

    out_csv = metadata_dir / "band_quality_summary.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["Band", "SNR_dB", "Entropy", "Avg_Gradient"])
        writer.writeheader()
        writer.writerows(summary_rows)

    labels = [row["Band"] for row in summary_rows]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, metric, color in zip(
        axes,
        ["SNR_dB", "Entropy", "Avg_Gradient"],
        [PALETTE["blue"], PALETTE["green"], PALETTE["orange"]],
    ):
        ax.bar(labels, [row[metric] for row in summary_rows], color=color)
        ax.set_title(metric.replace("_", " "))
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("SWIR band quality summary", fontsize=14, fontweight="bold")
    fig.tight_layout()
    out_fig = figures_dir / "fig_band_quality_summary.png"
    fig.savefig(out_fig, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved band quality summary to {out_csv} and {out_fig}")


def write_roi_template(metadata_dir: Path) -> None:
    rows = []
    specs = [
        ("building", "Urban facade or concrete"),
        ("road", "Asphalt or road marking"),
        ("vegetation", "Tree or grass"),
        ("metal_industrial", "Metal roof, pipe, or facility"),
    ]
    for material, note in specs:
        for idx in range(1, 4):
            rows.append(
                {
                    "ROI_ID": f"{material}_{idx:02d}",
                    "Source_Scene_ID": "TODO",
                    "Scene_Category": "TODO",
                    "Surface_Material": material,
                    "Crop_X": "TODO",
                    "Crop_Y": "TODO",
                    "Width": 64,
                    "Height": 64,
                    "B1_mean": "TODO",
                    "B2_mean": "TODO",
                    "B3_mean": "TODO",
                    "B4_mean": "TODO",
                    "B5_mean": "TODO",
                    "Notes": note,
                }
            )
    out_csv = metadata_dir / "roi_response_template.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved ROI template to {out_csv}")


def write_registration_todo(metadata_dir: Path) -> None:
    rows = []
    for scene in range(1, 8):
        for band in BANDS:
            rows.append(
                {
                    "Source_Scene_ID": f"S{scene:02d}",
                    "Band": f"B{band}",
                    "Registration_RMSE_px": "TODO",
                    "Max_Registration_Error_px": "TODO",
                    "Control_Point_Count": "TODO",
                    "Checkpoint_Count": "TODO",
                    "Edge_Overlay_Figure": f"fig_registration_S{scene:02d}_B{band}_edge.png",
                    "Checkerboard_Figure": f"fig_registration_S{scene:02d}_B{band}_checker.png",
                    "Zoom_Figure": f"fig_registration_S{scene:02d}_B{band}_zoom.png",
                    "Status": "needs_measurement",
                }
            )
    out_csv = metadata_dir / "registration_quality_todo.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved registration TODO table to {out_csv}")


def generate_matrix_template(metadata_dir: Path, figures_dir: Path) -> None:
    rows = []
    model_inputs = [
        ("GrayRep", "B1-B5", "local_done"),
        ("pix2pix-U-Net256", "B1-B5", "server_train"),
        ("pix2pix-ResNet9", "B124", "server_train"),
        ("TFD-GAN", "B124", "server_train"),
        ("TFD-GAN", "5-band", "optional_server_train"),
    ]
    for model, input_bands, status in model_inputs:
        rows.append(
            {
                "Model": model,
                "Input": input_bands,
                "PSNR": "TODO",
                "SSIM": "TODO",
                "MAE": "TODO",
                "CIEDE2000": "TODO",
                "Edge_Consistency": "TODO",
                "LPIPS": "optional",
                "Status": status,
            }
        )
    out_csv = metadata_dir / "model_band_experiment_matrix_template.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    fig, ax = plt.subplots(figsize=(11, 3.4))
    ax.axis("off")
    table = ax.table(
        cellText=[[row["Model"], row["Input"], row["Status"]] for row in rows],
        colLabels=["Model", "Input", "Status"],
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.6)
    ax.set_title("Server experiment matrix", fontsize=14, fontweight="bold", pad=12)
    out_fig = figures_dir / "fig_model_band_matrix_template.png"
    fig.savefig(out_fig, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved experiment matrix to {out_csv} and {out_fig}")


def generate_processing_pipeline(figures_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    steps = [
        "Task folders\nB1-B5, 5-band",
        "Local checks\ncounts, size, A/B",
        "GrayRep\nB1-B5",
        "Quality figures\nSNR, ROI template",
        "Server train\nU-Net, ResNet9, TFD-GAN",
        "Unified metrics\npaper tables",
    ]
    xs = np.linspace(0.05, 0.82, len(steps))
    for idx, (x, step) in enumerate(zip(xs, steps)):
        box = plt.Rectangle((x, 0.48), 0.13, 0.22, fill=False, edgecolor=PALETTE["blue"], linewidth=1.5)
        ax.add_patch(box)
        ax.text(x + 0.065, 0.59, step, ha="center", va="center", fontsize=9)
        if idx < len(steps) - 1:
            ax.annotate("", xy=(xs[idx + 1] - 0.01, 0.59), xytext=(x + 0.14, 0.59), arrowprops={"arrowstyle": "->"})
    ax.set_title("Local-to-server experiment workflow", fontsize=15, fontweight="bold", loc="left")
    out_fig = figures_dir / "fig_local_to_server_pipeline.png"
    fig.savefig(out_fig, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved local-to-server pipeline figure to {out_fig}")


def main() -> None:
    args = parse_args()
    repo_root = resolve_root(args.repo_root)
    tasks_dir = resolve_path(args.tasks_dir, repo_root, repo_root / "data" / "processed" / "tasks")
    metadata_dir = resolve_path(args.metadata_dir, repo_root, repo_root / "data" / "processed" / "metadata")
    figures_dir = resolve_path(args.figures_dir, repo_root, repo_root / "paper" / "figures")
    results_dir = resolve_path(args.results_dir, repo_root, repo_root / "artifacts" / "results")
    metadata_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    verify_tasks(tasks_dir, metadata_dir, args.sample_check_count)
    if not args.skip_grayrep:
        export_grayrep(tasks_dir, results_dir)
        generate_grayrep_qualitative(tasks_dir, figures_dir)
    generate_band_quality(metadata_dir, figures_dir)
    write_roi_template(metadata_dir)
    write_registration_todo(metadata_dir)
    generate_matrix_template(metadata_dir, figures_dir)
    generate_processing_pipeline(figures_dir)


if __name__ == "__main__":
    main()
