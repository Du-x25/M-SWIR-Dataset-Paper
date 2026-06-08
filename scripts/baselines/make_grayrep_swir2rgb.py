"""
Create a non-learning SWIR->RGB gray-replication baseline.

For each aligned pix2pix sample in tasks/swir2rgb_bandK/test, the left half is
the SWIR input and the right half is the RGB target. This script exports a
pix2pix-style result folder where fake_B is simply the SWIR input replicated to
three channels and real_B is the target RGB image.
"""

from __future__ import annotations

import argparse
from pathlib import Path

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
    parser.add_argument("--tasks-dir", help="Task directory. Defaults to <repo-root>/data/processed/tasks.")
    parser.add_argument("--results-dir", help="Results directory. Defaults to <repo-root>/artifacts/results.")
    parser.add_argument("--band", type=int, default=1, choices=[1, 2, 3, 4, 5], help="SWIR band to use.")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"], help="Split to export.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = resolve_root(args.repo_root)
    tasks_dir = resolve_path(args.tasks_dir, repo_root, repo_root / "data" / "processed" / "tasks")
    results_dir = resolve_path(args.results_dir, repo_root, repo_root / "artifacts" / "results")

    src_dir = tasks_dir / f"swir2rgb_band{args.band}" / args.split
    out_dir = results_dir / f"grayrep_swir2rgb_band{args.band}" / f"{args.split}_latest" / "images"
    out_dir.mkdir(parents=True, exist_ok=True)

    count = 0
    for sample_path in sorted(src_dir.glob("*.png")):
        image = Image.open(sample_path).convert("RGB")
        width, height = image.size
        swir_input = image.crop((0, 0, width // 2, height)).convert("RGB")
        rgb_target = image.crop((width // 2, 0, width, height)).convert("RGB")

        stem = sample_path.stem
        swir_input.save(out_dir / f"{stem}_real_A.png")
        swir_input.save(out_dir / f"{stem}_fake_B.png")
        rgb_target.save(out_dir / f"{stem}_real_B.png")
        count += 1

    print(f"Exported {count} gray-replication samples to {out_dir}")


if __name__ == "__main__":
    main()
