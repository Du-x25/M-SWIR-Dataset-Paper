# M-SWIR Project

M-SWIR is a research codebase for multi-band SWIR--RGB paired dataset preparation, low-visibility SWIR-to-RGB colorization protocol design, auxiliary RGB-to-SWIR reverse-task checks, benchmark evaluation, and paper asset maintenance.

本项目用于整理 M-SWIR 多波段 SWIR--RGB 配对数据处理流程、面向 SWIR-to-RGB 彩色化的任务协议、辅助 RGB-to-SWIR 翻译实验、评估脚本和论文素材生成流程，当前已经整理成适合长期维护和后续公开发布的研究仓库结构。

## Overview

This repository is organized around six practical goals:

- prepare raw RGB and multi-band SWIR captures into training-ready paired task folders
- define SWIR-to-RGB colorization benchmarks with scene-disjoint splits
- document physics-driven acquisition metadata for haze and low-visibility scenes
- keep pix2pix-based RGB-to-SWIR experiments as auxiliary reverse-task checks
- compute evaluation metrics from generated results
- maintain manuscript figures and generate candidate replacement figures only after visual QA

当前本地工作区已经将源码、数据、论文、第三方依赖和运行产物分层，便于继续实验，也便于后续裁剪出 GitHub 公开版本。

## Highlights

- Relative-path workflow: custom scripts no longer depend on fixed local absolute paths.
- Structured workspace: source code, data, paper assets, third-party dependencies, and generated artifacts are clearly separated.
- Reproducible entry points: data processing, training, testing, evaluation, and figure generation all have explicit script entry points.
- Paper-ready assets: `paper/main.tex` is the Chinese master manuscript; `paper/main_en.tex` is only a derived English draft until the Chinese logic draft is approved.

## Repository Layout

- `scripts/`
  - `data/`: dataset preprocessing and release-export helpers
  - `eval/`: metric computation
  - `figures/`: paper figure generation
  - `train/`: training and testing entry scripts
- `docs/`
  - usage notes, project structure, and third-party dependency notes
- `paper/`
  - LaTeX sources and paper figures
- `data/`
  - local raw data, processed tasks, and release-package staging area
- `external/`
  - local third-party dependency checkout
- `artifacts/`
  - checkpoints, inference outputs, and logs
- `patches/`
  - project-specific notes or patches for third-party dependencies

## Quick Start

### 1. Process Raw Data

```bash
python scripts/data/process_dataset.py
```

默认从 `data/raw/` 读取原始场景数据，并将处理结果输出到 `data/processed/`。

This command generates both the historical auxiliary `rgb2swir_*` folders and the primary `swir2rgb_*` benchmark folders:

- `swir2rgb_band1` to `swir2rgb_band5`
- `swir2rgb_5band`
- expanded metadata with physical acquisition fields when `scene_conditions_template.csv` is filled

### 2. Export Release Package

```bash
python scripts/data/populate_release.py
```

默认将整理后的结果写入 `data/release/M-SWIR-Dataset-v1.0/`。

### 3. Train SWIR-to-RGB Baselines

```bash
bash scripts/train/train_swir2rgb_pix2pix.sh
```

默认依赖：

- task data: `data/processed/tasks`
- pix2pix root: `external/pytorch-CycleGAN-and-pix2pix`
- checkpoints: `artifacts/checkpoints`

The maintained SWIR-to-RGB script trains single-band pix2pix baselines for Bands 1--5. A five-band ResUNet or custom multi-channel baseline should use `tasks/swir2rgb_5band` and report metrics through the same benchmark table.

Historical RGB-to-SWIR auxiliary checks are still available:

```bash
bash scripts/train/train_gpu_full.sh
```

### 4. Test and Evaluate

```bash
bash scripts/train/test_swir2rgb_pix2pix.sh
```

该脚本默认会：

- 运行 SWIR-to-RGB 单波段测试任务
- 生成 Band 1 灰度复制非学习基线
- 输出推理结果到 `artifacts/results`
- 生成 `data/processed/metadata/swir2rgb_metrics.csv`

RGB-to-SWIR auxiliary checks can still be tested with:

```bash
bash scripts/train/test_gpu_full.sh
```

### 5. Generate Non-Inference Paper Figures

```bash
python scripts/figures/generate_sci_figures.py
```

The next SCI manuscript revision should use the Python figure workflow to generate physics, pipeline, dataset-overview, quality-control, and benchmark-summary figures.

## Path Strategy

All maintained custom scripts now follow the same path strategy:

- infer the repository root from the script location
- use repository-relative defaults
- allow explicit override through CLI arguments or environment variables

这意味着项目不再依赖固定盘符或固定机器路径，迁移到别的目录后也更容易继续运行。

## Third-Party Dependency

The local pix2pix dependency is kept at:

- `external/pytorch-CycleGAN-and-pix2pix/`

It is treated as a runtime dependency rather than part of the main project source tree. Generated outputs are redirected to:

- `artifacts/checkpoints/`
- `artifacts/results/`

未来如果发布 GitHub 公开版本，建议不直接保留整个第三方仓库，而是保留获取方式和项目相关改动说明。

## Recommended GitHub Scope

Recommended to publish:

- `README.md`
- `.gitignore`
- `requirements.txt`
- `docs/`
- `scripts/`
- `paper/`
- `patches/`

Recommended to keep local only:

- `data/`
- `artifacts/`
- `external/`

## Citation

If you use this project, please cite the corresponding paper or dataset release once the public citation information is finalized.

如果后续论文或数据集正式公开，建议在这里补充正式的 BibTeX 条目。

## Documentation

- [Usage Guide](./docs/usage.md)
- [Project Structure](./docs/project-structure.md)
- [Third-Party Notes](./docs/third-party.md)
- [Dataset Notes](./docs/dataset-notes.md)
- [Acquisition Protocol](./docs/acquisition-protocol.md)
- [Benchmark Protocol](./docs/benchmark-protocol.md)
- [Data Release and FAIR Checklist](./docs/data-release-fair.md)
