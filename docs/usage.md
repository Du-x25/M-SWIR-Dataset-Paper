# Usage

## 1. Directory Assumptions

本项目默认使用以下目录约定：

- 原始数据：`data/raw/`
- 处理中间结果：`data/processed/`
- 数据发布目录：`data/release/M-SWIR-Dataset-v1.0/`
- 第三方依赖：`external/pytorch-CycleGAN-and-pix2pix/`
- 训练权重：`artifacts/checkpoints/`
- 测试结果：`artifacts/results/`
- 论文目录：`paper/`

如果你的本地目录不同，可以通过 CLI 参数或环境变量覆盖。

## 2. Data Processing

默认从 `data/raw/` 读取场景数据，并将 patch 任务、metadata 等输出到 `data/processed/`：

```bash
python scripts/data/process_dataset.py
```

常见用法：

```bash
python scripts/data/process_dataset.py \
  --raw-dir data/raw \
  --processed-dir data/processed \
  --stride 256
```

建议在运行前确认：

- `data/raw/` 下已存在各场景目录
- 场景内 RGB 和 SWIR band 文件命名符合脚本预期

## 3. Release Export

将处理后的数据和 metadata 整理到发布目录：

```bash
python scripts/data/populate_release.py
```

常见用法：

```bash
python scripts/data/populate_release.py \
  --processed-dir data/processed \
  --release-dir data/release/M-SWIR-Dataset-v1.0
```

这个步骤更适合本地整理发布包，不建议直接把生成后的大体积内容全部提交到 GitHub。

## 4. Training

主任务训练入口为 SWIR-to-RGB：

```bash
bash scripts/train/train_swir2rgb_pix2pix.sh
```

默认配置：

- 任务数据目录：`data/processed/tasks`
- pix2pix 根目录：`external/pytorch-CycleGAN-and-pix2pix`
- checkpoints 输出：`artifacts/checkpoints`
- 默认训练 `swir2rgb_band1` 到 `swir2rgb_band5` 五个单波段任务

可通过环境变量覆盖默认值：

```bash
PIX2PIX_ROOT=/path/to/pix2pix \
DATAROOT=/path/to/tasks \
CHECKPOINTS_DIR=/path/to/checkpoints \
bash scripts/train/train_swir2rgb_pix2pix.sh
```

如果你换了机器或换了目录，这套方式可以避免再修改脚本内部路径。

历史 RGB-to-SWIR 辅助反向任务仍可通过旧入口运行：

```bash
bash scripts/train/train_gpu_full.sh
```

## 5. Testing, Metrics, and Qualitative Figure

主任务测试入口为：

```bash
bash scripts/train/test_swir2rgb_pix2pix.sh
```

默认会做这些事：

1. 运行 `swir2rgb_band1` 到 `swir2rgb_band5` 五个单波段测试
2. 将推理结果输出到 `artifacts/results`
3. 生成 Band 1 灰度复制非学习基线
4. 调用 `scripts/eval/compute_swir2rgb_metrics.py`
5. 生成 `data/processed/metadata/swir2rgb_metrics.csv`

如果需要覆盖目录：

```bash
PIX2PIX_ROOT=/path/to/pix2pix \
DATAROOT=/path/to/tasks \
RESULTS_DIR=/path/to/results \
PAPER_DIR=/path/to/paper \
bash scripts/train/test_swir2rgb_pix2pix.sh
```

## 6. Metric Computation

也可以单独运行 SWIR-to-RGB 指标计算：

```bash
python scripts/eval/compute_swir2rgb_metrics.py
```

常见用法：

```bash
python scripts/eval/compute_swir2rgb_metrics.py \
  --results-dir artifacts/results \
  --output-csv data/processed/metadata/swir2rgb_metrics.csv
```

输出通常会写入：

- `data/processed/metadata/swir2rgb_metrics.csv`

历史 RGB-to-SWIR 辅助指标仍可使用：

```bash
python scripts/eval/compute_metrics.py
```

## 7. Figure Generation

### Figures that do not depend on inference outputs

```bash
python scripts/figures/generate_sci_figures.py
```

默认读取：

- `data/processed/metadata/`

默认输出到：

- `paper/figures/`

注意：当前中文主稿 `paper/main.tex` 以原始图件和原 TikZ 数据处理流程为准。下面脚本输出的是英文草稿/后续重绘候选图，不作为当前中文主稿的默认图件；只有在逐图预览、确认版式和替换理由后，才应写入正文引用。

该脚本可生成的候选非推理图包括：

- `fig1_physics_chain.png`
- `fig3_processing_pipeline.png`
- `fig4_dataset_overview.png`
- `fig6_benchmark_design.png`

### Legacy figures that depend on test results

```bash
python scripts/figures/generate_fig6.py
```

常见用法：

```bash
python scripts/figures/generate_fig6.py \
  --results-dir artifacts/results \
  --paper-dir paper
```

## 8. Paper Assets

当前唯一论文目录为：

- `paper/`

当前主稿约定：

- `paper/main.tex`：中文逻辑主稿，保留原始图片、公式、表格、数据处理工作流和技术验证内容
- `paper/main_en.tex`：英文派生草稿，不作为当前主稿替代品

这里应该只保留：

- LaTeX 源文件
- bibliography
- 论文实际引用的图片

这里不建议保留：

- `.aux`
- `.bbl`
- `.blg`
- `.log`
- `.out`
- `.pdf`
- `.synctex.gz`
- `build/`

## 9. Recommended GitHub Upload Scope

推荐上传：

- `README.md`
- `.gitignore`
- `requirements.txt`
- `docs/`
- `scripts/`
- `paper/`
- `patches/`

不推荐上传：

- `data/`
- `artifacts/`
- `external/`

## 10. Suggested First Commit Message

如果你准备做第一次结构化提交，可以考虑：

```text
refactor: reorganize local project structure and remove hardcoded paths
```

如果你想强调研究仓库整理，也可以用：

```text
chore: clean up project layout, docs, and relative-path workflow
```
