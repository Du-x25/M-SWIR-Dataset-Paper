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

训练入口：

```bash
bash scripts/train/train_gpu_full.sh
```

默认配置：

- 任务数据目录：`data/processed/tasks`
- pix2pix 根目录：`external/pytorch-CycleGAN-and-pix2pix`
- checkpoints 输出：`artifacts/checkpoints`

可通过环境变量覆盖默认值：

```bash
PIX2PIX_ROOT=/path/to/pix2pix \
DATAROOT=/path/to/tasks \
CHECKPOINTS_DIR=/path/to/checkpoints \
bash scripts/train/train_gpu_full.sh
```

如果你换了机器或换了目录，这套方式可以避免再修改脚本内部路径。

## 5. Testing, Metrics, and Qualitative Figure

测试入口：

```bash
bash scripts/train/test_gpu_full.sh
```

默认会做这些事：

1. 运行 band1、band3、band5、5-band 四组测试
2. 将推理结果输出到 `artifacts/results`
3. 调用 `scripts/eval/compute_metrics.py`
4. 生成 `paper/figures/fig6_qualitative.png`

如果需要覆盖目录：

```bash
PIX2PIX_ROOT=/path/to/pix2pix \
DATAROOT=/path/to/tasks \
RESULTS_DIR=/path/to/results \
PAPER_DIR=/path/to/paper \
bash scripts/train/test_gpu_full.sh
```

## 6. Metric Computation

也可以单独运行指标计算：

```bash
python scripts/eval/compute_metrics.py
```

常见用法：

```bash
python scripts/eval/compute_metrics.py \
  --processed-dir data/processed \
  --results-dir artifacts/results
```

输出通常会写入：

- `data/processed/metadata/baseline_metrics.csv`

## 7. Figure Generation

### Figures that do not depend on inference outputs

```bash
python scripts/figures/generate_figures.py
```

默认读取：

- `data/raw/`

默认输出到：

- `paper/figures/`

### Figure that depends on test results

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
