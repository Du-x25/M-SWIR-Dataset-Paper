# Local Laptop and Server Experiment Runbook

This runbook separates CPU-friendly local preparation from CUDA server training.

## Local laptop

Run from `old_datasets_article/`.

```bash
python scripts/data/make_swir2rgb_b124_task.py --overwrite
python scripts/local/prepare_laptop_tasks.py
python scripts/eval/compute_swir2rgb_metrics.py --models \
  grayrep_swir2rgb_band1 grayrep_swir2rgb_band2 grayrep_swir2rgb_band3 \
  grayrep_swir2rgb_band4 grayrep_swir2rgb_band5 \
  --output-csv data/processed/metadata/swir2rgb_grayrep_b1_b5_metrics.csv
```

CPU smoke test:

```bash
GPU_IDS=-1 BANDS="1" EPOCHS=1 DECAY=0 BATCH=1 MAX_DATASET_SIZE=8 \
  bash scripts/train/train_swir2rgb_pix2pix.sh
```

If Bash is unavailable on the Windows laptop, use the PowerShell equivalent:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/train/smoke_cpu_pix2pix.ps1
```

Expected local outputs:

- `data/processed/metadata/local_task_verification.csv`
- `data/processed/metadata/swir2rgb_grayrep_b1_b5_metrics.csv`
- `data/processed/metadata/roi_response_template.csv`
- `data/processed/metadata/registration_quality_todo.csv`
- `data/processed/metadata/model_band_experiment_matrix_template.csv`
- `paper/figures/fig_grayrep_b1_b5_qualitative.png`
- `paper/figures/fig_band_quality_summary.png`
- `paper/figures/fig_model_band_matrix_template.png`
- `paper/figures/fig_local_to_server_pipeline.png`

## CUDA server

Use a CUDA machine for full training. Recommended: 12 GB or more VRAM. Use
`BATCH=1` or `BATCH=2` on 8 GB GPUs.

pix2pix U-Net256 single-band baseline:

```bash
GPU_IDS=0 BANDS="1 2 3 4 5" NETG=unet_256 MODEL_PREFIX=pix2pix_swir2rgb \
  EPOCHS=100 DECAY=100 BATCH=4 \
  bash scripts/train/train_swir2rgb_pix2pix.sh

GPU_IDS=0 BANDS="1 2 3 4 5" NETG=unet_256 MODEL_PREFIX=pix2pix_swir2rgb \
  bash scripts/train/test_swir2rgb_pix2pix.sh
```

pix2pix ResNet-9 B124 baseline:

```bash
python scripts/data/make_swir2rgb_b124_task.py --overwrite

GPU_IDS=0 TASKS="swir2rgb_b124" NETG=resnet_9blocks MODEL_PREFIX=resnet9_swir2rgb \
  EPOCHS=100 DECAY=100 BATCH=4 \
  bash scripts/train/train_swir2rgb_pix2pix.sh

GPU_IDS=0 TASKS="swir2rgb_b124" NETG=resnet_9blocks MODEL_PREFIX=resnet9_swir2rgb \
  bash scripts/train/test_swir2rgb_pix2pix.sh
```

TFD-GAN baseline:

- Put the senior TFD-GAN code at `external/TFD-GAN/` or set `TFD_GAN_ROOT`.
- First target: `swir2rgb_b124`.
- Optional target: `swir2rgb_5band`, only if the first layer or loader supports five SWIR channels.
- Export results to pix2pix-style folders:
  - `artifacts/results/tfdgan_swir2rgb_b124/test_latest/images/*_fake_B.png`
  - `artifacts/results/tfdgan_swir2rgb_b124/test_latest/images/*_real_B.png`

Unified metric pass after server outputs:

```bash
python scripts/eval/compute_swir2rgb_metrics.py \
  --output-csv data/processed/metadata/swir2rgb_server_metrics.csv
```
