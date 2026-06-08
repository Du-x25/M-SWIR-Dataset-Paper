#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"

PIX2PIX_ROOT="${PIX2PIX_ROOT:-${REPO_ROOT}/external/pytorch-CycleGAN-and-pix2pix}"
DATAROOT="${DATAROOT:-${REPO_ROOT}/data/processed/tasks}"
CHECKPOINTS_DIR="${CHECKPOINTS_DIR:-${REPO_ROOT}/artifacts/checkpoints}"

EPOCHS="${EPOCHS:-100}"
DECAY="${DECAY:-100}"
BATCH="${BATCH:-4}"
SAVE_FREQ="${SAVE_FREQ:-50}"
GPU_IDS="${GPU_IDS:-0}"

mkdir -p "${CHECKPOINTS_DIR}"

echo "=========================================="
echo "M-SWIR pix2pix training"
echo "Repo root:        ${REPO_ROOT}"
echo "pix2pix root:     ${PIX2PIX_ROOT}"
echo "Task data root:   ${DATAROOT}"
echo "Checkpoints root: ${CHECKPOINTS_DIR}"
echo "=========================================="

echo "[1/4] Training RGB -> SWIR Band 1"
python "${PIX2PIX_ROOT}/train.py" --dataroot "${DATAROOT}/rgb2swir_band1" \
  --checkpoints_dir "${CHECKPOINTS_DIR}" \
  --name mswir_band1_sd --model pix2pix \
  --netG unet_256 --direction AtoB --input_nc 3 --output_nc 1 \
  --load_size 256 --crop_size 256 --batch_size "${BATCH}" \
  --n_epochs "${EPOCHS}" --n_epochs_decay "${DECAY}" \
  --display_id -1 --gpu_ids "${GPU_IDS}" --save_epoch_freq "${SAVE_FREQ}"

echo "[2/4] Training RGB -> SWIR Band 3"
python "${PIX2PIX_ROOT}/train.py" --dataroot "${DATAROOT}/rgb2swir_band3" \
  --checkpoints_dir "${CHECKPOINTS_DIR}" \
  --name mswir_band3_sd --model pix2pix \
  --netG unet_256 --direction AtoB --input_nc 3 --output_nc 1 \
  --load_size 256 --crop_size 256 --batch_size "${BATCH}" \
  --n_epochs "${EPOCHS}" --n_epochs_decay "${DECAY}" \
  --display_id -1 --gpu_ids "${GPU_IDS}" --save_epoch_freq "${SAVE_FREQ}"

echo "[3/4] Training RGB -> SWIR Band 5"
python "${PIX2PIX_ROOT}/train.py" --dataroot "${DATAROOT}/rgb2swir_band5" \
  --checkpoints_dir "${CHECKPOINTS_DIR}" \
  --name mswir_band5_sd --model pix2pix \
  --netG unet_256 --direction AtoB --input_nc 3 --output_nc 1 \
  --load_size 256 --crop_size 256 --batch_size "${BATCH}" \
  --n_epochs "${EPOCHS}" --n_epochs_decay "${DECAY}" \
  --display_id -1 --gpu_ids "${GPU_IDS}" --save_epoch_freq "${SAVE_FREQ}"

echo "[4/4] Training RGB -> SWIR 5-band Joint"
python "${PIX2PIX_ROOT}/train.py" --dataroot "${DATAROOT}/rgb2swir_5band" \
  --checkpoints_dir "${CHECKPOINTS_DIR}" \
  --name mswir_5band_sd --model pix2pix \
  --netG unet_256 --direction AtoB --input_nc 3 --output_nc 5 \
  --dataset_mode aligned_multiband --preprocess none --no_flip \
  --batch_size "${BATCH}" --n_epochs "${EPOCHS}" --n_epochs_decay "${DECAY}" \
  --display_id -1 --gpu_ids "${GPU_IDS}" --save_epoch_freq "${SAVE_FREQ}"

echo "=========================================="
echo "All training complete!"
echo "Now run: bash scripts/train/test_gpu_full.sh"
echo "=========================================="
