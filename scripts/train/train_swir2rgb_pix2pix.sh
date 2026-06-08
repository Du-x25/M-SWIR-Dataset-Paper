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
BANDS="${BANDS:-1 2 3 4 5}"

mkdir -p "${CHECKPOINTS_DIR}"

echo "=========================================="
echo "M-SWIR SWIR->RGB pix2pix training"
echo "Repo root:        ${REPO_ROOT}"
echo "pix2pix root:     ${PIX2PIX_ROOT}"
echo "Task data root:   ${DATAROOT}"
echo "Checkpoints root: ${CHECKPOINTS_DIR}"
echo "Bands:            ${BANDS}"
echo "=========================================="

for BAND in ${BANDS}; do
  TASK="swir2rgb_band${BAND}"
  NAME="pix2pix_swir2rgb_band${BAND}"
  echo "Training ${TASK} -> ${NAME}"
  python "${PIX2PIX_ROOT}/train.py" --dataroot "${DATAROOT}/${TASK}" \
    --checkpoints_dir "${CHECKPOINTS_DIR}" \
    --name "${NAME}" --model pix2pix \
    --netG unet_256 --direction AtoB --input_nc 3 --output_nc 3 \
    --load_size 256 --crop_size 256 --batch_size "${BATCH}" \
    --n_epochs "${EPOCHS}" --n_epochs_decay "${DECAY}" \
    --display_id -1 --gpu_ids "${GPU_IDS}" --save_epoch_freq "${SAVE_FREQ}"
done

echo "=========================================="
echo "SWIR->RGB pix2pix training complete."
echo "Now run: bash scripts/train/test_swir2rgb_pix2pix.sh"
echo "=========================================="
