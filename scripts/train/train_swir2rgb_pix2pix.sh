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
TASKS="${TASKS:-}"
NETG="${NETG:-unet_256}"
MODEL_PREFIX="${MODEL_PREFIX:-pix2pix_swir2rgb}"
INPUT_NC="${INPUT_NC:-3}"
OUTPUT_NC="${OUTPUT_NC:-3}"
MAX_DATASET_SIZE="${MAX_DATASET_SIZE:-inf}"

mkdir -p "${CHECKPOINTS_DIR}"

echo "=========================================="
echo "M-SWIR SWIR->RGB pix2pix training"
echo "Repo root:        ${REPO_ROOT}"
echo "pix2pix root:     ${PIX2PIX_ROOT}"
echo "Task data root:   ${DATAROOT}"
echo "Checkpoints root: ${CHECKPOINTS_DIR}"
echo "Bands:            ${BANDS}"
echo "Tasks override:   ${TASKS:-<none>}"
echo "Generator:        ${NETG}"
echo "Model prefix:     ${MODEL_PREFIX}"
echo "Max dataset size: ${MAX_DATASET_SIZE}"
echo "=========================================="

if [[ -n "${TASKS}" ]]; then
  TRAIN_ITEMS="${TASKS}"
else
  TRAIN_ITEMS=""
  for BAND in ${BANDS}; do
    TRAIN_ITEMS="${TRAIN_ITEMS} swir2rgb_band${BAND}"
  done
fi

for TASK in ${TRAIN_ITEMS}; do
  SUFFIX="${TASK#swir2rgb_}"
  NAME="${MODEL_PREFIX}_${SUFFIX}"
  echo "Training ${TASK} -> ${NAME}"
  python "${PIX2PIX_ROOT}/train.py" --dataroot "${DATAROOT}/${TASK}" \
    --checkpoints_dir "${CHECKPOINTS_DIR}" \
    --name "${NAME}" --model pix2pix \
    --netG "${NETG}" --direction AtoB --input_nc "${INPUT_NC}" --output_nc "${OUTPUT_NC}" \
    --load_size 256 --crop_size 256 --batch_size "${BATCH}" \
    --n_epochs "${EPOCHS}" --n_epochs_decay "${DECAY}" \
    --max_dataset_size "${MAX_DATASET_SIZE}" \
    --display_id -1 --gpu_ids "${GPU_IDS}" --save_epoch_freq "${SAVE_FREQ}"
done

echo "=========================================="
echo "SWIR->RGB pix2pix training complete."
echo "Now run: bash scripts/train/test_swir2rgb_pix2pix.sh"
echo "=========================================="
