#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"

PIX2PIX_ROOT="${PIX2PIX_ROOT:-${REPO_ROOT}/external/pytorch-CycleGAN-and-pix2pix}"
DATAROOT="${DATAROOT:-${REPO_ROOT}/data/processed/tasks}"
CHECKPOINTS_DIR="${CHECKPOINTS_DIR:-${REPO_ROOT}/artifacts/checkpoints}"
RESULTS_DIR="${RESULTS_DIR:-${REPO_ROOT}/artifacts/results}"
GPU_IDS="${GPU_IDS:-0}"
BANDS="${BANDS:-1 2 3 4 5}"

mkdir -p "${CHECKPOINTS_DIR}" "${RESULTS_DIR}"

echo "=========================================="
echo "M-SWIR SWIR->RGB pix2pix testing"
echo "Repo root:        ${REPO_ROOT}"
echo "pix2pix root:     ${PIX2PIX_ROOT}"
echo "Task data root:   ${DATAROOT}"
echo "Checkpoints root: ${CHECKPOINTS_DIR}"
echo "Results root:     ${RESULTS_DIR}"
echo "Bands:            ${BANDS}"
echo "=========================================="

for BAND in ${BANDS}; do
  TASK="swir2rgb_band${BAND}"
  NAME="pix2pix_swir2rgb_band${BAND}"
  echo "Testing ${TASK} -> ${NAME}"
  python "${PIX2PIX_ROOT}/test.py" --dataroot "${DATAROOT}/${TASK}" \
    --checkpoints_dir "${CHECKPOINTS_DIR}" --results_dir "${RESULTS_DIR}" \
    --name "${NAME}" --model pix2pix --netG unet_256 \
    --direction AtoB --input_nc 3 --output_nc 3 \
    --load_size 256 --crop_size 256 \
    --num_test 999 --eval --gpu_ids "${GPU_IDS}"
done

echo "Generating gray-replication baseline for Band 1..."
python "${REPO_ROOT}/scripts/baselines/make_grayrep_swir2rgb.py" \
  --repo-root "${REPO_ROOT}" \
  --tasks-dir "${DATAROOT}" \
  --results-dir "${RESULTS_DIR}" \
  --band 1 \
  --split test

echo "Computing SWIR->RGB metrics..."
python "${REPO_ROOT}/scripts/eval/compute_swir2rgb_metrics.py" \
  --repo-root "${REPO_ROOT}" \
  --results-dir "${RESULTS_DIR}"

echo "Done. Check ${RESULTS_DIR} and data/processed/metadata/swir2rgb_metrics.csv."
