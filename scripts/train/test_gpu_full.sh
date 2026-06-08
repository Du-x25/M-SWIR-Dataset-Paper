#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"

PIX2PIX_ROOT="${PIX2PIX_ROOT:-${REPO_ROOT}/external/pytorch-CycleGAN-and-pix2pix}"
DATAROOT="${DATAROOT:-${REPO_ROOT}/data/processed/tasks}"
CHECKPOINTS_DIR="${CHECKPOINTS_DIR:-${REPO_ROOT}/artifacts/checkpoints}"
RESULTS_DIR="${RESULTS_DIR:-${REPO_ROOT}/artifacts/results}"
PAPER_DIR="${PAPER_DIR:-${REPO_ROOT}/paper}"
GPU_IDS="${GPU_IDS:-0}"

mkdir -p "${CHECKPOINTS_DIR}" "${RESULTS_DIR}" "${PAPER_DIR}/figures"

echo "=========================================="
echo "M-SWIR pix2pix testing"
echo "Repo root:        ${REPO_ROOT}"
echo "pix2pix root:     ${PIX2PIX_ROOT}"
echo "Task data root:   ${DATAROOT}"
echo "Checkpoints root: ${CHECKPOINTS_DIR}"
echo "Results root:     ${RESULTS_DIR}"
echo "=========================================="

echo "[1/4] Testing Band 1..."
python "${PIX2PIX_ROOT}/test.py" --dataroot "${DATAROOT}/rgb2swir_band1" \
  --checkpoints_dir "${CHECKPOINTS_DIR}" --results_dir "${RESULTS_DIR}" \
  --name mswir_band1_sd --model pix2pix --netG unet_256 \
  --direction AtoB --input_nc 3 --output_nc 1 \
  --load_size 256 --crop_size 256 \
  --num_test 999 --eval --gpu_ids "${GPU_IDS}"

echo "[2/4] Testing Band 3..."
python "${PIX2PIX_ROOT}/test.py" --dataroot "${DATAROOT}/rgb2swir_band3" \
  --checkpoints_dir "${CHECKPOINTS_DIR}" --results_dir "${RESULTS_DIR}" \
  --name mswir_band3_sd --model pix2pix --netG unet_256 \
  --direction AtoB --input_nc 3 --output_nc 1 \
  --load_size 256 --crop_size 256 \
  --num_test 999 --eval --gpu_ids "${GPU_IDS}"

echo "[3/4] Testing Band 5..."
python "${PIX2PIX_ROOT}/test.py" --dataroot "${DATAROOT}/rgb2swir_band5" \
  --checkpoints_dir "${CHECKPOINTS_DIR}" --results_dir "${RESULTS_DIR}" \
  --name mswir_band5_sd --model pix2pix --netG unet_256 \
  --direction AtoB --input_nc 3 --output_nc 1 \
  --load_size 256 --crop_size 256 \
  --num_test 999 --eval --gpu_ids "${GPU_IDS}"

echo "[4/4] Testing 5-band..."
python "${PIX2PIX_ROOT}/test.py" --dataroot "${DATAROOT}/rgb2swir_5band" \
  --checkpoints_dir "${CHECKPOINTS_DIR}" --results_dir "${RESULTS_DIR}" \
  --name mswir_5band_sd --model pix2pix --netG unet_256 \
  --direction AtoB --input_nc 3 --output_nc 5 \
  --dataset_mode aligned_multiband --preprocess none --no_flip \
  --num_test 999 --eval --gpu_ids "${GPU_IDS}"

echo
echo "All testing complete!"
echo "Now computing metrics..."
python "${REPO_ROOT}/scripts/eval/compute_metrics.py" \
  --repo-root "${REPO_ROOT}" \
  --processed-dir "${REPO_ROOT}/data/processed" \
  --results-dir "${RESULTS_DIR}"

echo "Generating Fig 6..."
python "${REPO_ROOT}/scripts/figures/generate_fig6.py" \
  --repo-root "${REPO_ROOT}" \
  --paper-dir "${PAPER_DIR}" \
  --results-dir "${RESULTS_DIR}"

echo "Done! Check ${PAPER_DIR}/figures for outputs."
