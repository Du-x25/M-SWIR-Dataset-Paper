# M-SWIR SWIR-to-RGB Benchmark Protocol

The primary benchmark direction is SWIR-to-RGB colorization. RGB-to-SWIR tasks are retained only as auxiliary reverse checks.

## Tasks

The processing pipeline should generate:

- `swir2rgb_band1`
- `swir2rgb_band2`
- `swir2rgb_band3`
- `swir2rgb_band4`
- `swir2rgb_band5`
- `swir2rgb_5band`

Single-band tasks use one SWIR band as input and RGB as target. The five-band task uses the stacked SWIR bands as input and RGB as target.

## Splits

Use scene-disjoint splits:

- train: S01, S03, S05, S06, S07
- validation: S04
- test: S02

Supplemental haze scenes should be assigned at scene level. A recommended first extension is:

- train: one hazy scene if at least three hazy scenes are available
- validation/test: at least one held-out hazy scene

If only one or two hazy scenes are collected, report them as qualitative or stress-test cases instead of mixing patches into the standard split.

## Baselines

Report at least:

- GrayRep: replicate SWIR grayscale input to three RGB channels
- U-Net or ResUNet: supervised reconstruction baseline
- pix2pix: paired conditional GAN baseline
- five-band model: a lightweight multi-channel model when the custom loader is ready

Do not report diffusion-model results in this dataset paper unless the environment, training budget, and ablations are complete. Discuss diffusion as future work.

## Metrics

Use a metric set that covers pixel, structure, color, and edge fidelity:

- PSNR
- SSIM
- MAE
- CIEDE2000 color difference
- edge consistency
- LPIPS, optional when dependencies are available

For all learned models, report mean metrics on the scene-disjoint test set. If haze scenes are used as stress tests, separate standard-test metrics from haze-test metrics.

## Required Result Tables

The manuscript should include:

- single-band comparison: B1-B5 input versus RGB target
- multi-band comparison: best single band versus five-band input
- baseline comparison: GrayRep, U-Net/ResUNet, pix2pix, optional five-band model
- stress-test summary: clear-condition test versus low-visibility supplemental scenes, when available

## Reproducibility

Each result table should be reproducible from:

- task folder name
- split file or scene-disjoint rule
- model name
- training command
- checkpoint path
- metric script version
- output CSV under `data/processed/metadata/`
