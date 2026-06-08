# M-SWIR Experiments

This directory contains experiment orchestration for the paper-facing SWIR-to-RGB benchmark.

Current policy:

- `paper/main.tex` remains the Chinese master manuscript.
- Experiments must use scene-disjoint splits.
- Results may enter the paper only after they are generated from local files.
- The first smoke test is a non-learning gray-replication baseline for SWIR-to-RGB.
- Full pix2pix, ResNet, ResUNet, or diffusion experiments should run only after the data and runtime checks pass.

Recommended first command from the repository root:

```powershell
python experiments\run_swir2rgb_smoke.py --prepare-data
```

Outputs:

- `data/processed/metadata/swir2rgb_grayrep_metrics.csv`
- `paper/tables/swir2rgb_grayrep_smoke.tex`
- `paper/figures/fig_swir2rgb_grayrep_smoke.png`

