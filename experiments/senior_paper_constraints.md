# Senior-Paper Constraints for the M-SWIR Benchmark

This note records how the senior student's four papers should constrain the local experiment design.

## Applied Optics 2025: NIR-to-RGB cGAN

- Treat paired NIR/SWIR-to-RGB colorization as the core task, not only image enhancement.
- Keep pix2pix/cGAN as a fair baseline family because paired data are available.
- Evaluate both structure and color. The paper used PSNR, SSIM, and color histogram similarity; this project should keep PSNR/SSIM but add stronger color metrics such as CIEDE2000.
- Architectural details such as U-Net variants, wavelet convolution, attention, and dual-scale discrimination are useful later, but they should not replace the dataset-paper baseline first.

## Applied Optics 2026: Three-Band SWIR Imaging

- The central benchmark question is data-centric: whether better SWIR inputs reduce same-gray-different-color ambiguity.
- The key band combination to preserve is B1/B2/B4: 1000-1050 nm, 1050-1100 nm, and 1525-1575 nm.
- Single-band inputs must be kept as comparison baselines.
- Generator comparison should include U-Net-style direct spatial skip behavior versus ResNet-style semantic bottleneck behavior.
- Metrics should include PSNR, SSIM, LPIPS, and CIEDE2000 when dependencies allow.

## NIRFuseNet

- This work is a branch-line inspiration, not the main dataset-paper task.
- The useful idea is modality complementarity: RGB carries appearance/color, while NIR/SWIR carries structure that is often more robust to illumination.
- Global-local modulation motivates later fusion or degradation-aware modules, but the present paper should remain focused on SWIR-to-RGB paired data and benchmark validity.

## Master's Thesis

- The thesis chain is: physical band reasoning -> paired dataset construction -> band selection -> GAN colorization -> software.
- The local paper should inherit this chain but not claim the paired dataset is already complete without evidence.
- For the next experimental ladder, use:
  1. non-learning gray-replication baseline,
  2. single-band SWIR-to-RGB baselines,
  3. B1/B2/B4 triplet baseline,
  4. five-band baseline,
  5. later complex-degradation and diffusion-model experiments.

## Consequence for This Repository

The first executable experiment should be a conservative smoke test:

- generate or verify `swir2rgb_band1` to `swir2rgb_band5`,
- run gray-replication baselines on the scene-disjoint test split,
- compute PSNR, SSIM, MAE, CIEDE2000, and edge consistency,
- place only these verified results into the Chinese manuscript.

