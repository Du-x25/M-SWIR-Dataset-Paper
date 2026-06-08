# Third-Party Dependency Notes

## Local Dependency

本地继续保留：

- `external/pytorch-CycleGAN-and-pix2pix/`

它作为运行依赖使用，不再和主项目源码混放。

## Project-Specific Dependencies on pix2pix

当前主项目依赖的本地改动主要包括：

- `data/aligned_multiband_dataset.py`
- `util/util.py` 中对多波段输出的适配

## Output Separation

训练和测试产物不再默认留在第三方仓库内部，而是统一写到：

- `artifacts/checkpoints/`
- `artifacts/results/`

## Future GitHub Strategy

未来 GitHub 版本不建议保留整个第三方仓库。

推荐做法：

1. 文档里说明如何获取官方仓库
2. 在 `patches/pix2pix/` 里保留改动记录或补丁
3. 主项目脚本通过 `PIX2PIX_ROOT` 或 `--pix2pix-root` 指向外部依赖
