# pix2pix Local Modifications

当前本地项目对 `pytorch-CycleGAN-and-pix2pix` 的依赖重点在以下文件：

- `data/aligned_multiband_dataset.py`
- `util/util.py`

这两个位置支撑了：

- RGB -> 5-band SWIR 联合任务的数据读取
- 多波段输出在可视化时的兼容处理

后续如果要裁剪成 GitHub 版本，建议把这里整理成真正的补丁文件或最小覆盖文件清单。
