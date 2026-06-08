# Dataset Notes

## Raw Layout

原始数据默认位于 `data/raw/`，每个场景目录包含：

- `scene{ID}.tif`
- `scene{ID}_band1.tif`
- `scene{ID}_band2.tif`
- `scene{ID}_band3.tif`
- `scene{ID}_band4.tif`
- `scene{ID}_band5.tif`

当前数据集包含 7 个原始场景。每个场景对应 1 张 RGB 图像和 5 张 SWIR 窄波段图像，因此唯一原始图像数量为 42 张。目录中如存在 `RGB/`、`SWIR/` 汇总副本，不应重复计入唯一原始图像统计。

五个 SWIR 窄波段为：

- Band 1: 1000--1050 nm
- Band 2: 1050--1100 nm
- Band 3: 1225--1275 nm
- Band 4: 1525--1575 nm
- Band 5: 1575--1625 nm

## Scene Split

- Train: `C1`, `C3`, `C5`, `C6`, `C7`
- Val: `C4`
- Test: `C2`

该划分是 scene-disjoint split，即以原始场景为最小独立单位划分训练、验证和测试集。不要在 patch 层面随机划分，否则同一原始场景的高度相似局部块可能同时进入训练集和测试集，导致性能被高估。

当前统计：

- Train: 5 scenes, 856 patches
- Val: 1 scene, 84 patches
- Test: 1 scene, 190 patches
- Total: 1130 patches

## Processed Outputs

`data/processed/tasks/` 下包含：

- `rgb2swir_band1`
- `rgb2swir_band3`
- `rgb2swir_band5`
- `rgb2swir_5band`

这些任务是当前已经整理出的 RGB-to-SWIR 辅助反向验证数据。修订后论文的主任务方向为 SWIR-to-RGB 彩色化，建议后续补充：

- `swir2rgb_band1`
- `swir2rgb_band2`
- `swir2rgb_band3`
- `swir2rgb_band4`
- `swir2rgb_band5`
- `swir2rgb_5band`

其中单波段任务用于分析不同波长对 RGB 颜色恢复的影响，五波段任务用于验证多波段输入是否降低 SWIR-to-RGB 的映射不确定性。

`data/processed/metadata/` 下包含：

- `metadata.csv`
- `scene_stats.csv`
- `baseline_metrics.csv`

## Metadata Extension

当前元数据已经记录 patch、场景、波段、裁剪坐标和划分信息。为了支撑后续复杂退化场景下的 SWIR-to-RGB 彩色化研究，建议新增或预留以下字段：

- `longitude`
- `latitude`
- `altitude`
- `acquisition_time`
- `solar_zenith_angle`
- `solar_azimuth_angle`
- `sensor_view_angle`
- `illumination_condition`
- `weather`
- `visibility`
- `relative_humidity`
- `temperature`
- `aerosol_or_fog_level`
- `surface_material`
- `surface_moisture`
- `shadow_condition`
- `registration_rmse`
- `max_registration_error`

这些字段不要求在旧 7 个场景中一次性补齐，但后续采集雾天、低照度、湿表面或其他复杂退化场景时应作为采集规范。
