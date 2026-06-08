# Project Structure

## Core Areas

- `scripts/`
  - `data/`: 数据处理与发布整理
  - `eval/`: 指标计算
  - `figures/`: 论文图生成
  - `train/`: 训练与测试入口
- `paper/`
  - 唯一论文目录
  - `figures/` 保存论文所需图片
- `data/`
  - `raw/`: 原始场景数据
  - `processed/`: patch 任务数据与 metadata
  - `release/`: 数据发布目录
- `external/`
  - 本地保留的第三方仓库
- `artifacts/`
  - 模型权重、测试结果、日志

## What Was Removed

- `myarticle_latex/`
- Windows `.bat` 包装脚本
- 重复的 `train_all.sh` / `test_all.sh`
- 本地 IDE/agent 配置目录
- 论文编译垃圾文件
- 过程性笔记和临时说明文件
