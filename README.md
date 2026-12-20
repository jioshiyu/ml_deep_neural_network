# 深度神经网络实现实验（公开脱敏版）

基于 PyTorch 的配置驱动、模块化实验平台，系统对比多种 CNN 架构、优化策略与正则化技术对图像分类性能的影响（MNIST / CIFAR-10）。

> 本仓库是从本地实验目录导出的**公开脱敏副本**：姓名、学号、邮箱已替换为“已脱敏”。
> 原实验目录不是 git 仓库，因此本导出是全新的单提交仓库，没有未脱敏的历史提交。

## 包含内容

- `深度神经网络/configs/`：15+ 个 YAML 实验配置（模型、优化器、正则化、迁移学习等）。
- `深度神经网络/src/`：数据集加载、6 种 CNN 模型、训练器、评估器与工具函数。
- `深度神经网络/outputs/figures/`：各实验的训练曲线、混淆矩阵、错误样本图。
- `深度神经网络/outputs/results/summary.csv`、`report_imgs/`：结果汇总与报告用图。
- `深度神经网络/*.py`：实验入口、集成学习、绘图与提交文件生成脚本。
- `报告_深度神经网络实现_脱敏版.pdf`：29 页实验报告（脱敏版）。

**不包含**：`data/raw/`（约 242 MB 原始数据集，可由代码自动下载）、`outputs/checkpoints/`（约 349 MB 模型权重）、含个人信息的原始报告 PDF。

## 主要特点

- 6 种 CNN：LeNet-5、BaseCNN、AlexNet、GoogLeNet、ResNet-18、BaseCNN_NoBN。
- 3 模型集成测试准确率 99.72%；ResNet-18 从 MNIST 迁移至 CIFAR-10 达 87.34%。
- YAML 配置驱动，实验可完全复现。

## 运行方式

```bash
pip install -r 深度神经网络/requirements.txt
python 深度神经网络/run_experiments.py
```

## 许可

All rights reserved（仅学术使用，引用请注明）（见 `LICENSE`）。
