
# 深度神经网络实现 — MNIST & CIFAR-10 分类实验

本项目基于 PyTorch 构建了一个**配置驱动、模块化**的深度学习实验平台，系统对比了多种卷积神经网络架构、优化策略与正则化技术对图像分类性能的影响。

主要特点：
- ✅ 支持 **6 种 CNN 模型**（LeNet-5、BaseCNN、AlexNet、GoogLeNet、ResNet-18、BaseCNN_NoBN）
- ✅ 支持 **MNIST** 和 **CIFAR-10** 双数据集，一键切换
- ✅ **YAML 配置文件驱动**，所有超参数集中管理，实验可完全复现
- ✅ **自动日志与可视化**：训练曲线、混淆矩阵、错误样本图自动生成
- ✅ **集成学习**：3 模型融合达到 **99.72%** 测试准确率
- ✅ **跨数据集迁移**：ResNet-18 从 MNIST 迁移至 CIFAR-10 达 **87.34%**

---

## 📁 项目结构

```
深度神经网络实现/
├── configs/                         # 所有实验配置文件（15+ 个 YAML）
│   ├── base.yaml                     # 基线配置（BaseCNN + Adam + bs=64）
│   ├── experiment_lenet.yaml         # LeNet-5 模型对比
│   ├── experiment_alexnet.yaml       # AlexNet 模型对比
│   ├── experiment_resnet.yaml        # ResNet-18 模型对比
│   ├── experiment_googlenet_fixed.yaml  # GoogLeNet（修正学习率）
│   ├── experiment_batch32.yaml       # Batch Size = 32
│   ├── experiment_batch128.yaml      # Batch Size = 128
│   ├── exp_sgd_momentum.yaml         # 优化器：SGD + Momentum
│   ├── exp_sgd_aug_20epoch.yaml      # 最佳配置（SGD + 增强 + 20 轮）
│   ├── exp_scheduler.yaml            # 学习率调度 StepLR
│   ├── exp_weight_decay.yaml         # L2 正则化
│   ├── exp_no_bn.yaml                # 批量归一化消融实验
│   ├── exp_label_smoothing.yaml      # 标签平滑
│   ├── exp_cifar10_resnet.yaml       # CIFAR-10 迁移（Adam）
│   └── exp_cifar10_resnet_sgd.yaml   # CIFAR-10 迁移（SGD）
│
├── src/                              # 核心源码（模块化设计）
│   ├── data/
│   │   └── dataset.py                # MNIST & CIFAR-10 加载器（含镜像重试）
│   ├── models/
│   │   ├── __init__.py               # 模型工厂（注册所有模型）
│   │   ├── base_cnn.py               # 基线 CNN（2 层卷积 + BN）
│   │   ├── base_cnn_no_bn.py         # 无 BN 的基线（消融实验）
│   │   ├── lenet.py                  # LeNet-5
│   │   ├── alexnet.py                # AlexNet（适配 28×28）
│   │   ├── resnet.py                 # ResNet-18（支持动态输入通道）
│   │   └── googlenet.py              # GoogLeNet（Inception 模块）
│   ├── trainers/
│   │   └── trainer.py                # 训练与评估循环
│   ├── evaluators/
│   │   └── evaluator.py              # 混淆矩阵与错误样本可视化
│   └── utils/
│       ├── seed.py                   # 随机种子固定（可复现）
│       └── logger.py                 # 日志工具（可选）
│
├── main.py                           # 主训练入口（YAML 配置驱动）
├── ensemble.py                       # 集成学习（3 模型融合）
├── generate_missing_visualizations.py # 批量补全实验图表
├── requirements.txt                  # 项目依赖
├── README.md                         # 项目说明（本文件）
└── outputs/                          # 实验结果（自动生成）
```

---

## 🔧 环境要求与安装

### 1. 环境要求
- Python 3.10 及以上（推荐 3.10）
- NVIDIA GPU（可选，代码自动降级 CPU）
- 操作系统：Windows / Linux / macOS

### 2. 安装依赖
在项目根目录下执行：

```bash
pip install -r requirements.txt
```

`requirements.txt` 包含以下核心库：
- `torch>=2.0.0`
- `torchvision>=0.15.0`
- `matplotlib>=3.5.0`
- `numpy>=1.21.0`
- `pyyaml>=6.0`
- `scikit-learn>=1.0.0`
- `pandas>=1.3.0`
- `tqdm>=4.64.0`

---

## 🚀 快速开始

### 运行基线实验
```bash
python main.py --config configs/base.yaml
```
> 首次运行会自动下载 MNIST 数据集（约 50 MB），程序已内置多个国内镜像重试机制，若自动下载失败请参考下方“注意事项”。

### 运行其他实验
```bash
# ResNet-18 模型对比
python main.py --config configs/experiment_resnet.yaml

# SGD 优化器对比
python main.py --config configs/exp_sgd_momentum.yaml

# 最佳配置（SGD + 数据增强 + 20 轮）
python main.py --config configs/exp_sgd_aug_20epoch.yaml

# CIFAR-10 迁移实验（SGD）
python main.py --config configs/exp_cifar10_resnet_sgd.yaml
```

### 集成学习
```bash
python ensemble.py
```
输出示例：
```
✅ Loaded base_cnn from ./outputs/checkpoints/...
✅ Loaded resnet from ./outputs/checkpoints/...
✅ Loaded base_cnn from ./outputs/checkpoints/...
🎯 Ensemble Accuracy: 99.72%
```

---

## 📊 实验结果摘要

| 实验 | 最佳准确率 |
|------|-----------|
| 基线（BaseCNN + Adam） | 99.18% |
| + 数据增强 | 99.33% |
| + 标签平滑 | 99.30% |
| ResNet-18 | 99.32% |
| SGD + Momentum | 99.34% |
| **最佳单模型（SGD + 增强 + 20 轮）** | **99.54%** |
| **集成学习（3 模型融合）** | **99.72%** |
| CIFAR-10 迁移（ResNet-18 + SGD） | 87.34% |

详细对比表格见实验报告第 4 章。

---

## 🧪 实验设计亮点

- **控制变量法**：以 `BaseCNN + MNIST + Adam + batch_size=64` 为基线，每次仅改变一个变量。
- **模型对比**：覆盖从轻量级（LeNet-5 4.4 万参数）到重量级（AlexNet 2850 万参数）的 5 种网络。
- **消融实验**：批量归一化（有 BN vs 无 BN）定量分析。
- **优化器对比**：Adam vs SGD+Momentum，在 MNIST 和 CIFAR-10 上双重验证。
- **正则化策略**：数据增强、标签平滑、权重衰减、学习率调度。
- **集成学习**：3 个最优模型通过 Logits 平均法融合。
- **迁移学习**：ResNet-18 从 MNIST 迁移至 CIFAR-10，仅修改输入通道数。

---

## 📌 注意事项

### 1. 数据集下载
- 程序首次运行会自动下载 MNIST 和 CIFAR-10 数据集。
- 若自动下载失败（常见于国内网络环境），程序会尝试多个国内镜像源（清华、中科大、AWS 等）。
- 若所有镜像均失败，请手动下载：
  - MNIST：将 4 个 `.gz` 文件放入 `data/raw/MNIST/raw/` 目录。
  - CIFAR-10：下载 `cifar-10-python.tar.gz` 放入 `data/raw/` 目录，程序会自动解压。

### 2. 硬件与性能
- 默认使用 GPU（CUDA），若无 GPU 自动降级 CPU。
- MNIST 实验约 10 秒/轮（GPU）或 30 秒/轮（CPU）。
- CIFAR-10 实验约 1.5 分钟/轮（ResNet-18 + GPU）。

### 3. 复现实验
- 所有实验随机种子固定为 **42**，确保结果可复现。
- 每个实验的训练曲线、混淆矩阵、错误样本图自动保存至 `outputs/figures/`。

