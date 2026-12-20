"""
plot_model_comparison.py

生成模型对比柱状图（图4-1）
"""

import matplotlib.pyplot as plt
import numpy as np
import matplotlib

# 设置中文字体（Windows 系统）
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Microsoft JhengHei']
matplotlib.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# 数据
models = ['LeNet-5', 'GoogLeNet', 'AlexNet', 'BaseCNN\n(基线)', 'ResNet-18']
accuracies = [98.99, 99.13, 99.16, 99.18, 99.32]

# 颜色：基线和最高亮显示
colors = ['#4C72B0', '#4C72B0', '#4C72B0', '#FFC107', '#55A868']

# 绘图
fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.bar(models, accuracies, color=colors, edgecolor='black', linewidth=1.2)

# 在柱子上方显示数值
for bar, acc in zip(bars, accuracies):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
            f'{acc:.2f}%', ha='center', va='bottom', fontsize=12, fontweight='bold')

# 设置y轴范围（从98%开始，突出差异）
ax.set_ylim(98, 100)
ax.set_ylabel('测试准确率 (%)', fontsize=12)
ax.set_title('不同模型在MNIST测试集上的分类准确率对比', fontsize=14, fontweight='bold')
ax.grid(axis='y', linestyle='--', alpha=0.3)

# 保存图片
import os
os.makedirs('report_imgs', exist_ok=True)
plt.savefig('report_imgs/fig4-1_model_comparison.png', dpi=300, bbox_inches='tight')
print("✅ 图4-1 已保存至 report_imgs/fig4-1_model_comparison.png")
plt.show()