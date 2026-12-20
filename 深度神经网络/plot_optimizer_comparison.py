"""
plot_optimizer_comparison.py

生成SGD与Adam优化器的训练收敛曲线对比图（图4-3）
"""

import matplotlib.pyplot as plt
import numpy as np

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# 数据：从你的训练日志中提取
epochs = list(range(1, 11))

# Adam（基线，无增强）
adam_train_acc = [86.31, 93.01, 94.46, 95.07, 95.61, 96.01, 96.39, 96.64, 96.75, 97.13]
adam_test_acc = [97.31, 98.55, 98.88, 98.91, 99.12, 98.99, 99.33, 99.28, 99.14, 99.33]

# SGD（无增强，exp_sgd_momentum）
sgd_train_acc = [93.38, 96.98, 97.78, 98.13, 98.48, 98.72, 98.83, 98.89, 99.07, 99.13]
sgd_test_acc = [98.35, 98.70, 98.83, 99.03, 98.94, 99.02, 99.03, 99.15, 99.14, 99.34]

# 绘图
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 左图：训练准确率
axes[0].plot(epochs, adam_train_acc, 'o-', label='Adam', color='#1f77b4', linewidth=2, markersize=6)
axes[0].plot(epochs, sgd_train_acc, 's-', label='SGD+Momentum', color='#ff7f0e', linewidth=2, markersize=6)
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Train Accuracy (%)')
axes[0].set_title('训练准确率收敛曲线')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# 右图：测试准确率
axes[1].plot(epochs, adam_test_acc, 'o-', label='Adam', color='#1f77b4', linewidth=2, markersize=6)
axes[1].plot(epochs, sgd_test_acc, 's-', label='SGD+Momentum', color='#ff7f0e', linewidth=2, markersize=6)
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Test Accuracy (%)')
axes[1].set_title('测试准确率收敛曲线')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

# 保存
plt.tight_layout()
plt.savefig('report_imgs/fig4-3_optimizer_comparison.png', dpi=300, bbox_inches='tight')
print("✅ 图4-3 已保存至 report_imgs/fig4-3_optimizer_comparison.png")
plt.show()