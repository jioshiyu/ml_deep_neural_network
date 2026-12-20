"""
plot_bn_comparison.py

生成有BN与无BN模型的训练收敛曲线对比图（图4-2）
"""

import matplotlib.pyplot as plt
import numpy as np

# 设置中文字体（消除警告）
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# 直接从你的训练日志中提取的数据
# 含BN（基线）：epoch 1-10
bn_epochs = list(range(1, 11))
bn_train_loss = [0.4314, 0.2259, 0.1815, 0.1610, 0.1446, 0.1314, 0.1211, 0.1121, 0.1071, 0.0992]
bn_train_acc = [86.31, 93.01, 94.46, 95.07, 95.61, 96.01, 96.39, 96.64, 96.75, 97.13]
bn_test_acc = [97.31, 98.55, 98.88, 98.91, 99.12, 98.99, 99.33, 99.28, 99.14, 99.33]

# 无BN（从exp_no_bn日志提取）
no_bn_epochs = list(range(1, 11))
no_bn_train_loss = [0.2950, 0.1028, 0.0764, 0.0622, 0.0530, 0.0474, 0.0410, 0.0368, 0.0321, 0.0304]
no_bn_train_acc = [90.91, 96.96, 97.78, 98.13, 98.43, 98.60, 98.73, 98.89, 99.00, 99.02]
no_bn_test_acc = [98.05, 98.61, 98.66, 98.92, 98.94, 99.09, 99.03, 99.10, 99.10, 99.13]

# 绘图
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 左图：训练损失
axes[0].plot(bn_epochs, bn_train_loss, 'o-', label='含BN', color='#1f77b4', linewidth=2, markersize=6)
axes[0].plot(no_bn_epochs, no_bn_train_loss, 's-', label='移除BN', color='#ff7f0e', linewidth=2, markersize=6)
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Train Loss')
axes[0].set_title('训练损失收敛曲线')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# 右图：测试准确率
axes[1].plot(bn_epochs, bn_test_acc, 'o-', label='含BN', color='#1f77b4', linewidth=2, markersize=6)
axes[1].plot(no_bn_epochs, no_bn_test_acc, 's-', label='移除BN', color='#ff7f0e', linewidth=2, markersize=6)
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Test Accuracy (%)')
axes[1].set_title('测试准确率收敛曲线')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

# 保存
plt.tight_layout()
plt.savefig('report_imgs/fig4-2_bn_comparison.png', dpi=300, bbox_inches='tight')
print("✅ 图4-2 已保存至 report_imgs/fig4-2_bn_comparison.png")
plt.show()