import torch.nn as nn
import torch.nn.functional as F

class BaseCNN_NoBN(nn.Module):
    """
    与 BaseCNN 相同，但移除 BatchNorm 层
    """
    def __init__(self, num_classes=10):
        super(BaseCNN_NoBN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        # 无 BN
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        # 无 BN
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 64 * 7 * 7)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x