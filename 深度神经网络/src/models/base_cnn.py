"""
base_cnn.py

Defines a simple baseline CNN for MNIST classification.
Architecture:
    - Conv2d (1→32) + BatchNorm + ReLU + MaxPool
    - Conv2d (32→64) + BatchNorm + ReLU + MaxPool
    - Fully Connected (64*7*7 → 128) + Dropout
    - Fully Connected (128 → num_classes)

Input:  (batch, 1, 28, 28)
Output: (batch, num_classes)
"""

import torch.nn as nn
import torch.nn.functional as F


class BaseCNN(nn.Module):
    """
    Baseline CNN model for MNIST digit classification.

    This model is designed for 28x28 grayscale images. It consists of:
        - Two convolutional blocks (each with Conv2d, BatchNorm, ReLU, MaxPool)
        - A flatten layer
        - Two fully connected layers with dropout

    Args:
        num_classes (int): Number of output classes (default: 10 for MNIST).
    """

    def __init__(self, num_classes: int = 10):
        """
        Initialize the network layers.
        """
        super(BaseCNN, self).__init__()

        # First convolutional block: 1 -> 32 channels
        self.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=32,
            kernel_size=3,
            padding=1  # keep spatial dimension
        )
        self.bn1 = nn.BatchNorm2d(32)  # batch normalization after conv1

        # Second convolutional block: 32 -> 64 channels
        self.conv2 = nn.Conv2d(
            in_channels=32,
            out_channels=64,
            kernel_size=3,
            padding=1
        )
        self.bn2 = nn.BatchNorm2d(64)

        # Max pooling layer (2x2, stride=2) reduces spatial size by half
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # After two poolings, feature map size: 28 -> 14 -> 7
        # So the flattened size is 64 * 7 * 7
        self.fc1 = nn.Linear(64 * 7 * 7, 128)

        # Dropout for regularization (prevents overfitting)
        self.dropout = nn.Dropout(p=0.5)

        # Output layer
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        """
        Defines the forward pass of the network.

        Args:
            x (torch.Tensor): Input tensor of shape (batch, 1, 28, 28)

        Returns:
            torch.Tensor: Logits of shape (batch, num_classes)
        """
        # First conv block: Conv2d -> BN -> ReLU -> MaxPool
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.pool(x)          # shape: (batch, 32, 14, 14)

        # Second conv block: Conv2d -> BN -> ReLU -> MaxPool
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.pool(x)          # shape: (batch, 64, 7, 7)

        # Flatten the spatial dimensions
        x = x.view(x.size(0), -1) # shape: (batch, 64*7*7)

        # Fully connected layers with dropout
        x = F.relu(self.fc1(x))
        x = self.dropout(x)       # dropout during training
        x = self.fc2(x)           # logits (no softmax, handled by loss)

        return x