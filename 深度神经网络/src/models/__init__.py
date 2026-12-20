"""
src/models/__init__.py

Model registry and factory for all available neural network architectures.

This module provides a unified interface for creating model instances via
the `create_model` factory function.

Available Models:
    - base_cnn         : Baseline CNN (2 conv + 2 FC layers)
    - lenet            : LeNet-5 (classic CNN for MNIST)
    - alexnet          : AlexNet (adapted for 28x28 input)
    - resnet           : ResNet-18 (with residual connections)
    - googlenet        : GoogLeNet (with Inception modules)
    - base_cnn_no_bn   : Baseline CNN without BatchNorm (for ablation study)

Usage:
    from src.models import create_model

    model = create_model('resnet', num_classes=10)
    model = create_model('base_cnn', num_classes=10)

    # For CIFAR-10 (ResNet with 3 input channels)
    model = create_model('resnet', num_classes=10, in_channels=3)

Adding a New Model:
    1. Import the model class at the top of this file.
    2. Add its class to the `model_map` dictionary.
    3. The `create_model` function will automatically handle it.
"""

import inspect
from typing import Any, Dict, Optional

from .base_cnn import BaseCNN
from .lenet import LeNet5
from .alexnet import AlexNet
from .resnet import ResNet18
from .base_cnn_no_bn import BaseCNN_NoBN
from .googlenet import GoogLeNet

# ==================== Model Registry ====================

# Map model names (strings) to their corresponding classes.
# This dictionary is the single source of truth for available models.
model_map: Dict[str, Any] = {
    'base_cnn': BaseCNN,
    'lenet': LeNet5,
    'alexnet': AlexNet,
    'resnet': ResNet18,
    'googlenet': GoogLeNet,
    'base_cnn_no_bn': BaseCNN_NoBN,
}


def create_model(
    model_name: str,
    num_classes: int = 10,
    **kwargs
) -> Any:
    """
    Factory function to create a model instance by name.

    This function looks up the requested model in the registry, instantiates
    it with `num_classes` and any additional keyword arguments. It also
    filters out arguments that the model's constructor does not accept,
    preventing TypeError when extra arguments are passed.

    Args:
        model_name (str): Name of the model to create. Must be one of the
            keys in `model_map` (see module docstring for full list).
        num_classes (int): Number of output classes. Defaults to 10.
        **kwargs: Additional keyword arguments passed to the model constructor.
            Extra arguments not accepted by the model are silently ignored.

    Returns:
        torch.nn.Module: The instantiated model.

    Raises:
        ValueError: If `model_name` is not registered in `model_map`.

    Examples:
        >>> # Create ResNet-18 for MNIST (1 input channel)
        >>> model = create_model('resnet', num_classes=10)

        >>> # Create ResNet-18 for CIFAR-10 (3 input channels)
        >>> model = create_model('resnet', num_classes=10, in_channels=3)

        >>> # Create baseline CNN with default parameters
        >>> model = create_model('base_cnn', num_classes=10)
    """
    # Validate model name
    if model_name not in model_map:
        available = list(model_map.keys())
        raise ValueError(
            f"Unknown model: '{model_name}'. "
            f"Available models: {available}"
        )

    # Get model class from registry
    model_class = model_map[model_name]

    # Filter kwargs to only those that the model's __init__ actually accepts
    # This prevents TypeError when extra arguments are passed (e.g., in_channels)
    init_signature = inspect.signature(model_class.__init__)
    accepted_kwargs = {
        key: value
        for key, value in kwargs.items()
        if key in init_signature.parameters
    }

    # Instantiate model with filtered arguments
    return model_class(num_classes=num_classes, **accepted_kwargs)


# ==================== Public API ====================

# Expose only the factory function and model_map for introspection
__all__ = ['create_model', 'model_map']