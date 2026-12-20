"""
ensemble.py

Ensemble learning: combine predictions from multiple best-performing models
to achieve higher accuracy than any single model.

Method:
    - Load three pre-trained models (SGD+Aug BaseCNN, ResNet, Aug BaseCNN)
    - For each test sample, compute the average logits across all models
    - Output the final ensemble accuracy on MNIST test set

Usage:
    python ensemble.py

Dependencies:
    torch, numpy, src.models, src.data.dataset

Output:
    Prints ensemble accuracy to console (e.g., 99.72%)
"""

import os
import torch
import numpy as np
from src.data.dataset import get_mnist_loaders
from src.models import create_model


def ensemble_predict(
    model_paths: list,
    model_names: list,
    num_classes: int = 10,
    batch_size: int = 128,
    num_workers: int = 0,
    device: str = 'cuda'
) -> float:
    """
    Load multiple models and perform ensemble prediction via logit averaging.

    Args:
        model_paths (list of str): Paths to .pth weight files.
        model_names (list of str): Corresponding model names for create_model().
        num_classes (int): Number of output classes. Defaults to 10.
        batch_size (int): Batch size for DataLoader. Defaults to 128.
        num_workers (int): Number of DataLoader workers. Set to 0 for Windows.
        device (str): 'cuda' or 'cpu'. Defaults to 'cuda'.

    Returns:
        float: Ensemble accuracy on the MNIST test set (percentage).

    Raises:
        FileNotFoundError: If any model_path does not exist.
        ValueError: If model_paths and model_names have different lengths.
    """
    # Validate inputs
    if len(model_paths) != len(model_names):
        raise ValueError(
            f"model_paths ({len(model_paths)}) and model_names ({len(model_names)}) "
            "must have the same length."
        )

    # Check that all model files exist
    for path in model_paths:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model file not found: {path}")

    # Load models
    models = []
    for name, path in zip(model_names, model_paths):
        try:
            model = create_model(name, num_classes).to(device)
            model.load_state_dict(torch.load(path, map_location=device))
            model.eval()
            models.append(model)
            print(f"✅ Loaded {name} from {path}")
        except Exception as e:
            raise RuntimeError(f"Failed to load model {name} from {path}: {e}")

    # Load MNIST test set (no augmentation)
    _, test_loader = get_mnist_loaders(
        batch_size=batch_size,
        num_workers=num_workers,
        data_root='./data/raw',
        augment=False
    )

    # Ensemble inference
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for data, target in test_loader:
            data = data.to(device)
            # Collect logits from all models
            logits_list = [m(data) for m in models]
            # Average logits across models
            avg_logits = torch.stack(logits_list).mean(dim=0)
            pred = avg_logits.argmax(dim=1)
            all_preds.extend(pred.cpu().numpy())
            all_labels.extend(target.numpy())

    # Calculate and print accuracy
    acc = (np.array(all_preds) == np.array(all_labels)).mean() * 100
    print(f"\n{'=' * 50}")
    print(f"🎯 Ensemble Accuracy: {acc:.2f}%")
    print(f"{'=' * 50}")
    return acc


if __name__ == "__main__":
    # Use CUDA if available, fallback to CPU
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Define ensemble models (adjust paths if needed)
    model_paths = [
        './outputs/checkpoints/sgd_aug_20epoch_base_cnn_20260621_093243/best_model.pth',
        './outputs/checkpoints/baseline_resnet_20260620_222749/best_model.pth',
        './outputs/checkpoints/baseline_base_cnn_20260621_092015/best_model.pth',
    ]
    model_names = ['base_cnn', 'resnet', 'base_cnn']

    # Run ensemble
    try:
        ensemble_predict(
            model_paths=model_paths,
            model_names=model_names,
            device=device,
            num_workers=0  # Set to 0 for Windows compatibility
        )
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        print(f"\n❌ Error: {e}")
        print("Please verify that all model paths are correct.")