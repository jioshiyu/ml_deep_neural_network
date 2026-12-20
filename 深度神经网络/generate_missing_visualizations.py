"""
generate_missing_visualizations.py

Automatically generate missing confusion matrices and error sample visualizations
for all completed experiments in ./outputs/checkpoints/.

Purpose:
    - Scan all experiment folders in ./outputs/checkpoints/
    - Identify those missing confusion_matrix.png or error_samples.png
    - Load the corresponding best_model.pth and generate missing figures
    - Skip experiments that already have both visualizations

Usage:
    python generate_missing_visualizations.py

Logic:
    - Detect model type from folder name (e.g., 'baseline_resnet_...' -> resnet)
    - Detect dataset type from folder name (MNIST vs CIFAR-10)
    - For CIFAR-10, pass in_channels=3 to ResNet; for MNIST, omit in_channels
    - Generate confusion matrix and top-20 error samples

Dependencies:
    torch, matplotlib, sklearn.metrics, src.models, src.data.dataset

Output:
    Saves confusion_matrix.png and error_samples.png to each missing experiment's
    figure directory under ./outputs/figures/.
"""

import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from src.models import create_model
from src.data.dataset import get_mnist_loaders, get_cifar10_loaders


def infer_model_name_from_dir(dirname):
    """
    Infer model name from checkpoint folder name.

    Args:
        dirname (str): Folder name (e.g., 'baseline_resnet_20260620_222749')

    Returns:
        str: Model name (e.g., 'resnet', 'base_cnn', 'alexnet', etc.)
    """
    if 'base_cnn_no_bn' in dirname:
        return 'base_cnn_no_bn'
    if 'base_cnn' in dirname:
        return 'base_cnn'
    if 'resnet' in dirname:
        return 'resnet'
    if 'alexnet' in dirname:
        return 'alexnet'
    if 'lenet' in dirname:
        return 'lenet'
    if 'googlenet' in dirname:
        return 'googlenet'
    return 'base_cnn'   # fallback


def get_dataset_loader(dirname, batch_size=128):
    """
    Determine dataset (MNIST or CIFAR-10) from folder name and return test loader.

    Args:
        dirname (str): Folder name.
        batch_size (int): Batch size for DataLoader.

    Returns:
        tuple: (test_loader, in_channels)
            - test_loader: DataLoader for test set
            - in_channels: 1 for MNIST, 3 for CIFAR-10
    """
    if 'cifar10' in dirname:
        print(f"   Dataset: CIFAR-10")
        _, test_loader = get_cifar10_loaders(
            batch_size=batch_size,
            num_workers=2,
            data_root='./data/raw',
            augment=False
        )
        in_channels = 3
    else:
        print(f"   Dataset: MNIST")
        _, test_loader = get_mnist_loaders(
            batch_size=batch_size,
            num_workers=2,
            data_root='./data/raw',
            augment=False
        )
        in_channels = 1
    return test_loader, in_channels


def generate_visualizations(model, test_loader, device, figure_dir):
    """
    Generate confusion matrix and error sample visualizations.

    Args:
        model (nn.Module): Trained model.
        test_loader (DataLoader): Test set DataLoader.
        device (str): 'cuda' or 'cpu'.
        figure_dir (str): Directory to save output images.
    """
    all_preds = []
    all_labels = []
    error_images = []
    error_preds = []
    error_labels = []

    model.eval()
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            _, pred = output.max(1)
            all_preds.extend(pred.cpu().numpy())
            all_labels.extend(target.cpu().numpy())
            for i in range(len(target)):
                if pred[i] != target[i]:
                    error_images.append(data[i].cpu())
                    error_preds.append(pred[i].cpu().item())
                    error_labels.append(target[i].cpu().item())

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.colorbar()
    tick_marks = np.arange(10)
    plt.xticks(tick_marks, range(10))
    plt.yticks(tick_marks, range(10))
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    thresh = cm.max() / 2.
    for i, j in np.ndindex(cm.shape):
        plt.text(j, i, format(cm[i, j], 'd'),
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black")
    cm_path = os.path.join(figure_dir, 'confusion_matrix.png')
    plt.savefig(cm_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   Saved confusion matrix to {cm_path}")

    # Error samples (up to 20)
    if len(error_images) > 0:
        num_show = min(20, len(error_images))
        fig, axes = plt.subplots(4, 5, figsize=(12, 10))
        axes = axes.flatten()
        for idx in range(num_show):
            img = error_images[idx]
            if img.shape[0] == 3:  # RGB
                img = img.permute(1, 2, 0)
                axes[idx].imshow(img)
            else:
                img = img.squeeze()
                axes[idx].imshow(img, cmap='gray')
            axes[idx].set_title(f"T:{error_labels[idx]} P:{error_preds[idx]}")
            axes[idx].axis('off')
        for idx in range(num_show, len(axes)):
            axes[idx].axis('off')
        plt.tight_layout()
        err_path = os.path.join(figure_dir, 'error_samples.png')
        plt.savefig(err_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"   Saved error samples to {err_path}")
    else:
        print("   No errors found on test set!")


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    checkpoints_root = './outputs/checkpoints'
    figures_root = './outputs/figures'

    if not os.path.exists(checkpoints_root):
        print("Checkpoints directory not found.")
        return

    for exp_dir in os.listdir(checkpoints_root):
        exp_path = os.path.join(checkpoints_root, exp_dir)
        if not os.path.isdir(exp_path):
            continue

        figure_dir = os.path.join(figures_root, exp_dir)
        if not os.path.exists(figure_dir):
            print(f"Skipping {exp_dir}: no figures directory.")
            continue

        cm_path = os.path.join(figure_dir, 'confusion_matrix.png')
        err_path = os.path.join(figure_dir, 'error_samples.png')
        if os.path.exists(cm_path) and os.path.exists(err_path):
            print(f"Skipping {exp_dir}: already has visualizations.")
            continue

        print(f"Processing {exp_dir}...")

        model_name = infer_model_name_from_dir(exp_dir)
        print(f"   Model: {model_name}")

        try:
            test_loader, in_channels = get_dataset_loader(exp_dir)
        except Exception as e:
            print(f"   Error loading dataset: {e}")
            continue

        # Create model: only pass in_channels for ResNet on CIFAR-10
        try:
            if 'cifar10' in exp_dir and model_name == 'resnet':
                model = create_model(model_name, num_classes=10, in_channels=3)
            else:
                model = create_model(model_name, num_classes=10)
        except Exception as e:
            print(f"   Error creating model: {e}")
            continue

        weight_path = os.path.join(exp_path, 'best_model.pth')
        if not os.path.exists(weight_path):
            print(f"   best_model.pth not found, skip.")
            continue

        try:
            model.load_state_dict(torch.load(weight_path, map_location=device))
        except Exception as e:
            print(f"   Error loading weights: {e}")
            continue

        model.to(device)

        try:
            generate_visualizations(model, test_loader, device, figure_dir)
        except Exception as e:
            print(f"   Error generating visualizations: {e}")
            continue

        print(f"   Done.\n")


if __name__ == "__main__":
    main()