#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
evaluator.py

Evaluation utilities for model analysis:
    - Confusion matrix generation
    - Error sample visualization
    - Accuracy and loss metrics

Usage:
    from src.evaluators.evaluator import (
        plot_confusion_matrix,
        plot_error_samples,
        collect_predictions
    )

    plot_confusion_matrix(model, test_loader, device, save_path)
    plot_error_samples(model, test_loader, device, save_path)
"""

import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader
from tqdm import tqdm


def plot_confusion_matrix(
    model,
    test_loader,
    device,
    save_path: str,
    num_classes: int = 10,
    normalize: bool = False
):
    """
    Generate and save confusion matrix plot.

    Args:
        model (nn.Module): Trained model.
        test_loader (DataLoader): Test set DataLoader.
        device (str): 'cuda' or 'cpu'.
        save_path (str): Path to save the plot image.
        num_classes (int): Number of classes (default: 10).
        normalize (bool): If True, plot normalized percentages.
    """
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for data, target in tqdm(test_loader, desc="Collecting predictions", leave=False):
            data, target = data.to(device), target.to(device)
            output = model(data)
            _, pred = output.max(1)
            all_preds.extend(pred.cpu().numpy())
            all_labels.extend(target.cpu().numpy())

    cm = confusion_matrix(all_labels, all_preds)

    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1, keepdims=True)
        cm = np.round(cm, 3)

    plt.figure(figsize=(10, 8))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix' + (' (normalized)' if normalize else ''))
    plt.colorbar()
    tick_marks = np.arange(num_classes)
    plt.xticks(tick_marks, range(num_classes))
    plt.yticks(tick_marks, range(num_classes))
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')

    # Add text annotations
    thresh = cm.max() / 2.
    for i, j in np.ndindex(cm.shape):
        val = cm[i, j]
        if normalize:
            text = f'{val:.2f}'
        else:
            text = f'{int(val)}'
        plt.text(
            j, i, text,
            horizontalalignment="center",
            color="white" if val > thresh else "black",
            fontsize=9
        )

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_error_samples(
    model,
    test_loader,
    device,
    save_path: str,
    num_samples: int = 20
):
    """
    Generate and save error sample visualization (top `num_samples` errors).

    Args:
        model (nn.Module): Trained model.
        test_loader (DataLoader): Test set DataLoader.
        device (str): 'cuda' or 'cpu'.
        save_path (str): Path to save the plot image.
        num_samples (int): Number of error samples to display (default: 20).
    """
    model.eval()
    error_images = []
    error_preds = []
    error_labels = []

    with torch.no_grad():
        for data, target in tqdm(test_loader, desc="Collecting errors", leave=False):
            data, target = data.to(device), target.to(device)
            output = model(data)
            _, pred = output.max(1)

            for i in range(len(target)):
                if pred[i] != target[i]:
                    error_images.append(data[i].cpu())
                    error_preds.append(pred[i].cpu().item())
                    error_labels.append(target[i].cpu().item())

    if len(error_images) == 0:
        print("✅ No errors found on test set!")
        return

    num_show = min(num_samples, len(error_images))
    fig, axes = plt.subplots(4, 5, figsize=(12, 10))
    axes = axes.flatten()

    for idx in range(num_show):
        img = error_images[idx]
        if img.shape[0] == 3:  # RGB image (C, H, W)
            img = img.permute(1, 2, 0)  # Convert to (H, W, C)
            axes[idx].imshow(img)
        else:  # Grayscale image (1, H, W) or (H, W)
            img = img.squeeze()
            axes[idx].imshow(img, cmap='gray')
        axes[idx].set_title(f"T:{error_labels[idx]} P:{error_preds[idx]}")
        axes[idx].axis('off')

    # Hide unused subplots
    for idx in range(num_show, len(axes)):
        axes[idx].axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Error samples saved to {save_path}")


def collect_predictions(model, test_loader, device):
    """
    Collect all predictions and true labels from the test set.

    Args:
        model (nn.Module): Trained model.
        test_loader (DataLoader): Test set DataLoader.
        device (str): 'cuda' or 'cpu'.

    Returns:
        tuple: (all_preds, all_labels)
            - all_preds (list): Predicted class indices.
            - all_labels (list): True class indices.
    """
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for data, target in tqdm(test_loader, desc="Collecting predictions", leave=False):
            data, target = data.to(device), target.to(device)
            output = model(data)
            _, pred = output.max(1)
            all_preds.extend(pred.cpu().numpy())
            all_labels.extend(target.cpu().numpy())

    return all_preds, all_labels