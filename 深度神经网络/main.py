#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
main.py

Main training script for MNIST and CIFAR-10 classification experiments.

Features:
    - YAML-driven configuration
    - Supports multiple datasets (MNIST, CIFAR-10)
    - Supports multiple models (BaseCNN, LeNet, AlexNet, ResNet, GoogLeNet)
    - Supports Adam and SGD optimizers
    - Supports learning rate scheduling (StepLR, ReduceLROnPlateau)
    - Supports label smoothing
    - Automatic experiment logging (CSV)
    - Visualizations: training curves, confusion matrix, error samples
    - Config validation to prevent missing fields

Usage:
    python main.py --config configs/experiment.yaml
"""

import os
import sys
import csv
import yaml
import argparse
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime
from tqdm import tqdm

from src.data.dataset import get_mnist_loaders, get_cifar10_loaders
from src.models import create_model
from src.trainers.trainer import train_one_epoch, evaluate
from src.evaluators.evaluator import plot_confusion_matrix, plot_error_samples
from src.utils.seed import set_seed


# ==================== Configuration Loading ====================

def load_config(config_path: str) -> dict:
    """Load YAML configuration file."""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


def validate_config(config: dict) -> None:
    """Validate required configuration fields."""
    required_fields = [
        'experiment_name', 'seed', 'batch_size', 'model',
        'num_classes', 'epochs', 'learning_rate', 'optimizer'
    ]
    missing = [f for f in required_fields if f not in config]
    if missing:
        raise ValueError(f"Missing required config fields: {missing}")

    if config.get('scheduler') == 'step':
        if 'step_size' not in config or 'gamma' not in config:
            raise ValueError("scheduler='step' requires 'step_size' and 'gamma' in config")

    if config.get('scheduler') == 'plateau':
        if 'patience' not in config:
            raise ValueError("scheduler='plateau' requires 'patience' in config")

    if config['optimizer'].lower() not in ['adam', 'sgd']:
        raise ValueError(f"Unsupported optimizer: '{config['optimizer']}'. Use 'adam' or 'sgd'.")

    if 'dataset_type' in config:
        if config['dataset_type'].lower() not in ['mnist', 'cifar10']:
            raise ValueError(f"Unsupported dataset: '{config['dataset_type']}'. Use 'mnist' or 'cifar10'.")


def print_config(config: dict) -> None:
    """Print all configuration parameters for logging/reproducibility."""
    print("\n" + "=" * 60)
    print("Configuration:")
    print("=" * 60)
    for key, value in config.items():
        print(f"  {key}: {value}")
    print("=" * 60 + "\n")


# ==================== Main Training Function ====================

def main(config: dict) -> float:
    # Validate configuration
    validate_config(config)

    # 1. Set random seed
    set_seed(config['seed'])

    # 2. Setup device
    if config['device'] == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(config['device'])

    print(f"Using device: {device}")
    print(f"PyTorch version: {torch.__version__}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # 3. Print configuration
    print_config(config)

    # 4. Load dataset (only read dataset_type once)
    dataset_type = config.get('dataset_type', 'mnist').lower()
    print("Loading dataset...")

    if dataset_type == 'mnist':
        train_loader, test_loader = get_mnist_loaders(
            batch_size=config['batch_size'],
            num_workers=config.get('num_workers', 0),
            data_root=config.get('data_root', './data/raw'),
            augment=config.get('augment', True)
        )
    elif dataset_type == 'cifar10':
        train_loader, test_loader = get_cifar10_loaders(
            batch_size=config['batch_size'],
            num_workers=config.get('num_workers', 0),
            data_root=config.get('data_root', './data/raw'),
            augment=config.get('augment', True)
        )
    else:
        raise ValueError(f"Unsupported dataset: '{dataset_type}'. Use 'mnist' or 'cifar10'.")

    print(f"  Train samples: {len(train_loader.dataset)}")
    print(f"  Test samples: {len(test_loader.dataset)}")

    # 5. Create model
    model_name = config['model']
    # Only ResNet on CIFAR-10 requires 3 input channels
    if dataset_type == 'cifar10' and model_name == 'resnet':
        model = create_model(model_name, num_classes=config['num_classes'], in_channels=3)
    else:
        model = create_model(model_name, num_classes=config['num_classes'])

    model = model.to(device)
    print(f"  Model: {model_name}")
    print(f"  Total parameters: {sum(p.numel() for p in model.parameters()):,}")

    # 6. Loss and optimizer
    label_smoothing = config.get('label_smoothing', 0.0)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    optimizer_name = config['optimizer'].lower()
    if optimizer_name == 'adam':
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config['learning_rate'],
            weight_decay=config.get('weight_decay', 0.0)
        )
    elif optimizer_name == 'sgd':
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=config['learning_rate'],
            momentum=config.get('momentum', 0.9),
            weight_decay=config.get('weight_decay', 0.0)
        )
    else:
        raise ValueError(f"Unsupported optimizer: '{optimizer_name}'. Use 'adam' or 'sgd'.")

    # 7. Learning rate scheduler
    scheduler = None
    scheduler_type = config.get('scheduler', 'none')
    if scheduler_type == 'step':
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=config['step_size'],
            gamma=config['gamma']
        )
    elif scheduler_type == 'plateau':
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='max',
            factor=0.5,
            patience=config.get('patience', 2)
        )

    # 8. Training loop
    epochs = config['epochs']
    train_losses, train_accs = [], []
    test_losses, test_accs = [], []
    best_acc = 0.0

    # Create output directories
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_name = f"{config['experiment_name']}_{config['model']}_{timestamp}"
    checkpoint_dir = os.path.join(config['checkpoint_dir'], exp_name)
    os.makedirs(checkpoint_dir, exist_ok=True)

    print(f"\n{'=' * 60}")
    print(f"Starting training: {exp_name}")
    print(f"{'=' * 60}\n")

    try:
        for epoch in range(1, epochs + 1):
            # Train one epoch with progress bar
            with tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", unit="batch") as pbar:
                train_loss, train_acc = train_one_epoch(
                    model, pbar, optimizer, criterion, device
                )

            train_losses.append(train_loss)
            train_accs.append(train_acc)

            # Evaluate on test set
            test_loss, test_acc = evaluate(
                model, test_loader, criterion, device, desc="Evaluating"
            )
            test_losses.append(test_loss)
            test_accs.append(test_acc)

            # Update scheduler
            if scheduler_type == 'step':
                scheduler.step()
            elif scheduler_type == 'plateau':
                scheduler.step(test_acc)

            # Print epoch summary
            print(f"Epoch {epoch}/{epochs}: "
                  f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | "
                  f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}%")

            # Save best model
            if test_acc > best_acc:
                best_acc = test_acc
                torch.save(
                    model.state_dict(),
                    os.path.join(checkpoint_dir, "best_model.pth")
                )

    except KeyboardInterrupt:
        print("\n⚠️ Training interrupted by user. Saving current best model...")
        if best_acc > 0:
            torch.save(
                model.state_dict(),
                os.path.join(checkpoint_dir, "best_model_interrupted.pth")
            )
            print(f"  Saved model to {checkpoint_dir}/best_model_interrupted.pth")
        sys.exit(0)

    except Exception as e:
        print(f"\n❌ Training failed with error: {e}")
        raise

    # 9. Final results
    print(f"\n{'=' * 60}")
    print(f"Best Test Accuracy: {best_acc:.2f}%")
    print(f"{'=' * 60}")

    # 10. Plot training curves
    print("\nGenerating training curves...")
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(range(1, epochs + 1), train_losses, label='Train Loss', marker='o', markersize=3)
    plt.plot(range(1, epochs + 1), test_losses, label='Test Loss', marker='s', markersize=3)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.title('Loss Curves')

    plt.subplot(1, 2, 2)
    plt.plot(range(1, epochs + 1), train_accs, label='Train Accuracy', marker='o', markersize=3)
    plt.plot(range(1, epochs + 1), test_accs, label='Test Accuracy', marker='s', markersize=3)
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.title('Accuracy Curves')

    figure_dir = os.path.join(config['figure_dir'], exp_name)
    os.makedirs(figure_dir, exist_ok=True)
    plt.savefig(os.path.join(figure_dir, "training_curves.png"), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved to: {figure_dir}/training_curves.png")

    # 11. Save results to CSV
    result_file = os.path.join(config.get('result_dir', './outputs/results'), 'summary.csv')
    os.makedirs(os.path.dirname(result_file), exist_ok=True)

    file_exists = os.path.exists(result_file) and os.path.getsize(result_file) > 0
    with open(result_file, 'a', newline='') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(['model', 'batch_size', 'optimizer', 'dataset', 'best_accuracy', 'exp_name'])
        writer.writerow([
            config['model'],
            config['batch_size'],
            config['optimizer'],
            dataset_type,
            f"{best_acc:.2f}",
            exp_name
        ])
    print(f"  Summary saved to: {result_file}")

    # 12. Generate confusion matrix and error samples using evaluator
    print("\n" + "=" * 60)
    print("Generating Confusion Matrix & Error Analysis...")
    print("=" * 60)

    # Load best model
    best_model_path = os.path.join(checkpoint_dir, "best_model.pth")
    if os.path.exists(best_model_path):
        model.load_state_dict(torch.load(best_model_path, map_location=device))
    else:
        print("⚠️ best_model.pth not found, using current model state.")
    model.to(device)
    model.eval()

    # Confusion matrix
    cm_path = os.path.join(figure_dir, "confusion_matrix.png")
    plot_confusion_matrix(model, test_loader, device, cm_path)
    print(f"  Confusion matrix saved to: {cm_path}")

    # Error samples
    err_path = os.path.join(figure_dir, "error_samples.png")
    plot_error_samples(model, test_loader, device, err_path)

    print(f"\n{'=' * 60}")
    print(f"✅ Experiment completed successfully!")
    print(f"   Results saved to: {figure_dir}")
    print(f"   Summary saved to: {result_file}")
    print(f"{'=' * 60}")

    return best_acc


# ==================== Entry Point ====================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train and evaluate deep learning models on MNIST or CIFAR-10."
    )
    parser.add_argument(
        '--config',
        type=str,
        default='configs/base.yaml',
        help='Path to the YAML configuration file (default: configs/base.yaml)'
    )
    args = parser.parse_args()

    try:
        config = load_config(args.config)
        main(config)
    except FileNotFoundError as e:
        print(f"\n❌ Error: {e}")
        sys.exit(1)
    except yaml.YAMLError as e:
        print(f"\n❌ YAML Error: {e}")
        sys.exit(1)
    except ValueError as e:
        print(f"\n❌ Configuration Error: {e}")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n⚠️ User interrupted.")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Unexpected Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)