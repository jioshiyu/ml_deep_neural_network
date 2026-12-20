"""
generate_kaggle_submission.py

Generate a Kaggle-compatible submission CSV file using the ensemble model.

Purpose:
    - Load the three best models (SGD+Aug BaseCNN, ResNet, Aug BaseCNN)
    - Perform ensemble inference on the official MNIST test set (10000 images)
    - Output a CSV file with 'ImageId' and 'Label' columns

Usage:
    python generate_kaggle_submission.py

Output:
    submission.csv  — Ready for upload to Kaggle "Digit Recognizer" competition

Dependencies:
    torch, pandas, numpy, src.models, torchvision.datasets

Expected Accuracy:
    ~99.7% on Kaggle public leaderboard
"""

import torch
import numpy as np
import pandas as pd
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from src.models import create_model


def generate_submission(model_paths, model_names, device='cuda'):
    """
    Generate submission.csv using ensemble of loaded models.

    Args:
        model_paths (list of str): Paths to .pth weight files.
        model_names (list of str): Corresponding model names.
        device (str): 'cuda' or 'cpu'.
    """
    # Load models
    models = []
    for name, path in zip(model_names, model_paths):
        model = create_model(name, num_classes=10).to(device)
        model.load_state_dict(torch.load(path, map_location=device))
        model.eval()
        models.append(model)
        print(f"Loaded {name} from {path}")

    # Prepare MNIST test set (no augmentation, no labels needed)
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    test_dataset = datasets.MNIST(root='./data/raw', train=False, download=True, transform=test_transform)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=2)

    all_preds = []
    with torch.no_grad():
        for data, _ in test_loader:
            data = data.to(device)
            logits_list = [m(data) for m in models]
            avg_logits = torch.stack(logits_list).mean(dim=0)
            pred = avg_logits.argmax(dim=1)
            all_preds.extend(pred.cpu().numpy())

    # Create submission DataFrame
    submission = pd.DataFrame({
        'ImageId': np.arange(1, len(all_preds) + 1),
        'Label': all_preds
    })
    submission.to_csv('submission.csv', index=False)
    print("\n✅ Kaggle submission saved to 'submission.csv'")
    print(f"   First 5 predictions: {all_preds[:5]}")


if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_paths = [
        './outputs/checkpoints/sgd_aug_20epoch_base_cnn_20260621_093243/best_model.pth',
        './outputs/checkpoints/baseline_resnet_20260620_222749/best_model.pth',
        './outputs/checkpoints/baseline_base_cnn_20260621_092015/best_model.pth',
    ]
    model_names = ['base_cnn', 'resnet', 'base_cnn']
    generate_submission(model_paths, model_names, device)