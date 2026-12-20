#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
trainer.py

Training and evaluation utilities.

Functions:
    train_one_epoch: Train the model for one epoch with progress bar.
    evaluate: Evaluate the model on a test set.

Usage:
    from src.trainers.trainer import train_one_epoch, evaluate

    train_loss, train_acc = train_one_epoch(
        model, pbar, optimizer, criterion, device
    )
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
"""

import torch
import torch.nn as nn
from tqdm import tqdm


def train_one_epoch(model, pbar, optimizer, criterion, device):
    """
    Train the model for one epoch.

    Args:
        model (nn.Module): The model to train.
        pbar (tqdm.tqdm): tqdm progress bar object (iterates over DataLoader).
        optimizer (torch.optim.Optimizer): Optimizer.
        criterion (nn.Module): Loss function.
        device (str): 'cuda' or 'cpu'.

    Returns:
        tuple: (epoch_loss, epoch_acc)
            - epoch_loss (float): Average loss over the epoch.
            - epoch_acc (float): Accuracy percentage.
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for data, target in pbar:
        data, target = data.to(device), target.to(device)

        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

        # Accumulate loss (weighted by batch size)
        running_loss += loss.item() * data.size(0)
        _, predicted = output.max(1)
        total += target.size(0)
        correct += predicted.eq(target).sum().item()

        # Update progress bar with real-time metrics
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{100. * correct / total:.2f}%'
        })

    epoch_loss = running_loss / total
    epoch_acc = 100.0 * correct / total
    return epoch_loss, epoch_acc


def evaluate(model, test_loader, criterion, device, desc="Evaluating"):
    """
    Evaluate the model on the test set.

    Args:
        model (nn.Module): The model to evaluate.
        test_loader (DataLoader): Test set DataLoader.
        criterion (nn.Module): Loss function.
        device (str): 'cuda' or 'cpu'.
        desc (str): Description for progress bar (optional).

    Returns:
        tuple: (test_loss, test_acc)
            - test_loss (float): Average loss on test set.
            - test_acc (float): Accuracy percentage.
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    # Use tqdm to show progress, but keep it minimal
    with tqdm(test_loader, desc=desc, leave=False) as pbar:
        for data, target in pbar:
            data, target = data.to(device), target.to(device)
            with torch.no_grad():
                output = model(data)
                loss = criterion(output, target)

            running_loss += loss.item() * data.size(0)
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()

            # Optionally update progress bar with current loss/acc
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100. * correct / total:.2f}%'
            })

    test_loss = running_loss / total
    test_acc = 100.0 * correct / total
    return test_loss, test_acc