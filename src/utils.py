"""
utils.py - Utility functions.

This module provides helper functions used throughout the pipeline.
"""

import os
import random
import numpy as np
import torch
from sklearn.metrics import cohen_kappa_score


def set_seed(seed=42):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def quadratic_weighted_kappa(y_true, y_pred):
    """
    Calculate Quadratic Weighted Kappa score.
    
    Args:
        y_true (array): Ground truth labels
        y_pred (array): Predicted labels
        
    Returns:
        float: QWK score
    """
    return cohen_kappa_score(y_true, y_pred, weights='quadratic')


class AverageMeter:
    """Compute and store the average and current value."""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def save_checkpoint(state, filename='checkpoint.pth'):
    """Save model checkpoint."""
    torch.save(state, filename)
    print(f"Checkpoint saved: {filename}")


def load_checkpoint(filename, model, optimizer=None):
    """Load model checkpoint."""
    if not os.path.exists(filename):
        raise FileNotFoundError(f"Checkpoint not found: {filename}")
    
    # Load with map_location to handle device compatibility
    device = next(model.parameters()).device
    checkpoint = torch.load(filename, map_location=device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    epoch = checkpoint.get('epoch', 0)
    best_score = checkpoint.get('best_score', 0.0)
    
    print(f"Checkpoint loaded: {filename} (epoch {epoch}, score {best_score:.4f})")
    return epoch, best_score


if __name__ == '__main__':
    # Test utilities
    print("Testing utilities...")
    
    # Test seed setting
    set_seed(42)
    print("Random seed set")
    
    # Test QWK calculation
    y_true = [0, 1, 2, 3, 4, 0, 1, 2]
    y_pred = [0, 1, 2, 3, 3, 0, 2, 2]
    kappa = quadratic_weighted_kappa(y_true, y_pred)
    print(f"QWK score: {kappa:.4f}")
    
    # Test AverageMeter
    meter = AverageMeter()
    for i in range(5):
        meter.update(i)
    print(f"Average: {meter.avg:.2f}")
