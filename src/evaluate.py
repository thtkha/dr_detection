"""
evaluate.py - Model evaluation and performance metrics.

This module handles final evaluation on test set with detailed metrics.
"""

import torch
import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    cohen_kappa_score
)
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from tqdm import tqdm

from model import create_model
from dataset import DRDataset, get_val_transforms
from torch.utils.data import DataLoader


def evaluate_model(model, dataloader, device='cuda'):
    """
    Evaluate model on a dataset.
    
    Args:
        model: PyTorch model
        dataloader: DataLoader for evaluation
        device: Device to run evaluation on
        
    Returns:
        predictions, labels, probabilities
    """
    model.eval()
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc='Evaluating'):
            images = images.to(device)
            
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            preds = torch.argmax(outputs, dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())
    
    return np.array(all_preds), np.array(all_labels), np.array(all_probs)


def plot_confusion_matrix(y_true, y_pred, save_path=None):
    """Plot confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=['0', '1', '2', '3', '4'],
        yticklabels=['0', '1', '2', '3', '4']
    )
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to {save_path}")
    
    plt.show()


def print_evaluation_metrics(y_true, y_pred):
    """Print detailed evaluation metrics."""
    # QWK score
    kappa = cohen_kappa_score(y_true, y_pred, weights='quadratic')
    
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    print(f"\nQuadratic Weighted Kappa: {kappa:.4f}")
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(
        y_true,
        y_pred,
        target_names=['Level 0', 'Level 1', 'Level 2', 'Level 3', 'Level 4']
    ))
    
    # Class-wise accuracy
    print("\nClass Distribution:")
    unique, counts = np.unique(y_true, return_counts=True)
    for cls, count in zip(unique, counts):
        acc = np.sum((y_true == cls) & (y_pred == cls)) / count
        print(f"  Level {cls}: {count} samples, Accuracy: {acc:.4f}")
    
    return kappa


def run_evaluation(args):
    """
    Main evaluation function.
    
    Args:
        args: Arguments containing model path and data paths
    """
    print("Starting evaluation...")
    
    # Load model
    model = create_model(
        backbone=args.backbone,
        num_classes=args.num_classes,
        pretrained=False,
        device=args.device
    )
    
    # Load checkpoint
    checkpoint = torch.load(args.model_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Model loaded from {args.model_path}")
    if 'best_score' in checkpoint:
        print(f"  Best score: {checkpoint['best_score']:.4f}")
    
    # Create dataset
    labels_df = pd.read_csv(args.labels_file)
    dataset = DRDataset(
        image_dir=args.data_dir,
        labels_df=labels_df,
        transform=get_val_transforms(args.image_size),
        image_size=args.image_size
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    # Evaluate
    preds, labels, probs = evaluate_model(model, dataloader, args.device)
    
    # Print metrics
    kappa = print_evaluation_metrics(labels, preds)
    
    # Plot confusion matrix
    if args.output_dir:
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        plot_confusion_matrix(
            labels,
            preds,
            save_path=output_dir / 'confusion_matrix.png'
        )
    
    return kappa, preds, labels, probs


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluate DR Detection Model')
    parser.add_argument('--model-path', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--data-dir', type=str, default='./sample',
                        help='Path to image directory')
    parser.add_argument('--labels-file', type=str, default='./trainLabels.csv',
                        help='Path to labels file')
    parser.add_argument('--backbone', type=str, default='resnet50',
                        help='Model backbone')
    parser.add_argument('--num-classes', type=int, default=5,
                        help='Number of classes')
    parser.add_argument('--image-size', type=int, default=224,
                        help='Image size')
    parser.add_argument('--batch-size', type=int, default=16,
                        help='Batch size')
    parser.add_argument('--num-workers', type=int, default=4,
                        help='Number of workers')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use')
    parser.add_argument('--output-dir', type=str, default='./outputs',
                        help='Output directory')
    
    args = parser.parse_args()
    run_evaluation(args)
