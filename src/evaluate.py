"""
evaluate.py - Model evaluation and performance metrics.

This module handles final evaluation on test set with detailed metrics.
It supports both cross-validation evaluation and single test set evaluation.
"""

import argparse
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
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedKFold

from model import create_model
from dataset import DRDataset, get_val_transforms, filter_existing_images
from utils import set_seed, quadratic_weighted_kappa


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


def evaluate_ensemble(models, dataloader, device='cuda'):
    """
    Evaluate an ensemble of models on a dataset.
    
    Args:
        models: List of PyTorch models
        dataloader: DataLoader for evaluation
        device: Device to run evaluation on
        
    Returns:
        predictions, labels, probabilities
    """
    for model in models:
        model.eval()
        model.to(device)
    
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc='Evaluating Ensemble'):
            images = images.to(device)
            
            # Get predictions from all models
            batch_probs = []
            for model in models:
                outputs = model(images)
                probs = torch.softmax(outputs, dim=1)
                batch_probs.append(probs)
            
            # Average probabilities (Soft Voting)
            # Stack: [num_models, batch_size, num_classes]
            # Mean: [batch_size, num_classes]
            avg_probs = torch.stack(batch_probs).mean(dim=0)
            preds = torch.argmax(avg_probs, dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(avg_probs.cpu().numpy())
    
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
    
    # plt.show() # Commented out to avoid blocking execution in non-interactive environments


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
        labels=[0, 1, 2, 3, 4],
        target_names=['Level 0', 'Level 1', 'Level 2', 'Level 3', 'Level 4'],
        zero_division=0
    ))
    
    return kappa


def evaluate_fold(model_path, data_dir, labels_df, val_idx, args):
    """Evaluate a single fold."""
    print(f"\nEvaluating fold from: {model_path}")
    
    # Load model
    model = create_model(
        backbone=args.backbone,
        num_classes=args.num_classes,
        pretrained=False,
        device=args.device
    )
    
    checkpoint = torch.load(model_path, map_location=args.device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if 'best_score' in checkpoint:
        print(f"  Checkpoint best score: {checkpoint['best_score']:.4f}")
    
    # Create validation dataset
    val_df = labels_df.iloc[val_idx].copy()
    val_dataset = DRDataset(
        image_dir=data_dir,
        labels_df=val_df,
        transform=get_val_transforms(args.image_size),
        image_size=args.image_size
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    # Evaluate
    preds, labels, probs = evaluate_model(model, val_loader, args.device)
    
    return preds, labels, probs


def main():
    parser = argparse.ArgumentParser(description='Evaluate Model Performance')
    parser.add_argument('--data-dir', type=str, required=True,
                        help='Path to data directory')
    parser.add_argument('--train-dir', type=str, default=None,
                        help='Path to training directory (if using separate dirs)')
    parser.add_argument('--labels-file', type=str, default='./trainLabels.csv',
                        help='Path to labels file (for CV mode)')
    parser.add_argument('--test-file', type=str, default=None,
                        help='Path to test split CSV file (for Test mode)')
    parser.add_argument('--checkpoint-dir', type=str, default='./checkpoints',
                        help='Directory containing checkpoints')
    parser.add_argument('--backbone', type=str, default='resnet50',
                        help='Model backbone')
    parser.add_argument('--num-classes', type=int, default=5,
                        help='Number of classes')
    parser.add_argument('--num-folds', type=int, default=5,
                        help='Number of folds used in training')
    parser.add_argument('--image-size', type=int, default=224,
                        help='Image size')
    parser.add_argument('--batch-size', type=int, default=16,
                        help='Batch size')
    parser.add_argument('--num-workers', type=int, default=4,
                        help='Number of workers')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use')
    parser.add_argument('--output-dir', type=str, default='./evaluation',
                        help='Output directory')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed (must match training)')
    parser.add_argument('--eval-best-only', action='store_true',
                        help='Only evaluate best_model.pth (not per-fold)')
    parser.add_argument('--ensemble', action='store_true',
                        help='Use ensemble of all available fold models')
    
    args = parser.parse_args()
    
    # Setup
    set_seed(args.seed)
    checkpoint_dir = Path(args.checkpoint_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Determine data directory
    data_dir = Path(args.train_dir) if args.train_dir else Path(args.data_dir)
    
    print("="*60)
    print("MODEL EVALUATION")
    print("="*60)
    print(f"Data directory: {data_dir}")
    print(f"Checkpoint directory: {checkpoint_dir}")
    print(f"Output directory: {output_dir}")
    
    # Determine evaluation mode
    if args.test_file:
        print(f"Test file: {args.test_file}")
        print("Mode: Test Set Evaluation")
        
        labels_df = pd.read_csv(args.test_file)
        # Filter existing images
        labels_df = filter_existing_images(labels_df, data_dir)
        
        print(f"\nTotal test samples: {len(labels_df)}")
        print(f"Class distribution:\n{labels_df['level'].value_counts().sort_index()}")
        
        if args.ensemble:
            print("\n" + "="*60)
            print("ENSEMBLE EVALUATION")
            print("="*60)
            
            # Find all fold models
            fold_models = sorted(list(checkpoint_dir.glob('best_model_fold_*.pth')))
            if not fold_models:
                print("No fold models found (best_model_fold_*.pth)!")
                return
                
            print(f"Found {len(fold_models)} models for ensemble:")
            models = []
            for model_path in fold_models:
                print(f"  - {model_path.name}")
                model = create_model(
                    backbone=args.backbone,
                    num_classes=args.num_classes,
                    pretrained=False,
                    device=args.device
                )
                checkpoint = torch.load(model_path, map_location=args.device)
                model.load_state_dict(checkpoint['model_state_dict'])
                models.append(model)
            
            dataset = DRDataset(
                image_dir=data_dir,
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
            
            preds, labels, probs = evaluate_ensemble(models, dataloader, args.device)
            kappa = print_evaluation_metrics(labels, preds)
            
            plot_confusion_matrix(
                labels,
                preds,
                save_path=output_dir / 'confusion_matrix_ensemble_test.png'
            )
            
            results_df = pd.DataFrame({
                'image': labels_df['image'].values,
                'true_level': labels,
                'predicted_level': preds
            })
            results_df.to_csv(output_dir / 'predictions_ensemble_test.csv', index=False)
            
        # Evaluate best model on test set
        elif args.eval_best_only:
            best_model_path = checkpoint_dir / 'best_model.pth'
            if not best_model_path.exists():
                print(f"Error: {best_model_path} not found!")
                return
                
            print(f"\nEvaluating model: {best_model_path}")
            
            model = create_model(
                backbone=args.backbone,
                num_classes=args.num_classes,
                pretrained=False,
                device=args.device
            )
            
            checkpoint = torch.load(best_model_path, map_location=args.device)
            model.load_state_dict(checkpoint['model_state_dict'])
            print(f"Loaded model (best score: {checkpoint.get('best_score', 'N/A')})")
            
            dataset = DRDataset(
                image_dir=data_dir,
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
            
            preds, labels, probs = evaluate_model(model, dataloader, args.device)
            kappa = print_evaluation_metrics(labels, preds)
            
            plot_confusion_matrix(
                labels,
                preds,
                save_path=output_dir / 'confusion_matrix_test.png'
            )
            
            # Save results
            results_df = pd.DataFrame({
                'image': labels_df['image'].values,
                'true_level': labels,
                'predicted_level': preds
            })
            results_df.to_csv(output_dir / 'predictions_test.csv', index=False)
        
    else:
        print(f"Labels file: {args.labels_file}")
        print("Mode: Cross-Validation Evaluation")
        
        # Load labels
        labels_df = pd.read_csv(args.labels_file)
        labels_df = filter_existing_images(labels_df, data_dir)
        
        # Check if test split was used during training and exclude it
        test_split_file = Path('./outputs/test_split.csv')
        if test_split_file.exists():
            print("\nDetected test split from training. Using training subset only.")
            test_df = pd.read_csv(test_split_file)
            # Remove test samples
            labels_df = labels_df[~labels_df['image'].isin(test_df['image'])]
        
        print(f"\nTotal CV samples: {len(labels_df)}")
        print(f"Class distribution:\n{labels_df['level'].value_counts().sort_index()}")
        
        if args.eval_best_only:
            print("\n" + "="*60)
            print("EVALUATING BEST MODEL ON FULL CV SET")
            print("="*60)
            
            best_model = checkpoint_dir / 'best_model.pth'
            if not best_model.exists():
                print(f"Error: {best_model} not found!")
                return
            
            model = create_model(
                backbone=args.backbone,
                num_classes=args.num_classes,
                pretrained=False,
                device=args.device
            )
            
            checkpoint = torch.load(best_model, map_location=args.device)
            model.load_state_dict(checkpoint['model_state_dict'])
            print(f"Loaded best model (score: {checkpoint.get('best_score', 'N/A')})")
            
            dataset = DRDataset(
                image_dir=data_dir,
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
            
            preds, labels, probs = evaluate_model(model, dataloader, args.device)
            kappa = print_evaluation_metrics(labels, preds)
            
            plot_confusion_matrix(
                labels,
                preds,
                save_path=output_dir / 'confusion_matrix_best_cv.png'
            )
            
        else:
            # Evaluate per-fold
            print("\n" + "="*60)
            print("EVALUATING PER-FOLD MODELS")
            print("="*60)
            
            skf = StratifiedKFold(
                n_splits=args.num_folds,
                shuffle=True,
                random_state=args.seed
            )
            
            all_preds = []
            all_labels = []
            fold_scores = []
            
            for fold, (train_idx, val_idx) in enumerate(skf.split(labels_df, labels_df['level']), 1):
                # Find best checkpoint for this fold
                fold_checkpoint = None
                for epoch in range(10, 0, -1):
                    potential = checkpoint_dir / f'checkpoint_epoch_{epoch}.pth'
                    if potential.exists():
                        fold_checkpoint = potential
                        break
                
                if fold_checkpoint is None:
                    print(f"\nFold {fold}: No checkpoint found, skipping")
                    continue
                
                print(f"\n--- Fold {fold}/{args.num_folds} ---")
                preds, labels, probs = evaluate_fold(
                    fold_checkpoint,
                    data_dir,
                    labels_df,
                    val_idx,
                    args
                )
                
                fold_kappa = quadratic_weighted_kappa(labels, preds)
                fold_scores.append(fold_kappa)
                print(f"Fold {fold} QWK: {fold_kappa:.4f}")
                
                all_preds.extend(preds)
                all_labels.extend(labels)
            
            print("\n" + "="*60)
            print("OVERALL CV RESULTS")
            print("="*60)
            
            overall_kappa = print_evaluation_metrics(
                np.array(all_labels),
                np.array(all_preds)
            )
            
            print(f"\nPer-fold scores:")
            for i, score in enumerate(fold_scores, 1):
                print(f"  Fold {i}: {score:.4f}")
            print(f"\nMean QWK: {np.mean(fold_scores):.4f} ± {np.std(fold_scores):.4f}")
            
            plot_confusion_matrix(
                np.array(all_labels),
                np.array(all_preds),
                save_path=output_dir / 'confusion_matrix_cv.png'
            )
    
    print(f"\n✓ Evaluation complete! Results saved to {output_dir}")


if __name__ == '__main__':
    main()
