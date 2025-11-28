"""
main.py - Main orchestration script.

This is the entry point for training. It handles:
- Data loading
- Cross-validation setup
- Training execution
"""

import sys
from pathlib import Path
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from args import get_args
from utils import set_seed
from model import create_model
from dataset import create_dataloaders, create_dataloaders_from_dirs
from trainer import Trainer


def main():
    """Main training pipeline."""
    # Parse arguments
    args = get_args()
    
    # Set random seed
    set_seed(args.seed)
    
    # Determine data loading mode
    if args.train_dir:
        data_mode = "separate_dirs"
        train_dir = args.train_dir
        test_dir = args.test_dir
        print(f"  Train directory: {train_dir}")
        if test_dir:
            print(f"  Test directory: {test_dir}")
    else:
        data_mode = "single_dir"
        train_dir = args.data_dir
        test_dir = None
    
    # Print configuration
    print("="*60)
    print("DIABETIC RETINOPATHY DETECTION - TRAINING")
    print("="*60)
    print(f"\nConfiguration:")
    print(f"  Data mode: {data_mode}")
    if data_mode == "single_dir":
        print(f"  Data directory: {args.data_dir}")
    else:
        print(f"  Train directory: {train_dir}")
        if test_dir:
            print(f"  Test directory: {test_dir}")
    print(f"  Labels file: {args.labels_file}")
    print(f"  Backbone: {args.backbone}")
    print(f"  Image size: {args.image_size}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Learning rate: {args.learning_rate}")
    print(f"  Number of folds: {args.num_folds}")
    print(f"  Device: {args.device}")
    print("="*60)
    
    # Load labels
    print(f"\nLoading data from {args.labels_file}...")
    labels_df = pd.read_csv(args.labels_file)
    print(f"Total samples in CSV: {len(labels_df)}")
    
    # Filter to only existing images
    from dataset import filter_existing_images
    labels_df = filter_existing_images(labels_df, train_dir)
    
    # Add this: Optional train/test split
    if args.test_split_ratio and args.test_split_ratio > 0:
        train_df, test_df = train_test_split(
            labels_df, 
            test_size=args.test_split_ratio,
            random_state=args.seed,
            stratify=labels_df['level']  # <-- This ensures proportional splitting
        )
        print(f"Split data: {len(train_df)} train, {len(test_df)} test")
        
        # Save test set for later evaluation
        test_df.to_csv(args.output_dir / 'test_split.csv', index=False)
        
        # Use only training portion for cross-validation
        labels_df = train_df
    
    print(f"\nClass distribution:")
    print(labels_df['level'].value_counts().sort_index())
    
    # Setup cross-validation
    skf = StratifiedKFold(  # <-- Cross-validation is also stratified
        n_splits=args.num_folds,  # Default: 5 folds
        shuffle=True,
        random_state=args.seed
    )
    
    fold_scores = []
    
    # Train each fold
    for fold, (train_idx, val_idx) in enumerate(skf.split(labels_df, labels_df['level']), 1):
        # This splits the TRAINING data into train/validation for each fold
        # No separate test holdout
        
        # Skip if specific fold is specified
        if args.fold is not None and fold != args.fold:
            continue
        
        print("\n" + "="*60)
        print(f"FOLD {fold}/{args.num_folds}")
        print("="*60)
        print(f"Train samples: {len(train_idx)}")
        print(f"Val samples: {len(val_idx)}")
        
        # Create dataloaders based on mode
        if data_mode == "separate_dirs":
            train_loader, val_loader, _ = create_dataloaders_from_dirs(
                train_dir=train_dir,
                test_dir=None,  # We don't need test loader for training
                labels_file=args.labels_file,
                train_idx=train_idx,
                val_idx=val_idx,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                image_size=args.image_size
            )
        else:
            train_loader, val_loader = create_dataloaders(
                data_dir=args.data_dir,
                labels_file=args.labels_file,
                train_idx=train_idx,
                val_idx=val_idx,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                image_size=args.image_size
            )
        
        # Create model
        model = create_model(
            backbone=args.backbone,
            num_classes=args.num_classes,
            pretrained=args.pretrained,
            device=args.device
        )
        
        # Create trainer
        trainer = Trainer(model, train_loader, val_loader, args)
        
        # Train
        best_score = trainer.fit()
        fold_scores.append(best_score)
        
        print(f"\nFold {fold} complete. Best QWK: {best_score:.4f}")
        
        # If training only one fold, break
        if args.fold is not None:
            break
    
    # Print overall results
    if len(fold_scores) > 1:
        print("\n" + "="*60)
        print("CROSS-VALIDATION RESULTS")
        print("="*60)
        for i, score in enumerate(fold_scores, 1):
            print(f"Fold {i}: {score:.4f}")
        print(f"\nMean QWK: {sum(fold_scores)/len(fold_scores):.4f}")
        print(f"Std QWK: {pd.Series(fold_scores).std():.4f}")
        print("="*60)
    
    print("\nTraining complete! 🎉")


if __name__ == '__main__':
    main()
