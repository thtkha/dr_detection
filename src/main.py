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
    
    # Set random seed - This ensures reproducibility
    set_seed(args.seed)  # Default: 42
    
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
    
    # Stratified split with fixed seed
    if args.test_split_ratio and args.test_split_ratio > 0:
        train_df, test_df = train_test_split(
            labels_df, 
            test_size=args.test_split_ratio,
            random_state=args.seed,  # Fixed seed here too!
            stratify=labels_df['level']
        )
        # Save test set for reproducibility
        test_df.to_csv(args.output_dir / 'test_split.csv', index=False)
        labels_df = train_df
    
    print(f"\nClass distribution:")
    print(labels_df['level'].value_counts().sort_index())
    
    # Cross-validation also uses fixed seed
    skf = StratifiedKFold(
        n_splits=args.num_folds,
        shuffle=True,
        random_state=args.seed  # And here!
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
        
        # Auto-resume logic: Find latest checkpoint for this fold
        fold_resume_path = None
        if not args.resume:  # Only auto-resume if user didn't specify a specific checkpoint
            checkpoint_dir = Path(args.checkpoint_dir)
            # Look for checkpoints like checkpoint_fold_1_epoch_100.pth
            fold_checkpoints = list(checkpoint_dir.glob(f'checkpoint_fold_{fold}_epoch_*.pth'))
            if fold_checkpoints:
                # Sort by epoch number
                # Extract epoch number from filename: ...epoch_100.pth
                def get_epoch(p):
                    try:
                        return int(p.stem.split('_epoch_')[1])
                    except (IndexError, ValueError):
                        return 0
                
                latest_ckpt = max(fold_checkpoints, key=get_epoch)
                print(f"  Auto-resuming fold {fold} from: {latest_ckpt}")
                fold_resume_path = str(latest_ckpt)
        
        # Create trainer
        # We pass the fold-specific resume path via a new argument to avoid modifying global args
        trainer = Trainer(model, train_loader, val_loader, args, fold=fold, resume_path=fold_resume_path)
        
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
