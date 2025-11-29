"""
args.py - Command-line arguments and hyperparameters configuration.

This module defines all the arguments needed to configure the training pipeline.
"""

import argparse
from pathlib import Path


def get_args():
    """Parse and return command-line arguments."""
    parser = argparse.ArgumentParser(
        description='Diabetic Retinopathy Detection Training'
    )
    
    # Data arguments
    parser.add_argument(
        '--data-dir',
        type=str,
        default='dataset_3500',
        help='Path to data directory containing images (for single directory mode)'
    )
    parser.add_argument(
        '--train-dir',
        type=str,
        default=None,
        help='Path to training images directory (for separate train/test mode)'
    )
    parser.add_argument(
        '--test-dir',
        type=str,
        default=None,
        help='Path to test images directory (for separate train/test mode)'
    )
    parser.add_argument(
        '--labels-file',
        type=str,
        default='./trainLabels.csv',
        help='Path to training labels CSV file'
    )
    parser.add_argument(
        '--image-size',
        type=int,
        default=300,
        help='Size to resize images to (default: 300)'
    )
    
    # Model arguments
    parser.add_argument(
        '--backbone',
        type=str,
        default='efficientnet_b3',
        choices=['resnet50', 'resnet101', 'efficientnet_b0', 'efficientnet_b3', 'efficientnet_b4'],
        help='Model backbone architecture'
    )
    parser.add_argument(
        '--pretrained',
        action='store_true',
        default=True,
        help='Use pretrained weights'
    )
    parser.add_argument(
        '--num-classes',
        type=int,
        default=5,
        help='Number of classes (default: 5 for DR levels 0-4)'
    )
    
    # Training arguments
    parser.add_argument(
        '--epochs',
        type=int,
        default=100,
        help='Number of training epochs'
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=8,
        help='Batch size for training'
    )
    parser.add_argument(
        '--learning-rate',
        type=float,
        default=0.001,
        help='Initial learning rate'
    )
    parser.add_argument(
        '--weight-decay',
        type=float,
        default=1e-4,
        help='Weight decay for optimizer'
    )
    parser.add_argument(
        '--num-workers',
        type=int,
        default=4,
        help='Number of data loading workers'
    )
    
    # Cross-validation arguments
    parser.add_argument(
        '--num-folds',
        type=int,
        default=5,
        help='Number of folds for cross-validation'
    )
    parser.add_argument(
        '--test-split-ratio',
        type=float,
        default=0.2,
        help='Ratio of data to hold out for final test (0.0 = no split, use folders as-is)'
    )
    parser.add_argument(
        '--fold',
        type=int,
        default=None,
        help='Specific fold to train (None means train all folds)'
    )
    
    # Output arguments
    parser.add_argument(
        '--output-dir',
        type=str,
        default='./outputs',
        help='Directory to save outputs'
    )
    parser.add_argument(
        '--checkpoint-dir',
        type=str,
        default='./checkpoints',
        help='Directory to save model checkpoints'
    )
    parser.add_argument(
        '--log-interval',
        type=int,
        default=10,
        help='How often to log training progress'
    )
    
    # Other arguments
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for reproducibility'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cuda',
        choices=['cuda', 'cpu'],
        help='Device to use for training'
    )
    parser.add_argument(
        '--resume',
        type=str,
        default=None,
        help='Path to checkpoint to resume training from'
    )
    
    args = parser.parse_args()
    
    # Convert paths to Path objects
    args.data_dir = Path(args.data_dir) if args.data_dir else None
    args.train_dir = Path(args.train_dir) if args.train_dir else None
    args.test_dir = Path(args.test_dir) if args.test_dir else None
    args.labels_file = Path(args.labels_file)
    args.output_dir = Path(args.output_dir)
    args.checkpoint_dir = Path(args.checkpoint_dir)
    
    # Create output directories
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    return args


if __name__ == '__main__':
    # Test argument parsing
    args = get_args()
    print("Configuration:")
    for arg, value in vars(args).items():
        print(f"  {arg}: {value}")
