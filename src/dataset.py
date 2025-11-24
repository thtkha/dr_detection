"""
dataset.py - Data loading and preprocessing.

This module handles all data input operations including:
- Reading images from disk
- Applying transformations
- Creating PyTorch Dataset and DataLoader
"""

import os
from pathlib import Path
from PIL import Image
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2


class DRDataset(Dataset):
    """Diabetic Retinopathy Dataset."""
    
    def __init__(self, image_dir, labels_df, transform=None, image_size=224):
        """
        Args:
            image_dir (str): Directory containing images
            labels_df (DataFrame): DataFrame with columns ['image', 'level']
            transform (callable, optional): Albumentations transforms
            image_size (int): Size to resize images to
        """
        self.image_dir = Path(image_dir)
        self.labels_df = labels_df.reset_index(drop=True)
        self.transform = transform
        self.image_size = image_size
        
    def __len__(self):
        return len(self.labels_df)
    
    def __getitem__(self, idx):
        """
        Returns:
            image (Tensor): Preprocessed image tensor
            label (int): DR severity level (0-4)
        """
        # Get image name and label
        img_name = self.labels_df.iloc[idx]['image']
        label = self.labels_df.iloc[idx]['level']
        
        # Read image
        img_path = self.image_dir / f"{img_name}.jpeg"
        image = cv2.imread(str(img_path))
        
        # Check if image was loaded successfully
        if image is None:
            raise FileNotFoundError(f"Image not found or cannot be read: {img_path}")
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Apply transforms
        if self.transform:
            augmented = self.transform(image=image)
            image = augmented['image']
        
        return image, label


def get_train_transforms(image_size=224):
    """Get training data augmentation transforms."""
    return A.Compose([
        A.Resize(image_size, image_size),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.Rotate(limit=15, p=0.5),
        A.RandomBrightnessContrast(p=0.5),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
        ToTensorV2(),
    ])


def get_val_transforms(image_size=224):
    """Get validation/test transforms (no augmentation)."""
    return A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
        ToTensorV2(),
    ])


def filter_existing_images(labels_df, image_dir):
    """Filter labels to only include images that exist."""
    image_dir = Path(image_dir)
    
    def image_exists(img_name):
        img_path = image_dir / f"{img_name}.jpeg"
        return img_path.exists()
    
    # Filter to only existing images
    mask = labels_df['image'].apply(image_exists)
    filtered_df = labels_df[mask].copy()
    
    missing_count = len(labels_df) - len(filtered_df)
    if missing_count > 0:
        print(f"  Warning: {missing_count} images from labels not found in {image_dir}")
        print(f"  Using {len(filtered_df)} available images")
    
    return filtered_df


def create_dataloaders(
    data_dir,
    labels_file,
    train_idx,
    val_idx,
    batch_size=16,
    num_workers=4,
    image_size=224
):
    """
    Create training and validation dataloaders.
    
    Args:
        data_dir (str): Path to image directory
        labels_file (str): Path to labels CSV
        train_idx (array): Indices for training
        val_idx (array): Indices for validation
        batch_size (int): Batch size
        num_workers (int): Number of data loading workers
        image_size (int): Image size
        
    Returns:
        train_loader, val_loader: PyTorch DataLoaders
    """
    # Read labels
    labels_df = pd.read_csv(labels_file)
    
    # Filter to only existing images
    labels_df = filter_existing_images(labels_df, data_dir)
    
    # Split into train and validation
    train_df = labels_df.iloc[train_idx].copy()
    val_df = labels_df.iloc[val_idx].copy()
    
    # Create datasets
    train_dataset = DRDataset(
        image_dir=data_dir,
        labels_df=train_df,
        transform=get_train_transforms(image_size),
        image_size=image_size
    )
    
    val_dataset = DRDataset(
        image_dir=data_dir,
        labels_df=val_df,
        transform=get_val_transforms(image_size),
        image_size=image_size
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader


if __name__ == '__main__':
    # Test dataset loading
    print("Testing dataset loading...")
    
    labels_df = pd.read_csv('../trainLabels.csv')
    print(f"Total samples: {len(labels_df)}")
    print(f"Class distribution:\n{labels_df['level'].value_counts().sort_index()}")
    
    # Create a small dataset for testing
    dataset = DRDataset(
        image_dir='../sample',
        labels_df=labels_df.head(10),
        transform=get_train_transforms(),
        image_size=224
    )
    
    print(f"\nDataset size: {len(dataset)}")
    
    # Test loading one sample
    image, label = dataset[0]
    print(f"Image shape: {image.shape}")
    print(f"Label: {label}")
