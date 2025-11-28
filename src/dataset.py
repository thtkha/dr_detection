"""
dataset.py - Data loading and preprocessing.

This module handles all data input operations including:
- Reading images from disk
- Applying transformations
- Creating PyTorch Dataset and DataLoader
- Supporting both single directory and separate train/test directories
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
    
    def __init__(self, image_dir, labels_df=None, transform=None, image_size=224, mode='train'):
        """
        Args:
            image_dir (str): Directory containing images
            labels_df (DataFrame, optional): DataFrame with columns ['image', 'level']
            transform (callable, optional): Albumentations transforms
            image_size (int): Size to resize images to
            mode (str): 'train' or 'test' - affects label handling
        """
        self.image_dir = Path(image_dir)
        self.transform = transform
        self.image_size = image_size
        self.mode = mode
        
        if labels_df is not None:
            self.labels_df = labels_df.reset_index(drop=True)
            self.image_files = None
        else:
            # For test mode without labels - get all image files
            self.labels_df = None
            self.image_files = self._get_image_files()
        
    def _get_image_files(self):
        """Get all image files in directory for test mode."""
        image_extensions = ['.jpg', '.jpeg', '.png']
        image_files = []
        
        for ext in image_extensions:
            image_files.extend(list(self.image_dir.glob(f'*{ext}')))
            image_files.extend(list(self.image_dir.glob(f'*{ext.upper()}')))
        
        return sorted(image_files)
    
    def __len__(self):
        if self.labels_df is not None:
            return len(self.labels_df)
        else:
            return len(self.image_files)
    
    def __getitem__(self, idx):
        """
        Returns:
            image (Tensor): Preprocessed image tensor
            label (int): DR severity level (0-4) or -1 for test mode
        """
        if self.labels_df is not None:
            # Training/validation mode with labels
            img_name = self.labels_df.iloc[idx]['image']
            label = self.labels_df.iloc[idx]['level']
            
            # Try different extensions
            img_path = None
            for ext in ['.jpeg', '.jpg', '.png']:
                potential_path = self.image_dir / f"{img_name}{ext}"
                if potential_path.exists():
                    img_path = potential_path
                    break
            
            if img_path is None:
                raise FileNotFoundError(f"Image not found: {img_name} in {self.image_dir}")
                
        else:
            # Test mode without labels
            img_path = self.image_files[idx]
            label = -1  # No label available
        
        # Read image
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
        # Check multiple extensions
        for ext in ['.jpeg', '.jpg', '.png']:
            img_path = image_dir / f"{img_name}{ext}"
            if img_path.exists():
                return True
        return False
    
    # Filter to only existing images
    mask = labels_df['image'].apply(image_exists)
    filtered_df = labels_df[mask].copy()
    
    missing_count = len(labels_df) - len(filtered_df)
    if missing_count > 0:
        print(f"  Warning: {missing_count} images from labels not found in {image_dir}")
        print(f"  Using {len(filtered_df)} available images")
    
    return filtered_df


def create_dataloaders_from_dirs(
    train_dir,
    test_dir=None,
    labels_file=None,
    train_idx=None,
    val_idx=None,
    batch_size=16,
    num_workers=4,
    image_size=224
):
    """
    Create dataloaders from separate train/test directories.
    
    Args:
        train_dir (str): Path to training images directory
        test_dir (str, optional): Path to test images directory
        labels_file (str, optional): Path to labels CSV (required for training)
        train_idx (array, optional): Indices for training split
        val_idx (array, optional): Indices for validation split
        batch_size (int): Batch size
        num_workers (int): Number of data loading workers
        image_size (int): Image size
        
    Returns:
        train_loader, val_loader, test_loader: PyTorch DataLoaders
    """
    loaders = []
    
    # Training and validation loaders
    if labels_file and train_idx is not None and val_idx is not None:
        # Read labels
        labels_df = pd.read_csv(labels_file)
        
        # Filter to only existing images in train directory
        labels_df = filter_existing_images(labels_df, train_dir)
        
        # Split into train and validation
        train_df = labels_df.iloc[train_idx].copy()
        val_df = labels_df.iloc[val_idx].copy()
        
        # Create datasets
        train_dataset = DRDataset(
            image_dir=train_dir,
            labels_df=train_df,
            transform=get_train_transforms(image_size),
            image_size=image_size,
            mode='train'
        )
        
        val_dataset = DRDataset(
            image_dir=train_dir,
            labels_df=val_df,
            transform=get_val_transforms(image_size),
            image_size=image_size,
            mode='train'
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
        
        loaders.extend([train_loader, val_loader])
    
    else:
        loaders.extend([None, None])
    
    # Test loader
    if test_dir and Path(test_dir).exists():
        test_dataset = DRDataset(
            image_dir=test_dir,
            labels_df=None,  # No labels for test
            transform=get_val_transforms(image_size),
            image_size=image_size,
            mode='test'
        )
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        )
        
        loaders.append(test_loader)
    else:
        loaders.append(None)
    
    return tuple(loaders)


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
    Create training and validation dataloaders (original function for backward compatibility).
    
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
    train_loader, val_loader, _ = create_dataloaders_from_dirs(
        train_dir=data_dir,
        test_dir=None,
        labels_file=labels_file,
        train_idx=train_idx,
        val_idx=val_idx,
        batch_size=batch_size,
        num_workers=num_workers,
        image_size=image_size
    )
    
    return train_loader, val_loader


if __name__ == '__main__':
    # Test dataset loading
    print("Testing dataset loading...")
    
    # Test with separate directories
    train_dir = '../train'
    test_dir = '../test'
    labels_file = '../trainLabels.csv'
    
    if Path(labels_file).exists():
        labels_df = pd.read_csv(labels_file)
        print(f"Total samples: {len(labels_df)}")
        print(f"Class distribution:\n{labels_df['level'].value_counts().sort_index()}")
        
        # Test train dataset
        train_dataset = DRDataset(
            image_dir=train_dir,
            labels_df=labels_df.head(10),
            transform=get_train_transforms(),
            image_size=224,
            mode='train'
        )
        print(f"Train dataset size: {len(train_dataset)}")
    
    # Test test dataset (no labels)
    if Path(test_dir).exists():
        test_dataset = DRDataset(
            image_dir=test_dir,
            labels_df=None,
            transform=get_val_transforms(),
            image_size=224,
            mode='test'
        )
        print(f"Test dataset size: {len(test_dataset)}")
