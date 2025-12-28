"""
Custom PyTorch Dataset for Chest X-Ray Images
Handles data loading, preprocessing, and batching
"""

import os
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from collections import Counter
import json

import sys
sys.path.append('..')
from src.config import *
from src.preprocessing import ImagePreprocessor, MedicalImagePreprocessor


class ChestXRayDataset(Dataset):
    """
    Custom Dataset for Chest X-Ray Images
    """
    
    def __init__(self, image_paths, labels, transform=None, mode='train'):
        """
        Initialize dataset
        
        Args:
            image_paths (list): List of image file paths
            labels (list): List of labels (0, 1, 2)
            transform (callable): Transform to apply to images
            mode (str): 'train', 'val', or 'test'
        """
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        self.mode = mode
        
        # Create default transform if none provided
        if self.transform is None:
            self.transform = ImagePreprocessor(img_size=IMG_SIZE, mode=mode)
        
        print(f"✅ {mode.upper()} Dataset initialized with {len(self.image_paths)} images")
    
    def __len__(self):
        """Return dataset size"""
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        """
        Get item at index
        
        Args:
            idx (int): Index
            
        Returns:
            tuple: (image, label)
        """
        # Load image
        img_path = self.image_paths[idx]
        image = cv2.imread(str(img_path))
        
        if image is None:
            raise ValueError(f"Failed to load image: {img_path}")
        
        # Convert BGR to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        # Get label
        label = self.labels[idx]
        
        return image, label


def create_data_splits(data_dir=RAW_DATA_DIR, save_splits=True):
    """
    Create train/val/test splits from dataset
    
    Args:
        data_dir (Path): Path to dataset directory
        save_splits (bool): Save splits to CSV files
        
    Returns:
        tuple: (train_paths, val_paths, test_paths, train_labels, val_labels, test_labels)
    """
    print("\n" + "="*70)
    print("CREATING DATA SPLITS")
    print("="*70)
    
    all_image_paths = []
    all_labels = []
    
    # Collect all images
    for class_name, class_idx in CLASS_TO_IDX.items():
        class_dir = data_dir / class_name / 'images'
        
        if not class_dir.exists():
            print(f"⚠️ Warning: {class_dir} not found!")
            continue
        
        # Get all image files
        image_files = list(class_dir.glob('*.png')) + list(class_dir.glob('*.jpg'))
        
        print(f"\n📁 {class_name}:")
        print(f"   Found {len(image_files)} images")
        
        # Add to lists
        all_image_paths.extend(image_files)
        all_labels.extend([class_idx] * len(image_files))
    
    # Convert to numpy arrays
    all_image_paths = np.array(all_image_paths)
    all_labels = np.array(all_labels)
    
    print(f"\n📊 Total images: {len(all_image_paths)}")
    print(f"   Class distribution: {Counter(all_labels)}")
    
    # First split: train+val vs test
    train_val_paths, test_paths, train_val_labels, test_labels = train_test_split(
        all_image_paths,
        all_labels,
        test_size=TEST_RATIO,
        stratify=all_labels,
        random_state=RANDOM_SEED
    )
    
    # Second split: train vs val
    val_size = VAL_RATIO / (TRAIN_RATIO + VAL_RATIO)
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        train_val_paths,
        train_val_labels,
        test_size=val_size,
        stratify=train_val_labels,
        random_state=RANDOM_SEED
    )
    
    # Print split statistics
    print("\n" + "-"*70)
    print("SPLIT STATISTICS")
    print("-"*70)
    
    print(f"\n📚 TRAIN SET:")
    print(f"   Total: {len(train_paths)} images ({len(train_paths)/len(all_image_paths)*100:.1f}%)")
    print(f"   Class distribution: {Counter(train_labels)}")
    
    print(f"\n📊 VALIDATION SET:")
    print(f"   Total: {len(val_paths)} images ({len(val_paths)/len(all_image_paths)*100:.1f}%)")
    print(f"   Class distribution: {Counter(val_labels)}")
    
    print(f"\n🧪 TEST SET:")
    print(f"   Total: {len(test_paths)} images ({len(test_paths)/len(all_image_paths)*100:.1f}%)")
    print(f"   Class distribution: {Counter(test_labels)}")
    
    # Save splits to CSV
    if save_splits:
        print("\n💾 Saving splits to CSV files...")
        
        # Create DataFrames
        train_df = pd.DataFrame({
            'image_path': [str(p) for p in train_paths],
            'label': train_labels,
            'class_name': [IDX_TO_CLASS[l] for l in train_labels]
        })
        
        val_df = pd.DataFrame({
            'image_path': [str(p) for p in val_paths],
            'label': val_labels,
            'class_name': [IDX_TO_CLASS[l] for l in val_labels]
        })
        
        test_df = pd.DataFrame({
            'image_path': [str(p) for p in test_paths],
            'label': test_labels,
            'class_name': [IDX_TO_CLASS[l] for l in test_labels]
        })
        
        # Save to CSV
        train_df.to_csv(SPLITS_DIR / 'train.csv', index=False)
        val_df.to_csv(SPLITS_DIR / 'val.csv', index=False)
        test_df.to_csv(SPLITS_DIR / 'test.csv', index=False)
        
        print(f"   ✅ Saved to {SPLITS_DIR}")
    
    print("="*70 + "\n")
    
    return train_paths, val_paths, test_paths, train_labels, val_labels, test_labels


def load_data_splits(splits_dir=SPLITS_DIR):
    """
    Load pre-saved data splits from CSV files
    
    Args:
        splits_dir (Path): Directory containing split CSV files
        
    Returns:
        tuple: (train_paths, val_paths, test_paths, train_labels, val_labels, test_labels)
    """
    print(f"📂 Loading data splits from {splits_dir}...")
    
    # Load CSVs
    train_df = pd.read_csv(splits_dir / 'train.csv')
    val_df = pd.read_csv(splits_dir / 'val.csv')
    test_df = pd.read_csv(splits_dir / 'test.csv')
    
    # Extract paths and labels
    train_paths = train_df['image_path'].values
    train_labels = train_df['label'].values
    
    val_paths = val_df['image_path'].values
    val_labels = val_df['label'].values
    
    test_paths = test_df['image_path'].values
    test_labels = test_df['label'].values
    
    print(f"✅ Loaded {len(train_paths)} train, {len(val_paths)} val, {len(test_paths)} test images")
    
    return train_paths, val_paths, test_paths, train_labels, val_labels, test_labels


def calculate_class_weights(labels):
    """
    Calculate class weights for imbalanced datasets
    
    Args:
        labels (array): Training labels
        
    Returns:
        torch.Tensor: Class weights
    """
    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(labels),
        y=labels
    )
    
    class_weights = torch.FloatTensor(class_weights)
    
    print("\n⚖️ Class Weights:")
    for idx, weight in enumerate(class_weights):
        print(f"   {IDX_TO_CLASS[idx]}: {weight:.4f}")
    
    return class_weights


def create_dataloaders(train_paths=None, val_paths=None, test_paths=None,
                       train_labels=None, val_labels=None, test_labels=None,
                       batch_size=BATCH_SIZE, num_workers=NUM_WORKERS,
                       load_from_csv=False):
    """
    Create PyTorch DataLoaders for train/val/test sets
    
    Args:
        train_paths, val_paths, test_paths: Image paths
        train_labels, val_labels, test_labels: Labels
        batch_size (int): Batch size
        num_workers (int): Number of data loading workers
        load_from_csv (bool): Load splits from saved CSV files
        
    Returns:
        tuple: (train_loader, val_loader, test_loader, class_weights)
    """
    print("\n" + "="*70)
    print("CREATING DATALOADERS")
    print("="*70)
    
    # Load or create splits
    if load_from_csv:
        train_paths, val_paths, test_paths, train_labels, val_labels, test_labels = load_data_splits()
    elif train_paths is None:
        train_paths, val_paths, test_paths, train_labels, val_labels, test_labels = create_data_splits()
    
    # Create transforms
    train_transform = ImagePreprocessor(img_size=IMG_SIZE, mode='train')
    val_transform = ImagePreprocessor(img_size=IMG_SIZE, mode='val')
    test_transform = ImagePreprocessor(img_size=IMG_SIZE, mode='test')
    
    # Create datasets
    train_dataset = ChestXRayDataset(train_paths, train_labels, train_transform, mode='train')
    val_dataset = ChestXRayDataset(val_paths, val_labels, val_transform, mode='val')
    test_dataset = ChestXRayDataset(test_paths, test_labels, test_transform, mode='test')
    
    # Calculate class weights
    class_weights = calculate_class_weights(train_labels)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=PIN_MEMORY,
        persistent_workers=PERSISTENT_WORKERS if num_workers > 0 else False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=PIN_MEMORY,
        persistent_workers=PERSISTENT_WORKERS if num_workers > 0 else False
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=PIN_MEMORY,
        persistent_workers=PERSISTENT_WORKERS if num_workers > 0 else False
    )
    
    print(f"\n✅ DataLoaders created successfully!")
    print(f"   Batch size: {batch_size}")
    print(f"   Train batches: {len(train_loader)}")
    print(f"   Val batches: {len(val_loader)}")
    print(f"   Test batches: {len(test_loader)}")
    print("="*70 + "\n")
    
    return train_loader, val_loader, test_loader, class_weights


def visualize_batch(dataloader, num_images=8, denormalize=True):
    """
    Visualize a batch of images from dataloader
    
    Args:
        dataloader (DataLoader): DataLoader to visualize
        num_images (int): Number of images to show
        denormalize (bool): Denormalize images for display
    """
    import matplotlib.pyplot as plt
    from src.preprocessing import denormalize_image
    
    # Get one batch
    images, labels = next(iter(dataloader))
    
    # Select images
    num_images = min(num_images, len(images))
    
    # Create grid
    rows = 2
    cols = num_images // rows
    
    fig, axes = plt.subplots(rows, cols, figsize=(15, 6))
    axes = axes.flatten()
    
    for i in range(num_images):
        img = images[i]
        label = labels[i].item()
        
        # Denormalize if needed
        if denormalize:
            img = denormalize_image(img)
        else:
            img = img.numpy().transpose(1, 2, 0)
        
        axes[i].imshow(img)
        axes[i].set_title(f'{IDX_TO_CLASS[label]}', fontweight='bold')
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # Test data loading
    print("Testing data loading pipeline...")
    
    # Create splits and dataloaders
    train_loader, val_loader, test_loader, class_weights = create_dataloaders()
    
    # Visualize a batch
    print("\nVisualizing training batch...")
    visualize_batch(train_loader, num_images=8)