"""
Image Preprocessing Module
Handles all image transformations, augmentation, and normalization
"""

import cv2
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
import torch
from torchvision import transforms
from PIL import Image

import sys
sys.path.append('..')
from src.config import *


class ImagePreprocessor:
    """
    Image preprocessing pipeline for chest X-ray images
    """
    
    def __init__(self, img_size=IMG_SIZE, mode='train'):
        """
        Initialize preprocessor
        
        Args:
            img_size (int): Target image size
            mode (str): 'train', 'val', or 'test'
        """
        self.img_size = img_size
        self.mode = mode
        
        # Create transforms based on mode
        if mode == 'train':
            self.transform = self.get_train_transforms()
        else:
            self.transform = self.get_val_transforms()
    
    def get_train_transforms(self):
        """
        Get augmentation transforms for training
        Includes heavy augmentation for better generalization
        """
        return A.Compose([
            # Resize
            A.Resize(height=self.img_size, width=self.img_size),
            
            # Geometric transformations
            A.HorizontalFlip(p=0.5),
            A.Rotate(limit=15, p=0.5),
            A.ShiftScaleRotate(
                shift_limit=0.1,
                scale_limit=0.1,
                rotate_limit=15,
                p=0.5
            ),
            
            # Optical distortions (mild - important for medical images)
            A.OneOf([
                A.OpticalDistortion(distort_limit=0.05, p=1.0),
                A.GridDistortion(num_steps=5, distort_limit=0.05, p=1.0),
            ], p=0.3),
            
            # Brightness and contrast adjustments
            A.RandomBrightnessContrast(
                brightness_limit=0.2,
                contrast_limit=0.2,
                p=0.5
            ),
            
            # Gamma correction
            A.RandomGamma(gamma_limit=(80, 120), p=0.3),
            
            # Gaussian noise (mild)
            A.GaussNoise(var_limit=(10.0, 50.0), p=0.2),
            
            # Gaussian blur
            A.GaussianBlur(blur_limit=(3, 5), p=0.2),
            
            # CLAHE (Contrast Limited Adaptive Histogram Equalization)
            # Very useful for chest X-rays
            A.CLAHE(clip_limit=2.0, p=0.3),
            
            # Normalization with ImageNet stats
            A.Normalize(
                mean=IMAGENET_MEAN,
                std=IMAGENET_STD,
                max_pixel_value=255.0
            ),
            
            # Convert to PyTorch tensor
            ToTensorV2()
        ])
    
    def get_val_transforms(self):
        """
        Get transforms for validation/testing
        Only resize and normalize, no augmentation
        """
        return A.Compose([
            A.Resize(height=self.img_size, width=self.img_size),
            A.Normalize(
                mean=IMAGENET_MEAN,
                std=IMAGENET_STD,
                max_pixel_value=255.0
            ),
            ToTensorV2()
        ])
    
    def __call__(self, image):
        """
        Apply transforms to image
        
        Args:
            image (np.array or PIL.Image): Input image
            
        Returns:
            torch.Tensor: Transformed image
        """
        # Convert to numpy array if PIL Image
        if isinstance(image, Image.Image):
            image = np.array(image)
        
        # Ensure image is RGB
        if len(image.shape) == 2:  # Grayscale
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif image.shape[2] == 4:  # RGBA
            image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
        
        # Apply transforms
        transformed = self.transform(image=image)
        return transformed['image']


class MedicalImagePreprocessor:
    """
    Specialized preprocessing for medical X-ray images
    Includes histogram equalization and edge enhancement
    """
    
    def __init__(self, img_size=IMG_SIZE, mode='train', enhance=True):
        """
        Initialize medical image preprocessor
        
        Args:
            img_size (int): Target image size
            mode (str): 'train', 'val', or 'test'
            enhance (bool): Apply medical image enhancements
        """
        self.img_size = img_size
        self.mode = mode
        self.enhance = enhance
        self.base_preprocessor = ImagePreprocessor(img_size, mode)
    
    def preprocess_medical_image(self, image):
        """
        Apply medical image specific preprocessing
        
        Args:
            image (np.array): Input image
            
        Returns:
            np.array: Enhanced image
        """
        if not self.enhance:
            return image
        
        # Convert to grayscale for processing
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        
        # Convert back to RGB
        enhanced = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)
        
        return enhanced
    
    def __call__(self, image):
        """
        Apply full preprocessing pipeline
        
        Args:
            image (np.array or PIL.Image): Input image
            
        Returns:
            torch.Tensor: Preprocessed image
        """
        # Convert to numpy if needed
        if isinstance(image, Image.Image):
            image = np.array(image)
        
        # Apply medical enhancements
        if self.enhance:
            image = self.preprocess_medical_image(image)
        
        # Apply standard transforms
        return self.base_preprocessor(image)


def denormalize_image(tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD):
    """
    Denormalize image tensor for visualization
    
    Args:
        tensor (torch.Tensor): Normalized image tensor (C, H, W)
        mean (list): Mean used for normalization
        std (list): Std used for normalization
        
    Returns:
        np.array: Denormalized image (H, W, C)
    """
    # Clone tensor to avoid modifying original
    tensor = tensor.clone()
    
    # Denormalize
    for t, m, s in zip(tensor, mean, std):
        t.mul_(s).add_(m)
    
    # Convert to numpy and transpose
    image = tensor.numpy().transpose(1, 2, 0)
    
    # Clip to [0, 1] range
    image = np.clip(image, 0, 1)
    
    return image


def visualize_augmentations(image_path, num_augmentations=9):
    """
    Visualize different augmentations on a single image
    
    Args:
        image_path (str): Path to image
        num_augmentations (int): Number of augmented versions to show
    """
    import matplotlib.pyplot as plt
    
    # Load image
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Create preprocessor
    preprocessor = ImagePreprocessor(mode='train')
    
    # Create grid
    rows = int(np.sqrt(num_augmentations + 1))
    cols = int(np.ceil((num_augmentations + 1) / rows))
    
    fig, axes = plt.subplots(rows, cols, figsize=(15, 15))
    axes = axes.flatten()
    
    # Show original
    axes[0].imshow(cv2.resize(image, (IMG_SIZE, IMG_SIZE)))
    axes[0].set_title('Original', fontweight='bold')
    axes[0].axis('off')
    
    # Show augmented versions
    for i in range(1, num_augmentations + 1):
        augmented = preprocessor(image)
        augmented = denormalize_image(augmented)
        
        axes[i].imshow(augmented)
        axes[i].set_title(f'Augmented {i}', fontweight='bold')
        axes[i].axis('off')
    
    # Hide extra subplots
    for i in range(num_augmentations + 1, len(axes)):
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.show()


def test_preprocessing():
    """Test preprocessing pipeline"""
    print("Testing preprocessing pipeline...")
    
    # Create dummy image
    dummy_image = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
    
    # Test train transforms
    print("\n1. Testing train transforms...")
    train_preprocessor = ImagePreprocessor(mode='train')
    train_output = train_preprocessor(dummy_image)
    print(f"   Input shape: {dummy_image.shape}")
    print(f"   Output shape: {train_output.shape}")
    print(f"   Output dtype: {train_output.dtype}")
    print(f"   Output range: [{train_output.min():.3f}, {train_output.max():.3f}]")
    
    # Test val transforms
    print("\n2. Testing validation transforms...")
    val_preprocessor = ImagePreprocessor(mode='val')
    val_output = val_preprocessor(dummy_image)
    print(f"   Input shape: {dummy_image.shape}")
    print(f"   Output shape: {val_output.shape}")
    print(f"   Output dtype: {val_output.dtype}")
    print(f"   Output range: [{val_output.min():.3f}, {val_output.max():.3f}]")
    
    # Test medical preprocessor
    print("\n3. Testing medical image preprocessor...")
    medical_preprocessor = MedicalImagePreprocessor(mode='train', enhance=True)
    medical_output = medical_preprocessor(dummy_image)
    print(f"   Input shape: {dummy_image.shape}")
    print(f"   Output shape: {medical_output.shape}")
    print(f"   Output dtype: {medical_output.dtype}")
    
    print("\n✅ All preprocessing tests passed!")


if __name__ == "__main__":
    test_preprocessing()