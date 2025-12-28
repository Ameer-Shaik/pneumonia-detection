import os
from pathlib import Path

 
# PROJECT PATHS
 

# Base directories
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw" / "COVID-19_Radiography_Dataset"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SPLITS_DIR = DATA_DIR / "splits"

# Model and results directories
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
LOGS_DIR = BASE_DIR / "logs"

# Create directories if they don't exist
for directory in [PROCESSED_DATA_DIR, SPLITS_DIR, MODELS_DIR, RESULTS_DIR, LOGS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

 
# DATASET CONFIGURATION
 

# Class names and mapping
CLASS_NAMES = ['COVID', 'Normal', 'Viral Pneumonia']
NUM_CLASSES = len(CLASS_NAMES)

CLASS_TO_IDX = {
    'COVID': 0,
    'Normal': 1,
    'Viral Pneumonia': 2
}

IDX_TO_CLASS = {v: k for k, v in CLASS_TO_IDX.items()}

# Dataset split ratios
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Verify ratios sum to 1.0
assert abs(TRAIN_RATIO + VAL_RATIO + TEST_RATIO - 1.0) < 1e-6, "Split ratios must sum to 1.0"

 
# IMAGE PREPROCESSING
 

# Image dimensions
IMG_SIZE = 224  # ViT typically uses 224x224
IMG_HEIGHT = IMG_SIZE
IMG_WIDTH = IMG_SIZE
IMG_CHANNELS = 3  # RGB

# ImageNet normalization (standard for pre-trained models)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Data augmentation parameters
AUGMENTATION_CONFIG = {
    'rotation_range': 15,
    'zoom_range': 0.1,
    'horizontal_flip': True,
    'vertical_flip': False,
    'brightness_range': [0.8, 1.2],
    'contrast_range': [0.8, 1.2],
}

 
# MODEL CONFIGURATION
 

# Vision Transformer model
MODEL_NAME = 'vit_base_patch16_224'  # From timm library
# Alternative models you can try:
# - 'vit_small_patch16_224'
# - 'vit_large_patch16_224'
# - 'vit_base_patch32_224'

PRETRAINED = True  # Use ImageNet pre-trained weights
DROPOUT_RATE = 0.1

 
# TRAINING CONFIGURATION
 

# Training hyperparameters
BATCH_SIZE = 32
NUM_EPOCHS = 50
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4

# Learning rate scheduler
LR_SCHEDULER = 'cosine'  # Options: 'cosine', 'step', 'plateau'
LR_WARMUP_EPOCHS = 5
LR_MIN = 1e-6

# Optimizer
OPTIMIZER = 'adamw'  # Options: 'adam', 'adamw', 'sgd'

# Early stopping
EARLY_STOPPING_PATIENCE = 10
EARLY_STOPPING_MIN_DELTA = 0.001

 
# DATA LOADING
 

NUM_WORKERS = 4  # Number of data loading workers
PIN_MEMORY = True  # Pin memory for faster GPU transfer
PERSISTENT_WORKERS = True  # Keep workers alive between epochs

 
# TRAINING SETTINGS
 

# Checkpoint saving
SAVE_BEST_ONLY = True
SAVE_CHECKPOINT_EVERY = 5  # Save checkpoint every N epochs

# Mixed precision training
USE_AMP = True  # Automatic Mixed Precision (faster training on modern GPUs)

# Gradient clipping
GRADIENT_CLIP_VALUE = 1.0

# Random seed for reproducibility
RANDOM_SEED = 42

# Device
DEVICE = 'cuda'  # Will be set dynamically in code: 'cuda', 'mps', or 'cpu'

 
# EVALUATION CONFIGURATION
 

# Metrics to track
METRICS = ['accuracy', 'precision', 'recall', 'f1_score', 'confusion_matrix']

# Test Time Augmentation
USE_TTA = False  # Test Time Augmentation
TTA_TRANSFORMS = 5  # Number of TTA transforms

 
# LOGGING AND VISUALIZATION
 

# Logging
LOG_INTERVAL = 10  # Log every N batches
SAVE_PLOTS = True

# TensorBoard
USE_TENSORBOARD = True
TENSORBOARD_LOG_DIR = LOGS_DIR / "tensorboard"

 
# CLASS WEIGHTS (for imbalanced datasets)
 

# Set to None to calculate automatically from data
# Or provide manual weights: [weight_covid, weight_normal, weight_pneumonia]
CLASS_WEIGHTS = None  # Will be calculated in data_loader.py

 
# ENSEMBLE SETTINGS (Optional - for advanced usage)
 

USE_ENSEMBLE = False
ENSEMBLE_MODELS = ['vit_base_patch16_224', 'vit_small_patch16_224']

 
# HELPER FUNCTIONS
 

def get_config_dict():
    """Return all configuration as a dictionary"""
    config = {
        'model': {
            'name': MODEL_NAME,
            'pretrained': PRETRAINED,
            'num_classes': NUM_CLASSES,
            'dropout': DROPOUT_RATE,
        },
        'data': {
            'img_size': IMG_SIZE,
            'batch_size': BATCH_SIZE,
            'num_workers': NUM_WORKERS,
            'train_ratio': TRAIN_RATIO,
            'val_ratio': VAL_RATIO,
            'test_ratio': TEST_RATIO,
        },
        'training': {
            'epochs': NUM_EPOCHS,
            'learning_rate': LEARNING_RATE,
            'weight_decay': WEIGHT_DECAY,
            'optimizer': OPTIMIZER,
            'scheduler': LR_SCHEDULER,
            'early_stopping_patience': EARLY_STOPPING_PATIENCE,
        },
        'augmentation': AUGMENTATION_CONFIG,
        'device': DEVICE,
        'random_seed': RANDOM_SEED,
    }
    return config


def print_config():
    """Print configuration in a readable format"""
    print("\n" + "="*70)
    print("PROJECT CONFIGURATION")
    print("="*70)
    
    print("\n📁 PATHS:")
    print(f"  Data Directory: {DATA_DIR}")
    print(f"  Models Directory: {MODELS_DIR}")
    print(f"  Results Directory: {RESULTS_DIR}")
    
    print("\n📊 DATASET:")
    print(f"  Classes: {CLASS_NAMES}")
    print(f"  Number of Classes: {NUM_CLASSES}")
    print(f"  Train/Val/Test Split: {TRAIN_RATIO}/{VAL_RATIO}/{TEST_RATIO}")
    
    print("\n🖼️ IMAGE PREPROCESSING:")
    print(f"  Image Size: {IMG_SIZE}x{IMG_SIZE}")
    print(f"  Normalization: ImageNet (mean={IMAGENET_MEAN}, std={IMAGENET_STD})")
    
    print("\n🤖 MODEL:")
    print(f"  Architecture: {MODEL_NAME}")
    print(f"  Pretrained: {PRETRAINED}")
    print(f"  Dropout Rate: {DROPOUT_RATE}")
    
    print("\n🎯 TRAINING:")
    print(f"  Batch Size: {BATCH_SIZE}")
    print(f"  Epochs: {NUM_EPOCHS}")
    print(f"  Learning Rate: {LEARNING_RATE}")
    print(f"  Optimizer: {OPTIMIZER}")
    print(f"  LR Scheduler: {LR_SCHEDULER}")
    print(f"  Early Stopping Patience: {EARLY_STOPPING_PATIENCE}")
    
    print("\n🔧 SYSTEM:")
    print(f"  Random Seed: {RANDOM_SEED}")
    print(f"  Mixed Precision: {USE_AMP}")
    print(f"  Num Workers: {NUM_WORKERS}")
    
    print("="*70 + "\n")


if __name__ == "__main__":
    print_config()