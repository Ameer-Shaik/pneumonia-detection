"""
Vision Transformer Model for Pneumonia Detection
Implements ViT architecture using timm library
"""

import torch
import torch.nn as nn
import timm
from typing import Optional

import sys
sys.path.append('..')
from src.config import *


class VisionTransformerClassifier(nn.Module):
    """
    Vision Transformer for Chest X-Ray Classification
    Uses pre-trained ViT from timm library
    """
    
    def __init__(
        self,
        model_name: str = MODEL_NAME,
        num_classes: int = NUM_CLASSES,
        pretrained: bool = PRETRAINED,
        dropout: float = DROPOUT_RATE,
        freeze_backbone: bool = False
    ):
        """
        Initialize Vision Transformer model
        
        Args:
            model_name (str): Name of ViT model from timm
            num_classes (int): Number of output classes
            pretrained (bool): Use ImageNet pretrained weights
            dropout (float): Dropout rate
            freeze_backbone (bool): Freeze backbone weights (only train classifier)
        """
        super(VisionTransformerClassifier, self).__init__()
        
        self.model_name = model_name
        self.num_classes = num_classes
        
        print(f"\n{'='*70}")
        print(f"INITIALIZING VISION TRANSFORMER MODEL")
        print(f"{'='*70}")
        print(f"Model: {model_name}")
        print(f"Pretrained: {pretrained}")
        print(f"Number of classes: {num_classes}")
        print(f"Dropout: {dropout}")
        
        # Load pre-trained ViT model
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,  # Remove original classifier
        )
        
        # Get feature dimension
        self.feature_dim = self.backbone.num_features
        print(f"Feature dimension: {self.feature_dim}")
        
        # Freeze backbone if specified
        if freeze_backbone:
            print("🔒 Freezing backbone weights...")
            for param in self.backbone.parameters():
                param.requires_grad = False
        
        # Create custom classifier head
        self.classifier = nn.Sequential(
            nn.LayerNorm(self.feature_dim),
            nn.Dropout(dropout),
            nn.Linear(self.feature_dim, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes)
        )
        
        print(f"✅ Model initialized successfully!")
        print(f"{'='*70}\n")
    
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x (torch.Tensor): Input images (B, C, H, W)
            
        Returns:
            torch.Tensor: Class logits (B, num_classes)
        """
        # Extract features using ViT backbone
        features = self.backbone(x)
        
        # Classify
        logits = self.classifier(features)
        
        return logits
    
    def get_attention_maps(self, x):
        """
        Get attention maps from the model
        Useful for visualization
        
        Args:
            x (torch.Tensor): Input images (B, C, H, W)
            
        Returns:
            torch.Tensor: Attention maps
        """
        # This is model-specific and requires accessing internal layers
        # Implementation depends on the specific ViT architecture
        pass
    
    def unfreeze_backbone(self):
        """Unfreeze backbone for fine-tuning"""
        print("🔓 Unfreezing backbone weights...")
        for param in self.backbone.parameters():
            param.requires_grad = True
    
    def freeze_backbone(self):
        """Freeze backbone weights"""
        print("🔒 Freezing backbone weights...")
        for param in self.backbone.parameters():
            param.requires_grad = False


class EnsembleViT(nn.Module):
    """
    Ensemble of multiple Vision Transformer models
    For advanced usage
    """
    
    def __init__(
        self,
        model_names: list,
        num_classes: int = NUM_CLASSES,
        pretrained: bool = True,
        dropout: float = DROPOUT_RATE
    ):
        """
        Initialize ensemble of ViT models
        
        Args:
            model_names (list): List of ViT model names
            num_classes (int): Number of output classes
            pretrained (bool): Use pretrained weights
            dropout (float): Dropout rate
        """
        super(EnsembleViT, self).__init__()
        
        self.models = nn.ModuleList([
            VisionTransformerClassifier(
                model_name=name,
                num_classes=num_classes,
                pretrained=pretrained,
                dropout=dropout
            )
            for name in model_names
        ])
        
        self.num_models = len(model_names)
        
        print(f"✅ Ensemble of {self.num_models} models created")
    
    def forward(self, x):
        """
        Forward pass through ensemble
        Averages predictions from all models
        
        Args:
            x (torch.Tensor): Input images (B, C, H, W)
            
        Returns:
            torch.Tensor: Averaged logits (B, num_classes)
        """
        outputs = []
        
        for model in self.models:
            outputs.append(model(x))
        
        # Average outputs
        ensemble_output = torch.stack(outputs).mean(dim=0)
        
        return ensemble_output


def create_model(
    model_name: str = MODEL_NAME,
    num_classes: int = NUM_CLASSES,
    pretrained: bool = PRETRAINED,
    dropout: float = DROPOUT_RATE,
    device: Optional[torch.device] = None
) -> VisionTransformerClassifier:
    """
    Factory function to create ViT model
    
    Args:
        model_name (str): ViT model name
        num_classes (int): Number of classes
        pretrained (bool): Use pretrained weights
        dropout (float): Dropout rate
        device (torch.device): Device to move model to
        
    Returns:
        VisionTransformerClassifier: Initialized model
    """
    # Create model
    model = VisionTransformerClassifier(
        model_name=model_name,
        num_classes=num_classes,
        pretrained=pretrained,
        dropout=dropout
    )
    
    # Move to device if specified
    if device is not None:
        model = model.to(device)
        print(f"📍 Model moved to {device}")
    
    return model


def get_model_summary(model, input_size=(1, 3, 224, 224)):
    """
    Print model summary
    
    Args:
        model (nn.Module): PyTorch model
        input_size (tuple): Input tensor size
    """
    from torchinfo import summary
    
    try:
        print("\n" + "="*70)
        print("MODEL SUMMARY")
        print("="*70)
        summary(
            model,
            input_size=input_size,
            col_names=["input_size", "output_size", "num_params", "trainable"],
            depth=3,
            device=next(model.parameters()).device
        )
        print("="*70 + "\n")
    except ImportError:
        print("⚠️ Install torchinfo for detailed summary: pip install torchinfo")
        
        # Basic summary
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        print(f"\n📊 Model Statistics:")
        print(f"   Total Parameters: {total_params:,}")
        print(f"   Trainable Parameters: {trainable_params:,}")
        print(f"   Non-trainable Parameters: {total_params - trainable_params:,}\n")


def test_model():
    """Test model creation and forward pass"""
    print("\n🧪 Testing Vision Transformer Model...")
    
    # Create dummy input
    batch_size = 4
    dummy_input = torch.randn(batch_size, 3, IMG_SIZE, IMG_SIZE)
    
    print(f"\n1. Creating model...")
    model = create_model(
        model_name='vit_base_patch16_224',
        num_classes=NUM_CLASSES,
        pretrained=False  # Faster for testing
    )
    
    print(f"\n2. Testing forward pass...")
    model.eval()
    with torch.no_grad():
        output = model(dummy_input)
    
    print(f"   Input shape: {dummy_input.shape}")
    print(f"   Output shape: {output.shape}")
    print(f"   Expected output shape: ({batch_size}, {NUM_CLASSES})")
    
    assert output.shape == (batch_size, NUM_CLASSES), "Output shape mismatch!"
    print(f"   ✅ Output shape correct!")
    
    print(f"\n3. Testing predictions...")
    probs = torch.softmax(output, dim=1)
    preds = torch.argmax(probs, dim=1)
    
    print(f"   Probabilities shape: {probs.shape}")
    print(f"   Predictions: {preds}")
    print(f"   Sample probabilities: {probs[0].tolist()}")
    
    print(f"\n4. Counting parameters...")
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"   Total Parameters: {total_params:,}")
    print(f"   Trainable Parameters: {trainable_params:,}")
    
    print(f"\n✅ All model tests passed!")
    
    return model


if __name__ == "__main__":
    # Test model
    model = test_model()
    
    # Print detailed summary
    try:
        get_model_summary(model)
    except:
        print("⚠️ Skipping detailed summary (install torchinfo for full details)")