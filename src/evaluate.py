"""
Evaluation Script for Vision Transformer
Tests trained model and generates comprehensive metrics
"""

import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.metrics import roc_curve, auc, roc_auc_score
from sklearn.preprocessing import label_binarize
import json

import sys
sys.path.append('..')
from src.config import *
from src.model import create_model
from src.utils import (
    get_device, plot_confusion_matrix, calculate_metrics,
    load_checkpoint, save_metrics
)
from src.data_loader import create_dataloaders


class ModelEvaluator:
    """
    Comprehensive model evaluation
    """
    
    def __init__(self, model, test_loader, device, class_names=CLASS_NAMES):
        """
        Initialize evaluator
        
        Args:
            model: Trained model
            test_loader: Test data loader
            device: Device to run evaluation on
            class_names: List of class names
        """
        self.model = model
        self.test_loader = test_loader
        self.device = device
        self.class_names = class_names
        self.num_classes = len(class_names)
        
        self.model.to(self.device)
        self.model.eval()
        
        print(f"\n{'='*70}")
        print(f"MODEL EVALUATOR INITIALIZED")
        print(f"{'='*70}")
        print(f"Device: {device}")
        print(f"Classes: {class_names}")
        print(f"Test samples: {len(test_loader.dataset)}")
        print(f"{'='*70}\n")
    
    def predict(self):
        """
        Get predictions for entire test set
        
        Returns:
            tuple: (all_labels, all_predictions, all_probabilities)
        """
        all_labels = []
        all_predictions = []
        all_probabilities = []
        
        print("🔮 Making predictions...")
        
        with torch.no_grad():
            for images, labels in tqdm(self.test_loader, desc='Predicting'):
                # Move to device
                images = images.to(self.device)
                
                # Forward pass
                outputs = self.model(images)
                probabilities = torch.softmax(outputs, dim=1)
                _, predictions = outputs.max(1)
                
                # Store results
                all_labels.extend(labels.cpu().numpy())
                all_predictions.extend(predictions.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())
        
        all_labels = np.array(all_labels)
        all_predictions = np.array(all_predictions)
        all_probabilities = np.array(all_probabilities)
        
        print(f"✅ Predictions complete!")
        print(f"   Total samples: {len(all_labels)}")
        
        return all_labels, all_predictions, all_probabilities
    
    def evaluate(self, save_results=True, results_dir=RESULTS_DIR):
        """
        Comprehensive evaluation
        
        Args:
            save_results (bool): Save results to disk
            results_dir (Path): Directory to save results
            
        Returns:
            dict: Evaluation metrics
        """
        print(f"\n{'='*70}")
        print(f"EVALUATING MODEL")
        print(f"{'='*70}\n")
        
        # Get predictions
        y_true, y_pred, y_prob = self.predict()
        
        # Calculate metrics
        metrics = calculate_metrics(y_true, y_pred, self.class_names)
        
        # Plot confusion matrix
        print("\n📊 Generating confusion matrix...")
        plot_confusion_matrix(
            y_true, y_pred, self.class_names,
            save_path=results_dir / 'confusion_matrix.png' if save_results else None
        )
        
        # Per-class metrics
        print("\n📈 Calculating per-class metrics...")
        per_class_metrics = self.calculate_per_class_metrics(y_true, y_pred, y_prob)
        
        # ROC curves
        print("\n📉 Generating ROC curves...")
        self.plot_roc_curves(
            y_true, y_prob,
            save_path=results_dir / 'roc_curves.png' if save_results else None
        )
        
        # Combine all metrics
        full_metrics = {
            **metrics,
            'per_class': per_class_metrics
        }
        
        # Save metrics
        if save_results:
            save_metrics(full_metrics, results_dir / 'test_metrics.json')
        
        print(f"\n{'='*70}")
        print(f"EVALUATION COMPLETE")
        print(f"{'='*70}\n")
        
        return full_metrics
    
    def calculate_per_class_metrics(self, y_true, y_pred, y_prob):
        """Calculate metrics for each class"""
        per_class = {}
        
        for idx, class_name in enumerate(self.class_names):
            # Binary classification for this class
            y_true_binary = (y_true == idx).astype(int)
            y_pred_binary = (y_pred == idx).astype(int)
            
            # Calculate metrics
            from sklearn.metrics import precision_score, recall_score, f1_score
            
            precision = precision_score(y_true_binary, y_pred_binary, zero_division=0)
            recall = recall_score(y_true_binary, y_pred_binary, zero_division=0)
            f1 = f1_score(y_true_binary, y_pred_binary, zero_division=0)
            
            # Specificity
            tn = np.sum((y_true_binary == 0) & (y_pred_binary == 0))
            fp = np.sum((y_true_binary == 0) & (y_pred_binary == 1))
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
            
            per_class[class_name] = {
                'precision': float(precision),
                'recall': float(recall),
                'f1_score': float(f1),
                'specificity': float(specificity)
            }
            
            print(f"\n{class_name}:")
            print(f"  Precision:   {precision:.4f}")
            print(f"  Recall:      {recall:.4f}")
            print(f"  F1-Score:    {f1:.4f}")
            print(f"  Specificity: {specificity:.4f}")
        
        return per_class
    
    def plot_roc_curves(self, y_true, y_prob, save_path=None):
        """Plot ROC curves for all classes"""
        # Binarize labels
        y_true_bin = label_binarize(y_true, classes=range(self.num_classes))
        
        # Calculate ROC curve for each class
        fpr = dict()
        tpr = dict()
        roc_auc = dict()
        
        for i in range(self.num_classes):
            fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_prob[:, i])
            roc_auc[i] = auc(fpr[i], tpr[i])
        
        # Plot
        plt.figure(figsize=(10, 8))
        colors = ['#FF6B6B', '#4ECDC4', '#95E1D3']
        
        for i, color in zip(range(self.num_classes), colors):
            plt.plot(
                fpr[i], tpr[i], color=color, lw=2,
                label=f'{self.class_names[i]} (AUC = {roc_auc[i]:.3f})'
            )
        
        plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12, fontweight='bold')
        plt.ylabel('True Positive Rate', fontsize=12, fontweight='bold')
        plt.title('ROC Curves - Multi-class Classification', fontsize=14, fontweight='bold')
        plt.legend(loc="lower right", fontsize=10)
        plt.grid(alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✅ ROC curves saved to {save_path}")
        
        plt.show()
        
        # Print AUC scores
        print("\n📊 AUC Scores:")
        for i in range(self.num_classes):
            print(f"   {self.class_names[i]}: {roc_auc[i]:.4f}")
    
    def plot_sample_predictions(self, num_samples=16, save_path=None):
        """Plot sample predictions with images"""
        # Get one batch
        images, labels = next(iter(self.test_loader))
        images = images[:num_samples].to(self.device)
        labels = labels[:num_samples]
        
        # Get predictions
        with torch.no_grad():
            outputs = self.model(images)
            probabilities = torch.softmax(outputs, dim=1)
            predictions = outputs.argmax(dim=1).cpu()
        
        # Plot
        from src.preprocessing import denormalize_image
        
        rows = 4
        cols = num_samples // rows
        
        fig, axes = plt.subplots(rows, cols, figsize=(16, 12))
        axes = axes.flatten()
        
        for i in range(num_samples):
            img = images[i].cpu()
            img = denormalize_image(img)
            
            true_label = labels[i].item()
            pred_label = predictions[i].item()
            confidence = probabilities[i, pred_label].item()
            
            axes[i].imshow(img)
            axes[i].axis('off')
            
            # Color: green if correct, red if wrong
            color = 'green' if true_label == pred_label else 'red'
            
            title = f"True: {self.class_names[true_label]}\n"
            title += f"Pred: {self.class_names[pred_label]}\n"
            title += f"Conf: {confidence:.2%}"
            
            axes[i].set_title(title, fontsize=9, color=color, fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✅ Sample predictions saved to {save_path}")
        
        plt.show()


def load_trained_model(checkpoint_path, device=None):
    """
    Load trained model from checkpoint
    
    Args:
        checkpoint_path (str): Path to checkpoint
        device: Device to load model on
        
    Returns:
        model: Loaded model
    """
    if device is None:
        device = get_device()
    
    # Create model
    model = create_model(device=device)
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    print(f"\n✅ Model loaded from {checkpoint_path}")
    print(f"   Epoch: {checkpoint['epoch']}")
    print(f"   Validation Accuracy: {checkpoint['accuracy']:.4f}")
    print(f"   Validation Loss: {checkpoint['loss']:.4f}")
    
    return model


def main():
    """Main evaluation function"""
    # Get device
    device = get_device()
    
    # Load test data
    print("\n📊 Loading test data...")
    _, _, test_loader, _ = create_dataloaders(
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        load_from_csv=True
    )
    
    # Load trained model
    print("\n🤖 Loading trained model...")
    checkpoint_path = MODELS_DIR / 'best_model.pth'
    
    if not checkpoint_path.exists():
        print(f"❌ Checkpoint not found: {checkpoint_path}")
        print(f"   Please train the model first!")
        return
    
    model = load_trained_model(checkpoint_path, device)
    
    # Create evaluator
    evaluator = ModelEvaluator(model, test_loader, device)
    
    # Evaluate
    metrics = evaluator.evaluate(save_results=True)
    
    # Plot sample predictions
    print("\n🖼️ Plotting sample predictions...")
    evaluator.plot_sample_predictions(
        num_samples=16,
        save_path=RESULTS_DIR / 'sample_predictions.png'
    )
    
    print("\n✅ Evaluation complete! Check the results directory.")


if __name__ == "__main__":
    main()