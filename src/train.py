"""
Training Script for Vision Transformer
Handles training loop, validation, and model checkpointing
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR, ReduceLROnPlateau
from tqdm import tqdm
import numpy as np
import time
from pathlib import Path

import sys
sys.path.append('..')
from src.config import *
from src.model import create_model
from src.utils import set_seed, get_device, save_checkpoint, create_directory
from src.data_loader import create_dataloaders


class Trainer:
    """
    Trainer class for Vision Transformer
    Handles complete training pipeline
    """
    
    def __init__(
        self,
        model,
        train_loader,
        val_loader,
        criterion,
        optimizer,
        scheduler,
        device,
        num_epochs=NUM_EPOCHS,
        early_stopping_patience=EARLY_STOPPING_PATIENCE,
        checkpoint_dir=MODELS_DIR,
        use_amp=USE_AMP
    ):
        """
        Initialize Trainer
        
        Args:
            model: PyTorch model
            train_loader: Training data loader
            val_loader: Validation data loader
            criterion: Loss function
            optimizer: Optimizer
            scheduler: Learning rate scheduler
            device: Device to train on
            num_epochs: Number of training epochs
            early_stopping_patience: Patience for early stopping
            checkpoint_dir: Directory to save checkpoints
            use_amp: Use automatic mixed precision
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.num_epochs = num_epochs
        self.early_stopping_patience = early_stopping_patience
        self.checkpoint_dir = Path(checkpoint_dir)
        self.use_amp = use_amp
        
        # Create checkpoint directory
        create_directory(self.checkpoint_dir)
        
        # Initialize history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': [],
            'learning_rates': []
        }
        
        # Best model tracking
        self.best_val_loss = float('inf')
        self.best_val_acc = 0.0
        self.best_epoch = 0
        self.epochs_without_improvement = 0
        
        # Mixed precision training
        self.scaler = torch.cuda.amp.GradScaler() if use_amp else None
        
        print(f"\n{'='*70}")
        print(f"TRAINER INITIALIZED")
        print(f"{'='*70}")
        print(f"Device: {device}")
        print(f"Epochs: {num_epochs}")
        print(f"Early stopping patience: {early_stopping_patience}")
        print(f"Mixed precision: {use_amp}")
        print(f"{'='*70}\n")
    
    def train_epoch(self):
        """Train for one epoch"""
        self.model.train()
        
        running_loss = 0.0
        correct = 0
        total = 0
        
        # Progress bar
        pbar = tqdm(self.train_loader, desc='Training', leave=False)
        
        for batch_idx, (images, labels) in enumerate(pbar):
            # Move to device
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass with mixed precision
            if self.use_amp:
                with torch.cuda.amp.autocast():
                    outputs = self.model(images)
                    loss = self.criterion(outputs, labels)
                
                # Backward pass
                self.scaler.scale(loss).backward()
                
                # Gradient clipping
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), GRADIENT_CLIP_VALUE)
                
                # Optimizer step
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                
                # Backward pass
                loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), GRADIENT_CLIP_VALUE)
                
                # Optimizer step
                self.optimizer.step()
            
            # Statistics
            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100.*correct/total:.2f}%'
            })
        
        # Calculate epoch statistics
        epoch_loss = running_loss / total
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    def validate(self):
        """Validate model"""
        self.model.eval()
        
        running_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc='Validation', leave=False)
            
            for images, labels in pbar:
                # Move to device
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                # Forward pass
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                
                # Statistics
                running_loss += loss.item() * images.size(0)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
                
                # Update progress bar
                pbar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'acc': f'{100.*correct/total:.2f}%'
                })
        
        # Calculate validation statistics
        val_loss = running_loss / total
        val_acc = 100. * correct / total
        
        return val_loss, val_acc
    
    def train(self):
        """Main training loop"""
        print(f"\n{'='*70}")
        print(f"STARTING TRAINING")
        print(f"{'='*70}\n")
        
        start_time = time.time()
        
        for epoch in range(1, self.num_epochs + 1):
            epoch_start_time = time.time()
            
            # Train
            train_loss, train_acc = self.train_epoch()
            
            # Validate
            val_loss, val_acc = self.validate()
            
            # Update learning rate
            if isinstance(self.scheduler, ReduceLROnPlateau):
                self.scheduler.step(val_loss)
            else:
                self.scheduler.step()
            
            # Get current learning rate
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_acc'].append(val_acc)
            self.history['learning_rates'].append(current_lr)
            
            # Calculate epoch time
            epoch_time = time.time() - epoch_start_time
            
            # Print epoch statistics
            print(f"\n{'─'*70}")
            print(f"Epoch [{epoch}/{self.num_epochs}] - Time: {epoch_time:.2f}s")
            print(f"{'─'*70}")
            print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
            print(f"Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.2f}%")
            print(f"Learning Rate: {current_lr:.6f}")
            
            # Check for improvement
            improved = False
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                improved = True
            
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.best_epoch = epoch
                improved = True
            
            # Save checkpoint
            if improved:
                self.epochs_without_improvement = 0
                self.save_best_model(epoch, val_loss, val_acc)
                print(f"✅ New best model saved! (Val Acc: {val_acc:.2f}%)")
            else:
                self.epochs_without_improvement += 1
                print(f"⏸️  No improvement ({self.epochs_without_improvement}/{self.early_stopping_patience})")
            
            # Save periodic checkpoint
            if epoch % SAVE_CHECKPOINT_EVERY == 0:
                self.save_checkpoint(epoch, val_loss, val_acc, f'checkpoint_epoch_{epoch}.pth')
            
            # Early stopping
            if self.epochs_without_improvement >= self.early_stopping_patience:
                print(f"\n🛑 Early stopping triggered after {epoch} epochs")
                print(f"   Best validation accuracy: {self.best_val_acc:.2f}% at epoch {self.best_epoch}")
                break
        
        # Training complete
        total_time = time.time() - start_time
        print(f"\n{'='*70}")
        print(f"TRAINING COMPLETE")
        print(f"{'='*70}")
        print(f"Total time: {total_time/60:.2f} minutes")
        print(f"Best validation accuracy: {self.best_val_acc:.2f}% (Epoch {self.best_epoch})")
        print(f"Best validation loss: {self.best_val_loss:.4f}")
        print(f"{'='*70}\n")
        
        return self.history
    
    def save_best_model(self, epoch, val_loss, val_acc):
        """Save best model"""
        filepath = self.checkpoint_dir / 'best_model.pth'
        save_checkpoint(
            self.model,
            self.optimizer,
            epoch,
            val_loss,
            val_acc,
            filepath
        )
    
    def save_checkpoint(self, epoch, val_loss, val_acc, filename):
        """Save checkpoint"""
        filepath = self.checkpoint_dir / filename
        save_checkpoint(
            self.model,
            self.optimizer,
            epoch,
            val_loss,
            val_acc,
            filepath
        )


def setup_training(
    model,
    train_loader,
    val_loader,
    class_weights=None,
    device=None
):
    """
    Setup training components
    
    Returns:
        tuple: (criterion, optimizer, scheduler)
    """
    # Get device
    if device is None:
        device = get_device()
    
    # Move model to device
    model = model.to(device)
    
    # Loss function
    if class_weights is not None:
        class_weights = class_weights.to(device)
    
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    
    # Optimizer
    if OPTIMIZER == 'adam':
        optimizer = optim.Adam(
            model.parameters(),
            lr=LEARNING_RATE,
            weight_decay=WEIGHT_DECAY
        )
    elif OPTIMIZER == 'adamw':
        optimizer = optim.AdamW(
            model.parameters(),
            lr=LEARNING_RATE,
            weight_decay=WEIGHT_DECAY
        )
    elif OPTIMIZER == 'sgd':
        optimizer = optim.SGD(
            model.parameters(),
            lr=LEARNING_RATE,
            momentum=0.9,
            weight_decay=WEIGHT_DECAY
        )
    else:
        raise ValueError(f"Unknown optimizer: {OPTIMIZER}")
    
    # Learning rate scheduler
    if LR_SCHEDULER == 'cosine':
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=NUM_EPOCHS,
            eta_min=LR_MIN
        )
    elif LR_SCHEDULER == 'step':
        scheduler = StepLR(
            optimizer,
            step_size=10,
            gamma=0.1
        )
    elif LR_SCHEDULER == 'plateau':
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=0.5,
            patience=5,
            verbose=True
        )
    else:
        raise ValueError(f"Unknown scheduler: {LR_SCHEDULER}")
    
    print(f"\n✅ Training setup complete!")
    print(f"   Loss: CrossEntropyLoss (weighted: {class_weights is not None})")
    print(f"   Optimizer: {OPTIMIZER}")
    print(f"   Scheduler: {LR_SCHEDULER}")
    
    return criterion, optimizer, scheduler


def main():
    """Main training function"""
    # Set seed
    set_seed(RANDOM_SEED)
    
    # Get device
    device = get_device()
    
    # Create dataloaders
    print("\n📊 Loading data...")
    train_loader, val_loader, test_loader, class_weights = create_dataloaders(
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        load_from_csv=True
    )
    
    # Create model
    print("\n🤖 Creating model...")
    model = create_model(device=device)
    
    # Setup training
    criterion, optimizer, scheduler = setup_training(
        model, train_loader, val_loader, class_weights, device
    )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        num_epochs=NUM_EPOCHS,
        early_stopping_patience=EARLY_STOPPING_PATIENCE,
        use_amp=USE_AMP
    )
    
    # Train
    history = trainer.train()
    
    # Save history
    import json
    with open(RESULTS_DIR / 'training_history.json', 'w') as f:
        json.dump(history, f, indent=4)
    print(f"✅ Training history saved to {RESULTS_DIR / 'training_history.json'}")


if __name__ == "__main__":
    main()