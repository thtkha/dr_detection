"""
trainer.py - Training and validation logic.

This module manages the training loop, validation, and model checkpointing.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from utils import AverageMeter, quadratic_weighted_kappa, save_checkpoint, load_checkpoint


class Trainer:
    """Handles model training and validation."""
    
    def __init__(self, model, train_loader, val_loader, args, fold=None, resume_path=None):
        """
        Args:
            model: PyTorch model
            train_loader: Training DataLoader
            val_loader: Validation DataLoader
            args: Parsed arguments
            fold: Current fold number (optional)
            resume_path: Path to checkpoint to resume from (optional)
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.args = args
        self.fold = fold
        
        # Loss function
        self.criterion = nn.CrossEntropyLoss()
        
        # Optimizer
        self.optimizer = optim.Adam(
            model.parameters(),
            lr=args.learning_rate,
            weight_decay=args.weight_decay
        )
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=args.epochs
        )
        
        # Device
        self.device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
        self.model = self.model.to(self.device)
        
        # Tracking
        self.best_score = 0.0
        self.start_epoch = 0
        
        # Load checkpoint if resuming
        checkpoint_to_load = resume_path if resume_path else args.resume
        
        if checkpoint_to_load:
            print(f"\nResuming training from checkpoint: {checkpoint_to_load}")
            self.start_epoch, self.best_score = load_checkpoint(
                checkpoint_to_load,
                self.model,
                self.optimizer
            )
            # Update scheduler to correct state
            for _ in range(self.start_epoch):
                self.scheduler.step()
            print(f"Resuming from epoch {self.start_epoch + 1} with best score {self.best_score:.4f}\n")
        
    def train_epoch(self, epoch):
        """Train for one epoch."""
        self.model.train()
        
        losses = AverageMeter()
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch}/{self.args.epochs} [Train]')
        
        for batch_idx, (images, labels) in enumerate(pbar):
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            # Forward pass
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            # Update metrics
            losses.update(loss.item(), images.size(0))
            
            # Update progress bar
            if batch_idx % self.args.log_interval == 0:
                pbar.set_postfix({'loss': f'{losses.avg:.4f}'})
        
        return losses.avg
    
    def validate(self, epoch):
        """Validate the model."""
        self.model.eval()
        
        losses = AverageMeter()
        all_preds = []
        all_labels = []
        
        pbar = tqdm(self.val_loader, desc=f'Epoch {epoch}/{self.args.epochs} [Val]')
        
        with torch.no_grad():
            for images, labels in pbar:
                images = images.to(self.device)
                labels_gpu = labels.to(self.device)
                
                # Forward pass
                outputs = self.model(images)
                loss = self.criterion(outputs, labels_gpu)
                
                # Get predictions
                preds = torch.argmax(outputs, dim=1)
                
                # Update metrics
                losses.update(loss.item(), images.size(0))
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.numpy())
                
                # Update progress bar
                pbar.set_postfix({'loss': f'{losses.avg:.4f}'})
        
        # Calculate QWK score
        kappa_score = quadratic_weighted_kappa(all_labels, all_preds)
        
        return losses.avg, kappa_score
    
    def fit(self):
        """Train the model for specified epochs."""
        print(f"\nTraining on {self.device}")
        print(f"Total epochs: {self.args.epochs}")
        print("-" * 60)
        
        for epoch in range(self.start_epoch + 1, self.args.epochs + 1):
            # Train
            train_loss = self.train_epoch(epoch)
            
            # Validate
            val_loss, val_kappa = self.validate(epoch)
            
            # Update scheduler
            self.scheduler.step()
            
            # Print epoch summary
            print(f"\nEpoch {epoch}/{self.args.epochs}:")
            print(f"  Train Loss: {train_loss:.4f}")
            print(f"  Val Loss: {val_loss:.4f}")
            print(f"  Val QWK: {val_kappa:.4f}")
            print(f"  LR: {self.optimizer.param_groups[0]['lr']:.6f}")
            
            # Save checkpoint
            is_best = val_kappa > self.best_score
            if is_best:
                self.best_score = val_kappa
                
            # Construct checkpoint names with fold info if available
            if self.fold is not None:
                ckpt_name = f'checkpoint_fold_{self.fold}_epoch_{epoch}.pth'
                best_name = f'best_model_fold_{self.fold}.pth'
            else:
                ckpt_name = f'checkpoint_epoch_{epoch}.pth'
                best_name = 'best_model.pth'

            checkpoint_path = self.args.checkpoint_dir / ckpt_name
            save_checkpoint({
                'epoch': epoch,
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'best_score': self.best_score,
                'val_kappa': val_kappa,
                'fold': self.fold
            }, filename=checkpoint_path)
            
            # Save best model separately
            if is_best:
                best_path = self.args.checkpoint_dir / best_name
                save_checkpoint({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'best_score': self.best_score,
                    'fold': self.fold
                }, filename=best_path)
                print(f"  ✓ New best model! QWK: {self.best_score:.4f}")
            
            print("-" * 60)
        
        print(f"\nTraining complete!")
        print(f"Best validation QWK: {self.best_score:.4f}")
        
        return self.best_score
