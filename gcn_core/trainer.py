"""
Training utilities for Graph Convolutional Networks

Provides comprehensive training, validation, and evaluation functionality
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau, StepLR
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import time
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from .utils import GraphUtils


class GCNTrainer:
    """
    Comprehensive trainer for GCN models
    
    Supports:
    - Multiple loss functions
    - Various optimizers and schedulers
    - Early stopping
    - Model checkpointing
    - Comprehensive evaluation metrics
    """
    
    def __init__(self, model: nn.Module, device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        self.model = model.to(device)
        self.device = device
        self.best_model_state = None
        self.training_history = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': [],
            'epoch_times': []
        }
    
    def train(self, data: Dict[str, torch.Tensor], 
              epochs: int = 200,
              lr: float = 0.01,
              weight_decay: float = 5e-4,
              optimizer_type: str = 'adam',
              scheduler_type: str = 'plateau',
              early_stopping_patience: int = 10,
              verbose: bool = True,
              save_best: bool = True) -> Dict[str, List[float]]:
        """
        Train the GCN model
        
        Args:
            data: Dictionary containing graph data
            epochs: Number of training epochs
            lr: Learning rate
            weight_decay: L2 regularization strength
            optimizer_type: Type of optimizer ('adam', 'sgd', 'rmsprop')
            scheduler_type: Type of scheduler ('plateau', 'step', 'none')
            early_stopping_patience: Patience for early stopping
            verbose: Whether to print training progress
            save_best: Whether to save best model state
            
        Returns:
            Training history dictionary
        """
        # Move data to device
        for key, value in data.items():
            if isinstance(value, torch.Tensor):
                data[key] = value.to(self.device)
        
        # Setup optimizer
        if optimizer_type == 'adam':
            optimizer = optim.Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        elif optimizer_type == 'sgd':
            optimizer = optim.SGD(self.model.parameters(), lr=lr, weight_decay=weight_decay, momentum=0.9)
        elif optimizer_type == 'rmsprop':
            optimizer = optim.RMSprop(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        else:
            raise ValueError(f"Unknown optimizer type: {optimizer_type}")
        
        # Setup scheduler
        if scheduler_type == 'plateau':
            scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
        elif scheduler_type == 'step':
            scheduler = StepLR(optimizer, step_size=50, gamma=0.5)
        elif scheduler_type == 'none':
            scheduler = None
        else:
            raise ValueError(f"Unknown scheduler type: {scheduler_type}")
        
        # Loss function
        criterion = nn.CrossEntropyLoss()
        
        # Normalize adjacency matrix
        adj_norm = GraphUtils.normalize_adjacency(data['adj'])
        
        # Early stopping variables
        best_val_loss = float('inf')
        patience_counter = 0
        
        # Training loop
        for epoch in range(epochs):
            start_time = time.time()
            
            # Training phase
            self.model.train()
            optimizer.zero_grad()
            
            # Forward pass
            outputs = self.model(data['features'], adj_norm)
            
            # Compute loss (only on training nodes)
            train_loss = criterion(outputs[data['train_mask']], data['labels'][data['train_mask']])
            
            # Backward pass
            train_loss.backward()
            optimizer.step()
            
            # Validation phase
            self.model.eval()
            with torch.no_grad():
                val_outputs = self.model(data['features'], adj_norm)
                val_loss = criterion(val_outputs[data['val_mask']], data['labels'][data['val_mask']])
                
                # Compute accuracies
                train_acc = self._compute_accuracy(outputs[data['train_mask']], 
                                                 data['labels'][data['train_mask']])
                val_acc = self._compute_accuracy(val_outputs[data['val_mask']], 
                                               data['labels'][data['val_mask']])
            
            # Update learning rate
            if scheduler is not None:
                if scheduler_type == 'plateau':
                    scheduler.step(val_loss)
                else:
                    scheduler.step()
            
            # Record metrics
            epoch_time = time.time() - start_time
            self.training_history['train_loss'].append(train_loss.item())
            self.training_history['val_loss'].append(val_loss.item())
            self.training_history['train_acc'].append(train_acc)
            self.training_history['val_acc'].append(val_acc)
            self.training_history['epoch_times'].append(epoch_time)
            
            # Early stopping check
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                if save_best:
                    self.best_model_state = self.model.state_dict().copy()
            else:
                patience_counter += 1
            
            # Print progress
            if verbose and (epoch + 1) % 10 == 0:
                print(f'Epoch {epoch+1:3d}/{epochs} | '
                      f'Train Loss: {train_loss.item():.4f} | '
                      f'Val Loss: {val_loss.item():.4f} | '
                      f'Train Acc: {train_acc:.4f} | '
                      f'Val Acc: {val_acc:.4f} | '
                      f'Time: {epoch_time:.2f}s')
            
            # Early stopping
            if patience_counter >= early_stopping_patience:
                if verbose:
                    print(f'Early stopping at epoch {epoch+1}')
                break
        
        # Load best model
        if save_best and self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
        
        return self.training_history
    
    def evaluate(self, data: Dict[str, torch.Tensor], 
                split: str = 'test') -> Dict[str, Any]:
        """
        Comprehensive model evaluation
        
        Args:
            data: Dictionary containing graph data
            split: Which split to evaluate on ('train', 'val', 'test')
            
        Returns:
            Dictionary with evaluation metrics
        """
        # Move data to device
        for key, value in data.items():
            if isinstance(value, torch.Tensor):
                data[key] = value.to(self.device)
        
        # Get mask for evaluation split
        if split == 'train':
            mask = data['train_mask']
        elif split == 'val':
            mask = data['val_mask']
        elif split == 'test':
            mask = data['test_mask']
        else:
            raise ValueError(f"Unknown split: {split}")
        
        # Normalize adjacency matrix
        adj_norm = GraphUtils.normalize_adjacency(data['adj'])
        
        # Evaluation
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(data['features'], adj_norm)
            predictions = torch.argmax(outputs, dim=1)
            
            # Get predictions and labels for the split
            split_predictions = predictions[mask].cpu().numpy()
            split_labels = data['labels'][mask].cpu().numpy()
            
            # Compute metrics
            accuracy = accuracy_score(split_labels, split_predictions)
            f1_macro = f1_score(split_labels, split_predictions, average='macro')
            f1_micro = f1_score(split_labels, split_predictions, average='micro')
            
            precision, recall, f1_weighted, _ = precision_recall_fscore_support(
                split_labels, split_predictions, average='weighted'
            )
            
            # Classification report
            class_report = classification_report(split_labels, split_predictions, 
                                               output_dict=True)
            
            # Confusion matrix
            conf_matrix = confusion_matrix(split_labels, split_predictions)
        
        return {
            'accuracy': accuracy,
            'f1_macro': f1_macro,
            'f1_micro': f1_micro,
            'f1_weighted': f1_weighted,
            'precision': precision,
            'recall': recall,
            'classification_report': class_report,
            'confusion_matrix': conf_matrix,
            'predictions': split_predictions,
            'labels': split_labels
        }
    
    def predict(self, data: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Make predictions on new data
        
        Args:
            data: Dictionary containing graph data
            
        Returns:
            Tuple of (predictions, probabilities)
        """
        # Move data to device
        for key, value in data.items():
            if isinstance(value, torch.Tensor):
                data[key] = value.to(self.device)
        
        # Normalize adjacency matrix
        adj_norm = GraphUtils.normalize_adjacency(data['adj'])
        
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(data['features'], adj_norm)
            probabilities = torch.softmax(outputs, dim=1)
            predictions = torch.argmax(outputs, dim=1)
        
        return predictions, probabilities
    
    def get_embeddings(self, data: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Extract node embeddings from the model
        
        Args:
            data: Dictionary containing graph data
            
        Returns:
            Node embeddings tensor
        """
        # Move data to device
        for key, value in data.items():
            if isinstance(value, torch.Tensor):
                data[key] = value.to(self.device)
        
        # Normalize adjacency matrix
        adj_norm = GraphUtils.normalize_adjacency(data['adj'])
        
        self.model.eval()
        
        # Hook to capture embeddings from second-to-last layer
        embeddings = None
        
        def hook_fn(module, input, output):
            nonlocal embeddings
            embeddings = output
        
        # Register hook on the second-to-last layer
        layers = list(self.model.children())
        if len(layers) >= 2:
            hook = layers[-2].register_forward_hook(hook_fn)
        else:
            hook = layers[-1].register_forward_hook(hook_fn)
        
        with torch.no_grad():
            _ = self.model(data['features'], adj_norm)
        
        hook.remove()
        
        return embeddings if embeddings is not None else torch.empty(0)
    
    def plot_training_curves(self, save_path: str = None):
        """Plot training and validation curves"""
        if not self.training_history['train_loss']:
            print("No training history available. Train the model first.")
            return
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        epochs = range(1, len(self.training_history['train_loss']) + 1)
        
        # Loss curves
        axes[0].plot(epochs, self.training_history['train_loss'], 'b-', label='Training Loss')
        axes[0].plot(epochs, self.training_history['val_loss'], 'r-', label='Validation Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Loss Curves')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Accuracy curves
        axes[1].plot(epochs, self.training_history['train_acc'], 'b-', label='Training Accuracy')
        axes[1].plot(epochs, self.training_history['val_acc'], 'r-', label='Validation Accuracy')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy')
        axes[1].set_title('Accuracy Curves')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        # Training time per epoch
        axes[2].plot(epochs, self.training_history['epoch_times'], 'g-', label='Time per Epoch')
        axes[2].set_xlabel('Epoch')
        axes[2].set_ylabel('Time (seconds)')
        axes[2].set_title('Training Time per Epoch')
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_confusion_matrix(self, conf_matrix: np.ndarray, class_names: List[str] = None,
                            title: str = "Confusion Matrix", save_path: str = None):
        """Plot confusion matrix"""
        plt.figure(figsize=(8, 6))
        
        sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names)
        
        plt.title(title, fontsize=16, fontweight='bold')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def save_model(self, path: str):
        """Save model state"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'training_history': self.training_history,
            'best_model_state': self.best_model_state
        }, path)
    
    def load_model(self, path: str):
        """Load model state"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.training_history = checkpoint.get('training_history', {})
        self.best_model_state = checkpoint.get('best_model_state', None)
    
    def _compute_accuracy(self, outputs: torch.Tensor, labels: torch.Tensor) -> float:
        """Compute accuracy from model outputs and labels"""
        predictions = torch.argmax(outputs, dim=1)
        correct = (predictions == labels).sum().item()
        total = labels.size(0)
        return correct / total if total > 0 else 0.0


class MultiTaskTrainer(GCNTrainer):
    """
    Trainer for multi-task learning with GCNs
    """
    
    def __init__(self, model: nn.Module, task_weights: Dict[str, float] = None,
                 device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        super().__init__(model, device)
        self.task_weights = task_weights or {}
    
    def train_multitask(self, data: Dict[str, Any], tasks: List[str],
                       epochs: int = 200, **kwargs) -> Dict[str, List[float]]:
        """
        Train model on multiple tasks simultaneously
        
        Args:
            data: Dictionary containing data for all tasks
            tasks: List of task names
            epochs: Number of training epochs
            **kwargs: Additional training arguments
            
        Returns:
            Training history for all tasks
        """
        # Setup task-specific loss functions
        task_criteria = {}
        for task in tasks:
            if task.endswith('_classification'):
                task_criteria[task] = nn.CrossEntropyLoss()
            elif task.endswith('_regression'):
                task_criteria[task] = nn.MSELoss()
            else:
                task_criteria[task] = nn.CrossEntropyLoss()  # Default
        
        # Initialize history for all tasks
        history = {f'{task}_{metric}': [] for task in tasks 
                  for metric in ['train_loss', 'val_loss', 'train_acc', 'val_acc']}
        
        # Training implementation would go here
        # This is a simplified version - full implementation would handle
        # multiple tasks, task-specific masks, and weighted loss combination
        
        return history


class FederatedTrainer(GCNTrainer):
    """
    Trainer for federated learning with GCNs
    """
    
    def __init__(self, model: nn.Module, num_clients: int = 5,
                 device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        super().__init__(model, device)
        self.num_clients = num_clients
        self.client_models = [type(model)(**model.__dict__) for _ in range(num_clients)]
    
    def federated_train(self, client_data: List[Dict[str, torch.Tensor]],
                       rounds: int = 10, local_epochs: int = 5) -> Dict[str, List[float]]:
        """
        Federated training across multiple clients
        
        Args:
            client_data: List of data dictionaries for each client
            rounds: Number of federated rounds
            local_epochs: Local training epochs per round
            
        Returns:
            Federated training history
        """
        # This would implement federated averaging algorithm
        # Simplified version for demonstration
        
        fed_history = {'round_losses': [], 'round_accs': []}
        
        for round_num in range(rounds):
            # Local training on each client
            client_updates = []
            
            for client_id, client_model in enumerate(self.client_models):
                if client_id < len(client_data):
                    # Train locally
                    client_trainer = GCNTrainer(client_model, self.device)
                    client_trainer.train(client_data[client_id], epochs=local_epochs, verbose=False)
                    client_updates.append(client_model.state_dict())
            
            # Federated averaging
            self._federated_average(client_updates)
            
            # Evaluate global model
            # This would evaluate on a global test set
            
        return fed_history
    
    def _federated_average(self, client_updates: List[Dict[str, torch.Tensor]]):
        """Average client model updates"""
        global_dict = self.model.state_dict()
        
        for key in global_dict.keys():
            global_dict[key] = torch.stack([update[key] for update in client_updates]).mean(0)
        
        self.model.load_state_dict(global_dict)
        
        # Update all client models with global parameters
        for client_model in self.client_models:
            client_model.load_state_dict(global_dict)
