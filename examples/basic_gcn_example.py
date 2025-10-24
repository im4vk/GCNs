#!/usr/bin/env python3
"""
Basic GCN Example - Step-by-step tutorial

This example demonstrates how to:
1. Create a simple graph dataset
2. Build a GCN model from scratch
3. Train the model for node classification
4. Evaluate and visualize results

Perfect for understanding the fundamentals of GCN implementation.
"""

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from typing import Dict, Tuple
import sys
import os

# Add parent directory to path to import our modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gcn_core import GCNModel, GCNTrainer
from gcn_core.utils import GraphUtils, Visualizer


def create_simple_graph() -> Dict[str, torch.Tensor]:
    """
    Create a simple synthetic graph with clear community structure
    
    Returns:
        Dictionary containing graph data
    """
    print("📊 Creating synthetic graph with community structure...")
    
    # Create two connected components (communities)
    G = nx.Graph()
    
    # Community 1: Nodes 0-9 (densely connected)
    community1 = list(range(10))
    for i in community1:
        for j in community1:
            if i < j and np.random.random() < 0.6:  # 60% connection probability
                G.add_edge(i, j)
    
    # Community 2: Nodes 10-19 (densely connected)
    community2 = list(range(10, 20))
    for i in community2:
        for j in community2:
            if i < j and np.random.random() < 0.6:
                G.add_edge(i, j)
    
    # Add few edges between communities (sparse)
    for i in community1[:3]:
        for j in community2[:3]:
            if np.random.random() < 0.1:  # 10% connection probability
                G.add_edge(i, j)
    
    # Convert to tensors
    num_nodes = len(G.nodes)
    adj = torch.tensor(nx.adjacency_matrix(G).toarray(), dtype=torch.float)
    
    # Create node features (random for simplicity)
    features = torch.randn(num_nodes, 16)  # 16-dimensional features
    
    # Create labels (binary classification: community 0 or 1)
    labels = torch.zeros(num_nodes, dtype=torch.long)
    labels[10:] = 1  # Community 2 gets label 1
    
    # Create train/val/test masks
    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    val_mask = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(num_nodes, dtype=torch.bool)
    
    # Use first 3 nodes from each community for training
    train_mask[[0, 1, 2, 10, 11, 12]] = True
    
    # Use next 2 nodes from each community for validation
    val_mask[[3, 4, 13, 14]] = True
    
    # Remaining nodes for testing
    test_mask[~(train_mask | val_mask)] = True
    
    data = {
        'features': features,
        'adj': adj,
        'labels': labels,
        'train_mask': train_mask,
        'val_mask': val_mask,
        'test_mask': test_mask
    }
    
    print(f"✅ Created graph with {num_nodes} nodes and {adj.sum().item()//2:.0f} edges")
    print(f"   Training nodes: {train_mask.sum().item()}")
    print(f"   Validation nodes: {val_mask.sum().item()}")
    print(f"   Test nodes: {test_mask.sum().item()}")
    
    return data, G


def build_gcn_model(input_dim: int, num_classes: int) -> GCNModel:
    """
    Build a simple 2-layer GCN model
    
    Args:
        input_dim: Number of input features
        num_classes: Number of output classes
        
    Returns:
        GCN model
    """
    print("🏗️ Building GCN model...")
    
    model = GCNModel(
        input_dim=input_dim,
        hidden_dims=[32, 16],  # Two hidden layers
        output_dim=num_classes,
        dropout=0.5,
        task_type='node_classification'
    )
    
    # Print model architecture
    print(f"   Model architecture:")
    print(f"   Input: {input_dim} → Hidden: [32, 16] → Output: {num_classes}")
    print(f"   Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    return model


def train_model(model: GCNModel, data: Dict[str, torch.Tensor]) -> Tuple[GCNTrainer, Dict]:
    """
    Train the GCN model
    
    Args:
        model: GCN model to train
        data: Graph data
        
    Returns:
        Trained model trainer and training history
    """
    print("🚀 Training GCN model...")
    
    trainer = GCNTrainer(model, device='cpu')  # Use CPU for this example
    
    # Train the model
    history = trainer.train(
        data=data,
        epochs=100,
        lr=0.01,
        weight_decay=5e-4,
        optimizer_type='adam',
        early_stopping_patience=10,
        verbose=True
    )
    
    print("✅ Training completed!")
    return trainer, history


def evaluate_model(trainer: GCNTrainer, data: Dict[str, torch.Tensor]) -> Dict:
    """
    Evaluate the trained model
    
    Args:
        trainer: Trained model trainer
        data: Graph data
        
    Returns:
        Evaluation results
    """
    print("📈 Evaluating model performance...")
    
    # Evaluate on all splits
    train_results = trainer.evaluate(data, split='train')
    val_results = trainer.evaluate(data, split='val')
    test_results = trainer.evaluate(data, split='test')
    
    print(f"   Training Accuracy:   {train_results['accuracy']:.4f}")
    print(f"   Validation Accuracy: {val_results['accuracy']:.4f}")
    print(f"   Test Accuracy:       {test_results['accuracy']:.4f}")
    print(f"   Test F1-Score:       {test_results['f1_macro']:.4f}")
    
    return test_results


def visualize_results(trainer: GCNTrainer, data: Dict[str, torch.Tensor], 
                     G: nx.Graph, history: Dict):
    """
    Visualize training results and predictions
    
    Args:
        trainer: Trained model
        data: Graph data
        G: NetworkX graph
        history: Training history
    """
    print("🎨 Creating visualizations...")
    
    # Get predictions
    predictions, probabilities = trainer.predict(data)
    
    # Create visualizations
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. Original graph with true labels
    ax1 = axes[0, 0]
    pos = nx.spring_layout(G, seed=42)
    true_labels = data['labels'].numpy()
    nx.draw(G, pos, node_color=true_labels, cmap='viridis', 
            node_size=300, with_labels=True, ax=ax1)
    ax1.set_title('True Communities')
    ax1.axis('off')
    
    # 2. Predicted labels
    ax2 = axes[0, 1]
    pred_labels = predictions.numpy()
    nx.draw(G, pos, node_color=pred_labels, cmap='viridis',
            node_size=300, with_labels=True, ax=ax2)
    ax2.set_title('Predicted Communities')
    ax2.axis('off')
    
    # 3. Training curves
    ax3 = axes[1, 0]
    epochs = range(1, len(history['train_loss']) + 1)
    ax3.plot(epochs, history['train_loss'], 'b-', label='Training Loss', linewidth=2)
    ax3.plot(epochs, history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('Loss')
    ax3.set_title('Training Progress')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. Accuracy curves
    ax4 = axes[1, 1]
    ax4.plot(epochs, history['train_acc'], 'b-', label='Training Accuracy', linewidth=2)
    ax4.plot(epochs, history['val_acc'], 'r-', label='Validation Accuracy', linewidth=2)
    ax4.set_xlabel('Epoch')
    ax4.set_ylabel('Accuracy')
    ax4.set_title('Accuracy Progress')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # Print prediction confidence
    print("\n🔍 Prediction Analysis:")
    print("Node | True | Pred | Confidence | Correct")
    print("-" * 45)
    for i in range(len(predictions)):
        true_label = true_labels[i]
        pred_label = pred_labels[i]
        confidence = probabilities[i, pred_label].item()
        correct = "✓" if true_label == pred_label else "✗"
        print(f"{i:4d} | {true_label:4d} | {pred_label:4d} | {confidence:10.3f} | {correct:7s}")


def demonstrate_gcn_concepts():
    """
    Demonstrate key GCN concepts with explanations
    """
    print("\n" + "="*60)
    print("🧠 Understanding GCN Concepts")
    print("="*60)
    
    print("\n1. 📡 Message Passing:")
    print("   - Each node aggregates information from its neighbors")
    print("   - This allows nodes to learn from their local neighborhood")
    print("   - Multiple layers capture multi-hop relationships")
    
    print("\n2. 🔄 Normalization:")
    print("   - Adjacency matrix is normalized: D^(-1/2) A D^(-1/2)")
    print("   - Prevents features from exploding during propagation")
    print("   - Ensures stable training")
    
    print("\n3. 🎯 Inductive Bias:")
    print("   - GCNs assume that connected nodes have similar properties")
    print("   - This works well for homophilic graphs (similar nodes connect)")
    print("   - May struggle with heterophilic graphs")
    
    print("\n4. 🌐 Representation Learning:")
    print("   - Learns low-dimensional embeddings that preserve graph structure")
    print("   - Embeddings can be used for downstream tasks")
    print("   - Similar to how word embeddings work for text")


def main():
    """Main function running the complete example"""
    print("🎓 Basic GCN Tutorial - Node Classification")
    print("="*50)
    
    # Step 1: Create synthetic data
    data, G = create_simple_graph()
    
    # Step 2: Build model
    model = build_gcn_model(
        input_dim=data['features'].size(1),
        num_classes=len(data['labels'].unique())
    )
    
    # Step 3: Train model
    trainer, history = train_model(model, data)
    
    # Step 4: Evaluate model
    results = evaluate_model(trainer, data)
    
    # Step 5: Visualize results
    visualize_results(trainer, data, G, history)
    
    # Step 6: Educational content
    demonstrate_gcn_concepts()
    
    print("\n🎉 Tutorial completed successfully!")
    print("\nNext steps:")
    print("- Try modifying the graph structure")
    print("- Experiment with different model architectures")
    print("- Run the full demo suite: python run_demo.py")
    print("- Explore real-world applications in the applications/ folder")


if __name__ == "__main__":
    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    main()
