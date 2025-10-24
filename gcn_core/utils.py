"""
Utility functions for Graph Convolutional Networks

Includes graph processing, data loading, visualization, and helper functions
"""

import torch
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple, List, Optional, Dict, Any
import scipy.sparse as sp
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import pickle
import json


class GraphUtils:
    """Utility functions for graph processing and manipulation"""
    
    @staticmethod
    def normalize_adjacency(adj: torch.Tensor, self_loops: bool = True) -> torch.Tensor:
        """
        Normalize adjacency matrix using D^(-1/2) A D^(-1/2)
        
        Args:
            adj: Adjacency matrix [num_nodes, num_nodes]
            self_loops: Whether to add self loops
            
        Returns:
            Normalized adjacency matrix
        """
        if self_loops:
            # Add self loops
            adj = adj + torch.eye(adj.size(0), device=adj.device)
        
        # Compute degree matrix
        degree = adj.sum(dim=1)
        degree_inv_sqrt = torch.pow(degree, -0.5)
        degree_inv_sqrt[degree_inv_sqrt == float('inf')] = 0
        
        # Create degree matrix
        degree_matrix = torch.diag(degree_inv_sqrt)
        
        # Normalize: D^(-1/2) A D^(-1/2)
        normalized_adj = torch.mm(torch.mm(degree_matrix, adj), degree_matrix)
        
        return normalized_adj
    
    @staticmethod
    def sparse_mx_to_torch_sparse_tensor(sparse_mx):
        """Convert scipy sparse matrix to torch sparse tensor"""
        sparse_mx = sparse_mx.tocoo().astype(np.float32)
        indices = torch.from_numpy(
            np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64)
        )
        values = torch.from_numpy(sparse_mx.data)
        shape = torch.Size(sparse_mx.shape)
        return torch.sparse_coo_tensor(indices, values, shape)
    
    @staticmethod
    def create_random_graph(num_nodes: int, edge_prob: float = 0.1,
                          feature_dim: int = 32, num_classes: int = 7) -> Dict[str, torch.Tensor]:
        """
        Create a random graph for testing
        
        Args:
            num_nodes: Number of nodes
            edge_prob: Probability of edge between any two nodes
            feature_dim: Dimension of node features
            num_classes: Number of node classes
            
        Returns:
            Dictionary with graph data
        """
        # Create random adjacency matrix
        adj = torch.rand(num_nodes, num_nodes) < edge_prob
        adj = adj.float()
        
        # Make symmetric and remove self loops
        adj = (adj + adj.t()) / 2
        adj = adj - torch.diag(torch.diag(adj))
        
        # Create random features
        features = torch.randn(num_nodes, feature_dim)
        
        # Create random labels
        labels = torch.randint(0, num_classes, (num_nodes,))
        
        # Create train/val/test splits
        train_mask = torch.zeros(num_nodes, dtype=torch.bool)
        val_mask = torch.zeros(num_nodes, dtype=torch.bool)
        test_mask = torch.zeros(num_nodes, dtype=torch.bool)
        
        indices = torch.randperm(num_nodes)
        train_size = int(0.6 * num_nodes)
        val_size = int(0.2 * num_nodes)
        
        train_mask[indices[:train_size]] = True
        val_mask[indices[train_size:train_size + val_size]] = True
        test_mask[indices[train_size + val_size:]] = True
        
        return {
            'features': features,
            'adj': adj,
            'labels': labels,
            'train_mask': train_mask,
            'val_mask': val_mask,
            'test_mask': test_mask
        }
    
    @staticmethod
    def graph_from_networkx(G: nx.Graph, feature_dim: int = None) -> Dict[str, torch.Tensor]:
        """
        Convert NetworkX graph to PyTorch tensors
        
        Args:
            G: NetworkX graph
            feature_dim: Dimension for random features (if None, use node attributes)
            
        Returns:
            Dictionary with graph data
        """
        # Get adjacency matrix
        adj = torch.tensor(nx.adjacency_matrix(G).toarray(), dtype=torch.float)
        
        # Get or create features
        num_nodes = len(G.nodes)
        if feature_dim is not None:
            # Create random features
            features = torch.randn(num_nodes, feature_dim)
        else:
            # Try to extract features from node attributes
            node_attrs = list(G.nodes(data=True))
            if node_attrs[0][1]:  # If nodes have attributes
                attr_keys = list(node_attrs[0][1].keys())
                features = torch.tensor([
                    [data.get(key, 0) for key in attr_keys] 
                    for _, data in node_attrs
                ], dtype=torch.float)
            else:
                # Use one-hot encoding of node indices
                features = torch.eye(num_nodes)
        
        # Extract labels if available
        labels = None
        if 'label' in node_attrs[0][1]:
            labels = torch.tensor([data.get('label', 0) for _, data in node_attrs])
        
        result = {
            'features': features,
            'adj': adj,
            'num_nodes': num_nodes
        }
        
        if labels is not None:
            result['labels'] = labels
        
        return result
    
    @staticmethod
    def get_laplacian(adj: torch.Tensor, normalized: bool = True) -> torch.Tensor:
        """
        Compute graph Laplacian matrix
        
        Args:
            adj: Adjacency matrix
            normalized: Whether to compute normalized Laplacian
            
        Returns:
            Laplacian matrix
        """
        degree = adj.sum(dim=1)
        
        if normalized:
            # Normalized Laplacian: I - D^(-1/2) A D^(-1/2)
            degree_inv_sqrt = torch.pow(degree, -0.5)
            degree_inv_sqrt[degree_inv_sqrt == float('inf')] = 0
            degree_matrix = torch.diag(degree_inv_sqrt)
            
            normalized_adj = torch.mm(torch.mm(degree_matrix, adj), degree_matrix)
            laplacian = torch.eye(adj.size(0), device=adj.device) - normalized_adj
        else:
            # Unnormalized Laplacian: D - A
            degree_matrix = torch.diag(degree)
            laplacian = degree_matrix - adj
        
        return laplacian


class DataLoader:
    """Data loading utilities for various graph datasets"""
    
    def __init__(self, data_dir: str = 'data'):
        self.data_dir = data_dir
        
    def load_karate_club(self) -> Dict[str, torch.Tensor]:
        """Load Zachary's Karate Club dataset"""
        G = nx.karate_club_graph()
        
        # Extract community labels
        communities = {node: G.nodes[node]['club'] for node in G.nodes()}
        label_encoder = LabelEncoder()
        labels = label_encoder.fit_transform(list(communities.values()))
        
        # Add labels to graph
        for i, (node, label) in enumerate(zip(G.nodes(), labels)):
            G.nodes[node]['label'] = label
        
        # Convert to tensors
        data = GraphUtils.graph_from_networkx(G, feature_dim=34)
        data['labels'] = torch.tensor(labels, dtype=torch.long)
        
        # Create train/val/test splits
        num_nodes = len(G.nodes)
        train_mask = torch.zeros(num_nodes, dtype=torch.bool)
        val_mask = torch.zeros(num_nodes, dtype=torch.bool)
        test_mask = torch.zeros(num_nodes, dtype=torch.bool)
        
        # Use community structure for splits
        community_0 = [i for i, label in enumerate(labels) if label == 0]
        community_1 = [i for i, label in enumerate(labels) if label == 1]
        
        train_mask[community_0[:len(community_0)//2]] = True
        train_mask[community_1[:len(community_1)//2]] = True
        
        val_mask[community_0[len(community_0)//2:len(community_0)*3//4]] = True
        val_mask[community_1[len(community_1)//2:len(community_1)*3//4]] = True
        
        test_mask[community_0[len(community_0)*3//4:]] = True
        test_mask[community_1[len(community_1)*3//4:]] = True
        
        data.update({
            'train_mask': train_mask,
            'val_mask': val_mask,
            'test_mask': test_mask
        })
        
        return data
    
    def load_cora_like_dataset(self, num_nodes: int = 2708, num_features: int = 1433,
                              num_classes: int = 7) -> Dict[str, torch.Tensor]:
        """Create a Cora-like citation network dataset"""
        # Create citation network structure
        G = nx.barabasi_albert_graph(num_nodes, 3)  # Scale-free network
        
        # Add some clustering
        communities = nx.community.greedy_modularity_communities(G)
        
        # Assign labels based on communities
        labels = torch.zeros(num_nodes, dtype=torch.long)
        for i, community in enumerate(communities[:num_classes]):
            for node in community:
                labels[node] = i
        
        # Create features (simulate bag-of-words)
        features = torch.zeros(num_nodes, num_features)
        for i in range(num_nodes):
            # Each node has some random "words"
            num_words = torch.randint(5, 20, (1,)).item()
            word_indices = torch.randperm(num_features)[:num_words]
            features[i, word_indices] = torch.rand(num_words)
        
        # Convert to graph data
        data = GraphUtils.graph_from_networkx(G)
        data['features'] = features
        data['labels'] = labels
        
        # Create splits
        num_per_class = 20  # Training examples per class
        train_mask = torch.zeros(num_nodes, dtype=torch.bool)
        val_mask = torch.zeros(num_nodes, dtype=torch.bool)
        test_mask = torch.zeros(num_nodes, dtype=torch.bool)
        
        for c in range(num_classes):
            class_indices = (labels == c).nonzero().squeeze()
            if class_indices.numel() > 0:
                if class_indices.dim() == 0:
                    class_indices = class_indices.unsqueeze(0)
                
                # Train: first num_per_class examples
                train_indices = class_indices[:num_per_class]
                train_mask[train_indices] = True
                
                # Val: next 30 examples
                val_indices = class_indices[num_per_class:num_per_class + 30]
                val_mask[val_indices] = True
                
                # Test: remaining examples
                test_indices = class_indices[num_per_class + 30:]
                test_mask[test_indices] = True
        
        data.update({
            'train_mask': train_mask,
            'val_mask': val_mask,
            'test_mask': test_mask
        })
        
        return data


class Visualizer:
    """Visualization utilities for graphs and GCN results"""
    
    def __init__(self, figsize: Tuple[int, int] = (12, 8)):
        self.figsize = figsize
        plt.style.use('seaborn-v0_8')
    
    def plot_graph(self, adj: torch.Tensor, features: torch.Tensor = None,
                   labels: torch.Tensor = None, node_colors: List = None,
                   title: str = "Graph Visualization", save_path: str = None):
        """
        Plot graph structure with optional node coloring
        
        Args:
            adj: Adjacency matrix
            features: Node features (optional)
            labels: Node labels for coloring (optional)
            node_colors: Custom node colors (optional)
            title: Plot title
            save_path: Path to save figure (optional)
        """
        # Convert to NetworkX
        G = nx.from_numpy_array(adj.cpu().numpy())
        
        plt.figure(figsize=self.figsize)
        
        # Choose layout
        if len(G.nodes) <= 50:
            pos = nx.spring_layout(G, k=1, iterations=50)
        else:
            pos = nx.spring_layout(G, k=0.5, iterations=20)
        
        # Determine node colors
        if node_colors is not None:
            colors = node_colors
        elif labels is not None:
            colors = labels.cpu().numpy()
            plt.colorbar(plt.cm.ScalarMappable(cmap='tab10'), label='Node Classes')
        else:
            colors = 'lightblue'
        
        # Draw graph
        nx.draw(G, pos, 
                node_color=colors,
                node_size=300,
                with_labels=len(G.nodes) <= 50,
                font_size=8,
                font_weight='bold',
                edge_color='gray',
                alpha=0.7,
                cmap='tab10')
        
        plt.title(title, fontsize=16, fontweight='bold')
        plt.axis('off')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_training_curves(self, train_losses: List[float], val_losses: List[float],
                           train_accs: List[float], val_accs: List[float],
                           title: str = "Training Progress", save_path: str = None):
        """Plot training and validation curves"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=self.figsize)
        
        epochs = range(1, len(train_losses) + 1)
        
        # Loss curves
        ax1.plot(epochs, train_losses, 'b-', label='Training Loss', linewidth=2)
        ax1.plot(epochs, val_losses, 'r-', label='Validation Loss', linewidth=2)
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Loss Curves')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Accuracy curves
        ax2.plot(epochs, train_accs, 'b-', label='Training Accuracy', linewidth=2)
        ax2.plot(epochs, val_accs, 'r-', label='Validation Accuracy', linewidth=2)
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy')
        ax2.set_title('Accuracy Curves')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_attention_weights(self, attention_weights: torch.Tensor, 
                             adj: torch.Tensor, node_labels: List[str] = None,
                             title: str = "Attention Weights", save_path: str = None):
        """Visualize attention weights from GAT"""
        plt.figure(figsize=self.figsize)
        
        # Only show attention for connected nodes
        masked_attention = attention_weights * adj
        
        # Create heatmap
        sns.heatmap(masked_attention.cpu().numpy(),
                   annot=len(masked_attention) <= 20,
                   cmap='Blues',
                   xticklabels=node_labels,
                   yticklabels=node_labels,
                   cbar_kws={'label': 'Attention Weight'})
        
        plt.title(title, fontsize=16, fontweight='bold')
        plt.xlabel('Target Nodes')
        plt.ylabel('Source Nodes')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_node_embeddings(self, embeddings: torch.Tensor, labels: torch.Tensor,
                           method: str = 'tsne', title: str = "Node Embeddings",
                           save_path: str = None):
        """Visualize node embeddings using dimensionality reduction"""
        from sklearn.manifold import TSNE
        from sklearn.decomposition import PCA
        
        # Reduce to 2D
        if method == 'tsne':
            reducer = TSNE(n_components=2, random_state=42)
        elif method == 'pca':
            reducer = PCA(n_components=2, random_state=42)
        else:
            raise ValueError("Method must be 'tsne' or 'pca'")
        
        embeddings_2d = reducer.fit_transform(embeddings.detach().cpu().numpy())
        
        plt.figure(figsize=self.figsize)
        
        # Plot embeddings colored by labels
        scatter = plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1],
                            c=labels.cpu().numpy(), cmap='tab10', s=50, alpha=0.7)
        
        plt.colorbar(scatter, label='Node Classes')
        plt.title(f"{title} ({method.upper()})", fontsize=16, fontweight='bold')
        plt.xlabel(f'{method.upper()} Component 1')
        plt.ylabel(f'{method.upper()} Component 2')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_graph_metrics(self, metrics: Dict[str, Any], title: str = "Graph Metrics",
                          save_path: str = None):
        """Plot various graph metrics"""
        fig, axes = plt.subplots(2, 2, figsize=self.figsize)
        axes = axes.ravel()
        
        # Degree distribution
        if 'degree_dist' in metrics:
            axes[0].hist(metrics['degree_dist'], bins=20, alpha=0.7, color='skyblue')
            axes[0].set_title('Degree Distribution')
            axes[0].set_xlabel('Degree')
            axes[0].set_ylabel('Frequency')
        
        # Clustering coefficient
        if 'clustering' in metrics:
            axes[1].hist(metrics['clustering'], bins=20, alpha=0.7, color='lightgreen')
            axes[1].set_title('Clustering Coefficient Distribution')
            axes[1].set_xlabel('Clustering Coefficient')
            axes[1].set_ylabel('Frequency')
        
        # Path lengths
        if 'path_lengths' in metrics:
            axes[2].hist(metrics['path_lengths'], bins=20, alpha=0.7, color='salmon')
            axes[2].set_title('Shortest Path Lengths')
            axes[2].set_xlabel('Path Length')
            axes[2].set_ylabel('Frequency')
        
        # Centrality
        if 'centrality' in metrics:
            axes[3].hist(metrics['centrality'], bins=20, alpha=0.7, color='gold')
            axes[3].set_title('Betweenness Centrality')
            axes[3].set_xlabel('Centrality')
            axes[3].set_ylabel('Frequency')
        
        plt.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
