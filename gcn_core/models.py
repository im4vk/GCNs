"""
Graph Convolutional Network Models

Complete model implementations built on top of custom GCN layers
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple
from .layers import GCNLayer, GraphSAGELayer, GATLayer, MultiScaleGCNLayer


class GCNModel(nn.Module):
    """
    Multi-layer Graph Convolutional Network
    
    Supports various tasks:
    - Node classification
    - Graph classification  
    - Link prediction
    - Node embedding
    """
    
    def __init__(self, input_dim: int, hidden_dims: List[int], output_dim: int,
                 dropout: float = 0.5, activation: str = 'relu', 
                 task_type: str = 'node_classification'):
        super(GCNModel, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.output_dim = output_dim
        self.dropout = dropout
        self.task_type = task_type
        
        # Build layer dimensions
        layer_dims = [input_dim] + hidden_dims + [output_dim]
        
        # Create GCN layers
        self.layers = nn.ModuleList()
        for i in range(len(layer_dims) - 1):
            # Last layer usually doesn't have activation for classification
            layer_activation = activation if i < len(layer_dims) - 2 else 'none'
            
            self.layers.append(GCNLayer(
                in_features=layer_dims[i],
                out_features=layer_dims[i + 1],
                dropout=dropout if i < len(layer_dims) - 2 else 0.0,
                activation=layer_activation
            ))
        
        # Task-specific heads
        if task_type == 'graph_classification':
            self.pool = nn.AdaptiveAvgPool1d(1)
            self.classifier = nn.Linear(output_dim, output_dim)
        elif task_type == 'link_prediction':
            self.link_predictor = nn.Bilinear(output_dim, output_dim, 1)
    
    def forward(self, x: torch.Tensor, adj: torch.Tensor, 
                batch: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Node features [num_nodes, input_dim]
            adj: Adjacency matrix [num_nodes, num_nodes]
            batch: Batch assignment for graph classification [num_nodes]
            
        Returns:
            Output based on task type
        """
        # Apply GCN layers
        h = x
        for layer in self.layers:
            h = layer(h, adj)
        
        # Task-specific output processing
        if self.task_type == 'node_classification':
            return F.log_softmax(h, dim=1)
        
        elif self.task_type in ['graph_classification', 'graph_regression']:
            # Global pooling for graph-level representation
            if batch is not None:
                # Batch-wise pooling
                graph_embeddings = self._global_pool(h, batch)
            else:
                # Single graph
                graph_embeddings = torch.mean(h, dim=0, keepdim=True)
            
            # For classification, use classifier layer; for regression, use direct output
            if self.task_type == 'graph_classification':
                # Return raw logits for proper loss computation
                # BCEWithLogitsLoss needs raw outputs, not log probabilities
                return self.classifier(graph_embeddings)
            else:  # graph_regression
                # For regression, we need a linear layer to map to the output dimension
                if not hasattr(self, 'regressor'):
                    self.regressor = nn.Linear(graph_embeddings.size(-1), 1).to(graph_embeddings.device)
                return self.regressor(graph_embeddings)
        
        elif self.task_type == 'link_prediction':
            return h  # Return node embeddings for link prediction
        
        else:
            return h  # Return embeddings
    
    def _global_pool(self, x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        """Global pooling for graph classification with proper gradient flow"""
        # Use manual pooling that preserves gradients
        batch_size = int(batch.max().item()) + 1
        
        # Use scatter operation equivalent with proper gradient flow
        pooled_list = []
        for i in range(batch_size):
            mask = batch == i
            if mask.sum() > 0:
                # This preserves gradients properly
                pooled_list.append(torch.mean(x[mask], dim=0, keepdim=True))
            else:
                # Create zero tensor with gradients
                pooled_list.append(torch.zeros(1, x.size(1), device=x.device, dtype=x.dtype))
        
        return torch.cat(pooled_list, dim=0)
    
    def predict_links(self, node_embeddings: torch.Tensor, 
                     edge_index: torch.Tensor) -> torch.Tensor:
        """Predict link probabilities"""
        row, col = edge_index
        return torch.sigmoid(self.link_predictor(
            node_embeddings[row], node_embeddings[col]
        )).squeeze()


class GraphSAGEModel(nn.Module):
    """
    GraphSAGE Model for inductive learning
    """
    
    def __init__(self, input_dim: int, hidden_dims: List[int], output_dim: int,
                 aggregation: str = 'mean', dropout: float = 0.5):
        super(GraphSAGEModel, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.output_dim = output_dim
        
        # Build layer dimensions
        layer_dims = [input_dim] + hidden_dims + [output_dim]
        
        # Create GraphSAGE layers
        self.layers = nn.ModuleList()
        for i in range(len(layer_dims) - 1):
            activation = 'relu' if i < len(layer_dims) - 2 else 'none'
            
            self.layers.append(GraphSAGELayer(
                in_features=layer_dims[i],
                out_features=layer_dims[i + 1],
                aggregation=aggregation,
                dropout=dropout if i < len(layer_dims) - 2 else 0.0,
                activation=activation
            ))
    
    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """Forward pass"""
        h = x
        for layer in self.layers:
            h = layer(h, adj)
        
        return F.log_softmax(h, dim=1)


class GATModel(nn.Module):
    """
    Graph Attention Network Model
    """
    
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int,
                 num_heads: int = 8, dropout: float = 0.6, alpha: float = 0.2):
        super(GATModel, self).__init__()
        
        self.dropout = dropout
        
        # First attention layer (multi-head)
        self.attention1 = GATLayer(
            in_features=input_dim,
            out_features=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            alpha=alpha,
            concat=True
        )
        
        # Second attention layer (single head for output)
        self.attention2 = GATLayer(
            in_features=hidden_dim * num_heads,
            out_features=output_dim,
            num_heads=1,
            dropout=dropout,
            alpha=alpha,
            concat=False
        )
    
    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """Forward pass"""
        x = F.dropout(x, self.dropout, training=self.training)
        x = self.attention1(x, adj)
        x = F.dropout(x, self.dropout, training=self.training)
        x = self.attention2(x, adj)
        
        return F.log_softmax(x, dim=1)


class HybridGCNModel(nn.Module):
    """
    Hybrid model combining different GCN variants
    """
    
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int,
                 use_attention: bool = True, use_sage: bool = True,
                 use_multiscale: bool = True):
        super(HybridGCNModel, self).__init__()
        
        self.use_attention = use_attention
        self.use_sage = use_sage 
        self.use_multiscale = use_multiscale
        
        components = []
        total_features = 0
        
        # Basic GCN component
        self.gcn = GCNLayer(input_dim, hidden_dim // 4)
        components.append('gcn')
        total_features += hidden_dim // 4
        
        # GraphSAGE component
        if use_sage:
            self.sage = GraphSAGELayer(input_dim, hidden_dim // 4, aggregation='mean')
            components.append('sage')
            total_features += hidden_dim // 4
        
        # Attention component
        if use_attention:
            self.gat = GATLayer(input_dim, hidden_dim // 4, num_heads=1, concat=False)
            components.append('gat')
            total_features += hidden_dim // 4
        
        # Multi-scale component
        if use_multiscale:
            self.multiscale = MultiScaleGCNLayer(input_dim, hidden_dim // 4)
            components.append('multiscale')
            total_features += hidden_dim // 4
        
        # Fusion layer
        self.fusion = nn.Sequential(
            nn.Linear(total_features, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim, output_dim)
        )
        
        self.components = components
    
    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """Forward pass combining all components"""
        features = []
        
        # Basic GCN
        gcn_out = self.gcn(x, adj)
        features.append(gcn_out)
        
        # GraphSAGE
        if self.use_sage:
            sage_out = self.sage(x, adj)
            features.append(sage_out)
        
        # GAT
        if self.use_attention:
            gat_out = self.gat(x, adj)
            features.append(gat_out)
        
        # Multi-scale
        if self.use_multiscale:
            ms_out = self.multiscale(x, adj)
            features.append(ms_out)
        
        # Combine features
        combined = torch.cat(features, dim=1)
        
        # Final prediction
        output = self.fusion(combined)
        
        return F.log_softmax(output, dim=1)


class DeepGCNModel(nn.Module):
    """
    Very deep GCN with residual connections and batch normalization
    """
    
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int,
                 num_layers: int = 16, dropout: float = 0.5):
        super(DeepGCNModel, self).__init__()
        
        self.num_layers = num_layers
        
        # Input projection
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        
        # Deep GCN layers with residual connections
        self.gcn_layers = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        
        for i in range(num_layers):
            self.gcn_layers.append(GCNLayer(
                hidden_dim, hidden_dim, dropout=dropout, activation='relu'
            ))
            self.batch_norms.append(nn.BatchNorm1d(hidden_dim))
        
        # Output layer
        self.output_layer = nn.Linear(hidden_dim, output_dim)
    
    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """Forward pass with residual connections"""
        # Input projection
        h = self.input_proj(x)
        h = F.relu(h)
        
        # Deep layers with residual connections
        for i in range(self.num_layers):
            residual = h
            
            # GCN layer
            h = self.gcn_layers[i](h, adj)
            
            # Batch normalization
            h = self.batch_norms[i](h)
            
            # Residual connection (every 2 layers)
            if i % 2 == 1 and i > 0:
                h = h + residual
        
        # Output
        h = self.output_layer(h)
        
        return F.log_softmax(h, dim=1)


class AdaptiveGCNModel(nn.Module):
    """
    Adaptive GCN that learns to weight different aggregation schemes
    """
    
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super(AdaptiveGCNModel, self).__init__()
        
        # Different aggregation schemes
        self.gcn_mean = GCNLayer(input_dim, hidden_dim)
        self.sage_mean = GraphSAGELayer(input_dim, hidden_dim, aggregation='mean')
        self.sage_max = GraphSAGELayer(input_dim, hidden_dim, aggregation='max')
        self.gat = GATLayer(input_dim, hidden_dim, num_heads=1, concat=False)
        
        # Attention weights for different schemes
        self.attention_weights = nn.Parameter(torch.ones(4) / 4)
        
        # Output layer
        self.output = nn.Linear(hidden_dim, output_dim)
    
    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """Forward pass with adaptive weighting"""
        # Compute outputs from different schemes
        out_gcn = self.gcn_mean(x, adj)
        out_sage_mean = self.sage_mean(x, adj)
        out_sage_max = self.sage_max(x, adj)
        out_gat = self.gat(x, adj)
        
        # Normalize attention weights
        weights = F.softmax(self.attention_weights, dim=0)
        
        # Weighted combination
        combined = (weights[0] * out_gcn + 
                   weights[1] * out_sage_mean +
                   weights[2] * out_sage_max + 
                   weights[3] * out_gat)
        
        # Final output
        output = self.output(combined)
        
        return F.log_softmax(output, dim=1)
