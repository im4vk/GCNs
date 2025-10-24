"""
Graph Convolutional Network Layers - Built from Scratch

This module implements various GCN layer types including:
- Basic GCN Layer (Kipf & Welling, 2017)
- GraphSAGE Layer (Hamilton et al., 2017)  
- Graph Attention Layer (Veličković et al., 2018)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple
import math


class GCNLayer(nn.Module):
    """
    Basic Graph Convolutional Layer
    
    Implements the GCN formulation from Kipf & Welling (2017):
    H^(l+1) = σ(D^(-1/2) A D^(-1/2) H^(l) W^(l))
    """
    
    def __init__(self, in_features: int, out_features: int, bias: bool = True, 
                 dropout: float = 0.0, activation: str = 'relu'):
        super(GCNLayer, self).__init__()
        
        self.in_features = in_features
        self.out_features = out_features
        self.dropout = dropout
        
        # Linear transformation
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        
        # Activation function
        if activation == 'relu':
            self.activation = F.relu
        elif activation == 'leaky_relu':
            self.activation = F.leaky_relu
        elif activation == 'tanh':
            self.activation = torch.tanh
        elif activation == 'none':
            self.activation = lambda x: x
        else:
            raise ValueError(f"Unknown activation: {activation}")
            
        self.reset_parameters()
    
    def reset_parameters(self):
        """Initialize parameters using Xavier uniform initialization"""
        stdv = 1.0 / math.sqrt(self.linear.weight.size(1))
        self.linear.weight.data.uniform_(-stdv, stdv)
        if self.linear.bias is not None:
            self.linear.bias.data.uniform_(-stdv, stdv)
    
    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Node features [num_nodes, in_features]
            adj: Normalized adjacency matrix [num_nodes, num_nodes]
            
        Returns:
            Updated node features [num_nodes, out_features]
        """
        # Apply dropout to input features
        x = F.dropout(x, self.dropout, training=self.training)
        
        # Linear transformation
        x = self.linear(x)
        
        # Graph convolution: multiply by adjacency matrix
        x = torch.mm(adj, x)
        
        # Apply activation
        x = self.activation(x)
        
        return x


class GraphSAGELayer(nn.Module):
    """
    GraphSAGE Layer with multiple aggregation functions
    
    Implements GraphSAGE from Hamilton et al. (2017)
    """
    
    def __init__(self, in_features: int, out_features: int, 
                 aggregation: str = 'mean', bias: bool = True,
                 dropout: float = 0.0, activation: str = 'relu'):
        super(GraphSAGELayer, self).__init__()
        
        self.in_features = in_features
        self.out_features = out_features
        self.aggregation = aggregation
        self.dropout = dropout
        
        # Self transformation
        self.self_linear = nn.Linear(in_features, out_features, bias=bias)
        
        # Neighbor transformation  
        self.neighbor_linear = nn.Linear(in_features, out_features, bias=bias)
        
        # Activation function
        if activation == 'relu':
            self.activation = F.relu
        elif activation == 'leaky_relu':
            self.activation = F.leaky_relu
        elif activation == 'tanh':
            self.activation = torch.tanh
        elif activation == 'none':
            self.activation = lambda x: x
        else:
            raise ValueError(f"Unknown activation: {activation}")
            
        self.reset_parameters()
    
    def reset_parameters(self):
        """Initialize parameters"""
        for linear in [self.self_linear, self.neighbor_linear]:
            stdv = 1.0 / math.sqrt(linear.weight.size(1))
            linear.weight.data.uniform_(-stdv, stdv)
            if linear.bias is not None:
                linear.bias.data.uniform_(-stdv, stdv)
    
    def aggregate_neighbors(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """Aggregate neighbor features"""
        if self.aggregation == 'mean':
            # Mean aggregation
            degree = adj.sum(dim=1, keepdim=True)
            degree[degree == 0] = 1  # Avoid division by zero
            neighbor_features = torch.mm(adj, x) / degree
            
        elif self.aggregation == 'max':
            # Max pooling aggregation
            num_nodes = x.size(0)
            neighbor_features = torch.zeros_like(x)
            
            for i in range(num_nodes):
                neighbors = adj[i].nonzero().squeeze()
                if neighbors.numel() > 0:
                    if neighbors.dim() == 0:
                        neighbors = neighbors.unsqueeze(0)
                    neighbor_features[i] = torch.max(x[neighbors], dim=0)[0]
                    
        elif self.aggregation == 'sum':
            # Sum aggregation
            neighbor_features = torch.mm(adj, x)
            
        else:
            raise ValueError(f"Unknown aggregation: {self.aggregation}")
            
        return neighbor_features
    
    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Node features [num_nodes, in_features] 
            adj: Adjacency matrix [num_nodes, num_nodes]
            
        Returns:
            Updated node features [num_nodes, out_features]
        """
        # Apply dropout
        x = F.dropout(x, self.dropout, training=self.training)
        
        # Self transformation
        self_features = self.self_linear(x)
        
        # Aggregate and transform neighbor features
        neighbor_features = self.aggregate_neighbors(x, adj)
        neighbor_features = self.neighbor_linear(neighbor_features)
        
        # Combine self and neighbor features
        output = self_features + neighbor_features
        
        # Apply activation
        output = self.activation(output)
        
        # L2 normalization (as in original paper)
        output = F.normalize(output, p=2, dim=1)
        
        return output


class GATLayer(nn.Module):
    """
    Graph Attention Layer
    
    Implements Graph Attention Networks from Veličković et al. (2018)
    """
    
    def __init__(self, in_features: int, out_features: int, 
                 num_heads: int = 1, dropout: float = 0.0,
                 alpha: float = 0.2, concat: bool = True):
        super(GATLayer, self).__init__()
        
        self.in_features = in_features
        self.out_features = out_features
        self.num_heads = num_heads
        self.dropout = dropout
        self.alpha = alpha  # LeakyReLU negative slope
        self.concat = concat
        
        # Linear transformation for each attention head
        self.W = nn.Parameter(torch.empty(size=(num_heads, in_features, out_features)))
        
        # Attention mechanism parameters
        self.a = nn.Parameter(torch.empty(size=(num_heads, 2 * out_features, 1)))
        
        # LeakyReLU activation
        self.leakyrelu = nn.LeakyReLU(self.alpha)
        
        self.reset_parameters()
    
    def reset_parameters(self):
        """Initialize parameters using Xavier uniform"""
        nn.init.xavier_uniform_(self.W.data, gain=1.414)
        nn.init.xavier_uniform_(self.a.data, gain=1.414)
    
    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Node features [num_nodes, in_features]
            adj: Adjacency matrix [num_nodes, num_nodes] 
            
        Returns:
            Updated node features [num_nodes, out_features * num_heads] if concat
                                  [num_nodes, out_features] if not concat
        """
        num_nodes = x.size(0)
        
        # Apply dropout to input
        x = F.dropout(x, self.dropout, training=self.training)
        
        # Linear transformation for each head: [num_heads, num_nodes, out_features]
        h = torch.matmul(x.unsqueeze(0), self.W)  # [num_heads, num_nodes, out_features]
        
        # Compute attention coefficients
        attention_outputs = []
        
        for head in range(self.num_heads):
            h_head = h[head]  # [num_nodes, out_features]
            
            # Self-attention mechanism
            a_input = self._prepare_attentional_mechanism_input(h_head)
            e = self.leakyrelu(torch.matmul(a_input, self.a[head]).squeeze(2))
            
            # Mask attention weights for non-adjacent nodes
            zero_vec = -9e15 * torch.ones_like(e)
            attention = torch.where(adj > 0, e, zero_vec)
            
            # Apply softmax
            attention = F.softmax(attention, dim=1)
            attention = F.dropout(attention, self.dropout, training=self.training)
            
            # Apply attention to features
            h_prime = torch.matmul(attention, h_head)
            attention_outputs.append(h_prime)
        
        if self.concat:
            # Concatenate multi-head outputs
            output = torch.cat(attention_outputs, dim=1)
        else:
            # Average multi-head outputs
            output = torch.stack(attention_outputs, dim=0).mean(dim=0)
            
        return output
    
    def _prepare_attentional_mechanism_input(self, h: torch.Tensor) -> torch.Tensor:
        """
        Prepare input for attention mechanism by creating pairwise concatenations
        
        Args:
            h: Node features [num_nodes, out_features]
            
        Returns:
            Pairwise concatenated features [num_nodes, num_nodes, 2 * out_features]
        """
        num_nodes = h.size(0)
        out_features = h.size(1)
        
        # Repeat for pairwise combinations
        h_repeated_in_chunks = h.repeat_interleave(num_nodes, dim=0)
        h_repeated_alternating = h.repeat(num_nodes, 1)
        
        # Concatenate to get [num_nodes * num_nodes, 2 * out_features]
        all_combinations = torch.cat([h_repeated_in_chunks, h_repeated_alternating], dim=1)
        
        # Reshape to [num_nodes, num_nodes, 2 * out_features]
        return all_combinations.view(num_nodes, num_nodes, 2 * out_features)


class MultiScaleGCNLayer(nn.Module):
    """
    Multi-scale GCN layer that captures information at different scales
    """
    
    def __init__(self, in_features: int, out_features: int, scales: list = [1, 2, 3]):
        super(MultiScaleGCNLayer, self).__init__()
        
        self.scales = scales
        self.num_scales = len(scales)
        
        # Different GCN layers for different scales
        self.gcn_layers = nn.ModuleList([
            GCNLayer(in_features, out_features // self.num_scales) 
            for _ in scales
        ])
        
        # Combination layer
        self.combine = nn.Linear(out_features, out_features)
    
    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """Apply GCN at multiple scales and combine results"""
        outputs = []
        
        current_adj = adj
        for i, scale in enumerate(self.scales):
            # Apply GCN at current scale
            out = self.gcn_layers[i](x, current_adj)
            outputs.append(out)
            
            # Increase scale by matrix multiplication (higher-order neighbors)
            if i < len(self.scales) - 1:
                current_adj = torch.mm(current_adj, adj)
        
        # Concatenate and combine
        combined = torch.cat(outputs, dim=1)
        result = self.combine(combined)
        
        return result
