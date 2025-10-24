"""
Graph Convolutional Networks - Core Implementation

This module provides from-scratch implementations of various GCN architectures
including basic GCN, GraphSAGE, and Graph Attention Networks (GAT).
"""

from .layers import GCNLayer, GraphSAGELayer, GATLayer
from .models import GCNModel, GraphSAGEModel, GATModel
from .utils import GraphUtils, DataLoader, Visualizer
from .trainer import GCNTrainer

__version__ = "1.0.0"
__author__ = "AI Assistant"

__all__ = [
    "GCNLayer", "GraphSAGELayer", "GATLayer",
    "GCNModel", "GraphSAGEModel", "GATModel", 
    "GraphUtils", "DataLoader", "Visualizer",
    "GCNTrainer"
]
