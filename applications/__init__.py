"""
Real-world applications of Graph Convolutional Networks

This module contains implementations for various domains:
- Social Network Analysis
- Molecular Property Prediction  
- Urban Traffic Prediction
- Knowledge Graph Reasoning
"""

from .social_network import SocialNetworkAnalysis
from .molecular_prediction import MolecularPropertyPredictor
from .traffic_prediction import UrbanTrafficPredictor

__all__ = [
    'SocialNetworkAnalysis',
    'MolecularPropertyPredictor', 
    'UrbanTrafficPredictor'
]
