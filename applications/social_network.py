"""
Social Network Analysis with Graph Convolutional Networks

Comprehensive suite of social network analysis tools including:
- Community detection
- Influence prediction
- Friend recommendation
- Sentiment propagation
- Network evolution analysis
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional, Any
import random
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import train_test_split
import pandas as pd
from datetime import datetime, timedelta

from gcn_core import GCNModel, GraphSAGEModel, GATModel, GCNTrainer
from gcn_core.utils import GraphUtils, DataLoader, Visualizer


class SocialNetworkAnalysis:
    """
    Comprehensive social network analysis using GCNs
    
    Features:
    - Community detection with GCNs
    - Influence prediction and cascade modeling
    - Link prediction for friend recommendations
    - Sentiment analysis and propagation
    - Network evolution and temporal analysis
    """
    
    def __init__(self, device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.graph = None
        self.node_features = None
        self.community_model = None
        self.influence_model = None
        self.link_model = None
        self.sentiment_model = None
        
        self.visualizer = Visualizer()
        self.data_loader = DataLoader()
    
    def load_karate_club_dataset(self) -> Dict[str, torch.Tensor]:
        """Load Zachary's Karate Club dataset for community detection"""
        print("Loading Zachary's Karate Club dataset...")
        
        # Load the classic dataset
        self.data = self.data_loader.load_karate_club()
        self.graph = nx.karate_club_graph()
        
        print(f"Loaded graph with {len(self.graph.nodes)} nodes and {len(self.graph.edges)} edges")
        return self.data
    
    def create_facebook_like_network(self, num_users: int = 1000, 
                                   num_communities: int = 5) -> Dict[str, torch.Tensor]:
        """
        Create a realistic Facebook-like social network
        
        Args:
            num_users: Number of users in the network
            num_communities: Number of communities to create
            
        Returns:
            Graph data dictionary
        """
        print(f"Creating Facebook-like network with {num_users} users and {num_communities} communities...")
        
        # Create community structure using stochastic block model
        community_sizes = [num_users // num_communities] * num_communities
        community_sizes[0] += num_users % num_communities  # Add remainder to first community
        
        # Probabilities for connections
        p_within = 0.3  # High probability within communities
        p_between = 0.01  # Low probability between communities
        
        prob_matrix = np.full((num_communities, num_communities), p_between)
        np.fill_diagonal(prob_matrix, p_within)
        
        # Generate graph
        self.graph = nx.stochastic_block_model(community_sizes, prob_matrix)
        
        # Add user attributes
        self._add_user_attributes()
        
        # Convert to tensor format
        self.data = self._facebook_graph_to_tensors()
        
        print(f"Created network with {len(self.graph.nodes)} users and {len(self.graph.edges)} connections")
        return self.data
    
    def _add_user_attributes(self):
        """Add realistic user attributes to the Facebook-like network"""
        ages = np.random.normal(30, 12, len(self.graph.nodes))
        ages = np.clip(ages, 13, 80).astype(int)
        
        interests = ['sports', 'music', 'movies', 'technology', 'travel', 'food', 'books', 'gaming']
        
        for i, node in enumerate(self.graph.nodes):
            # Basic demographics
            self.graph.nodes[node]['age'] = ages[i]
            self.graph.nodes[node]['gender'] = random.choice(['M', 'F', 'Other'])
            
            # Interests (each user has 2-5 interests)
            num_interests = random.randint(2, 5)
            user_interests = random.sample(interests, num_interests)
            for interest in interests:
                self.graph.nodes[node][f'interest_{interest}'] = 1 if interest in user_interests else 0
            
            # Activity level
            self.graph.nodes[node]['activity_level'] = random.uniform(0, 1)
            
            # Influence score (based on degree and activity)
            degree = self.graph.degree[node]
            activity = self.graph.nodes[node]['activity_level']
            self.graph.nodes[node]['influence_score'] = (degree * 0.7 + activity * 0.3)
    
    def _facebook_graph_to_tensors(self) -> Dict[str, torch.Tensor]:
        """Convert Facebook-like NetworkX graph to tensor format"""
        num_nodes = len(self.graph.nodes)
        
        # Adjacency matrix
        adj = torch.tensor(nx.adjacency_matrix(self.graph).toarray(), dtype=torch.float)
        
        # Node features
        feature_names = ['age', 'activity_level', 'influence_score'] + \
                       [f'interest_{interest}' for interest in ['sports', 'music', 'movies', 'technology', 'travel', 'food', 'books', 'gaming']]
        
        features = torch.zeros(num_nodes, len(feature_names))
        
        for i, node in enumerate(self.graph.nodes):
            for j, feature in enumerate(feature_names):
                if feature == 'age':
                    features[i, j] = self.graph.nodes[node][feature] / 80.0  # Normalize age
                else:
                    features[i, j] = self.graph.nodes[node][feature]
        
        # Community labels (from graph structure)
        communities = list(nx.community.greedy_modularity_communities(self.graph))
        labels = torch.zeros(num_nodes, dtype=torch.long)
        
        for community_id, community in enumerate(communities):
            for node in community:
                labels[node] = community_id
        
        # Create train/val/test splits
        train_mask = torch.zeros(num_nodes, dtype=torch.bool)
        val_mask = torch.zeros(num_nodes, dtype=torch.bool)
        test_mask = torch.zeros(num_nodes, dtype=torch.bool)
        
        # Stratified split by community
        for community_id in range(len(communities)):
            community_nodes = (labels == community_id).nonzero().squeeze()
            if community_nodes.numel() > 0:
                if community_nodes.dim() == 0:
                    community_nodes = community_nodes.unsqueeze(0)
                
                n_community = len(community_nodes)
                n_train = max(1, n_community // 2)
                n_val = max(1, n_community // 4)
                
                indices = torch.randperm(n_community)
                train_mask[community_nodes[indices[:n_train]]] = True
                val_mask[community_nodes[indices[n_train:n_train + n_val]]] = True
                test_mask[community_nodes[indices[n_train + n_val:]]] = True
        
        return {
            'features': features,
            'adj': adj,
            'labels': labels,
            'train_mask': train_mask,
            'val_mask': val_mask,
            'test_mask': test_mask,
            'num_communities': len(communities)
        }
    
    def train_community_detection(self, model_type: str = 'gcn', **kwargs) -> GCNTrainer:
        """
        Train a GCN model for community detection
        
        Args:
            model_type: Type of model ('gcn', 'gat', 'sage')
            **kwargs: Additional training arguments
            
        Returns:
            Trained model trainer
        """
        print(f"Training {model_type.upper()} model for community detection...")
        
        if self.data is None:
            raise ValueError("No data loaded. Call load_karate_club_dataset() or create_facebook_like_network() first.")
        
        # Model parameters
        input_dim = self.data['features'].size(1)
        hidden_dim = kwargs.get('hidden_dim', 64)
        output_dim = self.data['labels'].max().item() + 1
        
        # Create model
        if model_type == 'gcn':
            model = GCNModel(
                input_dim=input_dim,
                hidden_dims=[hidden_dim, hidden_dim],
                output_dim=output_dim,
                dropout=0.5,
                task_type='node_classification'
            )
        elif model_type == 'gat':
            model = GATModel(
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                output_dim=output_dim,
                num_heads=8,
                dropout=0.6
            )
        elif model_type == 'sage':
            model = GraphSAGEModel(
                input_dim=input_dim,
                hidden_dims=[hidden_dim, hidden_dim],
                output_dim=output_dim,
                aggregation='mean',
                dropout=0.5
            )
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        # Train model
        trainer = GCNTrainer(model, self.device)
        
        training_args = {
            'epochs': kwargs.get('epochs', 200),
            'lr': kwargs.get('lr', 0.01),
            'weight_decay': kwargs.get('weight_decay', 5e-4),
            'early_stopping_patience': kwargs.get('patience', 10),
            'verbose': kwargs.get('verbose', True)
        }
        
        history = trainer.train(self.data, **training_args)
        
        # Evaluate on test set
        test_results = trainer.evaluate(self.data, 'test')
        print(f"\nTest Results:")
        print(f"Accuracy: {test_results['accuracy']:.4f}")
        print(f"F1-Score (macro): {test_results['f1_macro']:.4f}")
        
        self.community_model = trainer
        return trainer
    
    def predict_communities(self, show_visualization: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict communities and optionally visualize results
        
        Args:
            show_visualization: Whether to show community visualization
            
        Returns:
            Tuple of (predicted_communities, prediction_probabilities)
        """
        if self.community_model is None:
            raise ValueError("No community model trained. Call train_community_detection() first.")
        
        predictions, probabilities = self.community_model.predict(self.data)
        
        if show_visualization:
            self.visualize_communities(predictions)
        
        return predictions, probabilities
    
    def visualize_communities(self, predictions: torch.Tensor = None, save_path: str = None):
        """Visualize detected communities"""
        if predictions is None and self.community_model is not None:
            predictions, _ = self.community_model.predict(self.data)
        elif predictions is None:
            predictions = self.data['labels']
        
        # Create NetworkX graph for visualization
        if self.graph is None:
            adj_matrix = self.data['adj'].cpu().numpy()
            self.graph = nx.from_numpy_array(adj_matrix)
        
        plt.figure(figsize=(12, 8))
        
        # Layout
        if len(self.graph.nodes) <= 50:
            pos = nx.spring_layout(self.graph, k=2, iterations=50)
        else:
            pos = nx.spring_layout(self.graph, k=1, iterations=20)
        
        # Color nodes by predicted communities
        num_communities = predictions.max().item() + 1
        colors = plt.cm.Set3(np.linspace(0, 1, num_communities))
        node_colors = [colors[predictions[node].item()] for node in self.graph.nodes()]
        
        # Draw graph
        nx.draw(self.graph, pos,
                node_color=node_colors,
                node_size=300,
                with_labels=len(self.graph.nodes) <= 50,
                font_size=8,
                font_weight='bold',
                edge_color='gray',
                alpha=0.8)
        
        plt.title("Community Detection Results", fontsize=16, fontweight='bold')
        
        # Add legend
        for i in range(num_communities):
            plt.scatter([], [], c=colors[i], label=f'Community {i+1}', s=100)
        plt.legend()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def analyze_influence_propagation(self, initial_seeds: List[int] = None, 
                                    num_steps: int = 5) -> Dict[str, Any]:
        """
        Analyze how influence propagates through the network
        
        Args:
            initial_seeds: Initial influential nodes (if None, select top influencers)
            num_steps: Number of propagation steps to simulate
            
        Returns:
            Dictionary with propagation results
        """
        print("Analyzing influence propagation...")
        
        if self.graph is None:
            adj_matrix = self.data['adj'].cpu().numpy()
            self.graph = nx.from_numpy_array(adj_matrix)
        
        # Select initial seeds if not provided
        if initial_seeds is None:
            # Select nodes with highest degree centrality
            centrality = nx.degree_centrality(self.graph)
            initial_seeds = sorted(centrality.keys(), key=lambda x: centrality[x], reverse=True)[:3]
        
        # Simulation parameters
        activation_prob = 0.1  # Probability of activating a neighbor
        influence_scores = np.zeros((num_steps + 1, len(self.graph.nodes)))
        
        # Initialize seeds
        for seed in initial_seeds:
            influence_scores[0, seed] = 1.0
        
        # Propagate influence
        for step in range(1, num_steps + 1):
            new_influence = influence_scores[step - 1].copy()
            
            for node in self.graph.nodes:
                if influence_scores[step - 1, node] > 0:  # If node is already influenced
                    # Try to influence neighbors
                    for neighbor in self.graph.neighbors(node):
                        if influence_scores[step - 1, neighbor] == 0:  # Not yet influenced
                            if np.random.random() < activation_prob:
                                new_influence[neighbor] = influence_scores[step - 1, node] * 0.8
            
            influence_scores[step] = new_influence
        
        # Analyze results
        total_influenced = [np.sum(influence_scores[step] > 0) for step in range(num_steps + 1)]
        influence_cascade = influence_scores
        
        # Visualize propagation
        self._visualize_influence_propagation(influence_scores, initial_seeds, num_steps)
        
        return {
            'initial_seeds': initial_seeds,
            'influence_cascade': influence_cascade,
            'total_influenced_per_step': total_influenced,
            'final_influenced_nodes': np.where(influence_scores[-1] > 0)[0].tolist()
        }
    
    def _visualize_influence_propagation(self, influence_scores: np.ndarray, 
                                       initial_seeds: List[int], num_steps: int):
        """Visualize influence propagation over time"""
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.ravel()
        
        if self.graph is None:
            adj_matrix = self.data['adj'].cpu().numpy()
            self.graph = nx.from_numpy_array(adj_matrix)
        
        pos = nx.spring_layout(self.graph, k=1, iterations=50)
        
        # Show propagation at different time steps
        steps_to_show = [0, 1, 2, num_steps//2, num_steps-1, num_steps]
        
        for i, step in enumerate(steps_to_show):
            if step > num_steps:
                step = num_steps
            
            ax = axes[i]
            
            # Color nodes based on influence at this step
            node_colors = []
            for node in self.graph.nodes:
                if node in initial_seeds:
                    node_colors.append('red')  # Initial seeds
                elif influence_scores[step, node] > 0:
                    node_colors.append('orange')  # Influenced
                else:
                    node_colors.append('lightblue')  # Not influenced
            
            nx.draw(self.graph, pos, ax=ax,
                   node_color=node_colors,
                   node_size=200,
                   with_labels=False,
                   edge_color='gray',
                   alpha=0.7)
            
            ax.set_title(f'Step {step}')
        
        plt.suptitle('Influence Propagation Over Time', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.show()
        
        # Plot total influenced over time
        plt.figure(figsize=(10, 6))
        total_influenced = [np.sum(influence_scores[step] > 0) for step in range(num_steps + 1)]
        plt.plot(range(num_steps + 1), total_influenced, 'b-o', linewidth=2, markersize=8)
        plt.xlabel('Time Step')
        plt.ylabel('Number of Influenced Nodes')
        plt.title('Influence Propagation: Total Influenced Nodes Over Time')
        plt.grid(True, alpha=0.3)
        plt.show()
    
    def train_link_prediction(self, test_ratio: float = 0.2) -> GCNTrainer:
        """
        Train a model for link prediction (friend recommendation)
        
        Args:
            test_ratio: Ratio of edges to hold out for testing
            
        Returns:
            Trained link prediction model
        """
        print("Training link prediction model for friend recommendations...")
        
        if self.data is None:
            raise ValueError("No data loaded.")
        
        # Create positive and negative edge samples
        adj = self.data['adj']
        edges = adj.nonzero().t()
        
        # Remove self-loops if any
        mask = edges[0] != edges[1]
        edges = edges[:, mask]
        
        # Create negative samples (non-existing edges)
        num_edges = edges.size(1)
        negative_edges = []
        
        while len(negative_edges) < num_edges:
            i, j = np.random.randint(0, adj.size(0), 2)
            if i != j and adj[i, j] == 0:
                negative_edges.append([i, j])
        
        negative_edges = torch.tensor(negative_edges).t()
        
        # Split edges for training and testing
        num_test_edges = int(test_ratio * num_edges)
        test_indices = np.random.choice(num_edges, num_test_edges, replace=False)
        train_indices = np.setdiff1d(np.arange(num_edges), test_indices)
        
        train_edges = edges[:, train_indices]
        test_edges = edges[:, test_indices]
        test_negative_edges = negative_edges[:, test_indices]
        
        # Create training adjacency matrix (remove test edges)
        train_adj = adj.clone()
        train_adj[test_edges[0], test_edges[1]] = 0
        train_adj[test_edges[1], test_edges[0]] = 0  # Ensure symmetry
        
        # Create link prediction model
        input_dim = self.data['features'].size(1)
        hidden_dim = 64
        
        model = GCNModel(
            input_dim=input_dim,
            hidden_dims=[hidden_dim, hidden_dim],
            output_dim=hidden_dim,
            task_type='link_prediction'
        )
        
        # Custom training for link prediction
        trainer = LinkPredictionTrainer(model, self.device)
        
        link_data = {
            'features': self.data['features'],
            'adj': train_adj,
            'train_edges': train_edges,
            'test_edges': test_edges,
            'test_negative_edges': test_negative_edges
        }
        
        trainer.train_link_prediction(link_data, epochs=200)
        
        self.link_model = trainer
        return trainer
    
    def recommend_friends(self, user_id: int, num_recommendations: int = 5) -> List[Tuple[int, float]]:
        """
        Recommend friends for a given user
        
        Args:
            user_id: User ID for recommendations
            num_recommendations: Number of friends to recommend
            
        Returns:
            List of (recommended_user_id, probability) tuples
        """
        if self.link_model is None:
            raise ValueError("No link prediction model trained. Call train_link_prediction() first.")
        
        # Get node embeddings
        embeddings = self.link_model.get_embeddings(self.data)
        user_embedding = embeddings[user_id]
        
        # Compute similarities with all other users
        similarities = torch.mm(user_embedding.unsqueeze(0), embeddings.t()).squeeze()
        
        # Exclude already connected users and self
        adj = self.data['adj']
        connected_users = adj[user_id].nonzero().squeeze()
        similarities[connected_users] = -float('inf')
        similarities[user_id] = -float('inf')
        
        # Get top recommendations
        _, top_indices = similarities.topk(num_recommendations)
        recommendations = [(idx.item(), similarities[idx].item()) 
                         for idx in top_indices]
        
        print(f"Friend recommendations for User {user_id}:")
        for i, (rec_user, score) in enumerate(recommendations, 1):
            print(f"{i}. User {rec_user} (similarity: {score:.4f})")
        
        return recommendations
    
    def analyze_network_metrics(self) -> Dict[str, Any]:
        """Compute comprehensive network analysis metrics"""
        if self.graph is None:
            adj_matrix = self.data['adj'].cpu().numpy()
            self.graph = nx.from_numpy_array(adj_matrix)
        
        print("Computing network analysis metrics...")
        
        metrics = {}
        
        # Basic metrics
        metrics['num_nodes'] = len(self.graph.nodes)
        metrics['num_edges'] = len(self.graph.edges)
        metrics['density'] = nx.density(self.graph)
        metrics['average_clustering'] = nx.average_clustering(self.graph)
        
        # Centrality measures
        metrics['degree_centrality'] = nx.degree_centrality(self.graph)
        metrics['betweenness_centrality'] = nx.betweenness_centrality(self.graph)
        metrics['closeness_centrality'] = nx.closeness_centrality(self.graph)
        metrics['eigenvector_centrality'] = nx.eigenvector_centrality(self.graph)
        
        # Community structure
        communities = nx.community.greedy_modularity_communities(self.graph)
        metrics['num_communities'] = len(communities)
        metrics['modularity'] = nx.community.modularity(self.graph, communities)
        
        # Path metrics
        if nx.is_connected(self.graph):
            metrics['average_path_length'] = nx.average_shortest_path_length(self.graph)
            metrics['diameter'] = nx.diameter(self.graph)
        else:
            # For disconnected graphs
            components = list(nx.connected_components(self.graph))
            largest_component = max(components, key=len)
            subgraph = self.graph.subgraph(largest_component)
            metrics['average_path_length'] = nx.average_shortest_path_length(subgraph)
            metrics['diameter'] = nx.diameter(subgraph)
        
        # Degree distribution
        degrees = [self.graph.degree(n) for n in self.graph.nodes()]
        metrics['degree_distribution'] = degrees
        metrics['average_degree'] = np.mean(degrees)
        metrics['degree_std'] = np.std(degrees)
        
        # Small world properties
        # Random graph comparison
        random_graph = nx.erdos_renyi_graph(len(self.graph.nodes), 
                                          len(self.graph.edges) / (len(self.graph.nodes) * (len(self.graph.nodes) - 1) / 2))
        random_clustering = nx.average_clustering(random_graph)
        random_path_length = nx.average_shortest_path_length(random_graph) if nx.is_connected(random_graph) else float('inf')
        
        metrics['small_world_sigma'] = (metrics['average_clustering'] / random_clustering) / (metrics['average_path_length'] / random_path_length) if random_path_length != float('inf') else float('inf')
        
        # Print summary
        print(f"\nNetwork Analysis Summary:")
        print(f"Nodes: {metrics['num_nodes']}, Edges: {metrics['num_edges']}")
        print(f"Density: {metrics['density']:.4f}")
        print(f"Average Clustering: {metrics['average_clustering']:.4f}")
        print(f"Average Path Length: {metrics['average_path_length']:.4f}")
        print(f"Number of Communities: {metrics['num_communities']}")
        print(f"Modularity: {metrics['modularity']:.4f}")
        print(f"Small World Sigma: {metrics['small_world_sigma']:.4f}")
        
        # Visualize degree distribution
        self._plot_network_metrics(metrics)
        
        return metrics
    
    def _plot_network_metrics(self, metrics: Dict[str, Any]):
        """Plot network analysis metrics"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Degree distribution
        axes[0, 0].hist(metrics['degree_distribution'], bins=20, alpha=0.7, color='skyblue')
        axes[0, 0].set_title('Degree Distribution')
        axes[0, 0].set_xlabel('Degree')
        axes[0, 0].set_ylabel('Frequency')
        
        # Centrality distributions
        centralities = ['degree_centrality', 'betweenness_centrality', 'closeness_centrality']
        colors = ['lightgreen', 'salmon', 'gold']
        
        for i, (centrality, color) in enumerate(zip(centralities, colors)):
            if i < 3:
                row, col = (0, 1) if i == 1 else (1, i)
                values = list(metrics[centrality].values())
                axes[row, col].hist(values, bins=20, alpha=0.7, color=color)
                axes[row, col].set_title(f'{centrality.replace("_", " ").title()}')
                axes[row, col].set_xlabel('Centrality Value')
                axes[row, col].set_ylabel('Frequency')
        
        plt.tight_layout()
        plt.show()


class LinkPredictionTrainer(GCNTrainer):
    """Specialized trainer for link prediction tasks"""
    
    def train_link_prediction(self, data: Dict[str, torch.Tensor], epochs: int = 200):
        """Train model specifically for link prediction"""
        # Move data to device
        for key, value in data.items():
            if isinstance(value, torch.Tensor):
                data[key] = value.to(self.device)
        
        # Setup optimizer
        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.01, weight_decay=5e-4)
        criterion = nn.BCEWithLogitsLoss()
        
        # Normalize adjacency
        adj_norm = GraphUtils.normalize_adjacency(data['adj'])
        
        print("Training link prediction model...")
        
        for epoch in range(epochs):
            self.model.train()
            optimizer.zero_grad()
            
            # Get node embeddings
            embeddings = self.model(data['features'], adj_norm)
            
            # Positive edge scores
            pos_edges = data['train_edges']
            pos_scores = (embeddings[pos_edges[0]] * embeddings[pos_edges[1]]).sum(dim=1)
            
            # Negative edge scores (sample random negative edges for this batch)
            num_pos = pos_edges.size(1)
            neg_edges = self._sample_negative_edges(data['adj'], num_pos)
            neg_scores = (embeddings[neg_edges[0]] * embeddings[neg_edges[1]]).sum(dim=1)
            
            # Combine scores and labels
            scores = torch.cat([pos_scores, neg_scores])
            labels = torch.cat([torch.ones(num_pos), torch.zeros(num_pos)]).to(self.device)
            
            # Compute loss
            loss = criterion(scores, labels)
            loss.backward()
            optimizer.step()
            
            if (epoch + 1) % 50 == 0:
                # Evaluate
                auc = self._evaluate_link_prediction(data, adj_norm)
                print(f'Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}, AUC: {auc:.4f}')
    
    def _sample_negative_edges(self, adj: torch.Tensor, num_samples: int) -> torch.Tensor:
        """Sample negative edges for training"""
        num_nodes = adj.size(0)
        negative_edges = []
        
        while len(negative_edges) < num_samples:
            i, j = np.random.randint(0, num_nodes, 2)
            if i != j and adj[i, j] == 0:
                negative_edges.append([i, j])
        
        return torch.tensor(negative_edges).t().to(self.device)
    
    def _evaluate_link_prediction(self, data: Dict[str, torch.Tensor], adj_norm: torch.Tensor) -> float:
        """Evaluate link prediction performance"""
        self.model.eval()
        with torch.no_grad():
            embeddings = self.model(data['features'], adj_norm)
            
            # Test positive edges
            pos_edges = data['test_edges']
            pos_scores = (embeddings[pos_edges[0]] * embeddings[pos_edges[1]]).sum(dim=1)
            
            # Test negative edges
            neg_edges = data['test_negative_edges']
            neg_scores = (embeddings[neg_edges[0]] * embeddings[neg_edges[1]]).sum(dim=1)
            
            # Compute AUC
            scores = torch.cat([pos_scores, neg_scores]).cpu().numpy()
            labels = torch.cat([torch.ones(pos_edges.size(1)), torch.zeros(neg_edges.size(1))]).numpy()
            
            auc = roc_auc_score(labels, scores)
            return auc
