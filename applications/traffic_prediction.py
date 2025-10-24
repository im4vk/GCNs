"""
Urban Traffic Flow Prediction with Graph Convolutional Networks

Comprehensive traffic analysis for smart city applications including:
- Traffic flow forecasting
- Congestion prediction
- Route optimization
- Incident impact analysis
- Real-time traffic monitoring
- Multi-modal transportation analysis
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional, Any, Union
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import networkx as nx
import random
import time
from datetime import datetime, timedelta
try:
    import folium
    import geopandas as gpd
    from geopy.distance import geodesic
except ImportError:
    # These are optional dependencies for enhanced features
    folium = None
    geopandas = None
    geodesic = None

import warnings
warnings.filterwarnings('ignore')

from gcn_core import GCNModel, GraphSAGEModel, GATModel, GCNTrainer
from gcn_core.utils import GraphUtils, Visualizer


class UrbanTrafficPredictor:
    """
    Comprehensive urban traffic prediction using GCNs
    
    Features:
    - Real-time traffic flow prediction
    - Congestion pattern analysis
    - Route optimization and recommendation
    - Incident impact assessment
    - Multi-temporal traffic forecasting
    - Transportation network analysis
    """
    
    def __init__(self, device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.road_network = None
        self.traffic_data = None
        self.node_features = None
        self.models = {}
        self.scalers = {}
        
        self.visualizer = Visualizer()
        
        # Traffic flow parameters
        self.time_windows = [15, 30, 60, 120]  # minutes
        self.prediction_horizons = [15, 30, 60]  # minutes ahead

        # Dataset configurations
        self.dataset_configs = {
            'metro_traffic': {
                'url': 'https://archive.ics.uci.edu/static/public/492/metro+interstate+traffic+volume.zip',
                'description': 'Metro Interstate Traffic Dataset (Minnesota)',
                'file_ext': 'zip',
                'is_zip': True
            },
            'pems_traffic': {
                'url': 'https://raw.githubusercontent.com/laiguokun/multivariate-time-series-data/master/traffic/traffic.txt.gz',
                'description': 'PeMS California Traffic Dataset',
                'file_ext': 'txt.gz',
                'is_gz': True
            },
            'city_traffic': {
                'url': 'https://raw.githubusercontent.com/nnzhan/Graph-WaveNet/master/data/METR-LA/adj_mx.pkl',
                'description': 'LA Traffic Network Dataset',
                'file_ext': 'pkl'
            },
            'seattle_traffic': {
                'url': 'https://data.seattle.gov/api/views/65db-xm6k/rows.csv?accessType=DOWNLOAD',
                'description': 'Seattle Loop Detector Dataset',
                'file_ext': 'csv'
            },
            'metr_la': {
                'url': 'https://github.com/liyaguang/DCRNN/raw/master/data/METR-LA.zip',
                'description': 'METR-LA Traffic Dataset',
                'file_ext': 'zip',
                'is_zip': True
            },
            'pems_bay': {
                'url': 'https://github.com/liyaguang/DCRNN/raw/master/data/PEMS-BAY.zip',
                'description': 'PEMS-BAY Traffic Dataset',
                'file_ext': 'zip',
                'is_zip': True
            }
        }
        
    def create_city_road_network(self, city_size: str = 'medium', 
                                num_intersections: int = None) -> Dict[str, Any]:
        """
        Create a realistic city road network
        
        Args:
            city_size: Size of city ('small', 'medium', 'large')
            num_intersections: Override number of intersections
            
        Returns:
            Network data dictionary
        """
        size_config = {
            'small': {'nodes': 50, 'grid_size': 7},
            'medium': {'nodes': 200, 'grid_size': 14},
            'large': {'nodes': 500, 'grid_size': 22}
        }
        
        config = size_config[city_size]
        if num_intersections:
            config['nodes'] = num_intersections
        
        print(f"Creating {city_size} city road network with {config['nodes']} intersections...")
        
        # Create grid-based road network with realistic modifications
        grid_size = config['grid_size']
        
        # Start with grid network
        G = nx.grid_2d_graph(grid_size, grid_size)
        
        # Convert to simple graph with integer node IDs
        mapping = {node: i for i, node in enumerate(G.nodes())}
        G = nx.relabel_nodes(G, mapping)
        
        # Add additional roads (highways, diagonals, etc.)
        self._add_highway_connections(G, grid_size)
        self._add_diagonal_roads(G, grid_size)
        
        # Add node attributes (intersections)
        self._add_intersection_attributes(G, grid_size)
        
        # Add edge attributes (road segments)
        self._add_road_attributes(G)
        
        self.road_network = G
        print(f"Created network with {len(G.nodes)} intersections and {len(G.edges)} road segments")
        
        # Convert to tensor format
        network_data = self._network_to_tensors()
        return network_data
    
    def _add_highway_connections(self, G: nx.Graph, grid_size: int):
        """Add highway connections to the grid"""
        # Horizontal highways
        for i in [grid_size // 4, 3 * grid_size // 4]:
            for j in range(grid_size - 1):
                node1 = i * grid_size + j
                node2 = i * grid_size + j + 1
                if node1 in G.nodes() and node2 in G.nodes():
                    if not G.has_edge(node1, node2):
                        G.add_edge(node1, node2, road_type='highway')
        
        # Vertical highways
        for j in [grid_size // 4, 3 * grid_size // 4]:
            for i in range(grid_size - 1):
                node1 = i * grid_size + j
                node2 = (i + 1) * grid_size + j
                if node1 in G.nodes() and node2 in G.nodes():
                    if not G.has_edge(node1, node2):
                        G.add_edge(node1, node2, road_type='highway')
    
    def _add_diagonal_roads(self, G: nx.Graph, grid_size: int):
        """Add some diagonal connections"""
        for i in range(0, grid_size - 1, 2):
            for j in range(0, grid_size - 1, 2):
                if random.random() < 0.3:  # 30% chance of diagonal
                    node1 = i * grid_size + j
                    node2 = (i + 1) * grid_size + (j + 1)
                    if node1 in G.nodes() and node2 in G.nodes():
                        G.add_edge(node1, node2, road_type='arterial')
    
    def _add_intersection_attributes(self, G: nx.Graph, grid_size: int):
        """Add realistic intersection attributes"""
        for node in G.nodes():
            # Position in grid
            row = node // grid_size
            col = node % grid_size
            
            # Coordinates (normalized)
            G.nodes[node]['x'] = col / grid_size
            G.nodes[node]['y'] = row / grid_size
            
            # Intersection type based on degree and position
            degree = G.degree[node]
            if degree <= 2:
                intersection_type = 'simple'
            elif degree == 3:
                intersection_type = 'T_junction'
            elif degree == 4:
                intersection_type = 'cross'
            else:
                intersection_type = 'complex'
            
            G.nodes[node]['intersection_type'] = intersection_type
            
            # Traffic signals (more likely in busy areas)
            center_distance = np.sqrt((row - grid_size//2)**2 + (col - grid_size//2)**2)
            signal_prob = max(0.1, 1.0 - center_distance / (grid_size * 0.7))
            G.nodes[node]['has_traffic_signal'] = random.random() < signal_prob
            
            # Business district (higher traffic in center)
            is_business = center_distance < grid_size * 0.3
            G.nodes[node]['business_district'] = is_business
            
            # Residential areas
            is_residential = center_distance > grid_size * 0.6
            G.nodes[node]['residential'] = is_residential
            
            # Speed limit (varies by area)
            if is_business:
                speed_limit = random.choice([25, 30, 35])
            elif is_residential:
                speed_limit = random.choice([20, 25, 30])
            else:
                speed_limit = random.choice([35, 40, 45])
            
            G.nodes[node]['speed_limit'] = speed_limit
    
    def _add_road_attributes(self, G: nx.Graph):
        """Add realistic road segment attributes"""
        for edge in G.edges():
            node1, node2 = edge
            
            # Distance (Euclidean distance scaled)
            x1, y1 = G.nodes[node1]['x'], G.nodes[node1]['y']
            x2, y2 = G.nodes[node2]['x'], G.nodes[node2]['y']
            distance = np.sqrt((x2 - x1)**2 + (y2 - y1)**2) * 1000  # meters
            
            # Road type (if not already set)
            if 'road_type' not in G.edges[edge]:
                # Determine based on surrounding area
                business1 = G.nodes[node1].get('business_district', False)
                business2 = G.nodes[node2].get('business_district', False)
                
                if business1 or business2:
                    road_type = 'arterial'
                else:
                    road_type = random.choice(['local', 'collector', 'arterial'], p=[0.6, 0.3, 0.1])
                
                G.edges[edge]['road_type'] = road_type
            
            # Number of lanes based on road type
            road_type = G.edges[edge]['road_type']
            if road_type == 'highway':
                lanes = random.choice([4, 6, 8])
            elif road_type == 'arterial':
                lanes = random.choice([2, 4])
            elif road_type == 'collector':
                lanes = random.choice([2, 3])
            else:  # local
                lanes = 2
            
            G.edges[edge]['lanes'] = lanes
            G.edges[edge]['distance'] = distance
            
            # Capacity (vehicles per hour)
            base_capacity = 1800 * lanes  # vehicles per hour per lane
            G.edges[edge]['capacity'] = base_capacity
            
            # Free flow speed
            if road_type == 'highway':
                free_speed = random.choice([60, 65, 70])
            elif road_type == 'arterial':
                free_speed = random.choice([45, 50, 55])
            else:
                free_speed = random.choice([25, 30, 35])
            
            G.edges[edge]['free_speed'] = free_speed
    
    def _network_to_tensors(self) -> Dict[str, torch.Tensor]:
        """Convert road network to tensor format"""
        if self.road_network is None:
            raise ValueError("No road network created")
        
        G = self.road_network
        num_nodes = len(G.nodes())
        
        # Adjacency matrix
        adj = torch.tensor(nx.adjacency_matrix(G).toarray(), dtype=torch.float)
        
        # Node features (intersection features)
        node_features = []
        for node in sorted(G.nodes()):
            features = []
            
            # Position
            features.extend([G.nodes[node]['x'], G.nodes[node]['y']])
            
            # Intersection type (one-hot)
            intersection_types = ['simple', 'T_junction', 'cross', 'complex']
            int_type = G.nodes[node]['intersection_type']
            for itype in intersection_types:
                features.append(1.0 if int_type == itype else 0.0)
            
            # Boolean features
            features.append(1.0 if G.nodes[node]['has_traffic_signal'] else 0.0)
            features.append(1.0 if G.nodes[node]['business_district'] else 0.0)
            features.append(1.0 if G.nodes[node]['residential'] else 0.0)
            
            # Degree (connectivity)
            features.append(float(G.degree[node]))
            
            # Speed limit (normalized)
            features.append(G.nodes[node]['speed_limit'] / 70.0)
            
            node_features.append(features)
        
        node_features = torch.tensor(node_features, dtype=torch.float)
        
        # Edge features (for GCN edge attributes)
        edge_features_dict = {}
        for edge in G.edges():
            edge_attr = []
            
            # Distance (normalized)
            edge_attr.append(G.edges[edge]['distance'] / 2000.0)
            
            # Number of lanes
            edge_attr.append(G.edges[edge]['lanes'] / 8.0)
            
            # Capacity (normalized)
            edge_attr.append(G.edges[edge]['capacity'] / 20000.0)
            
            # Free speed (normalized)
            edge_attr.append(G.edges[edge]['free_speed'] / 70.0)
            
            # Road type (one-hot)
            road_types = ['local', 'collector', 'arterial', 'highway']
            road_type = G.edges[edge]['road_type']
            for rtype in road_types:
                edge_attr.append(1.0 if road_type == rtype else 0.0)
            
            edge_features_dict[edge] = edge_attr
        
        return {
            'adj': adj,
            'node_features': node_features,
            'edge_features': edge_features_dict,
            'num_nodes': num_nodes,
            'network': G
        }
    
    def load_real_traffic_data(self, dataset_name: str = 'metro_traffic', 
                              max_timepoints: Optional[int] = None) -> Dict[str, torch.Tensor]:
        """
        Load real traffic flow data from datasets
        
        Args:
            dataset_name: Name of dataset ('metro_traffic', 'pems_traffic', 'city_traffic')
            max_timepoints: Maximum number of time points to load (None for all)
            
        Returns:
            Traffic data dictionary
        """
        print(f"Loading real traffic data from {dataset_name} dataset...")
        
        # Check if dataset exists locally
        data_dir = Path('data/traffic')
        dataset_path = data_dir / f'{dataset_name}_processed.pt'
        
        if dataset_path.exists():
            # Load preprocessed data
            traffic_data = torch.load(dataset_path, weights_only=False)
            print(f"Loaded preprocessed traffic data from {dataset_path}")
        else:
            # Download and process real traffic data
            traffic_data = self._download_traffic_dataset(dataset_name)
            
            # Save processed data
            data_dir.mkdir(parents=True, exist_ok=True)
            torch.save(traffic_data, dataset_path)
            print(f"Saved processed traffic data to {dataset_path}")
        
        # Limit time points if requested
        if max_timepoints is not None and traffic_data['time_steps'] > max_timepoints:
            traffic_data['node_flows'] = traffic_data['node_flows'][:max_timepoints]
            if 'edge_flows' in traffic_data:
                traffic_data['edge_flows'] = traffic_data['edge_flows'][:max_timepoints]
            traffic_data['time_steps'] = max_timepoints
            print(f"Limited data to {max_timepoints} time points")
        
        self.traffic_data = traffic_data
        print(f"Loaded traffic data: {traffic_data['time_steps']} time steps, "
              f"{traffic_data['node_flows'].shape[1]} nodes")
        
        return traffic_data
    
    def _download_traffic_dataset(self, dataset_name: str) -> Dict[str, Any]:
        """Download real traffic dataset from online sources"""
        config = self.dataset_configs.get(dataset_name)
        if not config:
            raise ValueError(f"Dataset '{dataset_name}' not found in dataset_configs.")

        url = config['url']
        file_ext = config['file_ext']
        dataset_dir = Path('data/traffic')
        dataset_dir.mkdir(parents=True, exist_ok=True)
        dataset_path = dataset_dir / f'{dataset_name}.{file_ext}'

        if dataset_path.exists():
            print(f"Dataset '{dataset_name}' already exists at {dataset_path}. Skipping download.")
        else:
            print(f"Downloading {config['description']} from {url} to {dataset_path}...")
            try:
                import requests
                response = requests.get(url, timeout=30)
                response.raise_for_status()
                with open(dataset_path, 'wb') as f:
                    f.write(response.content)
                print(f"Dataset downloaded successfully to {dataset_path}")
            except requests.exceptions.RequestException as e:
                raise RuntimeError(f"Failed to download dataset from {url}: {e}")

        # Extract if needed
        extracted_path = dataset_path
        if config.get('is_zip'):
            print(f"Extracting ZIP file: {dataset_path}")
            import zipfile
            extract_dir = dataset_dir / dataset_name
            extract_dir.mkdir(exist_ok=True)
            with zipfile.ZipFile(dataset_path, 'r') as zip_ref:
                zip_ref.extractall(extract_dir)
            extracted_path = extract_dir
            print(f"Extracted to: {extracted_path}")
        elif config.get('is_gz'):
            print(f"Extracting GZ file: {dataset_path}")
            import gzip
            import shutil
            extracted_path = dataset_dir / f'{dataset_name}.txt'
            with gzip.open(dataset_path, 'rb') as f_in:
                with open(extracted_path, 'wb') as f_out:
                    shutil.copyfileobj(f_in, f_out)
            print(f"Extracted to: {extracted_path}")

        # Process the downloaded dataset
        return self._process_traffic_data(extracted_path, dataset_name)
    
    def _process_traffic_data(self, raw_data_path: Path, dataset_name: str) -> Dict[str, torch.Tensor]:
        """Process raw traffic data into tensor format"""
        print(f"Processing traffic data for {dataset_name}...")
        
        if dataset_name == 'seattle_traffic':
            return self._process_seattle_traffic(raw_data_path)
        elif dataset_name == 'pems_traffic':
            return self._process_pems_traffic(raw_data_path)
        elif dataset_name == 'metro_traffic':
            return self._process_metro_traffic(raw_data_path)
        elif dataset_name in ['metr_la', 'pems_bay']:
            return self._process_dcrnn_format(raw_data_path, dataset_name)
        elif dataset_name == 'city_traffic':
            return self._process_city_traffic(raw_data_path)
        else:
            raise ValueError(f"Unknown dataset format for {dataset_name}")
    
    def _process_seattle_traffic(self, csv_path: Path) -> Dict[str, torch.Tensor]:
        """Process Seattle traffic CSV data"""
        import pandas as pd
        
        # Read CSV data
        df = pd.read_csv(csv_path)
        print(f"Seattle data shape: {df.shape}")
        
        # Convert date column to datetime
        df['Date'] = pd.to_datetime(df['Date'])
        df = df.sort_values('Date')
        
        # Extract traffic flow columns (exclude date)
        traffic_cols = [col for col in df.columns if col != 'Date']
        traffic_data = df[traffic_cols].values.astype(float)
        
        # Handle missing values
        traffic_data = np.nan_to_num(traffic_data, nan=0.0)
        
        # Create simple adjacency matrix (3 sensors connected linearly)
        num_nodes = len(traffic_cols)
        adj_matrix = np.zeros((num_nodes, num_nodes))
        for i in range(num_nodes - 1):
            adj_matrix[i, i + 1] = 1
            adj_matrix[i + 1, i] = 1
        
        # Add self-loops
        np.fill_diagonal(adj_matrix, 1)
        
        return {
            'node_flows': torch.tensor(traffic_data.T, dtype=torch.float32),  # [num_nodes, time_steps]
            'adjacency_matrix': torch.tensor(adj_matrix, dtype=torch.float32),
            'time_steps': traffic_data.shape[0],
            'num_nodes': num_nodes,
            'timestamps': df['Date'].tolist()
        }
    
    def _process_pems_traffic(self, txt_path: Path) -> Dict[str, torch.Tensor]:
        """Process PeMS traffic TXT data (comma-separated values)"""
        
        # Read the text file
        with open(txt_path, 'r') as f:
            lines = f.readlines()
        
        # Parse comma-separated values
        traffic_data = []
        for line in lines:
            if line.strip():
                values = [float(x.strip()) for x in line.strip().split(',') if x.strip()]
                if values:  # Only add non-empty rows
                    traffic_data.append(values)
        
        traffic_data = np.array(traffic_data)
        print(f"PeMS data shape: {traffic_data.shape}")
        
        # Create adjacency matrix (assume sensors are connected in a grid-like pattern)
        num_nodes = traffic_data.shape[1]
        adj_matrix = self._create_grid_adjacency(num_nodes)
        
        return {
            'node_flows': torch.tensor(traffic_data.T, dtype=torch.float32),  # [num_nodes, time_steps]
            'adjacency_matrix': torch.tensor(adj_matrix, dtype=torch.float32),
            'time_steps': traffic_data.shape[0],
            'num_nodes': num_nodes,
            'timestamps': list(range(traffic_data.shape[0]))  # Sequential timestamps
        }
    
    def _process_metro_traffic(self, extract_dir: Path) -> Dict[str, torch.Tensor]:
        """Process Metro traffic data (from extracted ZIP)"""
        import pandas as pd
        import gzip
        
        # Find the CSV.GZ file in the extracted directory
        gz_files = list(extract_dir.glob('*.csv.gz'))
        if not gz_files:
            raise FileNotFoundError(f"No CSV.GZ files found in {extract_dir}")
        
        gz_path = gz_files[0]
        print(f"Processing metro traffic file: {gz_path}")
        
        # Read compressed CSV
        with gzip.open(gz_path, 'rt') as f:
            df = pd.read_csv(f)
        
        print(f"Metro data shape: {df.shape}")
        print(f"Metro columns: {df.columns.tolist()}")
        
        # Extract numeric traffic columns (exclude date/time and categorical columns)
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if not numeric_cols:
            # If no numeric columns, try to convert some columns
            potential_traffic_cols = [col for col in df.columns 
                                    if any(keyword in col.lower() 
                                          for keyword in ['traffic', 'volume', 'count', 'flow'])]
            if potential_traffic_cols:
                for col in potential_traffic_cols:
                    try:
                        df[col] = pd.to_numeric(df[col], errors='coerce')
                        numeric_cols.append(col)
                    except:
                        pass
        
        if not numeric_cols:
            raise ValueError("No numeric traffic columns found in metro dataset")
        
        traffic_data = df[numeric_cols].values.astype(float)
        traffic_data = np.nan_to_num(traffic_data, nan=0.0)
        
        # Create simple linear adjacency for available sensors
        num_nodes = len(numeric_cols)
        adj_matrix = np.eye(num_nodes)  # Start with identity
        for i in range(num_nodes - 1):
            adj_matrix[i, i + 1] = 1
            adj_matrix[i + 1, i] = 1
        
        return {
            'node_flows': torch.tensor(traffic_data.T, dtype=torch.float32),
            'adjacency_matrix': torch.tensor(adj_matrix, dtype=torch.float32),
            'time_steps': traffic_data.shape[0],
            'num_nodes': num_nodes,
            'timestamps': list(range(traffic_data.shape[0]))
        }
    
    def _process_dcrnn_format(self, extract_dir: Path, dataset_name: str) -> Dict[str, torch.Tensor]:
        """Process DCRNN format data (METR-LA, PEMS-BAY)"""
        # This is a placeholder for DCRNN format processing
        # These datasets typically have specific formats with adjacency matrices and sensor data
        raise NotImplementedError(f"DCRNN format processing for {dataset_name} not yet implemented")
    
    def _process_city_traffic(self, pkl_path: Path) -> Dict[str, torch.Tensor]:
        """Process city traffic PKL data"""
        # This is a placeholder for PKL format processing
        raise NotImplementedError("PKL format processing not yet implemented")
    
    def _create_grid_adjacency(self, num_nodes: int) -> np.ndarray:
        """Create a grid-like adjacency matrix for traffic sensors"""
        adj_matrix = np.eye(num_nodes)
        
        # Estimate grid dimensions
        grid_size = int(np.sqrt(num_nodes))
        
        for i in range(num_nodes):
            # Connect to neighbors in grid pattern
            row, col = divmod(i, grid_size)
            
            # Right neighbor
            if col < grid_size - 1:
                neighbor = row * grid_size + col + 1
                if neighbor < num_nodes:
                    adj_matrix[i, neighbor] = 1
                    adj_matrix[neighbor, i] = 1
            
            # Bottom neighbor
            if row < grid_size - 1:
                neighbor = (row + 1) * grid_size + col
                if neighbor < num_nodes:
                    adj_matrix[i, neighbor] = 1
                    adj_matrix[neighbor, i] = 1
        
        return adj_matrix
    
    def get_available_traffic_datasets(self) -> Dict[str, str]:
        """Get list of available real traffic datasets"""
        return self.dataset_configs
    
    def prepare_prediction_dataset(self, sequence_length: int = 12, 
                                 prediction_horizon: int = 4) -> Dict[str, torch.Tensor]:
        """
        Prepare dataset for traffic flow prediction
        
        Args:
            sequence_length: Number of historical time steps to use
            prediction_horizon: Number of future steps to predict
            
        Returns:
            Prepared dataset for training
        """
        if self.traffic_data is None:
            raise ValueError("No traffic data generated. Call generate_traffic_data() first.")
        
        print(f"Preparing prediction dataset (seq_len={sequence_length}, horizon={prediction_horizon})...")
        
        node_flows = self.traffic_data['node_flows']
        # node_flows is [num_nodes, time_steps], transpose to [time_steps, num_nodes]
        node_flows = node_flows.T
        time_steps, num_nodes = node_flows.shape
        
        # Create sequences
        X_sequences = []
        y_sequences = []
        
        for t in range(sequence_length, time_steps - prediction_horizon + 1):
            # Input sequence
            x_seq = node_flows[t - sequence_length:t]  # [seq_len, num_nodes]
            
            # Target sequence
            y_seq = node_flows[t:t + prediction_horizon]  # [horizon, num_nodes]
            
            X_sequences.append(x_seq)
            y_sequences.append(y_seq)
        
        X = torch.stack(X_sequences)  # [num_samples, seq_len, num_nodes]
        y = torch.stack(y_sequences)  # [num_samples, horizon, num_nodes]
        
        # Train/val/test split
        num_samples = X.size(0)
        train_size = int(0.7 * num_samples)
        val_size = int(0.15 * num_samples)
        
        # Time-based split (no shuffling to preserve temporal order)
        X_train = X[:train_size]
        y_train = y[:train_size]
        X_val = X[train_size:train_size + val_size]
        y_val = y[train_size:train_size + val_size]
        X_test = X[train_size + val_size:]
        y_test = y[train_size + val_size:]
        
        # Normalize data
        self.scaler = StandardScaler()
        
        # Fit on training data
        X_train_flat = X_train.reshape(-1, num_nodes)
        self.scaler.fit(X_train_flat.numpy())
        
        # Transform all data
        X_train_norm = torch.tensor(self.scaler.transform(X_train_flat.numpy())).reshape(X_train.shape)
        X_val_norm = torch.tensor(self.scaler.transform(X_val.reshape(-1, num_nodes).numpy())).reshape(X_val.shape)
        X_test_norm = torch.tensor(self.scaler.transform(X_test.reshape(-1, num_nodes).numpy())).reshape(X_test.shape)
        
        y_train_norm = torch.tensor(self.scaler.transform(y_train.reshape(-1, num_nodes).numpy())).reshape(y_train.shape)
        y_val_norm = torch.tensor(self.scaler.transform(y_val.reshape(-1, num_nodes).numpy())).reshape(y_val.shape)
        y_test_norm = torch.tensor(self.scaler.transform(y_test.reshape(-1, num_nodes).numpy())).reshape(y_test.shape)
        
        dataset = {
            'X_train': X_train_norm,
            'y_train': y_train_norm,
            'X_val': X_val_norm,
            'y_val': y_val_norm,
            'X_test': X_test_norm,
            'y_test': y_test_norm,
            'sequence_length': sequence_length,
            'prediction_horizon': prediction_horizon,
            'num_nodes': num_nodes,
            'scaler': self.scaler
        }
        
        print(f"Dataset prepared: {X_train.size(0)} train, {X_val.size(0)} val, {X_test.size(0)} test samples")
        return dataset
    
    def train_traffic_prediction_model(self, dataset: Dict[str, torch.Tensor],
                                     model_type: str = 'gcn', **kwargs) -> GCNTrainer:
        """
        Train a GCN model for traffic flow prediction
        
        Args:
            dataset: Prepared prediction dataset
            model_type: Type of model ('gcn', 'gat', 'sage')
            **kwargs: Additional training arguments
            
        Returns:
            Trained traffic prediction model
        """
        print(f"Training {model_type.upper()} model for traffic prediction...")
        
        # Get network data
        if self.road_network is None:
            raise ValueError("No road network created")
        
        network_data = self._network_to_tensors()
        adj = network_data['adj']
        node_features = network_data['node_features']
        
        # Model parameters
        input_dim = dataset['sequence_length']  # Using time sequence as features
        hidden_dim = kwargs.get('hidden_dim', 64)
        output_dim = dataset['prediction_horizon']
        
        # Create temporal GCN model
        model = TemporalGCNModel(
            adj=adj,
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            num_nodes=dataset['num_nodes']
        )
        
        # Train model
        trainer = TrafficTrainer(model, self.device)
        
        training_args = {
            'epochs': kwargs.get('epochs', 100),
            'lr': kwargs.get('lr', 0.001),
            'weight_decay': kwargs.get('weight_decay', 1e-4),
            'batch_size': kwargs.get('batch_size', 32),
            'verbose': kwargs.get('verbose', True)
        }
        
        history = trainer.train_traffic(dataset, **training_args)
        
        # Evaluate
        test_results = trainer.evaluate_traffic(dataset)
        print(f"\nTraffic Prediction Results:")
        print(f"RMSE: {test_results['rmse']:.4f}")
        print(f"MAE: {test_results['mae']:.4f}")
        print(f"MAPE: {test_results['mape']:.2f}%")
        
        self.models['traffic_prediction'] = trainer
        return trainer
    
    def predict_traffic_flow(self, current_sequence: torch.Tensor, 
                           steps_ahead: int = 4) -> torch.Tensor:
        """
        Predict future traffic flow
        
        Args:
            current_sequence: Current traffic data sequence [seq_len, num_nodes]
            steps_ahead: Number of time steps to predict
            
        Returns:
            Predicted traffic flows [steps_ahead, num_nodes]
        """
        if 'traffic_prediction' not in self.models:
            raise ValueError("No traffic prediction model trained")
        
        model = self.models['traffic_prediction'].model
        model.eval()
        
        # Ensure input has correct shape [batch_size=1, seq_len, num_nodes]
        if current_sequence.dim() == 2:
            # Input is [seq_len, num_nodes], add batch dimension
            current_norm = current_sequence.unsqueeze(0)
        else:
            current_norm = current_sequence
        
        # Normalize input if scaler is available
        if hasattr(self, 'scaler'):
            # Reshape for scaler: [batch_size * seq_len, num_nodes]
            batch_size, seq_len, num_nodes = current_norm.shape
            current_flat = current_norm.reshape(-1, num_nodes)
            current_scaled = torch.tensor(
                self.scaler.transform(current_flat.numpy()),
                dtype=torch.float
            ).reshape(batch_size, seq_len, num_nodes)
            current_norm = current_scaled
        
        with torch.no_grad():
            predictions = model(current_norm)  # [batch_size, prediction_horizon, num_nodes]
        
        # Remove batch dimension and handle denormalization
        predictions = predictions.squeeze(0)  # [prediction_horizon, num_nodes]
        
        # Denormalize predictions if scaler is available
        if hasattr(self, 'scaler'):
            pred_flat = predictions.reshape(-1, predictions.shape[-1])  # [prediction_horizon, num_nodes]
            pred_denorm = torch.tensor(
                self.scaler.inverse_transform(pred_flat.numpy()),
                dtype=torch.float
            ).reshape(predictions.shape)
            return pred_denorm
        else:
            return predictions
    
    def analyze_congestion_patterns(self) -> Dict[str, Any]:
        """Analyze congestion patterns in the traffic data"""
        if self.traffic_data is None:
            raise ValueError("No traffic data available")
        
        print("Analyzing congestion patterns...")
        
        node_flows = self.traffic_data['node_flows']
        steps_per_day = self.traffic_data['steps_per_day']
        num_days = self.traffic_data['num_days']
        
        # Average traffic by time of day
        avg_hourly_traffic = np.zeros((24, node_flows.size(1)))
        
        for day in range(num_days):
            for hour in range(24):
                start_step = day * steps_per_day + hour * (steps_per_day // 24)
                end_step = start_step + (steps_per_day // 24)
                
                if end_step <= node_flows.size(0):
                    avg_hourly_traffic[hour] += node_flows[start_step:end_step].mean(dim=0).numpy()
        
        avg_hourly_traffic /= num_days
        
        # Identify rush hours
        total_hourly_traffic = avg_hourly_traffic.sum(axis=1)
        morning_rush = np.argmax(total_hourly_traffic[6:10]) + 6
        evening_rush = np.argmax(total_hourly_traffic[16:20]) + 16
        
        # Congestion hotspots
        avg_node_traffic = node_flows.mean(dim=0).numpy()
        congestion_threshold = np.percentile(avg_node_traffic, 90)
        hotspots = np.where(avg_node_traffic >= congestion_threshold)[0]
        
        # Traffic variability
        traffic_std = node_flows.std(dim=0).numpy()
        variability_score = traffic_std / (avg_node_traffic + 1e-6)
        
        analysis_results = {
            'avg_hourly_traffic': avg_hourly_traffic,
            'morning_rush_hour': morning_rush,
            'evening_rush_hour': evening_rush,
            'congestion_hotspots': hotspots,
            'avg_node_traffic': avg_node_traffic,
            'traffic_variability': variability_score,
            'peak_traffic_ratio': total_hourly_traffic.max() / total_hourly_traffic.min()
        }
        
        # Visualize patterns
        self._plot_congestion_analysis(analysis_results)
        
        return analysis_results
    
    def _plot_congestion_analysis(self, analysis: Dict[str, Any]):
        """Plot congestion analysis results"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Hourly traffic pattern
        hours = range(24)
        total_hourly = analysis['avg_hourly_traffic'].sum(axis=1)
        
        axes[0, 0].plot(hours, total_hourly, 'b-', linewidth=2, marker='o')
        axes[0, 0].axvline(analysis['morning_rush_hour'], color='red', linestyle='--', 
                          label=f'Morning Rush ({analysis["morning_rush_hour"]}:00)')
        axes[0, 0].axvline(analysis['evening_rush_hour'], color='orange', linestyle='--',
                          label=f'Evening Rush ({analysis["evening_rush_hour"]}:00)')
        axes[0, 0].set_title('Average Traffic by Hour of Day')
        axes[0, 0].set_xlabel('Hour')
        axes[0, 0].set_ylabel('Total Traffic Flow')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Congestion hotspots
        if self.road_network is not None:
            G = self.road_network
            pos = {node: (G.nodes[node]['x'], G.nodes[node]['y']) for node in G.nodes()}
            
            axes[0, 1].set_aspect('equal')
            nx.draw_networkx_edges(G, pos, ax=axes[0, 1], alpha=0.3, width=0.5)
            
            # Color nodes by traffic level
            node_colors = []
            for node in sorted(G.nodes()):
                if node in analysis['congestion_hotspots']:
                    node_colors.append('red')
                else:
                    node_colors.append('lightblue')
            
            nx.draw_networkx_nodes(G, pos, ax=axes[0, 1], node_color=node_colors, 
                                 node_size=50, alpha=0.8)
            axes[0, 1].set_title('Congestion Hotspots (Red = High Traffic)')
        
        # Traffic distribution
        axes[1, 0].hist(analysis['avg_node_traffic'], bins=30, alpha=0.7, color='skyblue')
        axes[1, 0].axvline(analysis['avg_node_traffic'].mean(), color='red', linestyle='--',
                          label=f'Mean: {analysis["avg_node_traffic"].mean():.1f}')
        axes[1, 0].set_title('Distribution of Average Node Traffic')
        axes[1, 0].set_xlabel('Average Traffic Flow')
        axes[1, 0].set_ylabel('Number of Intersections')
        axes[1, 0].legend()
        
        # Traffic variability
        axes[1, 1].scatter(analysis['avg_node_traffic'], analysis['traffic_variability'], 
                          alpha=0.6, color='green')
        axes[1, 1].set_title('Traffic Level vs Variability')
        axes[1, 1].set_xlabel('Average Traffic Flow')
        axes[1, 1].set_ylabel('Traffic Variability (CV)')
        
        plt.tight_layout()
        plt.show()
    
    def recommend_optimal_routes(self, start_node: int, end_node: int,
                               current_time: Optional[datetime] = None,
                               avoid_congestion: bool = True) -> Dict[str, Any]:
        """
        Recommend optimal routes considering current traffic conditions
        
        Args:
            start_node: Starting intersection ID
            end_node: Destination intersection ID
            current_time: Current time for traffic prediction
            avoid_congestion: Whether to avoid congested areas
            
        Returns:
            Route recommendations
        """
        if self.road_network is None:
            raise ValueError("No road network available")
        
        G = self.road_network.copy()
        
        # Get current traffic predictions if model is available
        if 'traffic_prediction' in self.models and self.traffic_data is not None:
            # Use latest traffic data for current conditions
            latest_traffic = self.traffic_data['node_flows'][-1].numpy()
        else:
            # Use average traffic as baseline
            if self.traffic_data is not None:
                latest_traffic = self.traffic_data['node_flows'].mean(dim=0).numpy()
            else:
                latest_traffic = np.ones(len(G.nodes())) * 50  # Default traffic
        
        # Update edge weights based on traffic conditions
        if avoid_congestion:
            node_list = sorted(G.nodes())
            for edge in G.edges():
                node1, node2 = edge
                idx1 = node_list.index(node1)
                idx2 = node_list.index(node2)
                
                # Traffic influence on travel time
                avg_traffic = (latest_traffic[idx1] + latest_traffic[idx2]) / 2
                capacity = G.edges[edge]['capacity']
                
                # BPR (Bureau of Public Roads) function for travel time
                free_time = G.edges[edge]['distance'] / G.edges[edge]['free_speed']
                congestion_factor = 1 + 0.15 * (avg_traffic / capacity) ** 4
                travel_time = free_time * congestion_factor
                
                G.edges[edge]['weight'] = travel_time
        else:
            # Use distance-based weights
            for edge in G.edges():
                G.edges[edge]['weight'] = G.edges[edge]['distance']
        
        try:
            # Find multiple routes
            routes = []
            
            # Shortest path (by current weights)
            shortest_path = nx.shortest_path(G, start_node, end_node, weight='weight')
            shortest_distance = nx.shortest_path_length(G, start_node, end_node, weight='weight')
            routes.append({
                'type': 'fastest' if avoid_congestion else 'shortest',
                'path': shortest_path,
                'total_cost': shortest_distance,
                'num_intersections': len(shortest_path)
            })
            
            # Alternative routes (remove edges from shortest path and find alternatives)
            for attempt in range(2):
                G_alt = G.copy()
                
                # Remove some edges from the shortest path
                edges_to_remove = [(shortest_path[i], shortest_path[i+1]) 
                                 for i in range(min(2 + attempt, len(shortest_path)-1))]
                G_alt.remove_edges_from(edges_to_remove)
                
                try:
                    alt_path = nx.shortest_path(G_alt, start_node, end_node, weight='weight')
                    alt_distance = nx.shortest_path_length(G_alt, start_node, end_node, weight='weight')
                    
                    routes.append({
                        'type': f'alternative_{attempt + 1}',
                        'path': alt_path,
                        'total_cost': alt_distance,
                        'num_intersections': len(alt_path)
                    })
                except nx.NetworkXNoPath:
                    continue
            
            # Calculate route statistics
            route_analysis = self._analyze_routes(routes, G, latest_traffic)
            
            print(f"Route recommendations from {start_node} to {end_node}:")
            for i, route in enumerate(routes):
                print(f"Route {i+1} ({route['type']}): {len(route['path'])} intersections, "
                      f"cost: {route['total_cost']:.2f}")
            
            return {
                'routes': routes,
                'analysis': route_analysis,
                'traffic_conditions': latest_traffic
            }
            
        except nx.NetworkXNoPath:
            return {
                'routes': [],
                'error': f"No path found between {start_node} and {end_node}"
            }
    
    def _analyze_routes(self, routes: List[Dict], G: nx.Graph, 
                       traffic_conditions: np.ndarray) -> Dict[str, Any]:
        """Analyze route characteristics"""
        analysis = {}
        
        node_list = sorted(G.nodes())
        
        for i, route in enumerate(routes):
            path = route['path']
            
            # Traffic exposure
            path_traffic = [traffic_conditions[node_list.index(node)] for node in path]
            avg_traffic = np.mean(path_traffic)
            max_traffic = np.max(path_traffic)
            
            # Road types used
            road_types = []
            for j in range(len(path) - 1):
                edge = (path[j], path[j+1])
                if G.has_edge(*edge):
                    road_types.append(G.edges[edge]['road_type'])
            
            analysis[f'route_{i+1}'] = {
                'average_traffic': avg_traffic,
                'max_traffic': max_traffic,
                'road_types': road_types,
                'highway_segments': road_types.count('highway'),
                'arterial_segments': road_types.count('arterial')
            }
        
        return analysis
    
    def save_model(self, model: nn.Module, model_name: str, dataset_name: str, 
                   model_params: Dict[str, Any]) -> str:
        """
        Save trained traffic prediction model to disk
        
        Args:
            model: Trained PyTorch model
            model_name: Name identifier for the model
            dataset_name: Dataset used for training
            model_params: Model parameters and metadata
            
        Returns:
            Path to saved model file
        """
        models_dir = Path('models/traffic')
        models_dir.mkdir(parents=True, exist_ok=True)
        
        # Create model filename
        model_filename = f'{model_name}_{dataset_name}.pth'
        model_path = models_dir / model_filename
        
        # Prepare model data for saving
        model_data = {
            'model_state_dict': model.state_dict(),
            'model_params': model_params,
            'dataset_name': dataset_name,
            'model_name': model_name,
            'timestamp': torch.tensor(time.time()),
            'model_class': model.__class__.__name__
        }
        
        # Save model
        torch.save(model_data, model_path)
        print(f"Traffic model saved to {model_path}")
        
        return str(model_path)
    
    def load_saved_models(self) -> Dict[str, Dict[str, Any]]:
        """
        Load all saved traffic prediction models from disk
        
        Returns:
            Dictionary of loaded models and their metadata
        """
        models_dir = Path('models/traffic')
        if not models_dir.exists():
            print("No saved traffic models found.")
            return {}
        
        loaded_models = {}
        model_files = list(models_dir.glob('*.pth'))
        
        if not model_files:
            print("No traffic model files found.")
            return {}
        
        print(f"Loading {len(model_files)} saved traffic models...")
        
        for model_file in model_files:
            try:
                # Load model data
                model_data = torch.load(model_file, map_location='cpu', weights_only=False)
                
                # Extract model information
                model_name = model_data.get('model_name', 'unknown')
                dataset_name = model_data.get('dataset_name', 'unknown')
                model_class = model_data.get('model_class', 'TemporalGCNModel')
                model_params = model_data.get('model_params', {})
                
                # Reconstruct model architecture
                if model_class == 'TemporalGCNModel':
                    # Get required parameters
                    adj_matrix = model_params.get('adjacency_matrix', torch.eye(3))
                    input_dim = model_params.get('input_dim', 1)
                    hidden_dim = model_params.get('hidden_dim', 32)
                    output_dim = model_params.get('output_dim', 4)
                    num_nodes = model_params.get('num_nodes', 3)
                    
                    # Create model instance
                    model = TemporalGCNModel(
                        adj=adj_matrix,
                        input_dim=input_dim,
                        hidden_dim=hidden_dim,
                        output_dim=output_dim,
                        num_nodes=num_nodes
                    )
                    
                    # Load state dict
                    model.load_state_dict(model_data['model_state_dict'])
                    model.eval()
                    
                    # Store model info
                    model_key = f"{model_name}_{dataset_name}"
                    loaded_models[model_key] = {
                        'model': model,
                        'model_name': model_name,
                        'dataset_name': dataset_name,
                        'model_params': model_params,
                        'file_path': str(model_file)
                    }
                    
                    print(f"✅ Loaded {model_class} for {dataset_name}")
                
                else:
                    print(f"⚠️ Unknown model class: {model_class}")
                    
            except Exception as e:
                print(f"❌ Failed to load {model_file}: {e}")
                continue
        
        print(f"Successfully loaded {len(loaded_models)} traffic models")
        return loaded_models
    
    def get_available_traffic_models(self) -> Dict[str, str]:
        """Get list of available saved traffic models"""
        models_dir = Path('models/traffic')
        if not models_dir.exists():
            return {}
        
        available_models = {}
        for model_file in models_dir.glob('*.pth'):
            try:
                model_data = torch.load(model_file, map_location='cpu', weights_only=False)
                model_name = model_data.get('model_name', 'unknown')
                dataset_name = model_data.get('dataset_name', 'unknown')
                model_key = f"{model_name}_{dataset_name}"
                available_models[model_key] = f"{model_name} trained on {dataset_name}"
            except:
                continue
        
        return available_models
    
    def train_traffic_model(self, dataset_name: str = 'seattle_traffic', 
                           model_name: str = 'temporal_gcn',
                           epochs: int = 50, sequence_length: int = 12, 
                           prediction_horizon: int = 4) -> Dict[str, Any]:
        """
        Train a traffic prediction model on specified dataset
        
        Args:
            dataset_name: Name of traffic dataset to use
            model_name: Name for the trained model
            epochs: Number of training epochs
            sequence_length: Input sequence length
            prediction_horizon: Number of future steps to predict
            
        Returns:
            Training results and model information
        """
        print(f"Training {model_name} on {dataset_name} dataset...")
        
        # Load traffic data
        traffic_data = self.load_real_traffic_data(dataset_name)
        
        # Prepare dataset
        dataset = self.prepare_prediction_dataset(
            sequence_length=sequence_length,
            prediction_horizon=prediction_horizon
        )
        
        # Create model
        adj_matrix = traffic_data['adjacency_matrix']
        num_nodes = traffic_data['num_nodes']
        
        model = TemporalGCNModel(
            adj=adj_matrix,
            input_dim=1,
            hidden_dim=64,
            output_dim=prediction_horizon,
            num_nodes=num_nodes
        )
        
        # Train model
        trainer = TrafficTrainer(model, device='cpu')
        history = trainer.train_traffic(dataset, epochs=epochs, verbose=True)
        
        # Save model
        model_params = {
            'adjacency_matrix': adj_matrix,
            'input_dim': 1,
            'hidden_dim': 64,
            'output_dim': prediction_horizon,
            'num_nodes': num_nodes,
            'sequence_length': sequence_length,
            'prediction_horizon': prediction_horizon,
            'training_history': history
        }
        
        model_path = self.save_model(model, model_name, dataset_name, model_params)
        
        return {
            'model_path': model_path,
            'training_history': history,
            'model_params': model_params,
            'dataset_info': {
                'name': dataset_name,
                'num_nodes': num_nodes,
                'time_steps': traffic_data['time_steps']
            }
        }


class TemporalGCNModel(nn.Module):
    """
    Temporal Graph Convolutional Network for traffic prediction
    Combines GCN with temporal modeling
    """
    
    def __init__(self, adj: torch.Tensor, input_dim: int, hidden_dim: int,
                 output_dim: int, num_nodes: int):
        super(TemporalGCNModel, self).__init__()
        
        self.adj = adj
        self.num_nodes = num_nodes
        
        # GCN layers for spatial modeling (input_dim=1 for single feature per node per timestep)
        self.gcn1 = nn.Linear(1, hidden_dim)  # Each node has 1 feature (traffic flow)
        self.gcn2 = nn.Linear(hidden_dim, hidden_dim)
        
        # Temporal modeling with LSTM
        self.lstm = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)
        
        # Output layer
        self.output_layer = nn.Linear(hidden_dim, output_dim)
        
        # Dropout
        self.dropout = nn.Dropout(0.2)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Input tensor [batch_size, seq_len, num_nodes]
            
        Returns:
            Predictions [batch_size, prediction_horizon, num_nodes]
        """
        batch_size, seq_len, num_nodes = x.shape
        
        # Normalize adjacency matrix
        import sys
        sys.path.insert(0, '.')
        from gcn_core.utils import GraphUtils
        adj_norm = GraphUtils.normalize_adjacency(self.adj.to(x.device))
        
        # Process each time step
        temporal_features = []
        
        for t in range(seq_len):
            # Get features for current time step: [batch_size, num_nodes]
            x_t = x[:, t, :]  # [batch_size, num_nodes]
            
            # Expand to [batch_size, num_nodes, 1] for linear layer
            x_t = x_t.unsqueeze(-1)  # [batch_size, num_nodes, 1]
            
            # GCN spatial processing
            h = F.relu(self.gcn1(x_t))  # [batch_size, num_nodes, hidden_dim]
            h = self.dropout(h)
            
            # Apply graph convolution: adj_norm @ h
            # adj_norm: [num_nodes, num_nodes], h: [batch_size, num_nodes, hidden_dim]
            # Use batch matrix multiplication for efficiency
            h_conv = torch.matmul(adj_norm.unsqueeze(0), h)  # [1, num_nodes, num_nodes] @ [batch_size, num_nodes, hidden_dim]
            
            h = F.relu(self.gcn2(h_conv))
            h = self.dropout(h)
            
            # Apply graph convolution again
            h_conv2 = torch.matmul(adj_norm.unsqueeze(0), h)
            
            temporal_features.append(h_conv2)
        
        # Stack temporal features: [batch_size, seq_len, num_nodes, hidden_dim]
        temporal_features = torch.stack(temporal_features, dim=1)
        
        # Process nodes independently through LSTM
        outputs = []
        for node in range(num_nodes):
            node_features = temporal_features[:, :, node, :]  # [batch_size, seq_len, hidden_dim]
            lstm_out, _ = self.lstm(node_features)
            
            # Use last output for prediction
            prediction = self.output_layer(lstm_out[:, -1, :])  # [batch_size, output_dim]
            outputs.append(prediction)
        
        # Stack node predictions: [batch_size, num_nodes, output_dim]
        outputs = torch.stack(outputs, dim=1)
        
        # Return as [batch_size, output_dim, num_nodes] to match training data format
        # Training expects [batch_size, prediction_horizon, num_nodes]
        return outputs.transpose(1, 2)


class TrafficTrainer(GCNTrainer):
    """Specialized trainer for traffic prediction"""
    
    def train_traffic(self, dataset: Dict[str, torch.Tensor], 
                     epochs: int = 100, lr: float = 0.001,
                     weight_decay: float = 1e-4, batch_size: int = 32,
                     verbose: bool = True) -> Dict[str, List[float]]:
        """Train traffic prediction model"""
        
        # Setup data
        X_train = dataset['X_train'].to(self.device)
        y_train = dataset['y_train'].to(self.device)
        X_val = dataset['X_val'].to(self.device)
        y_val = dataset['y_val'].to(self.device)
        
        # Validate tensor shapes
        if verbose:
            print(f"Training data shapes:")
            print(f"  X_train: {X_train.shape} (expected: [batch_size, seq_len, num_nodes])")
            print(f"  y_train: {y_train.shape} (expected: [batch_size, prediction_horizon, num_nodes])")
            print(f"  X_val: {X_val.shape}")
            print(f"  y_val: {y_val.shape}")
        
        # Validate that shapes are compatible
        if len(X_train.shape) != 3:
            raise ValueError(f"X_train should have 3 dimensions [batch_size, seq_len, num_nodes], got {X_train.shape}")
        if len(y_train.shape) != 3:
            raise ValueError(f"y_train should have 3 dimensions [batch_size, prediction_horizon, num_nodes], got {y_train.shape}")
        if X_train.shape[0] != y_train.shape[0]:
            raise ValueError(f"Batch size mismatch: X_train {X_train.shape[0]} vs y_train {y_train.shape[0]}")
        if X_train.shape[2] != y_train.shape[2]:
            raise ValueError(f"Number of nodes mismatch: X_train {X_train.shape[2]} vs y_train {y_train.shape[2]}")
        
        # Setup optimizer and loss
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        criterion = nn.MSELoss()
        
        print("Training traffic prediction model...")
        
        train_losses = []
        val_losses = []
        
        for epoch in range(epochs):
            self.model.train()
            
            # Mini-batch training
            num_batches = (X_train.size(0) + batch_size - 1) // batch_size
            epoch_train_loss = 0
            
            for batch_idx in range(num_batches):
                start_idx = batch_idx * batch_size
                end_idx = min((batch_idx + 1) * batch_size, X_train.size(0))
                
                batch_X = X_train[start_idx:end_idx]
                batch_y = y_train[start_idx:end_idx]
                
                optimizer.zero_grad()
                
                # Forward pass
                outputs = self.model(batch_X)
                
                # Validate output shape matches target shape
                if outputs.shape != batch_y.shape:
                    raise RuntimeError(f"Shape mismatch: model output {outputs.shape} vs target {batch_y.shape}")
                
                loss = criterion(outputs, batch_y)
                
                # Backward pass
                loss.backward()
                optimizer.step()
                
                epoch_train_loss += loss.item()
            
            epoch_train_loss /= num_batches
            train_losses.append(epoch_train_loss)
            
            # Validation
            if (epoch + 1) % 10 == 0:
                self.model.eval()
                with torch.no_grad():
                    val_outputs = self.model(X_val)
                    val_loss = criterion(val_outputs, y_val).item()
                    val_losses.append(val_loss)
                    
                    if verbose:
                        print(f'Epoch {epoch+1}/{epochs}, Train Loss: {epoch_train_loss:.6f}, '
                              f'Val Loss: {val_loss:.6f}')
        
        return {'train_losses': train_losses, 'val_losses': val_losses}
    
    def evaluate(self, data: Dict[str, torch.Tensor], 
                split: str = 'test') -> Dict[str, Any]:
        """
        Override base evaluate method for traffic prediction
        
        Args:
            data: Dictionary containing traffic dataset (X_train, y_train, X_val, y_val, X_test, y_test)
            split: Which split to evaluate on ('train', 'val', 'test')
            
        Returns:
            Dictionary with traffic-specific evaluation metrics
        """
        # Get the appropriate data split
        if split == 'train':
            X_data = data['X_train'].to(self.device)
            y_data = data['y_train'].to(self.device)
        elif split == 'val':
            X_data = data['X_val'].to(self.device)
            y_data = data['y_val'].to(self.device)
        elif split == 'test':
            X_data = data['X_test'].to(self.device)
            y_data = data['y_test'].to(self.device)
        else:
            raise ValueError(f"Unknown split: {split}. Use 'train', 'val', or 'test'")
        
        return self._evaluate_traffic_data(X_data, y_data, split)
    
    def evaluate_traffic(self, dataset: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """
        Evaluate traffic prediction model (legacy method, calls evaluate with 'test' split)
        
        Args:
            dataset: Dictionary containing traffic dataset
            
        Returns:
            Dictionary with evaluation metrics for test split
        """
        return self.evaluate(dataset, split='test')
    
    def _evaluate_traffic_data(self, X_data: torch.Tensor, y_data: torch.Tensor, 
                              split: str) -> Dict[str, Any]:
        """
        Internal method to evaluate traffic prediction on given data
        
        Args:
            X_data: Input sequences [batch_size, seq_len, num_nodes]
            y_data: Target sequences [batch_size, prediction_horizon, num_nodes]
            split: Name of the split being evaluated
            
        Returns:
            Dictionary with comprehensive evaluation metrics
        """
        self.model.eval()
        
        # Validate input shapes
        if len(X_data.shape) != 3 or len(y_data.shape) != 3:
            raise ValueError(f"Expected 3D tensors, got X: {X_data.shape}, y: {y_data.shape}")
        
        batch_size, seq_len, num_nodes = X_data.shape
        _, pred_horizon, _ = y_data.shape
        
        # Batch evaluation for memory efficiency
        batch_size_eval = min(512, batch_size)  # Process in smaller batches
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for i in range(0, batch_size, batch_size_eval):
                end_idx = min(i + batch_size_eval, batch_size)
                batch_X = X_data[i:end_idx]
                batch_y = y_data[i:end_idx]
                
                # Forward pass
                batch_pred = self.model(batch_X)
                
                # Validate output shape
                if batch_pred.shape != batch_y.shape:
                    raise RuntimeError(f"Model output shape {batch_pred.shape} doesn't match target {batch_y.shape}")
                
                all_predictions.append(batch_pred.cpu())
                all_targets.append(batch_y.cpu())
        
        # Concatenate all batches
        predictions = torch.cat(all_predictions, dim=0).numpy()
        targets = torch.cat(all_targets, dim=0).numpy()
        
        # Calculate comprehensive metrics
        metrics = self._calculate_traffic_metrics(predictions, targets, split)
        
        # Add per-node and per-timestep metrics
        node_metrics = self._calculate_per_node_metrics(predictions, targets)
        timestep_metrics = self._calculate_per_timestep_metrics(predictions, targets)
        
        # Combine all metrics
        result = {
            **metrics,
            'per_node_metrics': node_metrics,
            'per_timestep_metrics': timestep_metrics,
            'data_info': {
                'split': split,
                'num_samples': batch_size,
                'num_nodes': num_nodes,
                'prediction_horizon': pred_horizon,
                'sequence_length': seq_len
            }
        }
        
        return result
    
    def _calculate_traffic_metrics(self, predictions: np.ndarray, targets: np.ndarray, 
                                  split: str) -> Dict[str, float]:
        """Calculate overall traffic prediction metrics"""
        # Flatten for overall metrics
        pred_flat = predictions.reshape(-1)
        target_flat = targets.reshape(-1)
        
        # Basic regression metrics
        rmse = np.sqrt(mean_squared_error(target_flat, pred_flat))
        mae = mean_absolute_error(target_flat, pred_flat)
        r2 = r2_score(target_flat, pred_flat)
        
        # MAPE with better handling of zero values
        epsilon = 1e-6
        mape = np.mean(np.abs((target_flat - pred_flat) / (np.abs(target_flat) + epsilon))) * 100
        
        # Traffic-specific metrics
        # Peak hour accuracy (assuming higher values are peak hours)
        peak_threshold = np.percentile(target_flat, 75)
        peak_mask = target_flat >= peak_threshold
        if np.sum(peak_mask) > 0:
            peak_rmse = np.sqrt(mean_squared_error(target_flat[peak_mask], pred_flat[peak_mask]))
            peak_mae = mean_absolute_error(target_flat[peak_mask], pred_flat[peak_mask])
        else:
            peak_rmse = rmse
            peak_mae = mae
        
        # Direction accuracy (whether prediction correctly predicts increase/decrease)
        if predictions.shape[1] > 1:  # Multi-step prediction
            target_diff = np.diff(targets, axis=1)
            pred_diff = np.diff(predictions, axis=1)
            direction_correct = np.sum(np.sign(target_diff) == np.sign(pred_diff))
            direction_total = target_diff.size
            direction_accuracy = direction_correct / direction_total if direction_total > 0 else 0.0
        else:
            direction_accuracy = 0.0
        
        return {
            f'{split}_rmse': float(rmse),
            f'{split}_mae': float(mae),
            f'{split}_mape': float(mape),
            f'{split}_r2': float(r2),
            f'{split}_peak_rmse': float(peak_rmse),
            f'{split}_peak_mae': float(peak_mae),
            f'{split}_direction_accuracy': float(direction_accuracy)
        }
    
    def _calculate_per_node_metrics(self, predictions: np.ndarray, targets: np.ndarray) -> Dict[str, List[float]]:
        """Calculate metrics for each node separately"""
        num_nodes = predictions.shape[2]
        node_rmse = []
        node_mae = []
        node_r2 = []
        
        for node in range(num_nodes):
            pred_node = predictions[:, :, node].reshape(-1)
            target_node = targets[:, :, node].reshape(-1)
            
            rmse = np.sqrt(mean_squared_error(target_node, pred_node))
            mae = mean_absolute_error(target_node, pred_node)
            r2 = r2_score(target_node, pred_node)
            
            node_rmse.append(float(rmse))
            node_mae.append(float(mae))
            node_r2.append(float(r2))
        
        return {
            'rmse': node_rmse,
            'mae': node_mae,
            'r2': node_r2
        }
    
    def _calculate_per_timestep_metrics(self, predictions: np.ndarray, targets: np.ndarray) -> Dict[str, List[float]]:
        """Calculate metrics for each prediction timestep separately"""
        pred_horizon = predictions.shape[1]
        timestep_rmse = []
        timestep_mae = []
        timestep_r2 = []
        
        for t in range(pred_horizon):
            pred_t = predictions[:, t, :].reshape(-1)
            target_t = targets[:, t, :].reshape(-1)
            
            rmse = np.sqrt(mean_squared_error(target_t, pred_t))
            mae = mean_absolute_error(target_t, pred_t)
            r2 = r2_score(target_t, pred_t)
            
            timestep_rmse.append(float(rmse))
            timestep_mae.append(float(mae))
            timestep_r2.append(float(r2))
        
        return {
            'rmse': timestep_rmse,
            'mae': timestep_mae,
            'r2': timestep_r2
        }
