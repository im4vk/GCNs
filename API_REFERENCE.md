# API Reference

Complete reference for the GCN Demo Suite APIs and components.

## Table of Contents

- [Core GCN Components](#core-gcn-components)
- [Application APIs](#application-apis)
- [Utility Functions](#utility-functions)
- [Training and Evaluation](#training-and-evaluation)
- [Web Interface](#web-interface)

---

## Core GCN Components

### GCN Layers

#### `GCNLayer`

Basic Graph Convolutional Layer implementation.

```python
class GCNLayer(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True, 
                 dropout: float = 0.0, activation: str = 'relu')
```

**Parameters:**
- `in_features` (int): Number of input features
- `out_features` (int): Number of output features  
- `bias` (bool): Whether to use bias term
- `dropout` (float): Dropout probability
- `activation` (str): Activation function ('relu', 'leaky_relu', 'tanh', 'none')

**Methods:**
- `forward(x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor`

**Example:**
```python
from gcn_core import GCNLayer

layer = GCNLayer(in_features=64, out_features=32, dropout=0.5)
output = layer(node_features, adjacency_matrix)
```

#### `GraphSAGELayer`

GraphSAGE layer with multiple aggregation functions.

```python
class GraphSAGELayer(nn.Module):
    def __init__(self, in_features: int, out_features: int, 
                 aggregation: str = 'mean', bias: bool = True,
                 dropout: float = 0.0, activation: str = 'relu')
```

**Parameters:**
- `aggregation` (str): Aggregation method ('mean', 'max', 'sum')

**Example:**
```python
from gcn_core import GraphSAGELayer

sage_layer = GraphSAGELayer(64, 32, aggregation='mean')
output = sage_layer(features, adj)
```

#### `GATLayer`

Graph Attention Network layer.

```python
class GATLayer(nn.Module):
    def __init__(self, in_features: int, out_features: int, 
                 num_heads: int = 1, dropout: float = 0.0,
                 alpha: float = 0.2, concat: bool = True)
```

**Parameters:**
- `num_heads` (int): Number of attention heads
- `alpha` (float): LeakyReLU negative slope
- `concat` (bool): Whether to concatenate or average multi-head outputs

### GCN Models

#### `GCNModel`

Multi-layer GCN for various tasks.

```python
class GCNModel(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: List[int], output_dim: int,
                 dropout: float = 0.5, activation: str = 'relu', 
                 task_type: str = 'node_classification')
```

**Parameters:**
- `hidden_dims` (List[int]): List of hidden layer dimensions
- `task_type` (str): Type of task ('node_classification', 'graph_classification', 'link_prediction')

**Methods:**
- `forward(x, adj, batch=None) -> torch.Tensor`

**Example:**
```python
from gcn_core import GCNModel

model = GCNModel(
    input_dim=128,
    hidden_dims=[64, 32],
    output_dim=7,
    task_type='node_classification'
)
```

---

## Application APIs

### Social Network Analysis

#### `SocialNetworkAnalysis`

Main class for social network analysis using GCNs.

```python
class SocialNetworkAnalysis:
    def __init__(self, device: str = 'cuda' if torch.cuda.is_available() else 'cpu')
```

**Methods:**

##### `load_karate_club_dataset()`
Load Zachary's Karate Club dataset.

**Returns:** `Dict[str, torch.Tensor]` - Graph data dictionary

##### `create_facebook_like_network(num_users: int = 1000, num_communities: int = 5)`
Create a realistic social network.

**Parameters:**
- `num_users` (int): Number of users
- `num_communities` (int): Number of communities

**Returns:** `Dict[str, torch.Tensor]` - Network data

##### `train_community_detection(model_type: str = 'gcn', **kwargs)`
Train community detection model.

**Parameters:**
- `model_type` (str): Model type ('gcn', 'gat', 'sage')
- `**kwargs`: Training parameters (epochs, lr, etc.)

**Returns:** `GCNTrainer` - Trained model

##### `predict_communities(show_visualization: bool = True)`
Predict community memberships.

**Returns:** `Tuple[torch.Tensor, torch.Tensor]` - (predictions, probabilities)

**Example:**
```python
from applications.social_network import SocialNetworkAnalysis

analyzer = SocialNetworkAnalysis()
data = analyzer.load_karate_club_dataset()
trainer = analyzer.train_community_detection(epochs=200)
predictions, probs = analyzer.predict_communities()
```

### Molecular Property Prediction

#### `MolecularPropertyPredictor`

Main class for molecular property prediction.

```python
class MolecularPropertyPredictor:
    def __init__(self, device: str = 'cuda' if torch.cuda.is_available() else 'cpu')
```

**Methods:**

##### `load_sample_molecules(num_molecules: int = 1000)`
Generate sample molecules with properties.

**Parameters:**
- `num_molecules` (int): Number of molecules to generate

**Returns:** `Dict[str, Any]` - Molecular dataset

##### `train_toxicity_prediction(**kwargs)`
Train toxicity prediction model.

**Returns:** `GCNTrainer` - Trained model

##### `train_property_prediction(property_name: str, **kwargs)`
Train property-specific prediction model.

**Parameters:**
- `property_name` (str): Property to predict ('solubility', 'bioavailability', etc.)

##### `predict_molecule_properties(smiles: str)`
Predict properties for a SMILES string.

**Parameters:**
- `smiles` (str): SMILES representation of molecule

**Returns:** `Dict[str, float]` - Predicted properties

**Example:**
```python
from applications.molecular_prediction import MolecularPropertyPredictor

predictor = MolecularPropertyPredictor()
dataset = predictor.load_sample_molecules(500)
trainer = predictor.train_toxicity_prediction(epochs=100)
predictions = predictor.predict_molecule_properties('CCO')
```

### Urban Traffic Prediction

#### `UrbanTrafficPredictor`

Main class for traffic prediction and analysis.

```python
class UrbanTrafficPredictor:
    def __init__(self, device: str = 'cuda' if torch.cuda.is_available() else 'cpu')
```

**Methods:**

##### `create_city_road_network(city_size: str = 'medium', num_intersections: int = None)`
Create realistic city road network.

**Parameters:**
- `city_size` (str): City size ('small', 'medium', 'large')
- `num_intersections` (int): Override number of intersections

**Returns:** `Dict[str, Any]` - Network data

##### `generate_traffic_data(num_days: int = 30, time_resolution: int = 15)`
Generate realistic traffic flow data.

**Parameters:**
- `num_days` (int): Number of days to simulate
- `time_resolution` (int): Time resolution in minutes

**Returns:** `Dict[str, torch.Tensor]` - Traffic data

##### `train_traffic_prediction_model(dataset, model_type: str = 'gcn', **kwargs)`
Train traffic prediction model.

**Parameters:**
- `dataset` (Dict): Prepared prediction dataset
- `model_type` (str): Model architecture

**Returns:** `GCNTrainer` - Trained model

**Example:**
```python
from applications.traffic_prediction import UrbanTrafficPredictor

predictor = UrbanTrafficPredictor()
network = predictor.create_city_road_network('medium')
traffic_data = predictor.generate_traffic_data(14)
dataset = predictor.prepare_prediction_dataset()
trainer = predictor.train_traffic_prediction_model(dataset)
```

---

## Utility Functions

### Graph Utilities

#### `GraphUtils`

Static utility methods for graph processing.

**Methods:**

##### `normalize_adjacency(adj: torch.Tensor, self_loops: bool = True)`
Normalize adjacency matrix using D^(-1/2) A D^(-1/2).

**Parameters:**
- `adj` (torch.Tensor): Adjacency matrix
- `self_loops` (bool): Whether to add self loops

**Returns:** `torch.Tensor` - Normalized adjacency matrix

##### `create_random_graph(num_nodes: int, edge_prob: float = 0.1, ...)`
Create random graph for testing.

**Returns:** `Dict[str, torch.Tensor]` - Graph data

**Example:**
```python
from gcn_core.utils import GraphUtils

# Normalize adjacency matrix
adj_norm = GraphUtils.normalize_adjacency(adj_matrix)

# Create random graph
graph_data = GraphUtils.create_random_graph(100, edge_prob=0.15)
```

### Data Loading

#### `DataLoader`

Utility for loading various graph datasets.

```python
class DataLoader:
    def __init__(self, data_dir: str = 'data')
```

**Methods:**

##### `load_karate_club()`
Load Zachary's Karate Club dataset.

##### `load_cora_like_dataset(num_nodes: int = 2708, ...)`
Create Cora-like citation network.

### Visualization

#### `Visualizer`

Comprehensive visualization utilities.

```python
class Visualizer:
    def __init__(self, figsize: Tuple[int, int] = (12, 8))
```

**Methods:**

##### `plot_graph(adj, features=None, labels=None, ...)`
Plot graph structure with optional node coloring.

##### `plot_training_curves(train_losses, val_losses, ...)`
Plot training and validation curves.

##### `plot_node_embeddings(embeddings, labels, method='tsne', ...)`
Visualize node embeddings using dimensionality reduction.

**Example:**
```python
from gcn_core.utils import Visualizer

viz = Visualizer()
viz.plot_graph(adj, labels=predictions)
viz.plot_training_curves(train_losses, val_losses, train_accs, val_accs)
```

---

## Training and Evaluation

### GCN Trainer

#### `GCNTrainer`

Comprehensive trainer for GCN models.

```python
class GCNTrainer:
    def __init__(self, model: nn.Module, device: str = 'cuda' if torch.cuda.is_available() else 'cpu')
```

**Methods:**

##### `train(data, epochs=200, lr=0.01, weight_decay=5e-4, ...)`
Train the GCN model.

**Parameters:**
- `data` (Dict): Graph data dictionary
- `epochs` (int): Number of training epochs
- `lr` (float): Learning rate
- `weight_decay` (float): L2 regularization
- `optimizer_type` (str): Optimizer ('adam', 'sgd', 'rmsprop')
- `scheduler_type` (str): LR scheduler ('plateau', 'step', 'none')
- `early_stopping_patience` (int): Early stopping patience

**Returns:** `Dict[str, List[float]]` - Training history

##### `evaluate(data, split='test')`
Comprehensive model evaluation.

**Parameters:**
- `data` (Dict): Graph data
- `split` (str): Data split to evaluate ('train', 'val', 'test')

**Returns:** `Dict[str, Any]` - Evaluation metrics

##### `predict(data)`
Make predictions on new data.

**Returns:** `Tuple[torch.Tensor, torch.Tensor]` - (predictions, probabilities)

##### `get_embeddings(data)`
Extract node embeddings.

**Returns:** `torch.Tensor` - Node embeddings

**Example:**
```python
from gcn_core import GCNModel, GCNTrainer

model = GCNModel(input_dim=64, hidden_dims=[32], output_dim=7)
trainer = GCNTrainer(model)

# Train model
history = trainer.train(
    data=graph_data,
    epochs=200,
    lr=0.01,
    early_stopping_patience=10
)

# Evaluate
results = trainer.evaluate(graph_data, split='test')
print(f"Test Accuracy: {results['accuracy']:.4f}")
```

---

## Web Interface

### Flask Application

#### Routes

**Main Pages:**
- `/` - Dashboard
- `/social` - Social network analysis
- `/molecular` - Molecular prediction
- `/traffic` - Traffic prediction
- `/tutorial` - Educational tutorial

**API Endpoints:**

##### `POST /api/social/load_data`
Load social network dataset.

**Request body:**
```json
{
    "dataset_type": "karate",
    "num_users": 500,
    "num_communities": 5
}
```

**Response:**
```json
{
    "success": true,
    "num_nodes": 34,
    "num_edges": 78,
    "num_communities": 2
}
```

##### `POST /api/social/train_model`
Train social network model.

**Request body:**
```json
{
    "model_type": "gcn",
    "epochs": 100
}
```

##### `POST /api/molecular/predict`
Predict molecular properties.

**Request body:**
```json
{
    "smiles": "CCO"
}
```

**Response:**
```json
{
    "success": true,
    "predictions": {
        "toxicity": 0.23,
        "solubility": -2.1
    },
    "molecule_image": "base64_encoded_image"
}
```

### JavaScript API

**Utility Functions:**
- `showLoading(elementId)` - Show loading spinner
- `hideLoading(elementId)` - Hide loading spinner
- `showAlert(message, type)` - Display alert message
- `handleAjaxError(xhr, status, error)` - Handle AJAX errors

**Example Usage:**
```javascript
// Load social network data
$.ajax({
    url: '/api/social/load_data',
    method: 'POST',
    contentType: 'application/json',
    data: JSON.stringify({dataset_type: 'karate'}),
    success: function(response) {
        if (response.success) {
            console.log('Data loaded:', response);
        }
    },
    error: handleAjaxError
});
```

---

## Error Handling

### Common Exceptions

#### `ValueError`
Raised for invalid parameter values or missing data.

#### `RuntimeError`
Raised for CUDA/computation errors.

#### `FileNotFoundError`
Raised when required data files are missing.

### Error Codes

**Web API Error Responses:**
```json
{
    "success": false,
    "error": "Error description",
    "error_code": "INVALID_SMILES"
}
```

**Common Error Codes:**
- `INVALID_SMILES` - Invalid molecular SMILES string
- `NO_DATA_LOADED` - Dataset not loaded before operation
- `MODEL_NOT_TRAINED` - Model needs training before prediction
- `CUDA_OOM` - CUDA out of memory

---

## Performance Considerations

### Memory Usage

**Large Graphs:**
- Use batch processing for graphs >10K nodes
- Enable gradient checkpointing for memory savings
- Consider GraphSAINT for very large graphs

**GPU Memory:**
- Monitor with `torch.cuda.memory_summary()`
- Reduce batch size if OOM errors occur
- Use mixed precision training

### Speed Optimization

**Training:**
- Use compiled models with `torch.compile()` (PyTorch 2.0+)
- Enable cuDNN benchmarking: `torch.backends.cudnn.benchmark = True`
- Use DataLoader with multiple workers

**Inference:**
- Use `torch.no_grad()` context
- Enable inference mode: `model.eval()`
- Consider model quantization for deployment

---

## Version Compatibility

### PyTorch Versions
- Minimum: PyTorch 1.12.0
- Recommended: PyTorch 2.0.0+
- CUDA: 11.7+ for GPU support

### Python Versions
- Minimum: Python 3.8
- Recommended: Python 3.9+
- Tested on: 3.8, 3.9, 3.10, 3.11

### Dependencies
See `requirements.txt` for complete dependency list with version constraints.

---

This API reference provides comprehensive documentation for all public interfaces in the GCN Demo Suite. For implementation details and examples, refer to the source code and example scripts.
