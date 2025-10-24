# Getting Started with GCN Demo Suite

Welcome to the Graph Convolutional Networks (GCN) Demo Suite! This comprehensive guide will help you get up and running with our real-world GCN applications.

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- CUDA-compatible GPU (optional, but recommended)
- 8GB+ RAM for full demos

### Installation

1. **Clone or navigate to the project directory:**
   ```bash
   cd GCNs
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the demo:**
   ```bash
   python run_demo.py --quick
   ```

### First Demo Run

For a quick introduction, try running each application individually:

```bash
# Social Network Analysis (2-3 minutes)
python run_demo.py --app social --quick

# Molecular Property Prediction (3-4 minutes)
python run_demo.py --app molecular --quick

# Urban Traffic Prediction (4-5 minutes)
python run_demo.py --app traffic --quick
```

## 🎯 Demo Applications

### 1. Social Network Analysis

**What it does:** Analyzes social networks using GCNs for community detection, influence propagation, and link prediction.

**Quick start:**
```python
from applications.social_network import SocialNetworkAnalysis

# Initialize analyzer
social_analyzer = SocialNetworkAnalysis()

# Load Karate Club dataset
data = social_analyzer.load_karate_club_dataset()

# Train community detection model
trainer = social_analyzer.train_community_detection(model_type='gcn')

# Visualize communities
predictions, probabilities = social_analyzer.predict_communities()
```

**Key features:**
- ✅ Community detection with multiple algorithms
- ✅ Influence propagation simulation
- ✅ Friend recommendation system
- ✅ Network analysis metrics

### 2. Molecular Property Prediction

**What it does:** Predicts molecular properties for drug discovery using molecular graph representations.

**Quick start:**
```python
from applications.molecular_prediction import MolecularPropertyPredictor

# Initialize predictor
mol_predictor = MolecularPropertyPredictor()

# Load sample molecules
dataset = mol_predictor.load_sample_molecules(num_molecules=500)

# Train toxicity prediction model
trainer = mol_predictor.train_toxicity_prediction()

# Predict properties for a new molecule
predictions = mol_predictor.predict_molecule_properties('CCO')  # Ethanol
```

**Key features:**
- ✅ Toxicity prediction
- ✅ ADMET properties (Absorption, Distribution, Metabolism, Excretion, Toxicity)
- ✅ Drug-likeness assessment
- ✅ Molecular visualization
- ✅ Property diversity analysis

### 3. Urban Traffic Prediction

**What it does:** Forecasts traffic flows and optimizes routes in urban transportation networks.

**Quick start:**
```python
from applications.traffic_prediction import UrbanTrafficPredictor

# Initialize predictor
traffic_predictor = UrbanTrafficPredictor()

# Create city road network
network_data = traffic_predictor.create_city_road_network(city_size='medium')

# Generate traffic data
traffic_data = traffic_predictor.generate_traffic_data(num_days=14)

# Train prediction model
dataset = traffic_predictor.prepare_prediction_dataset()
trainer = traffic_predictor.train_traffic_prediction_model(dataset)
```

**Key features:**
- ✅ Traffic flow forecasting
- ✅ Congestion pattern analysis
- ✅ Route optimization
- ✅ Real-time prediction
- ✅ Smart city planning tools

## 🌐 Web Interface

Launch the interactive web interface for a visual experience:

```bash
python run_demo.py --interactive
```

Then open your browser to `http://localhost:5000`

**Web interface features:**
- Interactive visualizations
- Real-time model training
- Parameter tuning
- Result comparison
- Educational tutorials

## 📊 Command Line Options

### Basic Usage
```bash
python run_demo.py [OPTIONS]
```

### Options
- `--app {social,molecular,traffic,all}`: Select which application to run (default: all)
- `--quick`: Run quick demos with smaller datasets
- `--interactive`: Launch web interface instead of command line demos

### Examples
```bash
# Run all demos in full mode
python run_demo.py

# Quick demo of social networks only
python run_demo.py --app social --quick

# Launch web interface
python run_demo.py --interactive

# Full molecular analysis
python run_demo.py --app molecular
```

## 🔧 Configuration

### GPU Support

The demos automatically detect and use GPU if available:

```python
import torch
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")
```

### Memory Management

For large datasets, adjust batch sizes:

```python
# In training functions
trainer.train(
    epochs=100,
    batch_size=16,  # Reduce if running out of memory
    lr=0.01
)
```

### Custom Datasets

You can use your own data with the applications:

```python
# Social network from NetworkX graph
data = social_analyzer.graph_from_networkx(your_graph)

# Molecular data from SMILES
molecules = mol_predictor.load_molecules_from_smiles(your_smiles_list)

# Traffic data from CSV
traffic_data = traffic_predictor.load_traffic_data('your_data.csv')
```

## 📚 Understanding the Output

### Social Network Results
- **Accuracy**: Community detection accuracy
- **Modularity**: Quality of community division
- **F1-Score**: Classification performance metric

### Molecular Prediction Results
- **AUC**: Area Under Curve for classification tasks
- **RMSE**: Root Mean Square Error for regression
- **R²**: Coefficient of determination

### Traffic Prediction Results
- **RMSE**: Prediction error in traffic units
- **MAE**: Mean Absolute Error
- **MAPE**: Mean Absolute Percentage Error

## 🐛 Troubleshooting

### Common Issues

**1. CUDA out of memory**
```bash
# Solution: Use CPU or reduce batch size
python run_demo.py --quick
```

**2. Missing dependencies**
```bash
# Install optional dependencies
pip install rdkit-pypi  # For molecular features
pip install folium geopandas  # For traffic visualization
```

**3. Slow performance**
```bash
# Use quick mode for faster demos
python run_demo.py --quick
```

**4. Port already in use (web interface)**
```bash
# Check what's using port 5000
lsof -i :5000
# Kill the process or use different port in web_interface.py
```

### Performance Tips

1. **Use GPU**: Significantly faster training
2. **Start small**: Use `--quick` for initial exploration
3. **Batch processing**: For large datasets, process in batches
4. **Memory monitoring**: Use `htop` or Task Manager to monitor usage

## 🎓 Learning Path

### Beginner
1. Run quick demos to see what's possible
2. Explore the web interface tutorials
3. Read the theory in the tutorial section
4. Modify simple parameters and observe changes

### Intermediate
1. Implement custom GCN layers
2. Try different datasets
3. Experiment with hyperparameters
4. Compare different model architectures

### Advanced
1. Extend applications to new domains
2. Implement new GCN variants
3. Add custom visualization features
4. Contribute to the project

## 📞 Getting Help

### Documentation
- [API Reference](API_REFERENCE.md)
- [Architecture Guide](ARCHITECTURE.md)
- [Examples](examples/)

### Issues
- Check existing issues for common problems
- Create detailed bug reports with system info
- Include error messages and steps to reproduce

### Development
- Follow the contribution guidelines
- Write tests for new features
- Document your changes

## 🔄 Next Steps

After getting familiar with the basics:

1. **Explore the Code**: Dive into `gcn_core/` to understand implementation
2. **Customize Models**: Modify architectures in `gcn_core/models.py`
3. **Add Features**: Extend applications with new functionality
4. **Benchmark**: Compare performance across different configurations
5. **Deploy**: Use models in your own applications

---

**Happy learning with Graph Convolutional Networks! 🧠🔬**
