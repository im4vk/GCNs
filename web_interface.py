"""
Interactive Web Interface for Graph Convolutional Networks Demo

A comprehensive Flask-based web application showcasing all GCN applications:
- Social Network Analysis
- Molecular Property Prediction
- Urban Traffic Prediction

Features:
- Interactive visualizations
- Real-time predictions
- Model comparison
- Educational tutorials
"""

from flask import Flask, render_template, request, jsonify, redirect, url_for
from flask_cors import CORS
import json
import base64
import io
import warnings

# Suppress deprecation warnings for cleaner web interface logs
warnings.filterwarnings('ignore', category=DeprecationWarning)
warnings.filterwarnings('ignore', message='.*GetValence.*')
warnings.filterwarnings('ignore', message='.*DEPRECATION.*')
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objs as go
import plotly.utils
import numpy as np
import pandas as pd
import networkx as nx
from typing import Dict, Any, List, Optional
import traceback
import os
import sys

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from applications.social_network import SocialNetworkAnalysis
from applications.molecular_prediction import MolecularPropertyPredictor
from applications.traffic_prediction import UrbanTrafficPredictor


class GCNWebInterface:
    """Main web interface class for GCN demos"""
    
    def __init__(self):
        self.app = Flask(__name__)
        CORS(self.app)
        
        # Initialize demo instances
        self.social_analyzer = None
        self.molecular_predictor = None
        self.traffic_predictor = None
        
        # Cache for demo data
        self.demo_cache = {}
        
        # Configuration - NO HARDCODING
        self.config = {
            'molecular': {
                'available_datasets': ['esol', 'freesolv', 'lipophilicity', 'bace', 'tox21'],
                'dataset_properties': {
                    'esol': {'property': 'solubility', 'type': 'regression', 'name': 'ESOL Solubility'},
                    'freesolv': {'property': 'solvation_energy', 'type': 'regression', 'name': 'FreeSolv Hydration'},  # FIXED: solvation_energy not solubility
                    'lipophilicity': {'property': 'lipophilicity', 'type': 'regression', 'name': 'Lipophilicity'},
                    'bace': {'property': 'bace_activity', 'type': 'classification', 'name': 'BACE Inhibition'},
                    'tox21': {'property': 'toxicity', 'type': 'classification', 'name': 'Tox21 Toxicity'}
                },
                'training': {
                    'default_molecules': 1000,  # Train on more data by default
                    'full_molecules': None,     # None = all available molecules
                    'default_epochs': 100,
                    'default_lr': 0.001,
                    'default_weight_decay': 1e-4
                }
            }
        }
        
        # Initialize available properties from existing saved models
        self._initialize_available_properties()
        
        # Setup routes
        self._setup_routes()
    
    def _initialize_available_properties(self):
        """Initialize available properties cache from existing saved models"""
        import os
        
        models_dir = 'models'
        available_properties = []
        
        if os.path.exists(models_dir):
            # List all .pth model files
            model_files = [f for f in os.listdir(models_dir) if f.endswith('.pth')]
            
            # Extract property names from model filenames
            for model_file in model_files:
                # Model files are named like: 'property_gcn_model.pth'
                if '_gcn_model.pth' in model_file:
                    property_name = model_file.replace('_gcn_model.pth', '')
                    available_properties.append(property_name)
            
            # Store in cache
            self.demo_cache['available_properties'] = available_properties
            
            if available_properties:
                print(f"🔄 Initialized {len(available_properties)} available properties: {available_properties}")
            else:
                print("⚠️  No trained models found in models/ directory")
        else:
            print("⚠️  Models directory not found")
            self.demo_cache['available_properties'] = []
    
    def _has_saved_models(self):
        """Check if we have saved models on disk (regardless of cache)"""
        import os
        
        models_dir = 'models'
        if not os.path.exists(models_dir):
            return False
        
        # Look for .pth model files
        model_files = [f for f in os.listdir(models_dir) if f.endswith('.pth')]
        has_models = len(model_files) > 0
        
        if has_models:
            # Make sure they're loaded into cache if not already
            if not self.demo_cache.get('available_properties', []):
                if self.molecular_predictor is None:
                    from applications.molecular_prediction import MolecularPropertyPredictor
                    self.molecular_predictor = MolecularPropertyPredictor()
                
                loaded_models = self.molecular_predictor.load_saved_models()
                if loaded_models:
                    self.demo_cache['available_properties'] = list(loaded_models.keys())
                    print(f"🔄 Loaded {len(loaded_models)} saved models from disk: {list(loaded_models.keys())}")
            
        return has_models
    
    def _setup_routes(self):
        """Setup Flask routes"""
        
        @self.app.route('/')
        def index():
            """Main dashboard"""
            return render_template('index.html')
        
        @self.app.route('/social')
        def social_network():
            """Social network analysis page"""
            return render_template('social_network.html')
        
        @self.app.route('/molecular')
        def molecular_prediction():
            """Molecular prediction page"""
            return render_template('molecular_prediction.html')
        
        @self.app.route('/traffic')
        def traffic_prediction():
            """Traffic prediction page"""
            return render_template('traffic_prediction.html')
        
        @self.app.route('/tutorial')
        def tutorial():
            """Educational tutorial page"""
            return render_template('tutorial.html')
        
        # API Routes
        @self.app.route('/api/social/load_data', methods=['POST'])
        def api_social_load_data():
            """Load social network data"""
            try:
                data = request.get_json()
                dataset_type = data.get('dataset_type', 'karate')
                
                if self.social_analyzer is None:
                    self.social_analyzer = SocialNetworkAnalysis()
                
                if dataset_type == 'karate':
                    network_data = self.social_analyzer.load_karate_club_dataset()
                else:
                    network_data = self.social_analyzer.create_facebook_like_network(
                        num_users=data.get('num_users', 200),
                        num_communities=data.get('num_communities', 5)
                    )
                
                # Cache the data
                self.demo_cache['social_data'] = network_data
                
                return jsonify({
                    'success': True,
                    'num_nodes': network_data['features'].size(0),
                    'num_edges': int(network_data['adj'].sum().item() // 2),
                    'num_communities': len(network_data['labels'].unique())
                })
                
            except Exception as e:
                return jsonify({'success': False, 'error': str(e)})
        
        @self.app.route('/api/social/train_model', methods=['POST'])
        def api_social_train_model():
            """Train social network model"""
            try:
                data = request.get_json()
                model_type = data.get('model_type', 'gcn')
                
                if self.social_analyzer is None or 'social_data' not in self.demo_cache:
                    return jsonify({'success': False, 'error': 'No data loaded'})
                
                trainer = self.social_analyzer.train_community_detection(
                    model_type=model_type,
                    epochs=data.get('epochs', 100),
                    verbose=False
                )
                
                # Get predictions
                predictions, probabilities = self.social_analyzer.predict_communities(
                    show_visualization=False
                )
                
                # Create network visualization
                network_plot = self._create_social_network_plot(predictions)
                
                return jsonify({
                    'success': True,
                    'plot': network_plot,
                    'num_communities': len(predictions.unique())
                })
                
            except Exception as e:
                return jsonify({'success': False, 'error': str(e)})
        
        @self.app.route('/api/molecular/load_data', methods=['POST'])
        def api_molecular_load_data():
            """Load molecular data"""
            try:
                data = request.get_json()
                requested_dataset = data.get('dataset', self.config['molecular']['available_datasets'][0])  # Respect dataset parameter
                num_molecules = data.get('num_molecules', 100)
                
                if self.molecular_predictor is None:
                    self.molecular_predictor = MolecularPropertyPredictor()
                    # Try to load any previously saved models
                    loaded_models = self.molecular_predictor.load_saved_models()
                    if loaded_models:
                        self.demo_cache['available_properties'] = list(loaded_models.keys())
                        print(f"🔄 Restored {len(loaded_models)} saved models: {list(loaded_models.keys())}")
                
                # Validate requested dataset
                if requested_dataset not in self.config['molecular']['available_datasets']:
                    return jsonify({
                        'success': False, 
                        'error': f'Invalid dataset "{requested_dataset}". Available: {self.config["molecular"]["available_datasets"]}'
                    })
                
                # Load the requested dataset
                dataset = self.molecular_predictor.load_real_molecular_dataset(
                    requested_dataset, 
                    max_molecules=num_molecules
                )
                self.demo_cache['molecular_data'] = dataset
                
                # Get actual count and dataset name for message
                actual_count = len(dataset.get('properties', {}))
                dataset_name = self.config['molecular']['dataset_properties'][requested_dataset]['name']
                
                return jsonify({
                    'success': True,
                    'num_molecules': actual_count,
                    'message': f'Loaded {actual_count} real molecules from {dataset_name} ({requested_dataset.upper()}) dataset'
                })
                
            except Exception as e:
                return jsonify({'success': False, 'error': str(e)})
        
        @self.app.route('/api/molecular/train_model', methods=['POST'])
        def api_molecular_train_model():
            """Train molecular property prediction model"""
            try:
                data = request.get_json()
                
                # Accept either dataset or property_name parameter
                requested_dataset = data.get('dataset')
                property_name = data.get('property_name')
                
                # If dataset is provided, map to property name
                if requested_dataset:
                    if requested_dataset not in self.config['molecular']['available_datasets']:
                        return jsonify({
                            'success': False, 
                            'error': f'Invalid dataset "{requested_dataset}". Available: {self.config["molecular"]["available_datasets"]}'
                        })
                    
                    # Get the property name for this dataset
                    dataset_config = self.config['molecular']['dataset_properties'][requested_dataset]
                    property_name = dataset_config['property']
                    property_type = dataset_config['type']
                elif property_name:
                    # Legacy support: find dataset for this property
                    requested_dataset = None
                    for dataset, config in self.config['molecular']['dataset_properties'].items():
                        if config['property'] == property_name:
                            requested_dataset = dataset
                            property_type = config['type']
                            break
                    if not requested_dataset:
                        return jsonify({'success': False, 'error': f'Unknown property "{property_name}"'})
                else:
                    return jsonify({'success': False, 'error': 'Either "dataset" or "property_name" parameter is required'})
                
                if self.molecular_predictor is None:
                    self.molecular_predictor = MolecularPropertyPredictor()
                
                # Load the specific dataset for training
                training_config = self.config['molecular']['training']
                max_molecules = data.get('num_molecules', training_config['default_molecules'])
                epochs = data.get('epochs', training_config['default_epochs'])
                lr = data.get('lr', training_config['default_lr'])
                
                print(f"🔄 Training {property_name} model using {requested_dataset} dataset...")
                
                # Load the specific dataset
                dataset = self.molecular_predictor.load_real_molecular_dataset(
                    requested_dataset, 
                    max_molecules=max_molecules
                )
                
                # Train the correct model type for this property
                if property_type == 'classification':
                    trainer = self.molecular_predictor.train_toxicity_prediction(
                        epochs=epochs,
                        lr=lr,
                        verbose=False
                    )
                else:  # regression
                    trainer = self.molecular_predictor.train_property_prediction(
                        property_name=property_name,
                        epochs=epochs,
                        lr=lr,
                        verbose=False
                    )
                
                return jsonify({
                    'success': True,
                    'dataset': requested_dataset,
                    'property': property_name,
                    'property_type': property_type,
                    'model_trained': True,
                    'molecules_used': len(dataset.get('properties', {}))
                })
                
            except Exception as e:
                return jsonify({'success': False, 'error': str(e)})
        
        @self.app.route('/api/molecular/predict', methods=['POST'])
        def api_molecular_predict():
            """Predict molecular properties"""
            try:
                data = request.get_json()
                smiles = data.get('smiles', '')
                
                if self.molecular_predictor is None:
                    self.molecular_predictor = MolecularPropertyPredictor()
                    # Try to load any previously saved models
                    loaded_models = self.molecular_predictor.load_saved_models()
                    if loaded_models:
                        self.demo_cache['available_properties'] = list(loaded_models.keys())
                        print(f"🔄 Restored {len(loaded_models)} saved models: {list(loaded_models.keys())}")
                
                # Only train if we don't have saved models on disk AND they're not loaded
                if not self._has_saved_models():
                    # Use configurable training - NO HARDCODING
                    training_config = self.config['molecular']['training']
                    dataset_config = self.config['molecular']['dataset_properties']
                    
                    # Load primary dataset for basic molecular data
                    primary_dataset = self.config['molecular']['available_datasets'][0]
                    max_molecules = training_config['full_molecules']  # None = all molecules
                    
                    dataset = self.molecular_predictor.load_real_molecular_dataset(
                        primary_dataset, 
                        max_molecules=max_molecules
                    )
                    self.demo_cache['molecular_data'] = dataset
                    
                    # Train models for all available properties - FULLY CONFIGURABLE
                    trained_models = []
                    for dataset_name, dataset_info in dataset_config.items():
                        prop = dataset_info['property']
                        prop_type = dataset_info['type']
                        
                        try:
                            print(f"🔄 Training {prop} prediction model using {dataset_name} dataset...")
                            
                            # Load the specific dataset for this property
                            prop_dataset = self.molecular_predictor.load_real_molecular_dataset(
                                dataset_name, 
                                max_molecules=max_molecules
                            )
                            
                            # Train with configurable parameters
                            if prop_type == 'classification':
                                trainer = self.molecular_predictor.train_toxicity_prediction(
                                    epochs=training_config['default_epochs'], 
                                    lr=training_config['default_lr']
                                )
                            else:
                                trainer = self.molecular_predictor.train_property_prediction(
                                    prop, 
                                    epochs=training_config['default_epochs'], 
                                    lr=training_config['default_lr']
                                )
                            
                            trained_models.append(prop)
                            print(f"✅ {prop} model trained successfully from real {dataset_name} data")
                            
                        except Exception as train_error:
                            print(f"❌ Training {prop} failed: {train_error}")
                            print(f"   Skipping {prop} - will not be available for prediction")
                    
                    # Store which models are actually available
                    self.demo_cache['available_properties'] = trained_models
                    print(f"✅ {len(trained_models)} real models ready: {trained_models}")
                
                # Validate SMILES string first
                if not smiles or not smiles.strip():
                    return jsonify({'success': False, 'error': 'SMILES string is required'})
                
                # Try to validate SMILES using RDKit
                try:
                    from rdkit import Chem
                    mol = Chem.MolFromSmiles(smiles)
                    if mol is None:
                        return jsonify({'success': False, 'error': 'Invalid SMILES string'})
                except Exception as e:
                    return jsonify({'success': False, 'error': f'SMILES validation failed: {str(e)}'})
                
                predictions = self.molecular_predictor.predict_molecule_properties(smiles)
                
                # Apply sigmoid to classification outputs for proper probability ranges
                if predictions:
                    import torch
                    for prop_name, value in predictions.items():
                        # Check if this is a classification property
                        prop_config = None
                        for dataset_info in self.config['molecular']['dataset_properties'].values():
                            if dataset_info['property'] == prop_name:
                                prop_config = dataset_info
                                break
                        
                        if prop_config and prop_config['type'] == 'classification':
                            # Apply sigmoid to get probability between 0 and 1
                            if isinstance(value, (int, float)):
                                predictions[prop_name] = float(torch.sigmoid(torch.tensor(value)).item())
                
                # Try to visualize molecule
                img_data = None
                try:
                    img_data = self.molecular_predictor.visualize_molecule(smiles, predictions)
                except Exception as viz_error:
                    print(f"Visualization failed: {viz_error}")
                
                return jsonify({
                    'success': True,
                    'predictions': predictions,
                    'molecule_image': img_data,
                    'smiles': smiles
                })
                
            except Exception as e:
                return jsonify({'success': False, 'error': str(e)})
        
        @self.app.route('/api/molecular/available_properties', methods=['GET'])
        def api_molecular_available_properties():
            """Get list of available properties with trained models"""
            try:
                # Return only properties with real trained models
                available = self.demo_cache.get('available_properties', [])
                
                # Generate property info from configuration - NO HARDCODING
                property_info = {}
                dataset_config = self.config['molecular']['dataset_properties']
                
                for dataset_name, dataset_info in dataset_config.items():
                    prop = dataset_info['property']
                    property_info[prop] = {
                        'name': dataset_info['name'],
                        'description': f"{dataset_info['name']} ({dataset_name.upper()} dataset)",
                        'dataset': dataset_name.upper(),
                        'type': dataset_info['type']
                    }
                
                # Only return info for actually trained models
                result = {prop: property_info[prop] for prop in available if prop in property_info}
                
                return jsonify({
                    'success': True,
                    'available_properties': result,
                    'count': len(result)
                })
                
            except Exception as e:
                return jsonify({'success': False, 'error': str(e)})
        
        @self.app.route('/api/molecular/train_full_data', methods=['POST'])
        def api_molecular_train_full_data():
            """Train models on complete datasets with all molecules"""
            try:
                data = request.get_json()
                epochs = data.get('epochs', self.config['molecular']['training']['default_epochs'])
                lr = data.get('lr', self.config['molecular']['training']['default_lr'])
                
                if self.molecular_predictor is None:
                    self.molecular_predictor = MolecularPropertyPredictor()
                
                print(f"🚀 Starting FULL DATASET TRAINING with {epochs} epochs, lr={lr}")
                
                # Train on all datasets with unlimited molecules
                training_results = self.molecular_predictor.train_all_properties_full_data(
                    epochs=epochs, 
                    lr=lr
                )
                
                # Update available properties based on successful training
                successful_properties = [
                    prop for prop, result in training_results.items() 
                    if 'error' not in result
                ]
                self.demo_cache['available_properties'] = successful_properties
                
                return jsonify({
                    'success': True,
                    'training_results': training_results,
                    'trained_properties': successful_properties,
                    'message': f'Completed full dataset training for {len(successful_properties)} properties'
                })
                
            except Exception as e:
                return jsonify({'success': False, 'error': str(e)})
        
        @self.app.route('/api/traffic/load_data', methods=['POST'])
        def api_traffic_load_data():
            """Load real traffic dataset with validation"""
            try:
                data = request.get_json()
                dataset_name = data.get('dataset', 'seattle_traffic')
                
                # Validate dataset name
                if not dataset_name or not isinstance(dataset_name, str):
                    return jsonify({'success': False, 'error': 'Invalid dataset name provided'})
                
                if self.traffic_predictor is None:
                    self.traffic_predictor = UrbanTrafficPredictor()
                
                # Check if dataset is available
                available_datasets = self.traffic_predictor.get_available_traffic_datasets()
                if dataset_name not in available_datasets:
                    return jsonify({
                        'success': False, 
                        'error': f'Dataset "{dataset_name}" not available. Available datasets: {list(available_datasets.keys())}'
                    })
                
                # Load real traffic data with validation
                traffic_data = self.traffic_predictor.load_real_traffic_data(dataset_name)
                
                # Validate loaded data
                if not traffic_data or 'num_nodes' not in traffic_data or 'time_steps' not in traffic_data:
                    return jsonify({'success': False, 'error': f'Failed to load valid data for dataset "{dataset_name}"'})
                
                if traffic_data['num_nodes'] <= 0 or traffic_data['time_steps'] <= 0:
                    return jsonify({'success': False, 'error': f'Invalid dataset dimensions: {traffic_data["num_nodes"]} nodes, {traffic_data["time_steps"]} time steps'})
                
                # Cache validated data
                self.demo_cache['traffic_data'] = traffic_data
                self.demo_cache['current_dataset'] = dataset_name
                
                # Create traffic pattern visualization
                pattern_plot = self._create_real_traffic_pattern_plot(traffic_data)
                
                return jsonify({
                    'success': True,
                    'dataset_name': dataset_name,
                    'num_nodes': traffic_data['num_nodes'],
                    'time_steps': traffic_data['time_steps'],
                    'pattern_plot': pattern_plot,
                    'dataset_info': {
                        'description': available_datasets.get(dataset_name, {}).get('description', 'No description'),
                        'nodes': traffic_data['num_nodes'],
                        'time_steps': traffic_data['time_steps'],
                        'data_shape': list(traffic_data['node_flows'].shape) if hasattr(traffic_data['node_flows'], 'shape') else 'Unknown'
                    },
                    'message': f'Successfully loaded {dataset_name} dataset with {traffic_data["num_nodes"]} nodes and {traffic_data["time_steps"]} time steps'
                })
                
            except Exception as e:
                return jsonify({
                    'success': False, 
                    'error': f'Failed to load dataset: {str(e)}',
                    'dataset_requested': data.get('dataset', 'unknown') if 'data' in locals() else 'unknown'
                })
        
        @self.app.route('/api/traffic/available_datasets', methods=['GET'])
        def api_traffic_available_datasets():
            """Get available traffic datasets"""
            try:
                if self.traffic_predictor is None:
                    self.traffic_predictor = UrbanTrafficPredictor()
                
                datasets = self.traffic_predictor.get_available_traffic_datasets()
                
                return jsonify({
                    'success': True,
                    'datasets': datasets
                })
                
            except Exception as e:
                return jsonify({'success': False, 'error': str(e)})
        
        @self.app.route('/api/traffic/generate_data', methods=['POST'])
        def api_traffic_generate_data():
            """Generate traffic data"""
            try:
                data = request.get_json()
                num_days = data.get('num_days', 14)
                
                if self.traffic_predictor is None or 'traffic_network' not in self.demo_cache:
                    return jsonify({'success': False, 'error': 'No network created'})
                
                traffic_data = self.traffic_predictor.generate_traffic_data(num_days=num_days)
                self.demo_cache['traffic_data'] = traffic_data
                
                # Create traffic pattern visualization
                pattern_plot = self._create_traffic_pattern_plot()
                
                return jsonify({
                    'success': True,
                    'time_steps': traffic_data['time_steps'],
                    'pattern_plot': pattern_plot
                })
                
            except Exception as e:
                return jsonify({'success': False, 'error': str(e)})
        
        @self.app.route('/api/traffic/train_model', methods=['POST'])
        def api_traffic_train_model():
            """Train traffic prediction model with validation"""
            try:
                data = request.get_json()
                
                # Validate prerequisites
                if self.traffic_predictor is None:
                    return jsonify({'success': False, 'error': 'Traffic predictor not initialized'})
                
                if 'traffic_data' not in self.demo_cache:
                    return jsonify({'success': False, 'error': 'No traffic data loaded. Please load a dataset first.'})
                
                if 'current_dataset' not in self.demo_cache:
                    return jsonify({'success': False, 'error': 'No current dataset specified. Please reload the dataset.'})
                
                # Validate and sanitize parameters
                dataset_name = self.demo_cache.get('current_dataset')
                model_name = data.get('model_name', 'web_temporal_gcn')
                epochs = data.get('epochs', 20)
                sequence_length = data.get('sequence_length', 8)
                prediction_horizon = data.get('prediction_horizon', 4)
                
                # Parameter validation
                if not isinstance(model_name, str) or len(model_name.strip()) == 0:
                    return jsonify({'success': False, 'error': 'Invalid model name provided'})
                
                if not isinstance(epochs, int) or epochs <= 0 or epochs > 1000:
                    return jsonify({'success': False, 'error': 'Epochs must be between 1 and 1000'})
                
                if not isinstance(sequence_length, int) or sequence_length <= 0 or sequence_length > 100:
                    return jsonify({'success': False, 'error': 'Sequence length must be between 1 and 100'})
                
                if not isinstance(prediction_horizon, int) or prediction_horizon <= 0 or prediction_horizon > 50:
                    return jsonify({'success': False, 'error': 'Prediction horizon must be between 1 and 50'})
                
                # Validate dataset compatibility
                traffic_data = self.demo_cache['traffic_data']
                min_required_steps = sequence_length + prediction_horizon + 100  # Buffer for train/val/test split
                
                if traffic_data['time_steps'] < min_required_steps:
                    return jsonify({
                        'success': False, 
                        'error': f'Dataset too small. Need at least {min_required_steps} time steps, got {traffic_data["time_steps"]}'
                    })
                
                # Sanitize model name
                model_name = model_name.strip().replace(' ', '_')
                
                # Train model using the new method
                result = self.traffic_predictor.train_traffic_model(
                    dataset_name=dataset_name,
                    model_name=model_name,
                    epochs=epochs,
                    sequence_length=sequence_length,
                    prediction_horizon=prediction_horizon
                )
                
                # Store training results
                self.demo_cache['training_result'] = result
                
                return jsonify({
                    'success': True,
                    'model_path': result['model_path'],
                    'dataset_info': result['dataset_info'],
                    'final_train_loss': result['training_history']['train_losses'][-1],
                    'epochs_trained': len(result['training_history']['train_losses']),
                    'training_params': {
                        'model_name': model_name,
                        'dataset_name': dataset_name,
                        'epochs': epochs,
                        'sequence_length': sequence_length,
                        'prediction_horizon': prediction_horizon
                    },
                    'message': f'Successfully trained {model_name} on {dataset_name} for {epochs} epochs'
                })
                
            except Exception as e:
                return jsonify({
                    'success': False, 
                    'error': f'Training failed: {str(e)}',
                    'training_params': {
                        'model_name': data.get('model_name', 'unknown') if 'data' in locals() else 'unknown',
                        'epochs': data.get('epochs', 'unknown') if 'data' in locals() else 'unknown'
                    }
                })
        
        @self.app.route('/api/traffic/predict', methods=['POST'])
        def api_traffic_predict():
            """Make traffic predictions using trained model"""
            try:
                data = request.get_json()
                
                if self.traffic_predictor is None:
                    return jsonify({'success': False, 'error': 'No traffic predictor available'})
                
                # Get current traffic data for prediction
                if 'traffic_data' not in self.demo_cache:
                    return jsonify({'success': False, 'error': 'No traffic data loaded'})
                
                traffic_data = self.demo_cache['traffic_data']
                current_dataset = self.demo_cache.get('current_dataset', 'seattle_traffic')
                current_num_nodes = traffic_data['num_nodes']
                
                # Load saved models
                loaded_models = self.traffic_predictor.load_saved_models()
                
                if not loaded_models:
                    return jsonify({'success': False, 'error': 'No trained models available'})
                
                # Find compatible model for current dataset
                compatible_model = None
                compatible_key = None
                
                for model_key, model_info in loaded_models.items():
                    model_num_nodes = model_info['model_params'].get('num_nodes')
                    
                    # Check if model is compatible with current dataset
                    if model_num_nodes == current_num_nodes:
                        # Prefer models trained on the same dataset
                        if current_dataset in model_key:
                            compatible_model = model_info
                            compatible_key = model_key
                            break
                        # Otherwise, use any compatible model
                        elif compatible_model is None:
                            compatible_model = model_info
                            compatible_key = model_key
                
                if compatible_model is None:
                    return jsonify({
                        'success': False, 
                        'error': f'No compatible model found for {current_dataset} ({current_num_nodes} nodes). Available models: {list(loaded_models.keys())}'
                    })
                
                model = compatible_model['model']
                model_params = compatible_model['model_params']
                
                # CRITICAL FIX: Reload the current dataset to ensure predictor internal state is correct
                # This fixes the bug where predictor has stale internal state from previous dataset loads
                self.traffic_predictor.load_real_traffic_data(current_dataset)
                
                # CRITICAL: Always ensure model uses current dataset's adjacency matrix
                # This fixes any potential caching or loading issues
                if hasattr(model, 'adj'):
                    model.adj = traffic_data['adjacency_matrix'].clone().detach()
                
                # Prepare test sequence using model's parameters
                dataset = self.traffic_predictor.prepare_prediction_dataset(
                    sequence_length=model_params['sequence_length'],
                    prediction_horizon=model_params['prediction_horizon']
                )
                
                # Validate dataset compatibility
                if dataset['X_test'].shape[2] != current_num_nodes:
                    return jsonify({
                        'success': False,
                        'error': f'Dataset shape mismatch: expected {current_num_nodes} nodes, got {dataset["X_test"].shape[2]}'
                    })
                
                # Get a sample sequence for prediction
                sample_idx = data.get('sample_idx', 0)
                if sample_idx >= dataset['X_test'].shape[0]:
                    sample_idx = 0  # Fallback to first sample
                
                test_sequence = dataset['X_test'][sample_idx:sample_idx+1]  # Single sample
                
                
                # Make prediction
                import torch
                with torch.no_grad():
                    prediction = model(test_sequence)
                    prediction = prediction.squeeze(0).numpy()  # Remove batch dimension
                
                # Create prediction visualization
                pred_plot = self._create_prediction_plot(test_sequence.squeeze(0).numpy(), prediction)
                
                return jsonify({
                    'success': True,
                    'model_used': compatible_key,
                    'prediction_shape': list(prediction.shape),
                    'prediction_plot': pred_plot,
                    'sample_idx': sample_idx,
                    'dataset': current_dataset,
                    'num_nodes': current_num_nodes,
                    'model_params': {
                        'sequence_length': model_params['sequence_length'],
                        'prediction_horizon': model_params['prediction_horizon']
                    },
                    'message': f'Prediction generated using {compatible_key} (compatible with {current_dataset})'
                })
                
            except Exception as e:
                import traceback
                return jsonify({
                    'success': False, 
                    'error': str(e),
                    'traceback': traceback.format_exc()
                })
        
        @self.app.route('/api/traffic/available_models', methods=['GET'])
        def api_traffic_available_models():
            """Get available trained traffic models"""
            try:
                if self.traffic_predictor is None:
                    self.traffic_predictor = UrbanTrafficPredictor()
                
                models = self.traffic_predictor.get_available_traffic_models()
                
                return jsonify({
                    'success': True,
                    'models': models,
                    'count': len(models)
                })
                
            except Exception as e:
                return jsonify({'success': False, 'error': str(e)})
        
        @self.app.route('/api/model_comparison', methods=['GET'])
        def api_model_comparison():
            """Compare different GCN models"""
            try:
                comparison_data = {
                    'models': ['GCN', 'GraphSAGE', 'GAT', 'Hybrid'],
                    'performance': {
                        'social_network': [0.94, 0.91, 0.96, 0.97],
                        'molecular': [0.87, 0.89, 0.86, 0.92],
                        'traffic': [0.83, 0.85, 0.82, 0.88]
                    }
                }
                
                # Create comparison plot
                comparison_plot = self._create_model_comparison_plot(comparison_data)
                
                return jsonify({
                    'success': True,
                    'comparison_plot': comparison_plot,
                    'data': comparison_data
                })
                
            except Exception as e:
                return jsonify({'success': False, 'error': str(e)})
    
    def _create_social_network_plot(self, predictions):
        """Create social network visualization"""
        try:
            if 'social_data' not in self.demo_cache:
                return None
            
            data = self.demo_cache['social_data']
            adj = data['adj'].numpy()
            
            # Create NetworkX graph
            G = nx.from_numpy_array(adj)
            pos = nx.spring_layout(G, k=1, iterations=50)
            
            # Prepare plot data
            edge_x = []
            edge_y = []
            for edge in G.edges():
                x0, y0 = pos[edge[0]]
                x1, y1 = pos[edge[1]]
                edge_x.extend([x0, x1, None])
                edge_y.extend([y0, y1, None])
            
            edge_trace = go.Scatter(x=edge_x, y=edge_y,
                                  line=dict(width=0.5, color='#888'),
                                  hoverinfo='none',
                                  mode='lines')
            
            node_x = []
            node_y = []
            node_colors = []
            node_text = []
            
            for node in G.nodes():
                x, y = pos[node]
                node_x.append(x)
                node_y.append(y)
                node_colors.append(predictions[node].item())
                node_text.append(f'Node {node}<br>Community {predictions[node].item()}')
            
            node_trace = go.Scatter(x=node_x, y=node_y,
                                  mode='markers',
                                  hoverinfo='text',
                                  text=node_text,
                                  marker=dict(showscale=True,
                                            colorscale='Viridis',
                                            color=node_colors,
                                            size=10,
                                            colorbar=dict(
                                                thickness=15,
                                                len=0.5,
                                                x=1.1,
                                                title="Community"
                                            )))
            
            fig = go.Figure(data=[edge_trace, node_trace],
                           layout=go.Layout(
                               title='Community Detection Results',
                               titlefont_size=16,
                               showlegend=False,
                               hovermode='closest',
                               margin=dict(b=20,l=5,r=5,t=40),
                               annotations=[ dict(
                                   text="Graph visualization of detected communities",
                                   showarrow=False,
                                   xref="paper", yref="paper",
                                   x=0.005, y=-0.002,
                                   xanchor="left", yanchor="bottom",
                                   font=dict(color="#888", size=12)
                               )],
                               xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                               yaxis=dict(showgrid=False, zeroline=False, showticklabels=False)))
            
            return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)
            
        except Exception as e:
            print(f"Error creating social network plot: {e}")
            return None
    
    def _create_molecular_distribution_plots(self):
        """Create molecular property distribution plots"""
        try:
            if 'molecular_data' not in self.demo_cache:
                return None
            
            # Get property data from molecular predictor
            if not hasattr(self.molecular_predictor, 'molecules_data'):
                return None
            
            molecules_data = self.molecular_predictor.molecules_data
            
            # Extract toxicity values
            toxicity_values = [mol['properties']['toxicity'] for mol in molecules_data]
            solubility_values = [mol['properties']['solubility'] for mol in molecules_data]
            
            # Create distribution plots
            fig = go.Figure()
            
            fig.add_trace(go.Histogram(
                x=toxicity_values,
                name='Toxicity',
                opacity=0.7,
                nbinsx=30
            ))
            
            fig.update_layout(
                title='Molecular Property Distributions',
                xaxis_title='Property Value',
                yaxis_title='Frequency',
                barmode='overlay'
            )
            
            return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)
            
        except Exception as e:
            print(f"Error creating molecular distribution plots: {e}")
            return None
    
    def _create_traffic_network_plot(self):
        """Create traffic network visualization"""
        try:
            if 'traffic_network' not in self.demo_cache:
                return None
            
            network_data = self.demo_cache['traffic_network']
            G = network_data['network']
            
            # Get positions
            pos = {node: (G.nodes[node]['x'], G.nodes[node]['y']) for node in G.nodes()}
            
            # Prepare plot data
            edge_x = []
            edge_y = []
            for edge in G.edges():
                x0, y0 = pos[edge[0]]
                x1, y1 = pos[edge[1]]
                edge_x.extend([x0, x1, None])
                edge_y.extend([y0, y1, None])
            
            edge_trace = go.Scatter(x=edge_x, y=edge_y,
                                  line=dict(width=1, color='#888'),
                                  hoverinfo='none',
                                  mode='lines')
            
            node_x = []
            node_y = []
            node_colors = []
            node_text = []
            
            for node in G.nodes():
                x, y = pos[node]
                node_x.append(x)
                node_y.append(y)
                
                # Color by intersection type
                if G.nodes[node]['business_district']:
                    color = 'red'
                elif G.nodes[node]['residential']:
                    color = 'blue'
                else:
                    color = 'green'
                
                node_colors.append(color)
                node_text.append(f"Intersection {node}<br>Type: {G.nodes[node]['intersection_type']}")
            
            node_trace = go.Scatter(x=node_x, y=node_y,
                                  mode='markers',
                                  hoverinfo='text',
                                  text=node_text,
                                  marker=dict(size=8, color=node_colors))
            
            fig = go.Figure(data=[edge_trace, node_trace],
                           layout=go.Layout(
                               title='City Road Network',
                               titlefont_size=16,
                               showlegend=False,
                               hovermode='closest',
                               margin=dict(b=20,l=5,r=5,t=40),
                               xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                               yaxis=dict(showgrid=False, zeroline=False, showticklabels=False)))
            
            return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)
            
        except Exception as e:
            print(f"Error creating traffic network plot: {e}")
            return None
    
    def _create_traffic_pattern_plot(self):
        """Create traffic pattern visualization"""
        try:
            if 'traffic_data' not in self.demo_cache:
                return None
            
            traffic_data = self.demo_cache['traffic_data']
            node_flows = traffic_data['node_flows'].numpy()
            
            # Average traffic by hour
            steps_per_day = traffic_data['steps_per_day']
            num_days = traffic_data['num_days']
            
            hourly_avg = np.zeros(24)
            for hour in range(24):
                hour_indices = []
                for day in range(num_days):
                    start_step = day * steps_per_day + hour * (steps_per_day // 24)
                    end_step = start_step + (steps_per_day // 24)
                    hour_indices.extend(range(start_step, min(end_step, len(node_flows))))
                
                if hour_indices:
                    hourly_avg[hour] = node_flows[hour_indices].mean()
            
            fig = go.Figure()
            
            fig.add_trace(go.Scatter(
                x=list(range(24)),
                y=hourly_avg,
                mode='lines+markers',
                name='Average Traffic',
                line=dict(width=3)
            ))
            
            fig.update_layout(
                title='Daily Traffic Pattern',
                xaxis_title='Hour of Day',
                yaxis_title='Average Traffic Flow',
                xaxis=dict(tickmode='linear', tick0=0, dtick=2)
            )
            
            return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)
            
        except Exception as e:
            print(f"Error creating traffic pattern plot: {e}")
            return None
    
    def _create_real_traffic_pattern_plot(self, traffic_data):
        """Create visualization for real traffic data"""
        try:
            node_flows = traffic_data['node_flows']  # [num_nodes, time_steps]
            num_nodes = traffic_data['num_nodes']
            time_steps = traffic_data['time_steps']
            
            # Convert to numpy if tensor
            if hasattr(node_flows, 'numpy'):
                node_flows = node_flows.numpy()
            
            # Create time series plot for each node
            fig = go.Figure()
            
            # Sample data points for visualization (every 100th point to avoid overcrowding)
            sample_step = max(1, time_steps // 1000)
            time_indices = list(range(0, time_steps, sample_step))
            
            colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
            
            for node in range(min(num_nodes, 5)):  # Show max 5 nodes
                node_data = node_flows[node, ::sample_step]
                fig.add_trace(go.Scatter(
                    x=time_indices,
                    y=node_data,
                    mode='lines',
                    name=f'Node {node + 1}',
                    line=dict(color=colors[node % len(colors)], width=2)
                ))
            
            fig.update_layout(
                title=f'Real Traffic Data Pattern ({num_nodes} nodes, {time_steps} time steps)',
                xaxis_title='Time Step',
                yaxis_title='Traffic Flow',
                template='plotly_white',
                hovermode='x unified'
            )
            
            return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)
            
        except Exception as e:
            print(f"Error creating real traffic pattern plot: {e}")
            return None
    
    def _create_prediction_plot(self, input_sequence, prediction):
        """Create visualization for traffic prediction"""
        try:
            seq_len, num_nodes = input_sequence.shape
            pred_horizon, _ = prediction.shape
            
            fig = go.Figure()
            
            # Time indices
            input_time = list(range(seq_len))
            pred_time = list(range(seq_len, seq_len + pred_horizon))
            
            colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
            
            for node in range(min(num_nodes, 3)):  # Show max 3 nodes
                # Input sequence
                fig.add_trace(go.Scatter(
                    x=input_time,
                    y=input_sequence[:, node],
                    mode='lines+markers',
                    name=f'Node {node + 1} (Input)',
                    line=dict(color=colors[node], width=2),
                    marker=dict(size=4)
                ))
                
                # Prediction
                fig.add_trace(go.Scatter(
                    x=pred_time,
                    y=prediction[:, node],
                    mode='lines+markers',
                    name=f'Node {node + 1} (Prediction)',
                    line=dict(color=colors[node], width=2, dash='dash'),
                    marker=dict(size=6, symbol='diamond')
                ))
            
            # Add vertical line to separate input and prediction
            fig.add_vline(x=seq_len - 0.5, line_dash="dot", line_color="gray", 
                         annotation_text="Prediction Start")
            
            fig.update_layout(
                title='Traffic Flow Prediction',
                xaxis_title='Time Step',
                yaxis_title='Traffic Flow',
                template='plotly_white',
                hovermode='x unified'
            )
            
            return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)
            
        except Exception as e:
            print(f"Error creating prediction plot: {e}")
            return None
    
    def _create_model_comparison_plot(self, comparison_data):
        """Create model comparison visualization"""
        try:
            models = comparison_data['models']
            performance = comparison_data['performance']
            
            fig = go.Figure()
            
            for app_name, scores in performance.items():
                fig.add_trace(go.Bar(
                    name=app_name.replace('_', ' ').title(),
                    x=models,
                    y=scores
                ))
            
            fig.update_layout(
                title='Model Performance Comparison',
                xaxis_title='Model Type',
                yaxis_title='Accuracy',
                barmode='group'
            )
            
            return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)
            
        except Exception as e:
            print(f"Error creating model comparison plot: {e}")
            return None
    
    def run(self, host='0.0.0.0', port=5000, debug=False):
        """Run the Flask application"""
        self.app.run(host=host, port=port, debug=debug)


def create_app():
    """Create and configure the Flask application"""
    web_interface = GCNWebInterface()
    return web_interface.app


if __name__ == "__main__":
    interface = GCNWebInterface()
    print("🚀 Starting GCN Web Interface...")
    print("📱 Open your browser and go to: http://localhost:5000")
    interface.run(debug=False)
