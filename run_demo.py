#!/usr/bin/env python3
"""
Graph Convolutional Networks - Comprehensive Demo Runner

This script demonstrates all three real-world applications:
1. Social Network Analysis
2. Molecular Property Prediction  
3. Urban Traffic Prediction

Usage:
    python run_demo.py [--app APP_NAME] [--quick] [--interactive]
    
    APP_NAME: 'social', 'molecular', 'traffic', or 'all' (default: 'all')
    --quick: Run quick demos with smaller datasets
    --interactive: Launch interactive web interface

    examples:
        python run_demo.py --app social --quick
        python run_demo.py --app molecular --quick
        python run_demo.py --app traffic --quick
        python run_demo.py --app all --quick
        python run_demo.py --app all --interactive
        python run_demo.py --app all --quick --interactive
"""

import argparse
import sys
import os
import time
from typing import Dict, Any

# Add current directory to path to handle imports
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

# Import with error handling for missing dependencies
try:
    from applications.social_network import SocialNetworkAnalysis
    from applications.molecular_prediction import MolecularPropertyPredictor  
    from applications.traffic_prediction import UrbanTrafficPredictor
except ImportError as e:
    print(f"Import error: {e}")
    print("Some dependencies may be missing. Installing core requirements...")
    import subprocess
    subprocess.run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
    # Try importing again
    from applications.social_network import SocialNetworkAnalysis
    from applications.molecular_prediction import MolecularPropertyPredictor
    from applications.traffic_prediction import UrbanTrafficPredictor


def print_banner():
    """Print welcome banner"""
    banner = """
    ╔══════════════════════════════════════════════════════════════════════════════╗
    ║                                                                              ║
    ║          🧠 Graph Convolutional Networks - Real-World Demo Suite 🧠🧠         ║
    ║                                                                              ║
    ║                          Built from Scratch with PyTorch                     ║
    ║                                                                              ║
    ║  🌐 Social Network Analysis  |  🧬 Molecular Prediction  |  🚦 Traffic Flow   ║
    ║                                                                              ║
    ╚══════════════════════════════════════════════════════════════════════════════╝
    """
    print(banner)


def run_social_network_demo(quick: bool = False) -> Dict[str, Any]:
    """Run social network analysis demo"""
    print("\n" + "="*80)
    print("🌐 SOCIAL NETWORK ANALYSIS DEMO")
    print("="*80)
    
    results = {}
    
    try:
        # Initialize social network analyzer
        social_analyzer = SocialNetworkAnalysis()
        
        if quick:
            print("📊 Loading Karate Club dataset (quick demo)...")
            data = social_analyzer.load_karate_club_dataset()
            results['dataset'] = 'karate_club'
        else:
            print("📊 Creating realistic Facebook-like network...")
            data = social_analyzer.create_facebook_like_network(num_users=500, num_communities=8)
            results['dataset'] = 'facebook_like'
        
        print(f"✅ Network loaded: {data['features'].size(0)} nodes, {data['adj'].sum().item()//2:.0f} edges")
        
        # 1. Community Detection
        print("\n🔍 Training community detection model...")
        community_trainer = social_analyzer.train_community_detection(
            model_type='gcn', 
            epochs=100 if quick else 200,
            verbose=not quick
        )
        
        print("🎯 Predicting and visualizing communities...")
        predictions, probabilities = social_analyzer.predict_communities(show_visualization=True)
        results['community_detection'] = {
            'num_communities': len(predictions.unique()),
            'modularity_equivalent': 'computed'
        }
        
        # 2. Network Analysis
        print("\n📈 Analyzing network metrics...")
        network_metrics = social_analyzer.analyze_network_metrics()
        results['network_metrics'] = {
            'num_nodes': network_metrics['num_nodes'],
            'density': network_metrics['density'],
            'clustering': network_metrics['average_clustering'],
            'communities': network_metrics['num_communities']
        }
        
        # 3. Influence Propagation
        print("\n💫 Simulating influence propagation...")
        influence_results = social_analyzer.analyze_influence_propagation(num_steps=8)
        results['influence_propagation'] = {
            'initial_seeds': len(influence_results['initial_seeds']),
            'final_influenced': len(influence_results['final_influenced_nodes'])
        }
        
        # 4. Link Prediction (Friend Recommendation)
        if not quick:
            print("\n🔗 Training link prediction model...")
            link_trainer = social_analyzer.train_link_prediction()
            
            print("👥 Generating friend recommendations...")
            user_id = 0  # Recommend friends for user 0
            recommendations = social_analyzer.recommend_friends(user_id, num_recommendations=5)
            results['link_prediction'] = {
                'user_id': user_id,
                'num_recommendations': len(recommendations)
            }
        
        print("✅ Social network analysis completed successfully!")
        
    except Exception as e:
        print(f"❌ Error in social network demo: {e}")
        results['error'] = str(e)
    
    return results


def run_molecular_demo(quick: bool = False) -> Dict[str, Any]:
    """Run molecular property prediction demo"""
    print("\n" + "="*80)
    print("🧬 MOLECULAR PROPERTY PREDICTION DEMO")
    print("="*80)
    
    results = {}
    
    try:
        # Initialize molecular predictor
        molecular_predictor = MolecularPropertyPredictor()
        
        # Train on all available datasets
        available_datasets = ['esol', 'freesolv', 'lipophilicity', 'bace', 'tox21']
        num_molecules = 300 if quick else 800  # Reduced per dataset to handle multiple datasets
        
        print(f"🧪 Training on ALL available molecular datasets: {available_datasets}")
        print(f"📊 Loading {num_molecules} molecules per dataset...")
        
        all_results = {}
        all_datasets = {}
        
        for dataset_name in available_datasets:
            print(f"\n🔬 Loading {dataset_name.upper()} dataset...")
            try:
                dataset = molecular_predictor.load_real_molecular_dataset(
                    dataset_name=dataset_name, 
                    max_molecules=num_molecules
                )
                all_datasets[dataset_name] = dataset
                all_results[dataset_name] = {
                    'dataset_size': dataset['num_molecules'],
                    'dataset_name': dataset_name
                }
                print(f"✅ {dataset_name.upper()}: {dataset['num_molecules']} valid molecules")
            except Exception as e:
                print(f"❌ Failed to load {dataset_name}: {e}")
                continue
        
        print(f"\n📊 Successfully loaded {len(all_datasets)} datasets")
        
        # Use the first successfully loaded dataset for the current demo structure
        dataset = list(all_datasets.values())[0] if all_datasets else None
        if not dataset:
            raise ValueError("No datasets could be loaded!")
        
        results['datasets_loaded'] = list(all_datasets.keys())
        results['total_datasets'] = len(all_datasets)
        
        # Train models on each dataset
        print(f"\n🧠 Training molecular property prediction models on {len(all_datasets)} datasets...")
        
        for dataset_name, dataset in all_datasets.items():
            print(f"\n{'='*60}")
            print(f"🔬 TRAINING ON {dataset_name.upper()} DATASET")
            print(f"{'='*60}")
            
            # Reload the dataset to avoid data overwrites from previous datasets
            print(f"📥 Reloading {dataset_name} dataset...")
            fresh_dataset = molecular_predictor.load_real_molecular_dataset(dataset_name=dataset_name, max_molecules=num_molecules)
            
            # Debug: Check what properties are available
            if molecular_predictor.molecules_data:
                available_props = list(molecular_predictor.molecules_data[0]['properties'].keys())
                print(f"🔍 Available properties: {available_props}")
            else:
                print("❌ No molecules_data found!")
                continue
            
            # Train models based on available properties in this dataset
            if dataset_name == 'esol':
                # ESOL: solubility 
                print("\n🧪 Training ESOL solubility prediction...")
                solubility_trainer = molecular_predictor.train_property_prediction(
                    property_name='solubility',
                    epochs=75 if quick else 150,
                    lr=0.01
                )
                # Evaluate the trained model using our fixed molecular evaluation
                data_for_eval = molecular_predictor._prepare_dataset()
                evaluation_data = molecular_predictor._create_batch_representation(data_for_eval, 'solubility')
                solubility_results = solubility_trainer.evaluate_molecular(evaluation_data)
                all_results[dataset_name]['solubility'] = solubility_results
                print(f"ESOL Solubility Results: R²={solubility_results.get('r2', 0):.4f}, RMSE={solubility_results.get('rmse', 0):.4f}")
                
            elif dataset_name == 'freesolv':
                # FreeSolv: solvation free energy
                print("\n🧪 Training FreeSolv solvation energy prediction...")
                solvation_trainer = molecular_predictor.train_property_prediction(
                    property_name='solvation_energy',
                    epochs=75 if quick else 150,
                    lr=0.01
                )
                # Evaluate the trained model using our fixed molecular evaluation
                data_for_eval = molecular_predictor._prepare_dataset()
                evaluation_data = molecular_predictor._create_batch_representation(data_for_eval, 'solvation_energy')
                results_freesolv = solvation_trainer.evaluate_molecular(evaluation_data)
                all_results[dataset_name]['solvation_energy'] = results_freesolv
                print(f"FreeSolv Solvation Results: R²={results_freesolv.get('r2', 0):.4f}, RMSE={results_freesolv.get('rmse', 0):.4f}")
                
            elif dataset_name == 'lipophilicity':
                # Lipophilicity dataset
                print("\n🧪 Training lipophilicity prediction...")
                lipo_trainer = molecular_predictor.train_property_prediction(
                    property_name='lipophilicity',
                    epochs=75 if quick else 150,
                    lr=0.01
                )
                # Evaluate the trained model using our fixed molecular evaluation
                data_for_eval = molecular_predictor._prepare_dataset()
                evaluation_data = molecular_predictor._create_batch_representation(data_for_eval, 'lipophilicity')
                lipo_results = lipo_trainer.evaluate_molecular(evaluation_data)
                all_results[dataset_name]['lipophilicity'] = lipo_results
                print(f"Lipophilicity Results: R²={lipo_results.get('r2', 0):.4f}, RMSE={lipo_results.get('rmse', 0):.4f}")
                
            elif dataset_name == 'bace':
                # BACE: enzyme inhibition (classification)
                print("\n🧪 Training BACE enzyme inhibition prediction...")
                bace_trainer = molecular_predictor.train_property_prediction(
                    property_name='bace_activity',
                    epochs=75 if quick else 150,
                    lr=0.01
                )
                # Evaluate the trained model using our fixed molecular evaluation
                data_for_eval = molecular_predictor._prepare_dataset()
                evaluation_data = molecular_predictor._create_batch_representation(data_for_eval, 'bace_activity')
                bace_results = bace_trainer.evaluate_molecular(evaluation_data)
                all_results[dataset_name]['bace_activity'] = bace_results
                print(f"BACE Activity Results: AUC={bace_results.get('auc', 0):.4f}, Accuracy={bace_results.get('accuracy', 0):.4f}")
                
            elif dataset_name == 'tox21':
                # Tox21: toxicity assays (classification)
                print("\n🧪 Training Tox21 toxicity prediction...")
                toxicity_trainer = molecular_predictor.train_toxicity_prediction(
                    epochs=75 if quick else 150,
                    lr=0.01
                )
                # Evaluate the trained model using our fixed molecular evaluation
                data_for_eval = molecular_predictor._prepare_dataset()
                evaluation_data = molecular_predictor._create_batch_representation(data_for_eval, 'toxicity')
                tox21_results = toxicity_trainer.evaluate_molecular(evaluation_data)
                all_results[dataset_name]['toxicity'] = tox21_results
                print(f"Tox21 Toxicity Results: AUC={tox21_results.get('auc', 0):.4f}, Accuracy={tox21_results.get('accuracy', 0):.4f}")
        
        # Store comprehensive results
        results['all_dataset_results'] = all_results
        results['models_trained'] = f"{len(all_datasets)} datasets"
        
        # 3. Molecular Diversity Analysis
        print("\n📊 Analyzing molecular diversity...")
        diversity_results = molecular_predictor.analyze_molecular_diversity()
        results['diversity_analysis'] = {
            'diversity_score': diversity_results['diversity_score'],
            'avg_similarity': diversity_results['average_similarity']
        }
        
        # 4. Predict Properties for New Molecules
        print("\n🎯 Testing predictions on example molecules...")
        test_molecules = [
            'CCO',  # Ethanol
            'CC(=O)OC1=CC=CC=C1C(=O)O',  # Aspirin
            'CN1C=NC2=C1C(=O)N(C(=O)N2C)C'  # Caffeine
        ]
        
        for i, smiles in enumerate(test_molecules):
            print(f"\nMolecule {i+1}: {smiles}")
            predictions = molecular_predictor.predict_molecule_properties(smiles)
            
            if predictions:
                for prop, value in predictions.items():
                    print(f"  {prop}: {value:.4f}")
                
                # Visualize molecule
                img_data = molecular_predictor.visualize_molecule(smiles, predictions)
                if img_data:
                    results[f'test_molecule_{i+1}'] = 'visualized'
        
        print("✅ Molecular property prediction completed successfully!")
        
    except Exception as e:
        print(f"❌ Error in molecular demo: {e}")
        results['error'] = str(e)
    
    return results


def run_traffic_demo(quick: bool = False) -> Dict[str, Any]:
    """Run urban traffic prediction demo"""
    print("\n" + "="*80)
    print("🚦 URBAN TRAFFIC PREDICTION DEMO")
    print("="*80)
    
    results = {}
    
    try:
        # Initialize traffic predictor
        traffic_predictor = UrbanTrafficPredictor()
        
        # 1. Create City Road Network
        city_size = 'small' if quick else 'medium'
        print(f"🏙️ Creating {city_size} city road network...")
        network_data = traffic_predictor.create_city_road_network(city_size=city_size)
        results['network_size'] = network_data['num_nodes']
        
        print(f"✅ Road network created: {network_data['num_nodes']} intersections")
        
        # 2. Generate Traffic Data
        num_days = 7 if quick else 21
        print(f"📈 Generating traffic data for {num_days} days...")
        traffic_data = traffic_predictor.generate_traffic_data(
            num_days=num_days, 
            time_resolution=15
        )
        results['traffic_data'] = {
            'days': num_days,
            'time_steps': traffic_data['time_steps']
        }
        
        print(f"✅ Traffic data generated: {traffic_data['time_steps']} time steps")
        
        # 3. Prepare Prediction Dataset
        print("\n🎯 Preparing traffic prediction dataset...")
        prediction_dataset = traffic_predictor.prepare_prediction_dataset(
            sequence_length=8 if quick else 12,
            prediction_horizon=2 if quick else 4
        )
        results['prediction_dataset'] = {
            'train_samples': prediction_dataset['X_train'].size(0),
            'test_samples': prediction_dataset['X_test'].size(0)
        }
        
        # 4. Train Traffic Prediction Model
        print("\n🤖 Training traffic flow prediction model...")
        traffic_trainer = traffic_predictor.train_traffic_prediction_model(
            prediction_dataset,
            model_type='gcn',
            epochs=50 if quick else 100,
            verbose=not quick
        )
        results['prediction_model'] = 'trained'
        
        # 5. Analyze Congestion Patterns
        print("\n🚥 Analyzing congestion patterns...")
        congestion_analysis = traffic_predictor.analyze_congestion_patterns()
        results['congestion_analysis'] = {
            'morning_rush': congestion_analysis['morning_rush_hour'],
            'evening_rush': congestion_analysis['evening_rush_hour'],
            'num_hotspots': len(congestion_analysis['congestion_hotspots'])
        }
        
        # 6. Route Optimization
        print("\n🗺️ Demonstrating route optimization...")
        # Find a suitable start and end node
        num_nodes = network_data['num_nodes']
        start_node = 0
        end_node = min(num_nodes - 1, 20)  # Ensure valid end node
        
        route_recommendations = traffic_predictor.recommend_optimal_routes(
            start_node=start_node,
            end_node=end_node,
            avoid_congestion=True
        )
        
        if 'routes' in route_recommendations and route_recommendations['routes']:
            results['route_optimization'] = {
                'num_routes': len(route_recommendations['routes']),
                'start_node': start_node,
                'end_node': end_node
            }
            
            print(f"🛣️ Found {len(route_recommendations['routes'])} alternative routes")
        
        # 7. Real-time Prediction Demo
        if not quick:
            print("\n⚡ Demonstrating real-time traffic prediction...")
            # Use recent traffic data for prediction
            recent_sequence = traffic_data['node_flows'][-12:]  # Last 12 time steps
            
            future_traffic = traffic_predictor.predict_traffic_flow(
                recent_sequence.transpose(0, 1),  # [num_nodes, seq_len]
                steps_ahead=4
            )
            
            print(f"🔮 Predicted traffic for next 4 time steps")
            results['real_time_prediction'] = 'demonstrated'
        
        print("✅ Urban traffic prediction completed successfully!")
        
    except Exception as e:
        print(f"❌ Error in traffic demo: {e}")
        results['error'] = str(e)
    
    return results


def launch_web_interface():
    """Launch interactive web interface"""
    try:
        print("\n🌐 Launching interactive web interface...")
        from web_interface import create_app
        
        app = create_app()
        print("🚀 Starting Flask server on http://localhost:5000")
        print("   Open your browser and navigate to the URL above")
        print("   Press Ctrl+C to stop the server")
        
        app.run(host='0.0.0.0', port=5000, debug=False)
        
    except ImportError:
        print("❌ Web interface not available. Install required dependencies:")
        print("   pip install flask dash plotly")
    except Exception as e:
        print(f"❌ Error launching web interface: {e}")


def main():
    """Main demo runner"""
    parser = argparse.ArgumentParser(description='GCN Real-World Demo Suite')
    parser.add_argument('--app', choices=['social', 'molecular', 'traffic', 'all'], 
                       default='all', help='Which application to demo')
    parser.add_argument('--quick', action='store_true', 
                       help='Run quick demos with smaller datasets')
    parser.add_argument('--interactive', action='store_true',
                       help='Launch interactive web interface')
    
    args = parser.parse_args()
    
    print_banner()
    
    if args.interactive:
        launch_web_interface()
        return
    
    start_time = time.time()
    all_results = {}
    
    print(f"🎬 Starting GCN demo suite (mode: {'quick' if args.quick else 'full'})")
    print(f"📱 Selected applications: {args.app}")
    
    try:
        if args.app in ['social', 'all']:
            social_results = run_social_network_demo(quick=args.quick)
            all_results['social_network'] = social_results
        
        if args.app in ['molecular', 'all']:
            molecular_results = run_molecular_demo(quick=args.quick)
            all_results['molecular_prediction'] = molecular_results
        
        if args.app in ['traffic', 'all']:
            traffic_results = run_traffic_demo(quick=args.quick)
            all_results['traffic_prediction'] = traffic_results
        
    except KeyboardInterrupt:
        print("\n⏹️ Demo interrupted by user")
        return
    except Exception as e:
        print(f"\n❌ Demo failed with error: {e}")
        return
    
    # Summary
    end_time = time.time()
    duration = end_time - start_time
    
    print("\n" + "="*80)
    print("📋 DEMO SUMMARY")
    print("="*80)
    
    for app_name, results in all_results.items():
        print(f"\n🎯 {app_name.replace('_', ' ').title()}:")
        if 'error' in results:
            print(f"   ❌ Failed: {results['error']}")
        else:
            print(f"   ✅ Completed successfully")
            # Print key metrics
            for key, value in results.items():
                if key != 'error' and isinstance(value, (int, float, str)):
                    print(f"   📊 {key}: {value}")
    
    print(f"\n⏱️ Total demo time: {duration:.1f} seconds")
    print("\n🎉 GCN Demo Suite completed!")
    print("\n💡 Tips:")
    print("   - Use --quick for faster demos with smaller datasets")
    print("   - Use --interactive to launch the web interface")
    print("   - Use --app to run specific applications only")
    print("\n📚 Check the README.md for detailed documentation and tutorials")


if __name__ == "__main__":
    main()
