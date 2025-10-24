#!/usr/bin/env python3
"""
Smart Dependency Installer for GCN Demo Suite

This script handles complex dependency installation with proper ordering
and fallbacks for problematic packages.
"""

import subprocess
import sys
import os
from typing import List


def run_pip_install(packages: List[str], ignore_errors: bool = False) -> bool:
    """Install packages via pip with error handling"""
    for package in packages:
        try:
            print(f"📦 Installing {package}...")
            result = subprocess.run([
                sys.executable, "-m", "pip", "install", package
            ], capture_output=True, text=True, check=True)
            print(f"✅ Successfully installed {package}")
        except subprocess.CalledProcessError as e:
            print(f"❌ Failed to install {package}")
            if not ignore_errors:
                print(f"Error: {e.stderr}")
                return False
            else:
                print(f"⚠️ Skipping {package} (optional dependency)")
    return True


def check_package_available(package_name: str) -> bool:
    """Check if a package is importable"""
    try:
        __import__(package_name.split('>=')[0].split('==')[0])
        return True
    except ImportError:
        return False


def install_core_dependencies():
    """Install essential dependencies for basic functionality"""
    print("🚀 Installing core dependencies...")
    
    core_packages = [
        "torch>=2.0.0",
        "numpy>=1.21.0", 
        "scipy>=1.7.0",
        "scikit-learn>=1.1.0",
        "networkx>=2.8.0",
        "pandas>=1.5.0",
        "matplotlib>=3.5.0",
        "seaborn>=0.11.0",
        "plotly>=5.10.0",
        "flask>=2.2.0",
        "flask-cors>=3.0.0",
        "tqdm>=4.64.0"
    ]
    
    if not run_pip_install(core_packages):
        print("❌ Failed to install core dependencies")
        return False
    
    print("✅ Core dependencies installed successfully!")
    return True


def install_torch_geometric():
    """Install PyTorch Geometric with proper dependency handling"""
    print("🔧 Installing PyTorch Geometric...")
    
    # Check if torch is available first
    if not check_package_available("torch"):
        print("❌ PyTorch not found. Install core dependencies first.")
        return False
    
    try:
        # Install torch-geometric first
        run_pip_install(["torch-geometric>=2.3.0"])
        
        # Try to install optional torch-geometric extensions
        extensions = [
            "torch-scatter", 
            "torch-sparse", 
            "torch-cluster"
        ]
        
        for ext in extensions:
            try:
                run_pip_install([ext], ignore_errors=True)
            except:
                print(f"⚠️ Could not install {ext}, continuing without it")
        
        print("✅ PyTorch Geometric installed!")
        return True
        
    except Exception as e:
        print(f"⚠️ PyTorch Geometric installation failed: {e}")
        print("📝 The demo will work without PyTorch Geometric using our custom implementation")
        return False


def install_molecular_dependencies():
    """Install molecular analysis dependencies"""
    print("🧬 Installing molecular analysis dependencies...")
    
    molecular_packages = [
        "rdkit-pypi",  # Easier to install than rdkit
    ]
    
    return run_pip_install(molecular_packages, ignore_errors=True)


def install_optional_dependencies():
    """Install optional dependencies with error tolerance"""
    print("⭐ Installing optional dependencies...")
    
    optional_packages = [
        "jupyter",
        "ipywidgets", 
        "geopandas",
        "folium",
        "dash",
        "streamlit"
    ]
    
    for package in optional_packages:
        run_pip_install([package], ignore_errors=True)


def main():
    """Main installation process"""
    print("🎯 GCN Demo Suite - Smart Dependency Installer")
    print("=" * 50)
    
    # Step 1: Install core dependencies
    if not install_core_dependencies():
        print("❌ Installation failed at core dependencies")
        sys.exit(1)
    
    # Step 2: Install PyTorch Geometric (optional but recommended)
    install_torch_geometric()
    
    # Step 3: Install molecular dependencies (optional)
    install_molecular_dependencies()
    
    # Step 4: Install other optional dependencies
    install_optional_dependencies()
    
    print("\n🎉 Installation completed!")
    print("\nNext steps:")
    print("1. Run quick demo: python run_demo.py --quick")
    print("2. Launch web interface: python run_demo.py --interactive")
    print("3. Try basic example: python examples/basic_gcn_example.py")
    
    # Test basic imports
    print("\n🔍 Testing basic imports...")
    test_packages = ["torch", "networkx", "matplotlib", "flask", "plotly"]
    
    for package in test_packages:
        try:
            __import__(package)
            print(f"✅ {package}")
        except ImportError:
            print(f"❌ {package} - installation may have failed")
    
    print("\n🚀 Ready to run GCN demos!")


if __name__ == "__main__":
    main()
