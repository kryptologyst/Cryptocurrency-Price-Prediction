#!/usr/bin/env python3
"""Quick test script to verify the cryptocurrency price prediction setup."""

import os
import sys
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")

def test_imports():
    """Test that all required packages can be imported."""
    print("🔍 Testing imports...")
    
    try:
        import numpy as np
        import pandas as pd
        import matplotlib.pyplot as plt
        import plotly.graph_objects as go
        from omegaconf import OmegaConf
        import yfinance as yf
        import xgboost as xgb
        import torch
        import streamlit as st
        
        print("✅ All core packages imported successfully")
        return True
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("Please install missing packages with: pip install -r requirements.txt")
        return False

def test_config():
    """Test configuration loading."""
    print("\n🔍 Testing configuration...")
    
    try:
        sys.path.append('src')
        from src.utils import load_config, validate_config
        
        config = load_config('configs/config.yaml')
        validate_config(config)
        
        print("✅ Configuration loaded and validated successfully")
        print(f"   Symbols: {config.data.symbols}")
        print(f"   Date range: {config.data.start_date} to {config.data.end_date}")
        return True
        
    except Exception as e:
        print(f"❌ Configuration error: {e}")
        return False

def test_data_loading():
    """Test data loading functionality."""
    print("\n🔍 Testing data loading...")
    
    try:
        from src.data import CryptoDataLoader
        from src.utils import load_config
        
        config = load_config('configs/config.yaml')
        loader = CryptoDataLoader(config)
        
        # Test with a small date range for faster testing
        test_config = config.copy()
        test_config.data.start_date = "2023-01-01"
        test_config.data.end_date = "2023-02-01"
        test_config.data.symbols = ["BTC-USD"]
        
        data = loader.download_data(
            test_config.data.symbols,
            test_config.data.start_date,
            test_config.data.end_date,
            save=False
        )
        
        if "BTC-USD" in data and len(data["BTC-USD"]) > 0:
            print("✅ Data loading successful")
            print(f"   Loaded {len(data['BTC-USD'])} samples for BTC-USD")
            return True
        else:
            print("❌ No data loaded")
            return False
            
    except Exception as e:
        print(f"❌ Data loading error: {e}")
        return False

def test_feature_engineering():
    """Test feature engineering."""
    print("\n🔍 Testing feature engineering...")
    
    try:
        from src.features import FeatureEngineer
        from src.utils import load_config
        import pandas as pd
        import numpy as np
        
        config = load_config('configs/config.yaml')
        
        # Create sample data
        dates = pd.date_range('2023-01-01', periods=100, freq='D')
        np.random.seed(42)
        prices = 100 * np.exp(np.cumsum(np.random.normal(0.001, 0.02, 100)))
        
        sample_data = pd.DataFrame({
            'Open': prices * 1.001,
            'High': prices * 1.01,
            'Low': prices * 0.99,
            'Close': prices,
            'Volume': np.random.lognormal(10, 1, 100)
        }, index=dates)
        
        # Test feature engineering
        engineer = FeatureEngineer(config)
        df_features = engineer.create_all_features(sample_data)
        X, y = engineer.prepare_features_and_target(df_features)
        
        print("✅ Feature engineering successful")
        print(f"   Created {X.shape[1]} features")
        print(f"   Prepared {X.shape[0]} samples")
        return True
        
    except Exception as e:
        print(f"❌ Feature engineering error: {e}")
        return False

def test_model_training():
    """Test model training."""
    print("\n🔍 Testing model training...")
    
    try:
        from src.models import ModelFactory
        from src.utils import load_config
        import numpy as np
        
        config = load_config('configs/config.yaml')
        
        # Create sample data
        np.random.seed(42)
        X_train = np.random.randn(100, 10)
        y_train = np.random.randn(100)
        X_test = np.random.randn(20, 10)
        y_test = np.random.randn(20)
        
        # Test XGBoost model
        model = ModelFactory.create_model('xgboost', config)
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        
        print("✅ Model training successful")
        print(f"   XGBoost predictions shape: {predictions.shape}")
        return True
        
    except Exception as e:
        print(f"❌ Model training error: {e}")
        return False

def main():
    """Run all tests."""
    print("🚀 Cryptocurrency Price Prediction - Setup Test")
    print("=" * 50)
    
    tests = [
        test_imports,
        test_config,
        test_data_loading,
        test_feature_engineering,
        test_model_training
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        if test():
            passed += 1
    
    print("\n" + "=" * 50)
    print(f"📊 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! The setup is ready.")
        print("\nNext steps:")
        print("1. Run the demo: streamlit run demo/app.py")
        print("2. Train a model: python scripts/train.py --symbol BTC-USD")
        print("3. Explore the notebook: jupyter notebook notebooks/demo.ipynb")
    else:
        print("❌ Some tests failed. Please check the errors above.")
        print("\nTroubleshooting:")
        print("1. Install dependencies: pip install -r requirements.txt")
        print("2. Check Python version: python --version (should be 3.10+)")
        print("3. Verify file structure matches the expected layout")
    
    print("\n⚠️  Remember: This is a research demo only. NOT investment advice.")

if __name__ == "__main__":
    main()
