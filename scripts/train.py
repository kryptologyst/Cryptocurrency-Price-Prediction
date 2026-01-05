#!/usr/bin/env python3
"""Main training script for cryptocurrency price prediction."""

import argparse
import os
import sys
from typing import Dict, List

import numpy as np
import pandas as pd
from omegaconf import DictConfig

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.data import CryptoDataLoader, load_crypto_data
from src.features import FeatureEngineer
from src.models import ModelFactory
from src.evaluation import ModelEvaluator
from src.utils import (
    load_config, 
    set_seed, 
    suppress_warnings, 
    Timer,
    validate_config
)


def train_model(
    config: DictConfig, 
    symbol: str, 
    model_type: str = "xgboost"
) -> Dict[str, float]:
    """Train a model for cryptocurrency price prediction.
    
    Args:
        config: Configuration object.
        symbol: Cryptocurrency symbol to train on.
        model_type: Type of model to train.
        
    Returns:
        Dictionary of evaluation metrics.
    """
    print(f"Training {model_type} model for {symbol}")
    
    # Load and prepare data
    with Timer("Data Loading"):
        data = load_crypto_data(config)
        if symbol not in data:
            raise ValueError(f"Symbol {symbol} not found in data")
        
        df = data[symbol]
        print(f"Loaded {len(df)} samples for {symbol}")
    
    # Create features
    with Timer("Feature Engineering"):
        feature_engineer = FeatureEngineer(config)
        df_features = feature_engineer.create_all_features(df)
        
        # Prepare features and target
        X, y = feature_engineer.prepare_features_and_target(df_features)
        print(f"Created {X.shape[1]} features")
    
    # Create time-based splits
    with Timer("Data Splitting"):
        loader = CryptoDataLoader(config)
        train_data, val_data, test_data = loader.create_time_splits(
            pd.concat([X, y], axis=1),
            config.evaluation.train_split,
            config.evaluation.val_split,
            config.evaluation.test_split
        )
        
        X_train = train_data.drop(columns=['Close'])
        y_train = train_data['Close']
        X_val = val_data.drop(columns=['Close'])
        y_val = val_data['Close']
        X_test = test_data.drop(columns=['Close'])
        y_test = test_data['Close']
        
        print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    
    # Train model
    with Timer("Model Training"):
        model = ModelFactory.create_model(model_type, config)
        model.fit(X_train.values, y_train.values)
        print(f"Model trained successfully")
    
    # Evaluate model
    with Timer("Model Evaluation"):
        evaluator = ModelEvaluator(config)
        
        # Validation metrics
        val_pred = model.predict(X_val.values)
        val_metrics = evaluator.evaluate_model(
            y_val.values, 
            val_pred,
            y_val  # Use validation prices for financial metrics
        )
        
        # Test metrics
        test_pred = model.predict(X_test.values)
        test_metrics = evaluator.evaluate_model(
            y_test.values, 
            test_pred,
            y_test  # Use test prices for financial metrics
        )
        
        print("Validation Metrics:")
        for metric, value in val_metrics.items():
            print(f"  {metric}: {value:.4f}")
        
        print("Test Metrics:")
        for metric, value in test_metrics.items():
            print(f"  {metric}: {value:.4f}")
    
    return test_metrics


def run_walk_forward_validation(
    config: DictConfig, 
    symbol: str, 
    model_type: str = "xgboost"
) -> List[Dict[str, float]]:
    """Run walk-forward validation.
    
    Args:
        config: Configuration object.
        symbol: Cryptocurrency symbol.
        model_type: Type of model to train.
        
    Returns:
        List of evaluation metrics for each fold.
    """
    print(f"Running walk-forward validation for {symbol}")
    
    # Load data
    data = load_crypto_data(config)
    if symbol not in data:
        raise ValueError(f"Symbol {symbol} not found in data")
    
    df = data[symbol]
    
    # Create features
    feature_engineer = FeatureEngineer(config)
    df_features = feature_engineer.create_all_features(df)
    X, y = feature_engineer.prepare_features_and_target(df_features)
    
    # Create walk-forward splits
    loader = CryptoDataLoader(config)
    splits = loader.create_walk_forward_splits(
        pd.concat([X, y], axis=1),
        config.evaluation.walk_forward_windows,
        config.evaluation.min_train_samples
    )
    
    # Run validation
    results = []
    evaluator = ModelEvaluator(config)
    
    for i, (train_data, test_data) in enumerate(splits):
        print(f"Fold {i+1}/{len(splits)}")
        
        X_train = train_data.drop(columns=['Close'])
        y_train = train_data['Close']
        X_test = test_data.drop(columns=['Close'])
        y_test = test_data['Close']
        
        # Train model
        model = ModelFactory.create_model(model_type, config)
        model.fit(X_train.values, y_train.values)
        
        # Evaluate
        test_pred = model.predict(X_test.values)
        metrics = evaluator.evaluate_model(
            y_test.values, 
            test_pred,
            y_test
        )
        
        results.append(metrics)
        
        print(f"  RMSE: {metrics.get('rmse', 0):.4f}")
        print(f"  Sharpe: {metrics.get('sharpe_ratio', 0):.4f}")
    
    return results


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Train cryptocurrency price prediction models")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Config file path")
    parser.add_argument("--symbol", type=str, default="BTC-USD", help="Cryptocurrency symbol")
    parser.add_argument("--model", type=str, default="xgboost", help="Model type")
    parser.add_argument("--walk-forward", action="store_true", help="Run walk-forward validation")
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    validate_config(config)
    
    # Set random seed
    set_seed(config.random_state)
    suppress_warnings()
    
    try:
        if args.walk_forward:
            # Run walk-forward validation
            results = run_walk_forward_validation(config, args.symbol, args.model)
            
            # Calculate average metrics
            avg_metrics = {}
            for metric in results[0].keys():
                avg_metrics[metric] = np.mean([r[metric] for r in results])
            
            print("\nWalk-Forward Validation Results:")
            for metric, value in avg_metrics.items():
                print(f"  {metric}: {value:.4f}")
        
        else:
            # Run single training
            metrics = train_model(config, args.symbol, args.model)
            
            print(f"\nFinal Results for {args.symbol}:")
            for metric, value in metrics.items():
                print(f"  {metric}: {value:.4f}")
    
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
