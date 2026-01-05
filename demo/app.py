"""Streamlit demo application for cryptocurrency price prediction."""

import os
import sys
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from omegaconf import DictConfig

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.data import CryptoDataLoader, load_crypto_data
from src.features import FeatureEngineer
from src.models import ModelFactory
from src.evaluation import ModelEvaluator
from src.utils import load_config, set_seed, suppress_warnings, validate_config


# Page configuration
st.set_page_config(
    page_title="Cryptocurrency Price Prediction",
    page_icon="₿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Disclaimer banner
st.warning(
    "⚠️ **RESEARCH DEMO ONLY** - This application is for educational and research purposes only. "
    "It is NOT investment advice. Past performance does not guarantee future results. "
    "Cryptocurrency investments are highly risky and volatile. Use at your own risk."
)

# Title
st.title("₿ Cryptocurrency Price Prediction")
st.markdown("**Research Demo - Not Investment Advice**")

# Sidebar configuration
st.sidebar.header("Configuration")

# Load configuration
@st.cache_data
def load_app_config():
    """Load application configuration."""
    try:
        config = load_config("configs/config.yaml")
        validate_config(config)
        return config
    except Exception as e:
        st.error(f"Error loading configuration: {e}")
        return None

config = load_app_config()
if config is None:
    st.stop()

# Model selection
model_type = st.sidebar.selectbox(
    "Select Model",
    ["xgboost", "lstm"],
    help="Choose the machine learning model for prediction"
)

# Symbol selection
available_symbols = config.data.symbols
symbol = st.sidebar.selectbox(
    "Select Cryptocurrency",
    available_symbols,
    help="Choose the cryptocurrency to analyze"
)

# Prediction horizon
horizon = st.sidebar.slider(
    "Prediction Horizon (days)",
    min_value=1,
    max_value=30,
    value=1,
    help="Number of days ahead to predict"
)

# Advanced options
st.sidebar.subheader("Advanced Options")
show_features = st.sidebar.checkbox("Show Feature Importance", value=False)
run_backtest = st.sidebar.checkbox("Run Backtest", value=True)

# Main content
if st.sidebar.button("🚀 Run Prediction", type="primary"):
    
    with st.spinner("Loading data and training model..."):
        
        # Set random seed
        set_seed(config.random_state)
        suppress_warnings()
        
        try:
            # Load data
            data = load_crypto_data(config)
            if symbol not in data:
                st.error(f"Symbol {symbol} not found in data")
                st.stop()
            
            df = data[symbol]
            st.success(f"Loaded {len(df)} samples for {symbol}")
            
            # Create features
            feature_engineer = FeatureEngineer(config)
            df_features = feature_engineer.create_all_features(df)
            X, y = feature_engineer.prepare_features_and_target(df_features)
            
            # Create splits
            loader = CryptoDataLoader(config)
            train_data, val_data, test_data = loader.create_time_splits(
                pd.concat([X, y], axis=1),
                config.evaluation.train_split,
                config.evaluation.val_split,
                config.evaluation.test_split
            )
            
            X_train = train_data.drop(columns=['Close'])
            y_train = train_data['Close']
            X_test = test_data.drop(columns=['Close'])
            y_test = test_data['Close']
            
            # Train model
            model = ModelFactory.create_model(model_type, config)
            model.fit(X_train.values, y_train.values)
            
            # Make predictions
            predictions = model.predict(X_test.values)
            
            # Create results DataFrame
            results_df = pd.DataFrame({
                'Date': X_test.index,
                'Actual': y_test.values,
                'Predicted': predictions
            })
            
            # Calculate metrics
            evaluator = ModelEvaluator(config)
            metrics = evaluator.evaluate_model(
                y_test.values, 
                predictions,
                y_test
            )
            
            st.success("Model training completed!")
            
        except Exception as e:
            st.error(f"Error during training: {e}")
            st.stop()
    
    # Display results
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📊 Performance Metrics")
        
        # ML Metrics
        st.markdown("**Machine Learning Metrics:**")
        ml_metrics = ['rmse', 'mae', 'mape', 'r2']
        for metric in ml_metrics:
            if metric in metrics:
                value = metrics[metric]
                if metric == 'r2':
                    st.metric(metric.upper(), f"{value:.4f}")
                else:
                    st.metric(metric.upper(), f"{value:.4f}")
        
        # Financial Metrics
        if run_backtest:
            st.markdown("**Financial Metrics:**")
            financial_metrics = ['sharpe_ratio', 'max_drawdown', 'hit_rate', 'profit_factor']
            for metric in financial_metrics:
                if metric in metrics:
                    value = metrics[metric]
                    if metric == 'max_drawdown':
                        st.metric(metric.replace('_', ' ').title(), f"{value:.4f}")
                    elif metric == 'hit_rate':
                        st.metric(metric.replace('_', ' ').title(), f"{value:.2%}")
                    else:
                        st.metric(metric.replace('_', ' ').title(), f"{value:.4f}")
    
    with col2:
        st.subheader("📈 Price Prediction Chart")
        
        # Create interactive plot
        fig = go.Figure()
        
        # Actual prices
        fig.add_trace(go.Scatter(
            x=results_df['Date'],
            y=results_df['Actual'],
            mode='lines',
            name='Actual Price',
            line=dict(color='blue', width=2)
        ))
        
        # Predicted prices
        fig.add_trace(go.Scatter(
            x=results_df['Date'],
            y=results_df['Predicted'],
            mode='lines',
            name='Predicted Price',
            line=dict(color='red', width=2, dash='dash')
        ))
        
        fig.update_layout(
            title=f"{symbol} Price Prediction",
            xaxis_title="Date",
            yaxis_title="Price (USD)",
            hovermode='x unified',
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    # Feature importance
    if show_features and hasattr(model, 'model') and hasattr(model.model, 'feature_importances_'):
        st.subheader("🔍 Feature Importance")
        
        feature_names = X_train.columns
        importance_df = pd.DataFrame({
            'Feature': feature_names,
            'Importance': model.model.feature_importances_
        }).sort_values('Importance', ascending=False)
        
        # Plot feature importance
        fig_importance = go.Figure(go.Bar(
            x=importance_df['Importance'],
            y=importance_df['Feature'],
            orientation='h'
        ))
        
        fig_importance.update_layout(
            title="Feature Importance",
            xaxis_title="Importance",
            height=400
        )
        
        st.plotly_chart(fig_importance, use_container_width=True)
    
    # Prediction accuracy
    st.subheader("🎯 Prediction Accuracy")
    
    # Calculate accuracy metrics
    accuracy_df = pd.DataFrame({
        'Metric': ['RMSE', 'MAE', 'MAPE', 'R²'],
        'Value': [
            metrics.get('rmse', 0),
            metrics.get('mae', 0),
            metrics.get('mape', 0),
            metrics.get('r2', 0)
        ]
    })
    
    st.dataframe(accuracy_df, use_container_width=True)
    
    # Download results
    csv = results_df.to_csv(index=False)
    st.download_button(
        label="📥 Download Results",
        data=csv,
        file_name=f"{symbol}_{model_type}_predictions.csv",
        mime="text/csv"
    )

# Footer
st.markdown("---")
st.markdown(
    "**Disclaimer:** This application is for educational and research purposes only. "
    "It is NOT investment advice. Cryptocurrency investments are highly risky and volatile. "
    "Past performance does not guarantee future results. Use at your own risk."
)
