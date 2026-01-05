"""Tests for cryptocurrency price prediction project."""

import numpy as np
import pandas as pd
import pytest
from omegaconf import DictConfig, OmegaConf

from src.data import CryptoDataLoader
from src.features import FeatureEngineer, TechnicalIndicators
from src.models import ModelFactory, XGBoostModel
from src.evaluation import FinancialMetrics, Backtester
from src.utils import set_seed, get_device, validate_config


@pytest.fixture
def sample_config():
    """Create a sample configuration for testing."""
    config_dict = {
        'data': {
            'symbols': ['BTC-USD'],
            'start_date': '2020-01-01',
            'end_date': '2021-01-01'
        },
        'features': {
            'lag_features': {
                'lags': [1, 2, 3],
                'returns': [1, 5],
                'volatilities': [5, 10]
            }
        },
        'models': {
            'xgboost': {
                'n_estimators': 100,
                'max_depth': 3,
                'learning_rate': 0.1,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'early_stopping_rounds': 10
            },
            'lstm': {
                'sequence_length': 10,
                'hidden_size': 32,
                'num_layers': 1,
                'dropout': 0.1,
                'learning_rate': 0.001,
                'batch_size': 16,
                'epochs': 5,
                'early_stopping_patience': 3
            }
        },
        'evaluation': {
            'train_split': 0.7,
            'val_split': 0.15,
            'test_split': 0.15,
            'walk_forward_windows': 3,
            'min_train_samples': 100,
            'metrics': {
                'ml_metrics': ['rmse', 'mae', 'r2'],
                'financial_metrics': ['sharpe_ratio', 'max_drawdown']
            }
        },
        'backtesting': {
            'initial_capital': 100000,
            'transaction_cost': 0.001,
            'slippage': 0.0005,
            'position_sizing': 'fixed',
            'rebalance_frequency': 'daily'
        },
        'risk': {
            'max_position_size': 0.1,
            'stop_loss': 0.05,
            'take_profit': 0.15,
            'max_drawdown_limit': 0.2
        },
        'random_state': 42,
        'device': 'cpu'
    }
    return OmegaConf.create(config_dict)


@pytest.fixture
def sample_data():
    """Create sample cryptocurrency data for testing."""
    dates = pd.date_range('2020-01-01', periods=1000, freq='D')
    np.random.seed(42)
    
    # Generate synthetic price data
    returns = np.random.normal(0.001, 0.02, 1000)  # 0.1% daily return, 2% volatility
    prices = 100 * np.exp(np.cumsum(returns))
    
    data = pd.DataFrame({
        'Open': prices * (1 + np.random.normal(0, 0.001, 1000)),
        'High': prices * (1 + np.abs(np.random.normal(0, 0.01, 1000))),
        'Low': prices * (1 - np.abs(np.random.normal(0, 0.01, 1000))),
        'Close': prices,
        'Volume': np.random.lognormal(10, 1, 1000)
    }, index=dates)
    
    return data


class TestTechnicalIndicators:
    """Test technical indicators."""
    
    def test_sma(self, sample_data):
        """Test Simple Moving Average."""
        sma = TechnicalIndicators.sma(sample_data['Close'], 20)
        assert len(sma) == len(sample_data)
        assert sma.iloc[19] == sample_data['Close'].iloc[:20].mean()
        assert pd.isna(sma.iloc[0])
    
    def test_ema(self, sample_data):
        """Test Exponential Moving Average."""
        ema = TechnicalIndicators.ema(sample_data['Close'], 20)
        assert len(ema) == len(sample_data)
        assert not pd.isna(ema.iloc[0])
    
    def test_rsi(self, sample_data):
        """Test Relative Strength Index."""
        rsi = TechnicalIndicators.rsi(sample_data['Close'], 14)
        assert len(rsi) == len(sample_data)
        assert all(0 <= val <= 100 for val in rsi.dropna())
    
    def test_macd(self, sample_data):
        """Test MACD."""
        macd = TechnicalIndicators.macd(sample_data['Close'])
        assert len(macd) == len(sample_data)
    
    def test_bollinger_bands(self, sample_data):
        """Test Bollinger Bands."""
        upper, middle, lower = TechnicalIndicators.bollinger_bands(sample_data['Close'])
        assert len(upper) == len(sample_data)
        assert len(middle) == len(sample_data)
        assert len(lower) == len(sample_data)
        assert all(upper >= middle)
        assert all(middle >= lower)


class TestFeatureEngineer:
    """Test feature engineering."""
    
    def test_create_technical_features(self, sample_data, sample_config):
        """Test technical feature creation."""
        engineer = FeatureEngineer(sample_config)
        features = engineer.create_technical_features(sample_data)
        
        assert len(features) == len(sample_data)
        assert 'sma_7' in features.columns
        assert 'rsi_14' in features.columns
        assert 'macd' in features.columns
    
    def test_create_time_features(self, sample_data, sample_config):
        """Test time feature creation."""
        engineer = FeatureEngineer(sample_config)
        features = engineer.create_time_features(sample_data)
        
        assert len(features) == len(sample_data)
        assert 'day_of_week' in features.columns
        assert 'month' in features.columns
        assert 'is_month_end' in features.columns
    
    def test_create_lag_features(self, sample_data, sample_config):
        """Test lag feature creation."""
        engineer = FeatureEngineer(sample_config)
        features = engineer.create_lag_features(sample_data)
        
        assert len(features) == len(sample_data)
        assert 'close_lag_1' in features.columns
        assert 'return_lag_1' in features.columns
    
    def test_prepare_features_and_target(self, sample_data, sample_config):
        """Test feature and target preparation."""
        engineer = FeatureEngineer(sample_config)
        df_features = engineer.create_all_features(sample_data)
        X, y = engineer.prepare_features_and_target(df_features)
        
        assert len(X) == len(y)
        assert 'Close' not in X.columns
        assert not X.isnull().any().any()
        assert not y.isnull().any()


class TestModels:
    """Test machine learning models."""
    
    def test_xgboost_model(self, sample_data, sample_config):
        """Test XGBoost model."""
        engineer = FeatureEngineer(sample_config)
        df_features = engineer.create_all_features(sample_data)
        X, y = engineer.prepare_features_and_target(df_features)
        
        # Use only first 200 samples for faster testing
        X_train = X.iloc[:150]
        y_train = y.iloc[:150]
        X_test = X.iloc[150:200]
        y_test = y.iloc[150:200]
        
        model = XGBoostModel(sample_config)
        model.fit(X_train.values, y_train.values)
        
        predictions = model.predict(X_test.values)
        assert len(predictions) == len(X_test)
        assert not np.isnan(predictions).any()
        
        # Test evaluation
        metrics = model.evaluate(X_test.values, y_test.values)
        assert 'rmse' in metrics
        assert 'mae' in metrics
        assert 'r2' in metrics
    
    def test_model_factory(self, sample_config):
        """Test model factory."""
        xgb_model = ModelFactory.create_model('xgboost', sample_config)
        assert isinstance(xgb_model, XGBoostModel)
        
        available_models = ModelFactory.get_available_models()
        assert 'xgboost' in available_models
        assert 'lstm' in available_models


class TestFinancialMetrics:
    """Test financial metrics."""
    
    def test_calculate_returns(self, sample_data):
        """Test returns calculation."""
        returns = FinancialMetrics.calculate_returns(sample_data['Close'])
        assert len(returns) == len(sample_data) - 1
        assert pd.isna(returns.iloc[0])
    
    def test_sharpe_ratio(self, sample_data):
        """Test Sharpe ratio calculation."""
        returns = FinancialMetrics.calculate_returns(sample_data['Close']).dropna()
        sharpe = FinancialMetrics.sharpe_ratio(returns)
        assert isinstance(sharpe, float)
    
    def test_max_drawdown(self, sample_data):
        """Test maximum drawdown calculation."""
        returns = FinancialMetrics.calculate_returns(sample_data['Close']).dropna()
        max_dd = FinancialMetrics.max_drawdown(returns)
        assert isinstance(max_dd, float)
        assert max_dd <= 0
    
    def test_hit_rate(self, sample_data):
        """Test hit rate calculation."""
        returns = FinancialMetrics.calculate_returns(sample_data['Close']).dropna()
        hit_rate = FinancialMetrics.hit_rate(returns)
        assert isinstance(hit_rate, float)
        assert 0 <= hit_rate <= 1


class TestBacktester:
    """Test backtesting functionality."""
    
    def test_backtester_initialization(self, sample_config):
        """Test backtester initialization."""
        backtester = Backtester(sample_config)
        assert backtester.initial_capital == 100000
        assert backtester.transaction_cost == 0.001
    
    def test_generate_signals(self, sample_data, sample_config):
        """Test signal generation."""
        backtester = Backtester(sample_config)
        predictions = sample_data['Close'].iloc[:100]
        
        signals = backtester._generate_signals(predictions, "long_only")
        assert len(signals) == len(predictions)
        assert all(signal in [0, 1] for signal in signals.dropna())


class TestUtils:
    """Test utility functions."""
    
    def test_set_seed(self):
        """Test random seed setting."""
        set_seed(42)
        # This is hard to test directly, but we can ensure it doesn't raise an error
        assert True
    
    def test_get_device(self):
        """Test device selection."""
        device = get_device("cpu")
        assert str(device) == "cpu"
        
        device = get_device("auto")
        assert device is not None
    
    def test_validate_config(self, sample_config):
        """Test configuration validation."""
        # Should not raise an error for valid config
        validate_config(sample_config)
        
        # Test invalid config
        invalid_config = sample_config.copy()
        invalid_config.evaluation.train_split = 0.5
        invalid_config.evaluation.val_split = 0.3
        invalid_config.evaluation.test_split = 0.3
        
        with pytest.raises(ValueError):
            validate_config(invalid_config)


class TestDataLoader:
    """Test data loading functionality."""
    
    def test_data_loader_initialization(self, sample_config):
        """Test data loader initialization."""
        loader = CryptoDataLoader(sample_config)
        assert loader.config == sample_config
    
    def test_create_time_splits(self, sample_data, sample_config):
        """Test time-based data splitting."""
        loader = CryptoDataLoader(sample_config)
        train, val, test = loader.create_time_splits(sample_data)
        
        assert len(train) + len(val) + len(test) == len(sample_data)
        assert len(train) > 0
        assert len(val) > 0
        assert len(test) > 0
        
        # Check that splits are in chronological order
        assert train.index[-1] <= val.index[0]
        assert val.index[-1] <= test.index[0]


if __name__ == "__main__":
    pytest.main([__file__])
