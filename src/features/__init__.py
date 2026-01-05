"""Feature engineering for cryptocurrency price prediction."""

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from omegaconf import DictConfig


class TechnicalIndicators:
    """Technical indicators for cryptocurrency price prediction."""
    
    @staticmethod
    def sma(prices: pd.Series, window: int) -> pd.Series:
        """Simple Moving Average.
        
        Args:
            prices: Price series.
            window: Window size.
            
        Returns:
            SMA series.
        """
        return prices.rolling(window=window).mean()
    
    @staticmethod
    def ema(prices: pd.Series, window: int) -> pd.Series:
        """Exponential Moving Average.
        
        Args:
            prices: Price series.
            window: Window size.
            
        Returns:
            EMA series.
        """
        return prices.ewm(span=window).mean()
    
    @staticmethod
    def rsi(prices: pd.Series, window: int = 14) -> pd.Series:
        """Relative Strength Index.
        
        Args:
            prices: Price series.
            window: Window size.
            
        Returns:
            RSI series.
        """
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
        rs = gain / loss
        return 100 - (100 / (1 + rs))
    
    @staticmethod
    def macd(prices: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.Series:
        """MACD (Moving Average Convergence Divergence).
        
        Args:
            prices: Price series.
            fast: Fast EMA window.
            slow: Slow EMA window.
            signal: Signal line EMA window.
            
        Returns:
            MACD series.
        """
        ema_fast = TechnicalIndicators.ema(prices, fast)
        ema_slow = TechnicalIndicators.ema(prices, slow)
        macd_line = ema_fast - ema_slow
        return macd_line
    
    @staticmethod
    def bollinger_bands(prices: pd.Series, window: int = 20, std_dev: float = 2) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """Bollinger Bands.
        
        Args:
            prices: Price series.
            window: Window size.
            std_dev: Standard deviation multiplier.
            
        Returns:
            Tuple of (upper, middle, lower) bands.
        """
        middle = TechnicalIndicators.sma(prices, window)
        std = prices.rolling(window=window).std()
        upper = middle + (std * std_dev)
        lower = middle - (std * std_dev)
        return upper, middle, lower
    
    @staticmethod
    def atr(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> pd.Series:
        """Average True Range.
        
        Args:
            high: High price series.
            low: Low price series.
            close: Close price series.
            window: Window size.
            
        Returns:
            ATR series.
        """
        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        return tr.rolling(window=window).mean()
    
    @staticmethod
    def stochastic(high: pd.Series, low: pd.Series, close: pd.Series, k_window: int = 14, d_window: int = 3) -> Tuple[pd.Series, pd.Series]:
        """Stochastic Oscillator.
        
        Args:
            high: High price series.
            low: Low price series.
            close: Close price series.
            k_window: %K window size.
            d_window: %D window size.
            
        Returns:
            Tuple of (%K, %D) series.
        """
        lowest_low = low.rolling(window=k_window).min()
        highest_high = high.rolling(window=k_window).max()
        k_percent = 100 * ((close - lowest_low) / (highest_high - lowest_low))
        d_percent = k_percent.rolling(window=d_window).mean()
        return k_percent, d_percent


class FeatureEngineer:
    """Feature engineering pipeline for cryptocurrency data."""
    
    def __init__(self, config: DictConfig):
        """Initialize feature engineer.
        
        Args:
            config: Configuration object.
        """
        self.config = config
        self.indicators = TechnicalIndicators()
    
    def create_technical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create technical indicator features.
        
        Args:
            df: DataFrame with OHLCV data.
            
        Returns:
            DataFrame with technical features added.
        """
        df_features = df.copy()
        
        # Price-based features
        close = df['Close']
        high = df['High']
        low = df['Low']
        volume = df['Volume']
        
        # Moving averages
        df_features['sma_7'] = self.indicators.sma(close, 7)
        df_features['sma_30'] = self.indicators.sma(close, 30)
        df_features['ema_12'] = self.indicators.ema(close, 12)
        df_features['ema_26'] = self.indicators.ema(close, 26)
        
        # Momentum indicators
        df_features['rsi_14'] = self.indicators.rsi(close, 14)
        df_features['macd'] = self.indicators.macd(close)
        
        # Bollinger Bands
        bb_upper, bb_middle, bb_lower = self.indicators.bollinger_bands(close)
        df_features['bb_upper'] = bb_upper
        df_features['bb_lower'] = bb_lower
        df_features['bb_width'] = (bb_upper - bb_lower) / bb_middle
        df_features['bb_position'] = (close - bb_lower) / (bb_upper - bb_lower)
        
        # Volatility
        df_features['atr_14'] = self.indicators.atr(high, low, close, 14)
        df_features['volatility_20'] = close.pct_change().rolling(20).std()
        
        # Stochastic
        stoch_k, stoch_d = self.indicators.stochastic(high, low, close)
        df_features['stoch_k'] = stoch_k
        df_features['stoch_d'] = stoch_d
        
        # Volume features
        df_features['volume_sma_20'] = self.indicators.sma(volume, 20)
        df_features['volume_ratio'] = volume / df_features['volume_sma_20']
        
        return df_features
    
    def create_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create time-based features.
        
        Args:
            df: DataFrame with datetime index.
            
        Returns:
            DataFrame with time features added.
        """
        df_features = df.copy()
        
        # Extract time components
        df_features['day_of_week'] = df.index.dayofweek
        df_features['month'] = df.index.month
        df_features['quarter'] = df.index.quarter
        df_features['year'] = df.index.year
        
        # Binary time features
        df_features['is_month_end'] = df.index.is_month_end.astype(int)
        df_features['is_quarter_end'] = df.index.is_quarter_end.astype(int)
        df_features['is_year_end'] = df.index.is_year_end.astype(int)
        
        # Cyclical encoding for time features
        df_features['day_of_week_sin'] = np.sin(2 * np.pi * df_features['day_of_week'] / 7)
        df_features['day_of_week_cos'] = np.cos(2 * np.pi * df_features['day_of_week'] / 7)
        df_features['month_sin'] = np.sin(2 * np.pi * df_features['month'] / 12)
        df_features['month_cos'] = np.cos(2 * np.pi * df_features['month'] / 12)
        
        return df_features
    
    def create_lag_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create lagged features.
        
        Args:
            df: DataFrame with price data.
            
        Returns:
            DataFrame with lag features added.
        """
        df_features = df.copy()
        
        close = df['Close']
        
        # Price lags
        for lag in self.config.features.lag_features.lags:
            df_features[f'close_lag_{lag}'] = close.shift(lag)
        
        # Return lags
        returns = close.pct_change()
        for lag in self.config.features.lag_features.returns:
            df_features[f'return_lag_{lag}'] = returns.shift(lag)
        
        # Volatility lags
        volatility = returns.rolling(20).std()
        for lag in self.config.features.lag_features.volatilities:
            df_features[f'volatility_lag_{lag}'] = volatility.shift(lag)
        
        return df_features
    
    def create_all_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create all features for the dataset.
        
        Args:
            df: DataFrame with OHLCV data.
            
        Returns:
            DataFrame with all features added.
        """
        # Create technical features
        df_features = self.create_technical_features(df)
        
        # Create time features
        df_features = self.create_time_features(df_features)
        
        # Create lag features
        df_features = self.create_lag_features(df_features)
        
        # Remove original OHLCV columns (keep Close for target)
        columns_to_keep = ['Close'] + [col for col in df_features.columns if col not in ['Open', 'High', 'Low', 'Volume']]
        df_features = df_features[columns_to_keep]
        
        return df_features
    
    def prepare_features_and_target(
        self, 
        df: pd.DataFrame, 
        target_col: str = 'Close',
        horizon: int = 1
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """Prepare features and target for modeling.
        
        Args:
            df: DataFrame with features.
            target_col: Target column name.
            horizon: Prediction horizon.
            
        Returns:
            Tuple of (features_df, target_series).
        """
        # Create target (future price)
        target = df[target_col].shift(-horizon)
        
        # Remove rows with NaN values
        valid_idx = ~(df.isnull().any(axis=1) | target.isnull())
        features_df = df[valid_idx].drop(columns=[target_col])
        target_series = target[valid_idx]
        
        return features_df, target_series
