"""Data loading and preprocessing utilities for cryptocurrency price prediction."""

import os
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import yfinance as yf
from omegaconf import DictConfig

from ..utils import ensure_dir, suppress_warnings


class CryptoDataLoader:
    """Cryptocurrency data loader with proper time series handling."""
    
    def __init__(self, config: DictConfig):
        """Initialize data loader.
        
        Args:
            config: Configuration object.
        """
        self.config = config
        self.data_dir = os.path.join("data", "raw")
        ensure_dir(self.data_dir)
        suppress_warnings()
    
    def download_data(
        self, 
        symbols: List[str], 
        start_date: str, 
        end_date: str,
        save: bool = True
    ) -> Dict[str, pd.DataFrame]:
        """Download cryptocurrency data from Yahoo Finance.
        
        Args:
            symbols: List of cryptocurrency symbols.
            start_date: Start date for data download.
            end_date: End date for data download.
            save: Whether to save data to disk.
            
        Returns:
            Dictionary mapping symbols to DataFrames.
        """
        data = {}
        
        for symbol in symbols:
            print(f"Downloading data for {symbol}...")
            
            try:
                ticker = yf.Ticker(symbol)
                df = ticker.history(start=start_date, end=end_date)
                
                if df.empty:
                    print(f"Warning: No data found for {symbol}")
                    continue
                
                # Ensure proper datetime index
                df.index = pd.to_datetime(df.index)
                df.index.name = "Date"
                
                # Add symbol column
                df["Symbol"] = symbol
                
                # Reorder columns
                columns = ["Symbol"] + [col for col in df.columns if col != "Symbol"]
                df = df[columns]
                
                data[symbol] = df
                
                if save:
                    file_path = os.path.join(self.data_dir, f"{symbol.replace('-', '_')}.csv")
                    df.to_csv(file_path)
                    print(f"Saved {symbol} data to {file_path}")
                
            except Exception as e:
                print(f"Error downloading {symbol}: {e}")
                continue
        
        return data
    
    def load_data(self, symbols: Optional[List[str]] = None) -> Dict[str, pd.DataFrame]:
        """Load cryptocurrency data from disk or download if not available.
        
        Args:
            symbols: List of symbols to load. If None, uses config symbols.
            
        Returns:
            Dictionary mapping symbols to DataFrames.
        """
        if symbols is None:
            symbols = self.config.data.symbols
        
        data = {}
        
        for symbol in symbols:
            file_path = os.path.join(self.data_dir, f"{symbol.replace('-', '_')}.csv")
            
            if os.path.exists(file_path):
                print(f"Loading {symbol} data from disk...")
                df = pd.read_csv(file_path, index_col="Date", parse_dates=True)
                data[symbol] = df
            else:
                print(f"Data file not found for {symbol}, downloading...")
                downloaded_data = self.download_data(
                    [symbol], 
                    self.config.data.start_date, 
                    self.config.data.end_date
                )
                if symbol in downloaded_data:
                    data[symbol] = downloaded_data[symbol]
        
        return data
    
    def validate_data(self, data: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
        """Validate and clean cryptocurrency data.
        
        Args:
            data: Dictionary of DataFrames to validate.
            
        Returns:
            Cleaned data dictionary.
        """
        cleaned_data = {}
        
        for symbol, df in data.items():
            print(f"Validating data for {symbol}...")
            
            # Check for missing values
            missing_pct = df.isnull().sum() / len(df) * 100
            if missing_pct.any():
                print(f"Warning: {symbol} has missing values:")
                print(missing_pct[missing_pct > 0])
            
            # Forward fill missing values
            df_clean = df.fillna(method='ffill')
            
            # Remove rows with all NaN values
            df_clean = df_clean.dropna(how='all')
            
            # Check for duplicate dates
            if df_clean.index.duplicated().any():
                print(f"Warning: {symbol} has duplicate dates, keeping last occurrence")
                df_clean = df_clean[~df_clean.index.duplicated(keep='last')]
            
            # Sort by date
            df_clean = df_clean.sort_index()
            
            # Check for sufficient data
            min_samples = self.config.evaluation.min_train_samples
            if len(df_clean) < min_samples:
                print(f"Warning: {symbol} has only {len(df_clean)} samples, minimum required: {min_samples}")
            
            cleaned_data[symbol] = df_clean
        
        return cleaned_data
    
    def create_time_splits(
        self, 
        data: pd.DataFrame, 
        train_split: float = 0.7,
        val_split: float = 0.15,
        test_split: float = 0.15
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Create time-based train/validation/test splits.
        
        Args:
            data: DataFrame with datetime index.
            train_split: Proportion of data for training.
            val_split: Proportion of data for validation.
            test_split: Proportion of data for testing.
            
        Returns:
            Tuple of (train, validation, test) DataFrames.
        """
        if not np.isclose(train_split + val_split + test_split, 1.0):
            raise ValueError("Splits must sum to 1.0")
        
        # Sort by date to ensure proper time ordering
        data = data.sort_index()
        
        n_samples = len(data)
        train_end = int(n_samples * train_split)
        val_end = int(n_samples * (train_split + val_split))
        
        train_data = data.iloc[:train_end]
        val_data = data.iloc[train_end:val_end]
        test_data = data.iloc[val_end:]
        
        print(f"Time splits - Train: {len(train_data)}, Val: {len(val_data)}, Test: {len(test_data)}")
        
        return train_data, val_data, test_data
    
    def create_walk_forward_splits(
        self, 
        data: pd.DataFrame, 
        n_windows: int = 5,
        min_train_samples: int = 1000
    ) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
        """Create walk-forward validation splits.
        
        Args:
            data: DataFrame with datetime index.
            n_windows: Number of walk-forward windows.
            min_train_samples: Minimum samples for training.
            
        Returns:
            List of (train, test) DataFrame tuples.
        """
        data = data.sort_index()
        n_samples = len(data)
        
        if n_samples < min_train_samples + 100:  # Need some test data
            raise ValueError(f"Insufficient data for walk-forward splits: {n_samples} samples")
        
        splits = []
        step_size = (n_samples - min_train_samples) // n_windows
        
        for i in range(n_windows):
            train_end = min_train_samples + i * step_size
            test_end = min(train_end + step_size, n_samples)
            
            if test_end <= train_end:
                break
            
            train_data = data.iloc[:train_end]
            test_data = data.iloc[train_end:test_end]
            
            splits.append((train_data, test_data))
        
        print(f"Created {len(splits)} walk-forward splits")
        return splits


def load_crypto_data(config: DictConfig) -> Dict[str, pd.DataFrame]:
    """Convenience function to load cryptocurrency data.
    
    Args:
        config: Configuration object.
        
    Returns:
        Dictionary mapping symbols to DataFrames.
    """
    loader = CryptoDataLoader(config)
    data = loader.load_data()
    return loader.validate_data(data)
