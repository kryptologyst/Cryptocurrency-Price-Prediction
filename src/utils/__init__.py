"""Utility functions for cryptocurrency price prediction project."""

import os
import random
import warnings
from typing import Any, Dict, Optional, Union

import numpy as np
import torch
import yaml
from omegaconf import DictConfig, OmegaConf


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility.
    
    Args:
        seed: Random seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # Make CUDA operations deterministic
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(device: str = "auto") -> torch.device:
    """Get the appropriate device for PyTorch operations.
    
    Args:
        device: Device preference ("auto", "cpu", "cuda", "mps").
        
    Returns:
        PyTorch device object.
    """
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        else:
            return torch.device("cpu")
    else:
        return torch.device(device)


def load_config(config_path: str) -> DictConfig:
    """Load configuration from YAML file.
    
    Args:
        config_path: Path to configuration file.
        
    Returns:
        OmegaConf configuration object.
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    return OmegaConf.load(config_path)


def save_config(config: DictConfig, save_path: str) -> None:
    """Save configuration to YAML file.
    
    Args:
        config: Configuration object to save.
        save_path: Path where to save the configuration.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    OmegaConf.save(config, save_path)


def suppress_warnings() -> None:
    """Suppress common warnings for cleaner output."""
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=DeprecationWarning)


def ensure_dir(path: str) -> None:
    """Ensure directory exists, create if it doesn't.
    
    Args:
        path: Directory path to ensure exists.
    """
    os.makedirs(path, exist_ok=True)


def format_number(value: float, decimals: int = 4) -> str:
    """Format number with specified decimal places.
    
    Args:
        value: Number to format.
        decimals: Number of decimal places.
        
    Returns:
        Formatted number string.
    """
    return f"{value:.{decimals}f}"


def format_percentage(value: float, decimals: int = 2) -> str:
    """Format number as percentage.
    
    Args:
        value: Number to format as percentage.
        decimals: Number of decimal places.
        
    Returns:
        Formatted percentage string.
    """
    return f"{value * 100:.{decimals}f}%"


class Timer:
    """Simple timer context manager."""
    
    def __init__(self, name: str = "Operation"):
        """Initialize timer.
        
        Args:
            name: Name of the operation being timed.
        """
        self.name = name
        self.start_time = None
    
    def __enter__(self):
        """Start timing."""
        import time
        self.start_time = time.time()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """End timing and print duration."""
        import time
        duration = time.time() - self.start_time
        print(f"{self.name} completed in {duration:.2f} seconds")


def validate_config(config: DictConfig) -> None:
    """Validate configuration parameters.
    
    Args:
        config: Configuration to validate.
        
    Raises:
        ValueError: If configuration is invalid.
    """
    # Check data configuration
    if not config.data.symbols:
        raise ValueError("At least one symbol must be specified")
    
    # Check evaluation splits sum to 1
    splits_sum = (
        config.evaluation.train_split + 
        config.evaluation.val_split + 
        config.evaluation.test_split
    )
    if not np.isclose(splits_sum, 1.0):
        raise ValueError("Train/val/test splits must sum to 1.0")
    
    # Check risk parameters
    if config.risk.max_position_size <= 0 or config.risk.max_position_size > 1:
        raise ValueError("Max position size must be between 0 and 1")
    
    if config.risk.stop_loss <= 0 or config.risk.stop_loss > 1:
        raise ValueError("Stop loss must be between 0 and 1")
    
    if config.risk.take_profit <= 0 or config.risk.take_profit > 1:
        raise ValueError("Take profit must be between 0 and 1")


def get_project_root() -> str:
    """Get the project root directory.
    
    Returns:
        Path to project root directory.
    """
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
