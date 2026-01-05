"""Evaluation and backtesting utilities for cryptocurrency price prediction."""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from omegaconf import DictConfig


class FinancialMetrics:
    """Financial performance metrics for trading strategies."""
    
    @staticmethod
    def calculate_returns(prices: pd.Series) -> pd.Series:
        """Calculate returns from price series.
        
        Args:
            prices: Price series.
            
        Returns:
            Returns series.
        """
        return prices.pct_change().dropna()
    
    @staticmethod
    def sharpe_ratio(returns: pd.Series, risk_free_rate: float = 0.02) -> float:
        """Calculate Sharpe ratio.
        
        Args:
            returns: Returns series.
            risk_free_rate: Risk-free rate (annual).
            
        Returns:
            Sharpe ratio.
        """
        excess_returns = returns - risk_free_rate / 252  # Daily risk-free rate
        if returns.std() == 0:
            return 0
        return excess_returns.mean() / returns.std() * np.sqrt(252)
    
    @staticmethod
    def sortino_ratio(returns: pd.Series, risk_free_rate: float = 0.02) -> float:
        """Calculate Sortino ratio.
        
        Args:
            returns: Returns series.
            risk_free_rate: Risk-free rate (annual).
            
        Returns:
            Sortino ratio.
        """
        excess_returns = returns - risk_free_rate / 252
        downside_returns = returns[returns < 0]
        if downside_returns.std() == 0:
            return 0
        return excess_returns.mean() / downside_returns.std() * np.sqrt(252)
    
    @staticmethod
    def max_drawdown(returns: pd.Series) -> float:
        """Calculate maximum drawdown.
        
        Args:
            returns: Returns series.
            
        Returns:
            Maximum drawdown.
        """
        cumulative = (1 + returns).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        return drawdown.min()
    
    @staticmethod
    def calmar_ratio(returns: pd.Series) -> float:
        """Calculate Calmar ratio.
        
        Args:
            returns: Returns series.
            
        Returns:
            Calmar ratio.
        """
        annual_return = returns.mean() * 252
        max_dd = abs(FinancialMetrics.max_drawdown(returns))
        if max_dd == 0:
            return 0
        return annual_return / max_dd
    
    @staticmethod
    def hit_rate(returns: pd.Series) -> float:
        """Calculate hit rate (percentage of positive returns).
        
        Args:
            returns: Returns series.
            
        Returns:
            Hit rate.
        """
        return (returns > 0).mean()
    
    @staticmethod
    def profit_factor(returns: pd.Series) -> float:
        """Calculate profit factor.
        
        Args:
            returns: Returns series.
            
        Returns:
            Profit factor.
        """
        gross_profit = returns[returns > 0].sum()
        gross_loss = abs(returns[returns < 0].sum())
        if gross_loss == 0:
            return float('inf') if gross_profit > 0 else 0
        return gross_profit / gross_loss


class Backtester:
    """Backtesting engine for cryptocurrency trading strategies."""
    
    def __init__(self, config: DictConfig):
        """Initialize backtester.
        
        Args:
            config: Configuration object.
        """
        self.config = config
        self.initial_capital = config.backtesting.initial_capital
        self.transaction_cost = config.backtesting.transaction_cost
        self.slippage = config.backtesting.slippage
        self.position_sizing = config.backtesting.position_sizing
        self.rebalance_frequency = config.backtesting.rebalance_frequency
    
    def run_backtest(
        self, 
        prices: pd.Series, 
        predictions: pd.Series,
        strategy: str = "long_only"
    ) -> Dict[str, float]:
        """Run backtest on predictions.
        
        Args:
            prices: Historical price series.
            predictions: Model predictions.
            strategy: Trading strategy ("long_only", "long_short").
            
        Returns:
            Dictionary of performance metrics.
        """
        # Align predictions with prices
        aligned_data = pd.DataFrame({
            'price': prices,
            'prediction': predictions
        }).dropna()
        
        if len(aligned_data) == 0:
            raise ValueError("No aligned data available for backtesting")
        
        # Calculate signals
        signals = self._generate_signals(aligned_data['prediction'], strategy)
        
        # Calculate returns
        returns = self._calculate_strategy_returns(
            aligned_data['price'], 
            signals
        )
        
        # Calculate metrics
        metrics = self._calculate_metrics(returns)
        
        return metrics
    
    def _generate_signals(self, predictions: pd.Series, strategy: str) -> pd.Series:
        """Generate trading signals from predictions.
        
        Args:
            predictions: Model predictions.
            strategy: Trading strategy.
            
        Returns:
            Trading signals (-1, 0, 1).
        """
        if strategy == "long_only":
            # Simple momentum strategy
            signal = np.where(predictions > predictions.shift(1), 1, 0)
        elif strategy == "long_short":
            # Mean reversion strategy
            signal = np.where(predictions > predictions.mean(), -1, 1)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")
        
        return pd.Series(signal, index=predictions.index)
    
    def _calculate_strategy_returns(
        self, 
        prices: pd.Series, 
        signals: pd.Series
    ) -> pd.Series:
        """Calculate strategy returns.
        
        Args:
            prices: Price series.
            signals: Trading signals.
            
        Returns:
            Strategy returns.
        """
        # Calculate price returns
        price_returns = prices.pct_change()
        
        # Calculate strategy returns
        strategy_returns = signals.shift(1) * price_returns
        
        # Apply transaction costs
        position_changes = signals.diff().abs()
        transaction_costs = position_changes * self.transaction_cost
        
        # Apply slippage
        slippage_costs = position_changes * self.slippage
        
        # Net returns
        net_returns = strategy_returns - transaction_costs - slippage_costs
        
        return net_returns.dropna()
    
    def _calculate_metrics(self, returns: pd.Series) -> Dict[str, float]:
        """Calculate performance metrics.
        
        Args:
            returns: Strategy returns.
            
        Returns:
            Dictionary of metrics.
        """
        if len(returns) == 0:
            return {metric: 0.0 for metric in self.config.evaluation.metrics.financial_metrics}
        
        metrics = {}
        
        # Calculate individual metrics
        if 'sharpe_ratio' in self.config.evaluation.metrics.financial_metrics:
            metrics['sharpe_ratio'] = FinancialMetrics.sharpe_ratio(returns)
        
        if 'sortino_ratio' in self.config.evaluation.metrics.financial_metrics:
            metrics['sortino_ratio'] = FinancialMetrics.sortino_ratio(returns)
        
        if 'max_drawdown' in self.config.evaluation.metrics.financial_metrics:
            metrics['max_drawdown'] = FinancialMetrics.max_drawdown(returns)
        
        if 'calmar_ratio' in self.config.evaluation.metrics.financial_metrics:
            metrics['calmar_ratio'] = FinancialMetrics.calmar_ratio(returns)
        
        if 'hit_rate' in self.config.evaluation.metrics.financial_metrics:
            metrics['hit_rate'] = FinancialMetrics.hit_rate(returns)
        
        if 'profit_factor' in self.config.evaluation.metrics.financial_metrics:
            metrics['profit_factor'] = FinancialMetrics.profit_factor(returns)
        
        # Additional metrics
        metrics['total_return'] = (1 + returns).prod() - 1
        metrics['annualized_return'] = (1 + returns).prod() ** (252 / len(returns)) - 1
        metrics['volatility'] = returns.std() * np.sqrt(252)
        
        return metrics


class ModelEvaluator:
    """Comprehensive model evaluation with financial metrics."""
    
    def __init__(self, config: DictConfig):
        """Initialize evaluator.
        
        Args:
            config: Configuration object.
        """
        self.config = config
        self.backtester = Backtester(config)
    
    def evaluate_model(
        self, 
        y_true: np.ndarray, 
        y_pred: np.ndarray,
        prices: Optional[pd.Series] = None
    ) -> Dict[str, float]:
        """Evaluate model performance comprehensively.
        
        Args:
            y_true: True values.
            y_pred: Predicted values.
            prices: Price series for financial metrics.
            
        Returns:
            Dictionary of evaluation metrics.
        """
        metrics = {}
        
        # ML metrics
        ml_metrics = self._calculate_ml_metrics(y_true, y_pred)
        metrics.update(ml_metrics)
        
        # Financial metrics (if prices provided)
        if prices is not None:
            financial_metrics = self._calculate_financial_metrics(y_true, y_pred, prices)
            metrics.update(financial_metrics)
        
        return metrics
    
    def _calculate_ml_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate machine learning metrics.
        
        Args:
            y_true: True values.
            y_pred: Predicted values.
            
        Returns:
            Dictionary of ML metrics.
        """
        metrics = {}
        
        # RMSE
        if 'rmse' in self.config.evaluation.metrics.ml_metrics:
            metrics['rmse'] = np.sqrt(np.mean((y_true - y_pred) ** 2))
        
        # MAE
        if 'mae' in self.config.evaluation.metrics.ml_metrics:
            metrics['mae'] = np.mean(np.abs(y_true - y_pred))
        
        # MAPE
        if 'mape' in self.config.evaluation.metrics.ml_metrics:
            mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
            metrics['mape'] = mape
        
        # SMAPE
        if 'smape' in self.config.evaluation.metrics.ml_metrics:
            smape = np.mean(2 * np.abs(y_true - y_pred) / (np.abs(y_true) + np.abs(y_pred))) * 100
            metrics['smape'] = smape
        
        # R²
        if 'r2' in self.config.evaluation.metrics.ml_metrics:
            ss_res = np.sum((y_true - y_pred) ** 2)
            ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
            metrics['r2'] = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
        
        return metrics
    
    def _calculate_financial_metrics(
        self, 
        y_true: np.ndarray, 
        y_pred: np.ndarray, 
        prices: pd.Series
    ) -> Dict[str, float]:
        """Calculate financial metrics.
        
        Args:
            y_true: True values.
            y_pred: Predicted values.
            prices: Price series.
            
        Returns:
            Dictionary of financial metrics.
        """
        try:
            # Create aligned series
            aligned_data = pd.DataFrame({
                'price': prices,
                'prediction': y_pred
            }).dropna()
            
            if len(aligned_data) == 0:
                return {}
            
            # Run backtest
            backtest_results = self.backtester.run_backtest(
                aligned_data['price'], 
                aligned_data['prediction']
            )
            
            return backtest_results
        
        except Exception as e:
            print(f"Error calculating financial metrics: {e}")
            return {}
