# Cryptocurrency Price Prediction

**Research Demo - Not Investment Advice**

A comprehensive machine learning framework for cryptocurrency price prediction using advanced time series models and financial metrics evaluation.

## ⚠️ Important Disclaimer

**THIS IS A RESEARCH DEMO ONLY - NOT INVESTMENT ADVICE**

- This project is for educational and research purposes only
- It is NOT investment advice and should not be used for actual trading
- Cryptocurrency investments are highly risky and volatile
- Past performance does not guarantee future results
- Use at your own risk

## Quick Start

### Prerequisites

- Python 3.10 or higher
- pip or conda package manager

### Installation

1. Clone the repository:
```bash
git clone https://github.com/kryptologyst/Cryptocurrency-Price-Prediction.git
cd Cryptocurrency-Price-Prediction
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Run the demo application:
```bash
streamlit run demo/app.py
```

## Features

### Models
- **XGBoost**: Gradient boosting for tabular features
- **LSTM**: Deep learning for sequential patterns
- **Technical Indicators**: RSI, MACD, Bollinger Bands, ATR, Stochastic
- **Time Features**: Cyclical encoding, seasonality detection
- **Lag Features**: Price, return, and volatility lags

### Evaluation
- **ML Metrics**: RMSE, MAE, MAPE, SMAPE, R²
- **Financial Metrics**: Sharpe ratio, Sortino ratio, Max drawdown, Calmar ratio, Hit rate, Profit factor
- **Backtesting**: Transaction costs, slippage, realistic trading simulation
- **Walk-forward Validation**: Time-series cross-validation

### Data Sources
- Yahoo Finance (yfinance)
- Support for multiple cryptocurrencies (BTC, ETH, ADA, etc.)
- Automatic data validation and cleaning

## Project Structure

```
├── src/                    # Source code
│   ├── data/              # Data loading and preprocessing
│   ├── features/           # Feature engineering
│   ├── models/            # Machine learning models
│   ├── evaluation/        # Evaluation and backtesting
│   └── utils/             # Utility functions
├── configs/               # Configuration files
├── scripts/               # Training scripts
├── demo/                  # Streamlit demo application
├── tests/                 # Unit tests
├── assets/                # Generated plots and results
└── data/                  # Data storage
    ├── raw/               # Raw data files
    └── processed/         # Processed data files
```

## 🔧 Configuration

The project uses YAML configuration files. Key parameters:

```yaml
# Data Configuration
data:
  symbols: ["BTC-USD", "ETH-USD", "ADA-USD"]
  start_date: "2015-01-01"
  end_date: "2024-01-01"

# Model Configuration
models:
  xgboost:
    n_estimators: 1000
    max_depth: 6
    learning_rate: 0.1
  
  lstm:
    sequence_length: 60
    hidden_size: 128
    num_layers: 2
    dropout: 0.2

# Evaluation Configuration
evaluation:
  train_split: 0.7
  val_split: 0.15
  test_split: 0.15
  walk_forward_windows: 5
```

## Usage

### Command Line Training

Train a model for Bitcoin price prediction:

```bash
python scripts/train.py --symbol BTC-USD --model xgboost
```

Run walk-forward validation:

```bash
python scripts/train.py --symbol BTC-USD --model xgboost --walk-forward
```

### Python API

```python
from src.data import load_crypto_data
from src.features import FeatureEngineer
from src.models import ModelFactory
from src.evaluation import ModelEvaluator

# Load configuration
config = load_config("configs/config.yaml")

# Load data
data = load_crypto_data(config)
df = data["BTC-USD"]

# Create features
feature_engineer = FeatureEngineer(config)
df_features = feature_engineer.create_all_features(df)
X, y = feature_engineer.prepare_features_and_target(df_features)

# Train model
model = ModelFactory.create_model("xgboost", config)
model.fit(X.values, y.values)

# Evaluate
evaluator = ModelEvaluator(config)
metrics = evaluator.evaluate_model(y.values, model.predict(X.values))
```

## Demo Application

The Streamlit demo provides an interactive interface for:

- Model selection (XGBoost, LSTM)
- Cryptocurrency symbol selection
- Real-time prediction visualization
- Performance metrics display
- Feature importance analysis
- Results download

Access the demo at: `http://localhost:8501`

## Evaluation Metrics

### Machine Learning Metrics
- **RMSE**: Root Mean Square Error
- **MAE**: Mean Absolute Error
- **MAPE**: Mean Absolute Percentage Error
- **SMAPE**: Symmetric Mean Absolute Percentage Error
- **R²**: Coefficient of Determination

### Financial Metrics
- **Sharpe Ratio**: Risk-adjusted returns
- **Sortino Ratio**: Downside risk-adjusted returns
- **Max Drawdown**: Maximum peak-to-trough decline
- **Calmar Ratio**: Annual return / Max drawdown
- **Hit Rate**: Percentage of profitable trades
- **Profit Factor**: Gross profit / Gross loss

## Research Applications

This framework is suitable for:

- **Academic Research**: Time series forecasting, financial modeling
- **Educational Purposes**: Learning ML for finance
- **Model Development**: Testing new algorithms and features
- **Backtesting**: Strategy validation with realistic costs

## Risk Management

The framework includes several risk management features:

- **Time-based Splits**: Prevents data leakage
- **Transaction Costs**: Realistic trading costs
- **Slippage Models**: Market impact simulation
- **Position Sizing**: Risk-controlled position management
- **Drawdown Limits**: Maximum loss protection

## Testing

Run the test suite:

```bash
pytest tests/
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Yahoo Finance for providing cryptocurrency data
- The open-source ML community for excellent libraries
- Financial research community for evaluation methodologies

## References

- [Time Series Forecasting Best Practices](https://www.oreilly.com/library/view/hands-on-time-series/9781789348811/)
- [Machine Learning for Trading](https://www.oreilly.com/library/view/machine-learning-for/9781492085249/)
- [Quantitative Finance with Python](https://www.oreilly.com/library/view/python-for-finance/9781491945360/)

---

**Remember: This is a research demo only. Not investment advice. Use at your own risk.**
# Cryptocurrency-Price-Prediction
