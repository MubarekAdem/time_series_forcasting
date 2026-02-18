# Time Series Forecasting - Tesla Stock Price Prediction

A comprehensive time series forecasting project implementing classical (ARIMA) and deep learning (LSTM) approaches for Tesla (TSLA) stock prices, including future forecasting, portfolio optimization, and strategy backtesting.

## Project Overview

This project demonstrates end-to-end time series analysis and forecasting, from data extraction and exploratory analysis to model implementation, future prediction, risk-adjusted portfolio optimization, and rigorous backtesting against market benchmarks.

## Features

- **Data Extraction**: Automated fetching of TSLA, BND, and SPY historical data using YFinance
- **Comprehensive EDA**: Statistical analysis, visualizations, and risk metrics (VaR, Sharpe Ratio)
- **Dual Modeling**: Implementation and performance comparison of ARIMA and LSTM models
- **Future Forecasting**: 6-month and 12-month ahead predictions with 95% confidence intervals
- **Portfolio Optimization**: Modern Portfolio Theory implementation using `PyPortfolioOpt` to identify Max Sharpe and Min Volatility portfolios
- **Strategy Backtesting**: Performance simulation against a 60/40 SPY/BND benchmark (Jan 2025 - Jan 2026)

## Project Structure

```
time-series-forecasting/
├── data/
│   ├── raw/                # Raw data from YFinance
│   └── processed/          # Cleaned and processed datasets
├── notebooks/
│   ├── eda.ipynb           # Exploratory Data Analysis
│   └── forecasting.ipynb   # Model implementation notebook
├── src/
│   └── data_loader.py      # Data extraction utilities
├── scripts/
│   ├── run_forecasting.py  # Model comparison and local evaluation
│   ├── generate_forecasts.py # Future price predictions (6-12m)
│   ├── portfolio_optimization.py # MPT and Efficient Frontier
│   └── backtest_strategy.py # Strategy performance simulation
├── outputs/                # Generated reports and visualizations
│   ├── forecasts/          # Forecast CSVs, plots, and trend analysis
│   ├── portfolio/          # Efficient Frontier and recommended allocations
│   └── backtesting/        # Backtest metrics and performance plots
├── model_comparison.csv     # Local evaluation metrics
├── discussion.md            # Model analysis and rationale
└── README.md
```

## Installation

1. Clone the repository:
```bash
git clone https://github.com/msultan001/time-series-forecasting.git
cd time-series-forecasting
```

2. Create a virtual environment (Python 3.10+ recommended):
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

3. Install dependencies:
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

4. (Optional) Run tests to verify the setup:
```bash
pytest
```

## Usage

Before running the scripts below, ensure that the processed data files exist under `data/processed/`.
If they do not, first run the data loader (step 1).

### 1. Data Extraction
Fetch and preprocess TSLA, BND, and SPY price data:
```bash
python src/data_loader.py
```

### 2. Model Comparison (Tasks 1 & 2)
Train and evaluate ARIMA and LSTM on historical TSLA data and write `model_comparison.csv`:
```bash
python scripts/run_forecasting.py
```

### 3. Future Forecasting (Task 3)
Generate 6- and 12‑month forecasts, confidence intervals, plots, and trend analysis under `outputs/forecasts/`:
```bash
python scripts/generate_forecasts.py
```

### 4. Portfolio Optimization (Task 4)
Build the Efficient Frontier for TSLA/BND/SPY and write JSON portfolio files under `outputs/portfolio/`:
```bash
python scripts/portfolio_optimization.py
```

### 5. Strategy Backtesting (Task 5)
Backtest the recommended portfolio vs. a 60/40 SPY/BND benchmark and write metrics/plots under `outputs/backtesting/`:
```bash
python scripts/backtest_strategy.py
```

All of these scripts now include basic error handling and structured logging. If a required input file is missing
or a model step fails, the script will log a clear error message instead of failing silently.

## Model Overview

The project uses two complementary time series models for TSLA:

- **ARIMA (AutoRegressive Integrated Moving Average)**
	- Linear, interpretable baseline using `pmdarima` for automatic order selection.
	- Works on the (differenced) price series and produces forecasts with 95% confidence intervals.
	- Best suited for capturing broad trend and mean-reverting structure.

- **LSTM (Long Short-Term Memory network)**
	- Deep learning model trained on 60‑day sliding windows of TSLA closing prices.
	- Captures non‑linear dynamics and long‑range temporal dependencies, which are important for a volatile stock like TSLA.
	- Achieved substantially lower forecast error than ARIMA (see `model_comparison.csv` and `discussion.md`).

Script roles:

- `scripts/run_forecasting.py`: compares ARIMA vs. LSTM on a held‑out test period and writes evaluation metrics.
- `scripts/generate_forecasts.py`: uses both models to produce forward‑looking 6‑ and 12‑month forecasts and a narrative trend analysis.
- `scripts/portfolio_optimization.py`: uses historical returns to construct Max Sharpe and Min Volatility portfolios with PyPortfolioOpt.
- `scripts/backtest_strategy.py`: evaluates the recommended portfolio vs. a 60/40 SPY/BND benchmark over 2025–2026.

## Logging and Error Handling

The main forecasting and portfolio scripts use Python's `logging` module and perform basic input validation:

- Log files are written under `outputs/logs/`:
	- `run_forecasting.log`
	- `generate_forecasts.log`
	- `portfolio_optimization.log`
	- `backtest_strategy.log`
- Critical steps such as loading CSVs, training models, and writing outputs are wrapped with error handling.
- If an exception occurs in a script, a stack trace is captured in the corresponding log file; for
	`scripts/run_forecasting.py` it is also written to `forecasting_error.log`.

You can inspect these log files to debug missing data, configuration issues, or runtime errors when reproducing results.

## Results Summary

### Model Performance (Historical Test)
| Model | MAE | RMSE | MAPE (%) |
|-------|-----|------|----------|
| ARIMA | 69.50 | 82.93 | 22.56 |
| **LSTM** | **20.30** | **25.36** | **5.61** |

### Portfolio Backtest (2025-2026)
| Metric | Optimized Portfolio | 60/40 Benchmark |
|--------|---------------------|-----------------|
| Total Return | **21.59%** | 15.07% |
| Sharpe Ratio | 0.605 | **0.893** |
| Max Drawdown | -26.03% | **-11.29%** |

## Task Breakdown

### Task 1 & 2: Data & Modeling ✅
- Extracts TSLA, BND, SPY data (2015-2026)
- Implements ARIMA and LSTM for historical evaluation
- LSTM achieved ~5.6% MAPE, capturing non-linear volatility better than ARIMA

### Task 3: Future Forecasting ✅
- Generates 6 and 12-month ahead forecasts from Jan 2026
- Includes 95% confidence bands for ARIMA predictions
- Outputs trend analysis identifying specific opportunities and risks

### Task 4: Portfolio Optimization ✅
- Uses `PyPortfolioOpt` for Efficient Frontier generation
- Identifies **Max Sharpe Ratio** and **Min Volatility** portfolios
- Provides clear allocation recommendations with metrics

### Task 5: Strategy Backtesting ✅
- Simulates recommended portfolio vs. 60/40 benchmark
- Calculates cumulative returns, Sharpe Ratio, and Max Drawdown
- Documents conclusive assessment of risk-adjusted performance

## Technical Details

- **ARIMA**: Statistical baseline using `pmdarima` for auto-parameter selection.
- **LSTM**: Multi-layer recurrent neural network with 60-day lookback for capturing long-term dependencies.
- **Optimization**: Modern Portfolio Theory (MPT) implementation for optimal capital allocation.

## Dependencies

- yfinance, pandas, numpy, matplotlib, seaborn, statsmodels, scikit-learn, pmdarima, tensorflow, pypfopt


