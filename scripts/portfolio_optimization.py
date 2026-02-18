"""
Portfolio Optimization using PyPortfolioOpt

This script performs portfolio optimization for TSLA, BND, and SPY using Modern Portfolio Theory.
Generates the Efficient Frontier and identifies Max Sharpe and Min Volatility portfolios.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json
from pypfopt import EfficientFrontier, risk_models, expected_returns
from pypfopt import plotting
import warnings
import logging
import os

warnings.filterwarnings('ignore')

# Set random seed for reproducibility
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)


LOG_DIR = "outputs/logs"
os.makedirs(LOG_DIR, exist_ok=True)

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
if not logger.handlers:
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    file_handler = logging.FileHandler(os.path.join(LOG_DIR, "portfolio_optimization.log"))
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)

def load_portfolio_data():
    """Load historical data for all three assets."""
    logger.info("Loading portfolio data...")
    
    assets = {}
    for ticker in ['TSLA', 'BND', 'SPY']:
        file_path = f'data/processed/{ticker}_processed.csv'
        if not os.path.exists(file_path):
            logger.error("Data file not found for %s at %s", ticker, file_path)
            raise FileNotFoundError(f"Data file not found for {ticker} at: {file_path}")

        try:
            df = pd.read_csv(file_path, index_col=0, parse_dates=True)
        except Exception:
            logger.exception("Failed to read data for %s from %s", ticker, file_path)
            raise
        assets[ticker] = df['Close']
    
    # Combine into single DataFrame
    prices = pd.DataFrame(assets)
    prices = prices.dropna()
    
    logger.info("Data range: %s to %s", prices.index.min(), prices.index.max())
    logger.info("Number of observations: %d", len(prices))
    
    return prices

def calculate_expected_returns_and_cov(prices):
    """Calculate expected returns and covariance matrix."""
    logger.info("Calculating expected returns and covariance matrix...")
    
    # Method 1: Mean historical returns
    mu = expected_returns.mean_historical_return(prices, frequency=252)
    logger.info("Expected Annual Returns:")
    for ticker, ret in mu.items():
        logger.info("  %s: %.2f%%", ticker, ret * 100)
    
    # Covariance matrix
    S = risk_models.sample_cov(prices, frequency=252)
    logger.info("Covariance matrix computed")
    
    return mu, S

def optimize_max_sharpe(mu, S):
    """Find the Maximum Sharpe Ratio portfolio."""
    logger.info("%s", "=" * 60)
    logger.info("Optimizing for Maximum Sharpe Ratio...")
    logger.info("%s", "=" * 60)
    
    ef = EfficientFrontier(mu, S)
    weights = ef.max_sharpe(risk_free_rate=0.04)  # Assuming 4% risk-free rate
    cleaned_weights = ef.clean_weights()
    
    performance = ef.portfolio_performance(risk_free_rate=0.04)
    expected_return, volatility, sharpe_ratio = performance
    
    logger.info("Max Sharpe Ratio Portfolio:")
    logger.info("  Expected Return: %.2f%%", expected_return * 100)
    logger.info("  Volatility (Risk): %.2f%%", volatility * 100)
    logger.info("  Sharpe Ratio: %.3f", sharpe_ratio)
    logger.info("  Asset Allocation:")
    for ticker, weight in cleaned_weights.items():
        if weight > 0.001:  # Only show allocations > 0.1%
            logger.info("    %s: %.2f%%", ticker, weight * 100)
    
    portfolio_data = {
        'weights': cleaned_weights,
        'expected_return': expected_return,
        'volatility': volatility,
        'sharpe_ratio': sharpe_ratio,
        'type': 'Max Sharpe Ratio'
    }
    
    return portfolio_data

def optimize_min_volatility(mu, S):
    """Find the Minimum Volatility portfolio."""
    logger.info("%s", "=" * 60)
    logger.info("Optimizing for Minimum Volatility...")
    logger.info("%s", "=" * 60)
    
    ef = EfficientFrontier(mu, S)
    weights = ef.min_volatility()
    cleaned_weights = ef.clean_weights()
    
    performance = ef.portfolio_performance(risk_free_rate=0.04)
    expected_return, volatility, sharpe_ratio = performance
    
    logger.info("Min Volatility Portfolio:")
    logger.info("  Expected Return: %.2f%%", expected_return * 100)
    logger.info("  Volatility (Risk): %.2f%%", volatility * 100)
    logger.info("  Sharpe Ratio: %.3f", sharpe_ratio)
    logger.info("  Asset Allocation:")
    for ticker, weight in cleaned_weights.items():
        if weight > 0.001:
            logger.info("    %s: %.2f%%", ticker, weight * 100)
    
    portfolio_data = {
        'weights': cleaned_weights,
        'expected_return': expected_return,
        'volatility': volatility,
        'sharpe_ratio': sharpe_ratio,
        'type': 'Minimum Volatility'
    }
    
    return portfolio_data

def plot_efficient_frontier(mu, S, max_sharpe_portfolio, min_vol_portfolio):
    """Plot the Efficient Frontier with marked portfolios."""
    logger.info("Generating Efficient Frontier plot...")
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Generate efficient frontier points
    ef = EfficientFrontier(mu, S)
    ax = plotting.plot_efficient_frontier(ef, ax=ax, show_assets=True)
    
    # Mark Max Sharpe portfolio
    max_sharpe_ret = max_sharpe_portfolio['expected_return']
    max_sharpe_vol = max_sharpe_portfolio['volatility']
    ax.scatter(max_sharpe_vol, max_sharpe_ret, marker='*', s=500, c='gold', 
               edgecolors='black', linewidths=2, label='Max Sharpe Ratio', zorder=5)
    
    # Mark Min Volatility portfolio
    min_vol_ret = min_vol_portfolio['expected_return']
    min_vol_vol = min_vol_portfolio['volatility']
    ax.scatter(min_vol_vol, min_vol_ret, marker='D', s=300, c='limegreen', 
               edgecolors='black', linewidths=2, label='Min Volatility', zorder=5)
    
    # Add annotations
    ax.annotate(f'Max Sharpe\nSR={max_sharpe_portfolio["sharpe_ratio"]:.2f}', 
                xy=(max_sharpe_vol, max_sharpe_ret), 
                xytext=(max_sharpe_vol+0.02, max_sharpe_ret+0.02),
                fontsize=10, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7),
                arrowprops=dict(arrowstyle='->', lw=1.5))
    
    ax.annotate(f'Min Vol\nRisk={min_vol_portfolio["volatility"]*100:.1f}%', 
                xy=(min_vol_vol, min_vol_ret), 
                xytext=(min_vol_vol-0.05, min_vol_ret-0.02),
                fontsize=10, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='lightgreen', alpha=0.7),
                arrowprops=dict(arrowstyle='->', lw=1.5))
    
    ax.set_title('Efficient Frontier - TSLA, BND, SPY Portfolio', fontsize=16, fontweight='bold', pad=20)
    ax.set_xlabel('Volatility (Risk)', fontsize=13)
    ax.set_ylabel('Expected Return', fontsize=13)
    ax.legend(fontsize=11, loc='lower right')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    output_path = 'outputs/portfolio/efficient_frontier.png'
    try:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        logger.info("Saved Efficient Frontier plot to %s", output_path)
    except Exception:
        logger.exception("Failed to save Efficient Frontier plot to %s", output_path)
        raise
    plt.close()

def generate_recommendation(max_sharpe_portfolio, min_vol_portfolio, mu):
    """Generate final portfolio recommendation."""
    logger.info("%s", "=" * 60)
    logger.info("Generating Portfolio Recommendation...")
    logger.info("%s", "=" * 60)
    
    # Recommend Max Sharpe for growth-oriented investors
    # But provide context for both
    
    recommendation = {
        'recommended_portfolio': 'Max Sharpe Ratio',
        'rationale': 'Optimizes risk-adjusted returns for growth-oriented investors',
        'allocation': max_sharpe_portfolio['weights'],
        'metrics': {
            'expected_return': max_sharpe_portfolio['expected_return'],
            'volatility': max_sharpe_portfolio['volatility'],
            'sharpe_ratio': max_sharpe_portfolio['sharpe_ratio']
        },
        'alternative': {
            'name': 'Min Volatility',
            'allocation': min_vol_portfolio['weights'],
            'metrics': {
                'expected_return': min_vol_portfolio['expected_return'],
                'volatility': min_vol_portfolio['volatility'],
                'sharpe_ratio': min_vol_portfolio['sharpe_ratio']
            }
        },
        'individual_returns': {ticker: float(ret) for ticker, ret in mu.items()}
    }
    
    logger.info("RECOMMENDED: Max Sharpe Ratio Portfolio")
    logger.info("Allocation:")
    for ticker, weight in max_sharpe_portfolio['weights'].items():
        if weight > 0.001:
                logger.info("  %s: %.2f%%", ticker, weight * 100)

            logger.info("Expected Performance:")
            logger.info("  Annual Return: %.2f%%", max_sharpe_portfolio['expected_return'] * 100)
            logger.info("  Annual Volatility: %.2f%%", max_sharpe_portfolio['volatility'] * 100)
            logger.info("  Sharpe Ratio: %.3f", max_sharpe_portfolio['sharpe_ratio'])

            logger.info("Alternative: Min Volatility Portfolio (for conservative investors)")
            logger.info("Allocation:")
    for ticker, weight in min_vol_portfolio['weights'].items():
        if weight > 0.001:
                logger.info("  %s: %.2f%%", ticker, weight * 100)

            logger.info("Expected Performance:")
            logger.info("  Annual Return: %.2f%%", min_vol_portfolio['expected_return'] * 100)
            logger.info("  Annual Volatility: %.2f%%", min_vol_portfolio['volatility'] * 100)
            logger.info("  Sharpe Ratio: %.3f", min_vol_portfolio['sharpe_ratio'])
    
    return recommendation

def save_portfolio_outputs(max_sharpe, min_vol, recommendation):
    """Save portfolio outputs to JSON files."""
    logger.info("Saving portfolio outputs...")
    
    # Convert numpy types to native Python types for JSON serialization
    def convert_to_serializable(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {key: convert_to_serializable(value) for key, value in obj.items()}
        else:
            return obj
    
    max_sharpe = convert_to_serializable(max_sharpe)
    min_vol = convert_to_serializable(min_vol)
    recommendation = convert_to_serializable(recommendation)
    
    with open('outputs/portfolio/max_sharpe_portfolio.json', 'w') as f:
        json.dump(max_sharpe, f, indent=2)
    logger.info("  - outputs/portfolio/max_sharpe_portfolio.json")

    with open('outputs/portfolio/min_volatility_portfolio.json', 'w') as f:
        json.dump(min_vol, f, indent=2)
    logger.info("  - outputs/portfolio/min_volatility_portfolio.json")

    with open('outputs/portfolio/recommended_portfolio.json', 'w') as f:
        json.dump(recommendation, f, indent=2)
    logger.info("  - outputs/portfolio/recommended_portfolio.json")

def main():
    """Main execution function."""
    logger.info("%s", "=" * 60)
    logger.info("Portfolio Optimization - TSLA, BND, SPY")
    logger.info("%s", "=" * 60)

    try:
        prices = load_portfolio_data()
        mu, S = calculate_expected_returns_and_cov(prices)

        max_sharpe_portfolio = optimize_max_sharpe(mu, S)
        min_vol_portfolio = optimize_min_volatility(mu, S)

        plot_efficient_frontier(mu, S, max_sharpe_portfolio, min_vol_portfolio)

        recommendation = generate_recommendation(max_sharpe_portfolio, min_vol_portfolio, mu)

        save_portfolio_outputs(max_sharpe_portfolio, min_vol_portfolio, recommendation)

        logger.info("%s", "=" * 60)
        logger.info("Portfolio Optimization Complete!")
        logger.info("%s", "=" * 60)
        logger.info("Outputs written to outputs/portfolio")
    except Exception:
        logger.exception("Portfolio optimization run failed")
        raise

if __name__ == "__main__":
    main()
