#!/usr/bin/env python3
"""
Stock Volatility Analyzer
=========================

Analyzes the risk/volatility of a stock compared to the S&P 500 (SPY).

This tool fetches one year of daily price data, calculates volatility
(standard deviation of returns), and computes Beta to determine how
the stock moves relative to the broader market.

Key Metrics:
    - Volatility: Annualized standard deviation of daily returns
    - Beta: Measures stock movement relative to the market
        > 1.2  = More volatile than market
        < 0.8  = Less volatile than market
        0.8-1.2 = Correlated with market

Usage:
    python stock_volatility.py              # Interactive mode
    python stock_volatility.py AMD          # Analyze single stock
    python stock_volatility.py AMD NVDA AAPL  # Analyze multiple stocks

Examples:
    $ python stock_volatility.py TSLA
    Fetching data for TSLA...
    Fetching data for SPY (S&P 500)...

    ==================================================
    VOLATILITY ANALYSIS: TSLA
    ==================================================
    Stock Annualized Volatility: 55.23%
    S&P 500 Annualized Volatility: 19.24%
    Beta: 1.85
    --------------------------------------------------
    Result: TSLA is **More Volatile** with the broader market.
    ==================================================

Requirements:
    pip install yfinance numpy
"""

import argparse
import logging
import re
import sys
import time

import numpy as np
import yfinance as yf

# Suppress yfinance warnings for cleaner output
logging.getLogger('yfinance').setLevel(logging.CRITICAL)

__version__ = "1.0.0"


class TickerError(Exception):
    """Custom exception for ticker-related errors."""
    pass


class NetworkError(Exception):
    """Custom exception for network-related errors."""
    pass


def validate_ticker(ticker: str) -> str:
    """
    Validate and clean ticker symbol.
    Returns cleaned ticker or raises TickerError.
    """
    if not ticker:
        raise TickerError("No ticker symbol entered. Please provide a symbol like 'AMD' or 'AAPL'.")

    ticker = ticker.strip().upper()

    if len(ticker) > 10:
        raise TickerError(f"Ticker '{ticker}' is too long. Ticker symbols are typically 1-5 characters.")

    if not re.match(r'^[A-Z][A-Z0-9.\-]*$', ticker):
        raise TickerError(
            f"Invalid ticker format: '{ticker}'. "
            "Tickers should start with a letter and contain only letters, numbers, dots, or hyphens."
        )

    return ticker


def fetch_daily_returns(ticker: str, period: str = "1y", max_retries: int = 3) -> np.ndarray:
    """
    Fetch historical data and calculate daily returns.
    Includes retry logic for transient network failures.
    """
    last_error = None

    for attempt in range(max_retries):
        try:
            stock = yf.Ticker(ticker)
            hist = stock.history(period=period)

            if hist.empty:
                raise TickerError(
                    f"No data found for '{ticker}'. "
                    "Please check the ticker symbol is correct and the stock is actively traded."
                )

            if len(hist) < 20:
                raise TickerError(
                    f"Insufficient data for '{ticker}' (only {len(hist)} days). "
                    "The stock may be newly listed or have limited trading history."
                )

            daily_returns = hist['Close'].pct_change().dropna()
            return daily_returns.values

        except TickerError:
            raise
        except Exception as e:
            last_error = e
            error_str = str(e).lower()

            if any(term in error_str for term in ['connection', 'timeout', 'network', 'ssl', 'socket']):
                if attempt < max_retries - 1:
                    wait_time = 2 ** attempt
                    print(f"  Network issue, retrying in {wait_time}s... (attempt {attempt + 2}/{max_retries})")
                    time.sleep(wait_time)
                    continue
                raise NetworkError(
                    "Unable to connect to Yahoo Finance. Please check your internet connection and try again."
                )

            if '429' in error_str or 'rate' in error_str:
                if attempt < max_retries - 1:
                    wait_time = 5 * (attempt + 1)
                    print(f"  Rate limited, waiting {wait_time}s... (attempt {attempt + 2}/{max_retries})")
                    time.sleep(wait_time)
                    continue
                raise NetworkError("Too many requests. Please wait a moment and try again.")

            if '404' in error_str or 'not found' in error_str:
                raise TickerError(
                    f"Ticker '{ticker}' not found. Please verify the symbol is correct."
                )

            raise

    raise NetworkError(f"Failed after {max_retries} attempts: {last_error}")


def calculate_volatility(returns: np.ndarray) -> float:
    """Calculate annualized volatility (standard deviation of returns)."""
    return np.std(returns) * np.sqrt(252)


def calculate_beta(stock_returns: np.ndarray, market_returns: np.ndarray) -> float:
    """Calculate beta: covariance(stock, market) / variance(market)."""
    covariance = np.cov(stock_returns, market_returns)[0, 1]
    market_variance = np.var(market_returns)

    if market_variance == 0:
        raise ValueError("Market variance is zero, cannot calculate beta.")

    return covariance / market_variance


def analyze_stock(ticker: str) -> dict:
    """Analyze a stock's volatility relative to the market (SPY)."""
    ticker = validate_ticker(ticker)

    print(f"Fetching data for {ticker}...")
    stock_returns = fetch_daily_returns(ticker)

    print("Fetching data for SPY (S&P 500)...")
    market_returns = fetch_daily_returns("SPY")

    # Align arrays to the same length
    min_len = min(len(stock_returns), len(market_returns))
    stock_returns = stock_returns[-min_len:]
    market_returns = market_returns[-min_len:]

    stock_volatility = calculate_volatility(stock_returns)
    market_volatility = calculate_volatility(market_returns)
    beta = calculate_beta(stock_returns, market_returns)

    if beta > 1.2:
        classification = "More Volatile"
    elif beta < 0.8:
        classification = "Less Volatile"
    else:
        classification = "Correlated"

    return {
        "ticker": ticker,
        "stock_volatility": stock_volatility,
        "market_volatility": market_volatility,
        "beta": beta,
        "classification": classification
    }


def display_results(results: dict) -> None:
    """Display analysis results in a formatted table."""
    print("\n" + "=" * 50)
    print(f"VOLATILITY ANALYSIS: {results['ticker']}")
    print("=" * 50)
    print(f"Stock Annualized Volatility: {results['stock_volatility']:.2%}")
    print(f"S&P 500 Annualized Volatility: {results['market_volatility']:.2%}")
    print(f"Beta: {results['beta']:.2f}")
    print("-" * 50)
    print(f"Result: {results['ticker']} is **{results['classification']}** with the broader market.")
    print("=" * 50)


def run_interactive():
    """Run in interactive mode, prompting for tickers."""
    print("Stock Volatility Analyzer v" + __version__)
    print("Compare any stock's volatility to the S&P 500")
    print("-" * 45)

    while True:
        try:
            ticker = input("\nEnter ticker (e.g., AMD) or 'quit' to exit: ").strip()

            if ticker.lower() in ('quit', 'exit', 'q'):
                print("Goodbye!")
                break

            results = analyze_stock(ticker)
            display_results(results)

        except TickerError as e:
            print(f"\n[Ticker Error] {e}")
        except NetworkError as e:
            print(f"\n[Network Error] {e}")
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"\n[Unexpected Error] {e}")
            print("Please try again or report this issue if it persists.")


def run_batch(tickers: list) -> int:
    """
    Analyze multiple tickers from command line.
    Returns exit code (0 = all success, 1 = some failures).
    """
    failures = 0

    for ticker in tickers:
        try:
            results = analyze_stock(ticker)
            display_results(results)
        except (TickerError, NetworkError) as e:
            print(f"\n[Error] {ticker}: {e}")
            failures += 1
        except Exception as e:
            print(f"\n[Unexpected Error] {ticker}: {e}")
            failures += 1

    return 1 if failures > 0 else 0


def main():
    """Main entry point with argument parsing."""
    parser = argparse.ArgumentParser(
        prog="stock_volatility",
        description="Analyze stock volatility relative to the S&P 500 (SPY).",
        epilog="""
Examples:
  %(prog)s              Interactive mode - enter tickers one by one
  %(prog)s AMD          Analyze AMD
  %(prog)s AAPL MSFT    Analyze multiple stocks

Beta Interpretation:
  > 1.2   More Volatile   Stock swings more than the market
  < 0.8   Less Volatile   Stock is more stable than the market
  0.8-1.2 Correlated      Stock moves similarly to the market
        """,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument(
        "tickers",
        nargs="*",
        metavar="TICKER",
        help="Stock ticker symbol(s) to analyze (e.g., AMD, AAPL, TSLA)"
    )

    parser.add_argument(
        "-v", "--version",
        action="version",
        version=f"%(prog)s {__version__}"
    )

    args = parser.parse_args()

    if args.tickers:
        sys.exit(run_batch(args.tickers))
    else:
        run_interactive()


if __name__ == "__main__":
    main()
