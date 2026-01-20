# Stock Volatility Analyzer

Analyze the risk/volatility of any stock compared to the S&P 500 (SPY).

## What It Does

- Fetches 1 year of daily price data from Yahoo Finance
- Calculates **volatility** (annualized standard deviation of returns)
- Computes **Beta** to measure how the stock moves relative to the market
- Classifies stocks as **More Volatile**, **Less Volatile**, or **Correlated**

## Installation

```bash
pip install yfinance numpy
```

## Usage

**Interactive mode:**
```bash
python stock_volatility.py
```

**Single stock:**
```bash
python stock_volatility.py AMD
```

**Multiple stocks:**
```bash
python stock_volatility.py AMD NVDA AAPL TSLA
```

**Help:**
```bash
python stock_volatility.py --help
```

## Example Output

```
==================================================
VOLATILITY ANALYSIS: TSLA
==================================================
Stock Annualized Volatility: 62.01%
S&P 500 Annualized Volatility: 19.24%
Beta: 2.20
--------------------------------------------------
Result: TSLA is **More Volatile** with the broader market.
==================================================
```

## Beta Interpretation

| Beta | Classification | Meaning |
|------|----------------|---------|
| > 1.2 | More Volatile | Stock swings more than the market |
| < 0.8 | Less Volatile | Stock is more stable than the market |
| 0.8 - 1.2 | Correlated | Stock moves similarly to the market |

## Requirements

- Python 3.7+
- yfinance
- numpy
