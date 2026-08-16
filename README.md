# PortfolioRiskAnalyzer

## Project Overview
PortfolioRiskAnalyzer is a financial portfolio analytics dashboard built for portfolio review, risk screening, and diversification analysis. It helps an analyst review position sizing, current value, portfolio performance, wealth concentration, and benchmark-relative returns using real market data from Yahoo Finance where available.

## Problem Statement
Many students and analysts need a simple, transparent tool to evaluate a portfolio with realistic market data. This project is designed to help a B.Tech student explain portfolio math clearly in an interview while staying within an educational and analytical framework.

## Features
- Multi-holding portfolio entry with ticker, quantity, and purchase price
- Portfolio summary KPIs for invested value, current value, P/L, and return
- Holding-level analysis with weights and returns
- Allocation charts and P/L charts
- Historical portfolio performance across common periods
- Risk analysis including annualized volatility, maximum drawdown, and Sharpe ratio
- Stock-level risk table with beta when available
- Correlation heatmap for holdings
- Benchmark comparison against ^NSEI, ^BSESN, or SPY
- Excel export workbook generation
- Error handling for invalid tickers and insufficient data

## Financial Concepts Used
- Portfolio return
- Weighting by current value
- Daily return series
- Annualized volatility
- Maximum drawdown
- Sharpe ratio
- Correlation analysis
- Benchmark normalization to 100

## Tech Stack
- Python 3.11+
- Streamlit
- Pandas
- NumPy
- Plotly
- yfinance
- openpyxl
- pytest

## Architecture
The project is intentionally structured into separate modules for readability:
- app.py: Streamlit dashboard
- services/market_data.py: market-data helper functions
- services/portfolio_metrics.py: portfolio arithmetic
- services/risk_metrics.py: risk calculations
- utils/formatting.py: formatting helpers
- tests/: pytest regression tests

## Project Structure
```text
PortfolioRiskAnalyzer/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── services/
│   ├── market_data.py
│   ├── portfolio_metrics.py
│   └── risk_metrics.py
├── utils/
│   └── formatting.py
├── tests/
│   ├── test_portfolio.py
│   └── test_risk.py
└── .venv/
```

## Installation
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Usage
```powershell
streamlit run app.py
```

## Example Portfolio
```text
RELIANCE.NS | 10 | 2500
TCS.NS | 5 | 3500
INFY.NS | 10 | 1500
```

## Financial Formulas
- Invested Value = Quantity × Purchase Price
- Current Value = Quantity × Current Market Price
- Profit/Loss = Current Value - Invested Value
- Portfolio Return = Total Profit/Loss / Total Invested Value × 100
- Annualized Volatility = Daily return standard deviation × sqrt(252)
- Sharpe Ratio = (Annualized portfolio return - Risk-free rate) / Annualized volatility
- Maximum Drawdown = (Portfolio value / Previous peak) - 1
- Portfolio Weight = Holding current value / Total portfolio current value
- Correlation = Pearson correlation of daily returns

## Data Source
Yahoo Finance is used for historical adjustment and close prices via yfinance. Data availability depends on ticker validity and market data access.

## Limitations
- Data may be unavailable or delayed by market providers.
- No investment advice is provided.
- Historical results are analytical and not predictive.
- A single invalid ticker should not crash the dashboard.

## Testing
```powershell
pytest
```

## Screenshots
Add screenshots here after running the app locally.

## Future Improvements
- Multi-currency support
- More advanced diversification metrics
- Watchlist and scenario analysis
- Improved sector mapping

## Disclaimer
Educational and analytical tool only. This application does not provide investment advice.
