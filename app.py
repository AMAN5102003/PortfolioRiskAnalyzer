from __future__ import annotations

import io
from typing import Iterable

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font
from openpyxl.utils import get_column_letter

from services.market_data import fetch_current_price, fetch_ticker_history, normalize_price_series
from services.portfolio_metrics import (
    build_holding_table,
    current_value,
    invested_value,
    portfolio_return,
    portfolio_weight,
    profit_loss,
    validate_portfolio_rows,
)
from services.risk_metrics import annualized_volatility, calculate_correlation_matrix, compute_annualized_return, max_drawdown, sharpe_ratio
from utils.formatting import format_currency, format_pct

st.set_page_config(page_title="PortfolioRiskAnalyzer", page_icon="📊", layout="wide")

DEFAULT_PORTFOLIO = [
    {"Ticker": "RELIANCE.NS", "Quantity": 10, "Purchase Price": 2500},
    {"Ticker": "TCS.NS", "Quantity": 5, "Purchase Price": 3500},
    {"Ticker": "INFY.NS", "Quantity": 10, "Purchase Price": 1500},
]

BENCHMARK_OPTIONS = ["^NSEI", "^BSESN", "SPY"]


@st.cache_data(ttl=3600)
def get_market_prices(tickers: Iterable[str], period: str = "1y", interval: str = "1d") -> dict[str, pd.Series]:
    prices: dict[str, pd.Series] = {}
    for ticker in tickers:
        series = fetch_ticker_history(ticker, period=period, interval=interval)
        if not series.empty:
            prices[ticker] = series
    return prices


def safe_float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def compute_portfolio_metrics(rows: list[dict], current_prices: dict[str, float | None]) -> tuple[pd.DataFrame, dict]:
    filtered_rows = validate_portfolio_rows(rows)
    table = build_holding_table(filtered_rows, current_prices)

    total_invested = float(table["Invested Value"].sum()) if not table.empty else 0.0
    total_current = float(table["Current Value"].sum()) if not table.empty else 0.0
    total_pl = float(table["Profit/Loss"].sum()) if not table.empty else 0.0
    total_return = portfolio_return(total_pl, total_invested)

    summary = {
        "Number of Holdings": int(len(table)),
        "Total Invested Value": total_invested,
        "Current Portfolio Value": total_current,
        "Absolute Profit/Loss": total_pl,
        "Portfolio Return %": total_return,
    }
    return table, summary


def get_historical_portfolio_data(rows: list[dict], period: str = "1y") -> pd.DataFrame:
    filtered_rows = validate_portfolio_rows(rows)
    if not filtered_rows:
        return pd.DataFrame(columns=["date", "portfolio_value", "daily_return", "cumulative_return"]) 

    prices_by_ticker: dict[str, pd.Series] = {}
    for row in filtered_rows:
        ticker = row["Ticker"]
        series = fetch_ticker_history(ticker, period=period, interval="1d")
        if series.empty:
            continue
        prices_by_ticker[ticker] = series

    if not prices_by_ticker:
        return pd.DataFrame(columns=["date", "portfolio_value", "daily_return", "cumulative_return"]) 

    portfolio_value_df = None
    for row in filtered_rows:
        ticker = row["Ticker"]
        if ticker not in prices_by_ticker:
            continue
        qty = float(row["Quantity"])
        series = prices_by_ticker[ticker].copy()
        if isinstance(series.index, pd.MultiIndex):
            series = series.reset_index(drop=True)
        series.name = ticker
        if portfolio_value_df is None:
            portfolio_value_df = pd.DataFrame(index=series.index)
        portfolio_value_df[ticker] = series * qty

    if portfolio_value_df is None or portfolio_value_df.empty:
        return pd.DataFrame(columns=["date", "portfolio_value", "daily_return", "cumulative_return"]) 

    portfolio_value = portfolio_value_df.sum(axis=1)
    daily_return = portfolio_value.pct_change().fillna(0.0)
    cumulative_return = (1 + daily_return).cumprod() - 1
    result = pd.DataFrame({
        "date": portfolio_value.index,
        "portfolio_value": portfolio_value,
        "daily_return": daily_return,
        "cumulative_return": cumulative_return,
    }).dropna(subset=["portfolio_value"]).reset_index(drop=True)
    return result


def get_benchmark_prices(symbol: str, period: str = "1y") -> pd.Series:
    price_data = yf.download(symbol, period=period, interval="1d", auto_adjust=False, progress=False, actions=False)
    if price_data is None or price_data.empty:
        return pd.Series(dtype=float, name=symbol)

    if isinstance(price_data, pd.DataFrame):
        price_data = price_data.copy()
        if isinstance(price_data.columns, pd.MultiIndex):
            flat_columns = []
            for col in price_data.columns:
                if isinstance(col, tuple):
                    flat_columns.append(str(col[0]))
                else:
                    flat_columns.append(str(col))
            price_data.columns = pd.Index(flat_columns)

        series = normalize_price_series(price_data, name=symbol)
        if not isinstance(series.index, pd.DatetimeIndex):
            series.index = pd.to_datetime(series.index)
        return series.sort_index().loc[~series.index.duplicated(keep="last")]

    if isinstance(price_data, pd.Series):
        series = normalize_price_series(price_data, name=symbol)
        if not isinstance(series.index, pd.DatetimeIndex):
            series.index = pd.to_datetime(series.index)
        return series.sort_index().loc[~series.index.duplicated(keep="last")]

    series = pd.Series(price_data, name=symbol)
    if isinstance(series.index, pd.MultiIndex):
        series = series.droplevel(-1, axis=0) if hasattr(series, 'droplevel') else series

    if not isinstance(series, pd.Series):
        raise ValueError(f"Expected benchmark_prices to be a Series, got {type(series).__name__}")

    if series.ndim != 1:
        raise ValueError(f"Data must be 1-dimensional, got ndarray of shape {series.shape} instead")

    if series.empty:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([], name='Date'), name=symbol)

    if not isinstance(series.index, pd.DatetimeIndex):
        series.index = pd.to_datetime(series.index)
    return series.sort_index().loc[~series.index.duplicated(keep="last")]


def build_benchmark_comparison(rows: list[dict], benchmark_symbol: str, period: str = "1y") -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    filtered_rows = validate_portfolio_rows(rows)
    if not filtered_rows:
        return pd.DataFrame(columns=["date", "portfolio_value", "benchmark_value", "portfolio_cumulative_return", "benchmark_cumulative_return"]), pd.DataFrame(), pd.Series(dtype=float), pd.Series(dtype=float)

    portfolio_history = get_historical_portfolio_data(filtered_rows, period=period)
    if portfolio_history.empty:
        return pd.DataFrame(columns=["date", "portfolio_value", "benchmark_value", "portfolio_cumulative_return", "benchmark_cumulative_return"]), pd.DataFrame(), pd.Series(dtype=float), pd.Series(dtype=float)

    benchmark_prices = get_benchmark_prices(benchmark_symbol, period=period)
    if benchmark_prices.empty:
        return pd.DataFrame(columns=["date", "portfolio_value", "benchmark_value", "portfolio_cumulative_return", "benchmark_cumulative_return"]), pd.DataFrame(), pd.Series(dtype=float), pd.Series(dtype=float)

    benchmark_prices = benchmark_prices.sort_index()
    benchmark_prices = normalize_price_series(benchmark_prices, name=benchmark_symbol)
    benchmark_prices = benchmark_prices.loc[~benchmark_prices.index.duplicated(keep='last')]

    portfolio_history = portfolio_history.copy()
    if "date" in portfolio_history.columns:
        portfolio_history["date"] = pd.to_datetime(portfolio_history["date"])
        portfolio_history = portfolio_history.set_index("date")

    benchmark_value = benchmark_prices.reindex(portfolio_history.index)
    benchmark_value = benchmark_value.ffill().bfill().astype(float)
    benchmark_value = pd.Series(benchmark_value, index=portfolio_history.index, name=benchmark_symbol)

    if benchmark_value.ndim != 1:
        raise ValueError(f"Data must be 1-dimensional, got ndarray of shape {benchmark_value.shape} instead")

    benchmark_df = pd.DataFrame({
        "date": benchmark_value.index,
        "benchmark_value": benchmark_value,
    })
    benchmark_df = benchmark_df.set_index("date")

    portfolio_cum = (1 + portfolio_history["daily_return"]).cumprod() - 1
    benchmark_daily = benchmark_value.pct_change().fillna(0.0)
    benchmark_cum = (1 + benchmark_daily).cumprod() - 1

    comparison = pd.DataFrame({
        "portfolio_value": portfolio_history["portfolio_value"],
        "benchmark_value": benchmark_value,
        "portfolio_cumulative_return": portfolio_cum,
        "benchmark_cumulative_return": benchmark_cum,
    }).dropna(subset=["portfolio_value", "benchmark_value"]).reset_index()
    comparison = comparison.rename(columns={"index": "date"})

    portfolio_total_return = ((comparison["portfolio_value"].iloc[-1] / comparison["portfolio_value"].iloc[0]) - 1) if len(comparison) > 1 else 0.0
    benchmark_total_return = ((comparison["benchmark_value"].iloc[-1] / comparison["benchmark_value"].iloc[0]) - 1) if len(comparison) > 1 else 0.0
    relative_performance = portfolio_total_return - benchmark_total_return

    period_summary = pd.DataFrame({
        "metric": ["Portfolio Return", "Benchmark Return", "Relative Performance"],
        "value": [portfolio_total_return, benchmark_total_return, relative_performance],
    })

    return comparison, period_summary, benchmark_value, benchmark_daily


def get_period_returns(rows: list[dict], benchmark_symbol: str, *, portfolio_history: pd.DataFrame | None = None, benchmark_prices: pd.Series | None = None) -> pd.DataFrame:
    periods = {
        "1M": 30,
        "3M": 90,
        "6M": 180,
        "1Y": 365,
    }
    filtered_rows = validate_portfolio_rows(rows)
    if not filtered_rows:
        return pd.DataFrame(columns=["Period", "Portfolio Return", "Benchmark Return", "Difference"])

    if portfolio_history is None:
        portfolio_history = get_historical_portfolio_data(filtered_rows, period="1y")
    if portfolio_history.empty:
        return pd.DataFrame(columns=["Period", "Portfolio Return", "Benchmark Return", "Difference"])

    if benchmark_prices is None:
        benchmark_prices = get_benchmark_prices(benchmark_symbol, period="1y")
    if benchmark_prices.empty:
        return pd.DataFrame(columns=["Period", "Portfolio Return", "Benchmark Return", "Difference"])

    benchmark_prices = normalize_price_series(benchmark_prices, name=benchmark_symbol)
    benchmark_prices = benchmark_prices.sort_index()
    benchmark_prices = benchmark_prices.loc[~benchmark_prices.index.duplicated(keep="last")]
    benchmark_prices = benchmark_prices[~benchmark_prices.isna()]
    benchmark_prices.index = pd.DatetimeIndex(pd.to_datetime(benchmark_prices.index))
    benchmark_prices.index = benchmark_prices.index.as_unit("ns")
    if benchmark_prices.index.tz is not None:
        benchmark_prices.index = benchmark_prices.index.tz_localize(None)

    portfolio_history = portfolio_history.copy()
    if "date" in portfolio_history.columns:
        portfolio_history["date"] = pd.to_datetime(portfolio_history["date"])
        portfolio_history = portfolio_history.set_index("date")
    if not isinstance(portfolio_history.index, pd.DatetimeIndex):
        portfolio_history.index = pd.DatetimeIndex(pd.to_datetime(portfolio_history.index))
    portfolio_history.index = portfolio_history.index.as_unit("ns")
    if portfolio_history.index.tz is not None:
        portfolio_history.index = portfolio_history.index.tz_localize(None)
    portfolio_history = portfolio_history.sort_index()

    rows_out = []
    end_date = pd.Timestamp(pd.to_datetime(portfolio_history.index.max()))
    end_date = end_date.tz_localize(None) if end_date.tzinfo is not None else end_date

    for label, days in periods.items():
        if len(portfolio_history) < 2:
            continue

        start_bound = pd.Timestamp(pd.to_datetime(end_date - pd.Timedelta(days=days)))
        start_bound = start_bound.tz_localize(None) if start_bound.tzinfo is not None else start_bound

        port_window = portfolio_history[portfolio_history.index <= end_date].copy()
        if port_window.empty:
            continue

        port_candidates_before_start = port_window[port_window.index <= start_bound]
        p_start = port_candidates_before_start["portfolio_value"].iloc[-1] if not port_candidates_before_start.empty else port_window["portfolio_value"].iloc[0]
        p_end = port_window["portfolio_value"].iloc[-1]

        if pd.isna(p_start) or pd.isna(p_end) or p_start == 0:
            p_return = np.nan
        else:
            p_return = ((p_end / p_start) - 1)

        benchmark_window = benchmark_prices[benchmark_prices.index <= end_date].copy()
        if benchmark_window.empty:
            b_return = np.nan
        else:
            bench_candidates_before_start = benchmark_window[benchmark_window.index <= start_bound]
            b_start = bench_candidates_before_start.iloc[-1] if not bench_candidates_before_start.empty else benchmark_window.iloc[0]
            b_end = benchmark_window.iloc[-1]
            if pd.isna(b_start) or pd.isna(b_end) or b_start == 0:
                b_return = np.nan
            else:
                b_return = ((b_end / b_start) - 1)

        rows_out.append({
            "Period": label,
            "Portfolio Return": p_return,
            "Benchmark Return": b_return,
            "Difference": (p_return - b_return) if pd.notna(p_return) and pd.notna(b_return) else np.nan,
        })

    return pd.DataFrame(rows_out)


def export_portfolio_excel(holdings_df: pd.DataFrame, summary: dict, historical_df: pd.DataFrame, risk_df: pd.DataFrame, correlation_df: pd.DataFrame, benchmark_df: pd.DataFrame, filename: str = "portfolio_report.xlsx") -> bytes:
    wb = Workbook()
    ws = wb.active
    ws.title = "Portfolio Summary"

    ws.append(["PortfolioRiskAnalyzer", ""])
    ws.append(["Metric", "Value"])
    for key, value in summary.items():
        ws.append([key, value])

    for col in ws.columns:
        max_length = max(len(str(cell.value)) for cell in col)
        ws.column_dimensions[get_column_letter(col[0].column)].width = max(16, min(max_length + 2, 28))

    for cell in ws[1]:
        cell.font = Font(bold=True)
    ws.freeze_panes = "A2"

    ws_holdings = wb.create_sheet("Holdings")
    if not holdings_df.empty:
        ws_holdings.append(list(holdings_df.columns))
        for _, row in holdings_df.iterrows():
            ws_holdings.append(list(row))
    ws_holdings.freeze_panes = "A2"

    ws_hist = wb.create_sheet("Historical Performance")
    if not historical_df.empty:
        ws_hist.append(list(historical_df.columns))
        for _, row in historical_df.iterrows():
            ws_hist.append(list(row))
    ws_hist.freeze_panes = "A2"

    ws_risk = wb.create_sheet("Risk Metrics")
    if not risk_df.empty:
        ws_risk.append(list(risk_df.columns))
        for _, row in risk_df.iterrows():
            ws_risk.append(list(row))
    ws_risk.freeze_panes = "A2"

    ws_corr = wb.create_sheet("Correlation Matrix")
    if not correlation_df.empty:
        ws_corr.append(["Metric", *list(correlation_df.columns)])
        for idx, row in correlation_df.iterrows():
            ws_corr.append([idx, *row.tolist()])
    ws_corr.freeze_panes = "A2"

    ws_bench = wb.create_sheet("Benchmark Comparison")
    if not benchmark_df.empty:
        ws_bench.append(list(benchmark_df.columns))
        for _, row in benchmark_df.iterrows():
            ws_bench.append(list(row))
    ws_bench.freeze_panes = "A2"

    for sheet in wb.worksheets:
        for row in sheet.iter_rows():
            for cell in row:
                cell.alignment = Alignment(horizontal="left", vertical="center")

    buffer = io.BytesIO()
    wb.save(buffer)
    return buffer.getvalue()


# Streamlit UI
st.title("PortfolioRiskAnalyzer")
st.caption("Portfolio Performance, Risk & Diversification Analytics")
st.markdown("Educational and analytical tool only. This application does not provide investment advice.")

with st.sidebar:
    st.header("Portfolio Inputs")
    if "portfolio_rows" not in st.session_state:
        st.session_state.portfolio_rows = [
            {"Ticker": "RELIANCE.NS", "Quantity": 10, "Purchase Price": 2500},
            {"Ticker": "TCS.NS", "Quantity": 5, "Purchase Price": 3500},
            {"Ticker": "INFY.NS", "Quantity": 10, "Purchase Price": 1500},
        ]

    portfolio_rows = st.session_state.portfolio_rows

    if st.button("Add Holding"):
        portfolio_rows.append({"Ticker": "", "Quantity": 1, "Purchase Price": 100})

    if st.button("Reset Example"):
        st.session_state.portfolio_rows = DEFAULT_PORTFOLIO.copy()
        portfolio_rows = st.session_state.portfolio_rows

    st.markdown("### Holdings")
    for i, row in enumerate(portfolio_rows):
        with st.container():
            st.text_input(f"Ticker {i + 1}", key=f"ticker_{i}", value=row.get("Ticker", ""), on_change=lambda idx=i: None)
            st.number_input(f"Quantity {i + 1}", min_value=0.01, key=f"qty_{i}", value=float(row.get("Quantity", 1)))
            st.number_input(f"Purchase Price {i + 1}", min_value=0.01, key=f"price_{i}", value=float(row.get("Purchase Price", 100)))
            if st.button(f"Remove {i + 1}", key=f"remove_{i}"):
                del portfolio_rows[i]
                st.rerun()

    st.session_state.portfolio_rows = [
        {"Ticker": st.session_state.get(f"ticker_{i}", ""), "Quantity": st.session_state.get(f"qty_{i}", 1), "Purchase Price": st.session_state.get(f"price_{i}", 100)}
        for i in range(len(portfolio_rows))
    ]

    benchmark_symbol = st.selectbox("Benchmark", BENCHMARK_OPTIONS, index=0)
    risk_free_rate = st.number_input("Risk-free rate (%)", min_value=0.0, max_value=20.0, value=6.0, step=0.1) / 100.0
    period_choice = st.selectbox("Historical Period", ["1mo", "3mo", "6mo", "1y", "3y", "5y"], index=3)

    period_map = {"1mo": "1mo", "3mo": "3mo", "6mo": "6mo", "1y": "1y", "3y": "3y", "5y": "5y"}
    selected_period = period_map[period_choice]

portfolio_rows = [
    {"Ticker": row["Ticker"], "Quantity": row["Quantity"], "Purchase Price": row["Purchase Price"]}
    for row in st.session_state.portfolio_rows
]

valid_rows = validate_portfolio_rows(portfolio_rows)
if not valid_rows:
    st.warning("Please enter at least one valid holding with a ticker, positive quantity, and positive purchase price.")
    st.stop()

current_prices = {}
for row in valid_rows:
    ticker = row["Ticker"]
    current_prices[ticker] = fetch_current_price(ticker)

holding_df, summary = compute_portfolio_metrics(valid_rows, current_prices)

metrics = {
    "Total Invested Value": summary["Total Invested Value"],
    "Current Portfolio Value": summary["Current Portfolio Value"],
    "Absolute Profit/Loss": summary["Absolute Profit/Loss"],
    "Portfolio Return %": summary["Portfolio Return %"],
    "Number of Holdings": summary["Number of Holdings"],
}

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Invested Value", format_currency(metrics["Total Invested Value"]))
col2.metric("Current Portfolio Value", format_currency(metrics["Current Portfolio Value"]))
col3.metric("Absolute Profit/Loss", format_currency(metrics["Absolute Profit/Loss"]))
col4.metric("Portfolio Return %", format_pct(metrics["Portfolio Return %"]))

st.markdown("### Holdings")
show_df = holding_df.copy()
show_df["Purchase Price"] = show_df["Purchase Price"].map(format_currency)
show_df["Current Price"] = show_df["Current Price"].map(lambda x: format_currency(x) if pd.notna(x) else "N/A")
show_df["Invested Value"] = show_df["Invested Value"].map(format_currency)
show_df["Current Value"] = show_df["Current Value"].map(format_currency)
show_df["Profit/Loss"] = show_df["Profit/Loss"].map(format_currency)
show_df["Return %"] = show_df["Return %"].map(format_pct)
show_df["Portfolio Weight"] = show_df["Portfolio Weight"].map(format_pct)
st.dataframe(show_df, use_container_width=True)

allocation_fig = px.pie(
    holding_df,
    names="Ticker",
    values="Current Value",
    hole=0.45,
    title="Portfolio Allocation by Holding",
)
allocation_fig.update_traces(textinfo="percent+label")
st.plotly_chart(allocation_fig, use_container_width=True)

pl_fig = px.bar(
    holding_df,
    x="Ticker",
    y="Profit/Loss",
    color="Ticker",
    title="Profit/Loss by Holding",
)
st.plotly_chart(pl_fig, use_container_width=True)

portfolio_history = get_historical_portfolio_data(valid_rows, period=selected_period)

st.subheader("Historical Portfolio Performance")
if portfolio_history.empty:
    st.info("Insufficient market data for the selected period. Try a shorter period or check ticker validity.")
else:
    hist_fig = px.line(portfolio_history, x="date", y="portfolio_value", title="Portfolio Value")
    st.plotly_chart(hist_fig, use_container_width=True)

    cum_return_fig = px.line(portfolio_history, x="date", y="cumulative_return", title="Cumulative Portfolio Return")
    st.plotly_chart(cum_return_fig, use_container_width=True)

    daily_return_fig = px.line(portfolio_history, x="date", y="daily_return", title="Daily Portfolio Return")
    st.plotly_chart(daily_return_fig, use_container_width=True)

benchmark_data = build_benchmark_comparison(valid_rows, benchmark_symbol, period=selected_period)
comparison_df = benchmark_data[0]
if comparison_df.empty:
    st.warning("Benchmark data is unavailable for the selected period or insufficient for comparison.")
else:
    benchmark_chart = go.Figure()
    benchmark_chart.add_trace(go.Scatter(x=comparison_df["date"], y=(comparison_df["portfolio_value"] / comparison_df["portfolio_value"].iloc[0] * 100), mode="lines", name="Portfolio"))
    benchmark_chart.add_trace(go.Scatter(x=comparison_df["date"], y=(comparison_df["benchmark_value"] / comparison_df["benchmark_value"].iloc[0] * 100), mode="lines", name=benchmark_symbol))
    benchmark_chart.update_layout(title="Normalized Performance (start = 100)")
    st.plotly_chart(benchmark_chart, use_container_width=True)

    benchmark_summary = pd.DataFrame({
        "Portfolio Return": [((comparison_df["portfolio_value"].iloc[-1] / comparison_df["portfolio_value"].iloc[0]) - 1) if len(comparison_df) > 1 else 0.0],
        "Benchmark Return": [((comparison_df["benchmark_value"].iloc[-1] / comparison_df["benchmark_value"].iloc[0]) - 1) if len(comparison_df) > 1 else 0.0],
        "Relative Performance": [(((comparison_df["portfolio_value"].iloc[-1] / comparison_df["portfolio_value"].iloc[0]) - 1) - ((comparison_df["benchmark_value"].iloc[-1] / comparison_df["benchmark_value"].iloc[0]) - 1)) if len(comparison_df) > 1 else 0.0],
    })
    st.dataframe(benchmark_summary, use_container_width=True)

risk_rows = []
for row in valid_rows:
    ticker = row["Ticker"]
    history = fetch_ticker_history(ticker, period=selected_period, interval="1d")
    if history.empty:
        continue
    daily = history.pct_change().dropna()
    vol = annualized_volatility(daily)
    dd = max_drawdown(history)
    try:
        beta = np.nan
        if benchmark_symbol in BENCHMARK_OPTIONS:
            benchmark_history = fetch_ticker_history(benchmark_symbol, period=selected_period, interval="1d")
            if not benchmark_history.empty:
                bench_daily = benchmark_history.pct_change().dropna()
                merged = pd.concat([daily, bench_daily], axis=1, join="inner")
                if not merged.empty and merged.shape[1] == 2:
                    beta = merged.iloc[:, 0].cov(merged.iloc[:, 1]) / merged.iloc[:, 1].var() if merged.iloc[:, 1].var() else np.nan
    except Exception:
        beta = np.nan
    risk_rows.append({
        "Ticker": ticker,
        "Annualized Volatility": vol,
        "Max Drawdown": dd,
        "Beta": beta,
    })

risk_df = pd.DataFrame(risk_rows)
if not risk_df.empty:
    st.subheader("Stock-Level Risk")
    st.dataframe(risk_df, use_container_width=True)

portfolio_daily = portfolio_history["daily_return"].dropna() if not portfolio_history.empty else pd.Series(dtype=float)
portfolio_annual_return = compute_annualized_return(portfolio_daily)
portfolio_vol = annualized_volatility(portfolio_daily)
port_drawdown = max_drawdown(portfolio_history["portfolio_value"]) if not portfolio_history.empty else 0.0
portfolio_sharpe = sharpe_ratio(portfolio_annual_return, portfolio_vol, risk_free_rate)

st.subheader("Portfolio Risk")
st.write(f"Annualized Volatility: {portfolio_vol:.2%}")
st.write(f"Maximum Drawdown: {port_drawdown:.2%}")
st.write(f"Sharpe Ratio: {portfolio_sharpe:.4f}")
st.caption("These are analytical risk metrics and not investment recommendations.")

corr_df = pd.DataFrame()
if len(valid_rows) > 1:
    series_map = {}
    for row in valid_rows:
        ticker = row["Ticker"]
        hist = fetch_ticker_history(ticker, period=selected_period, interval="1d")
        if hist.empty:
            continue
        series_map[ticker] = hist.pct_change().dropna()
    if series_map:
        corr_df = pd.DataFrame(series_map).corr().fillna(0.0)
        st.subheader("Correlation Matrix")
        fig_corr = px.imshow(corr_df, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
        st.plotly_chart(fig_corr, use_container_width=True)
        st.caption("Correlation close to +1: assets tend to move together. Correlation close to 0: limited linear relationship. Correlation close to -1: assets tend to move in opposite directions. This is analytical context, not proof of diversification quality.")

largest_weight = holding_df["Portfolio Weight"].max() if not holding_df.empty else 0.0
top3_weight = holding_df["Portfolio Weight"].nlargest(3).sum() if not holding_df.empty else 0.0
st.subheader("Diversification Analysis")
st.write(f"Number of holdings: {len(valid_rows)}")
st.write(f"Largest holding weight: {largest_weight:.2f}%")
st.write(f"Top-3 holding weight: {top3_weight:.2f}%")
st.caption(f"Portfolio concentration is relatively high because one holding represents {largest_weight:.2f}% of portfolio value.")

period_table = get_period_returns(valid_rows, benchmark_symbol)
st.subheader("Period Performance")
if period_table.empty:
    st.info("Not enough data to show period returns.")
else:
    st.dataframe(period_table, use_container_width=True)

with st.expander("Methodology"):
    st.markdown("""
    - Portfolio return = (Current Value - Invested Value) / Invested Value × 100
    - Annualized volatility = Daily return standard deviation × sqrt(252)
    - Sharpe ratio = (Annualized portfolio return - Risk-free rate) / Annualized volatility
    - Maximum drawdown = (Current portfolio value / Previous peak) - 1
    - Portfolio weight = Holding current value / Total portfolio current value
    - Correlation = Linear relationship between daily returns of holdings
    - Benchmark comparison = Portfolio cumulative return vs benchmark cumulative return from a normalized start value of 100
    """)

if st.button("Export Excel Report"):
    summary_excel = {
        "Total Invested Value": summary["Total Invested Value"],
        "Current Portfolio Value": summary["Current Portfolio Value"],
        "Absolute Profit/Loss": summary["Absolute Profit/Loss"],
        "Portfolio Return %": summary["Portfolio Return %"],
        "Number of Holdings": summary["Number of Holdings"],
    }
    risk_export = pd.DataFrame({
        "Metric": ["Annualized Volatility", "Maximum Drawdown", "Sharpe Ratio"],
        "Value": [portfolio_vol, port_drawdown, portfolio_sharpe],
    })
    export_data = export_portfolio_excel(
        holding_df,
        summary_excel,
        portfolio_history,
        risk_export,
        corr_df,
        comparison_df,
        "portfolio_risk_report.xlsx",
    )
    st.download_button("Download Excel Report", data=export_data, file_name="portfolio_risk_report.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
