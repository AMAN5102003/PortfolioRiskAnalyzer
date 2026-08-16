from __future__ import annotations

from typing import Any

import pandas as pd
import yfinance as yf


def _as_series_from_dataframe(frame: pd.DataFrame, *, name: str | None = None) -> pd.Series:
    """Return a clean 1D Series for price data from a DataFrame.

    yfinance may return a single-column DataFrame or a MultiIndex-column object.
    This helper keeps the index intact and only selects the unambiguous price column.
    """
    if frame is None:
        return pd.Series(dtype=float, name=name)

    if isinstance(frame, pd.Series):
        series = frame.copy()
        if series.ndim != 1:
            raise ValueError(f"Data must be 1-dimensional, got {series.shape} instead")
        return series.rename(name or series.name)

    if not isinstance(frame, pd.DataFrame):
        series = pd.Series(frame)
        if series.ndim != 1:
            raise ValueError(f"Data must be 1-dimensional, got {series.shape} instead")
        return series.rename(name)

    if frame.empty:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([], name="Date"), name=name)

    columns = frame.columns
    working_frame = frame.copy()

    if isinstance(columns, pd.MultiIndex):
        flat_columns = []
        for col in columns:
            if isinstance(col, tuple):
                if len(col) > 1 and str(col[0]).lower() in {
                    "adj close", "close", "high", "low", "open", "volume", "price"
                }:
                    flat_columns.append(col[0])
                else:
                    flat_columns.append(col[-1])
            else:
                flat_columns.append(col)
        working_frame = working_frame.copy()
        working_frame.columns = pd.Index(flat_columns)
        columns = working_frame.columns

    if len(columns) == 1:
        return working_frame.iloc[:, 0].copy().rename(name or str(columns[0]))

    preferred = ["Close", "Adj Close", "close", "adj close"]
    for candidate in preferred:
        if candidate in columns:
            return working_frame[candidate].copy().rename(name or candidate)

    for candidate in columns:
        if str(candidate).lower() in {"close", "adj close", "price", "value"}:
            return working_frame[str(candidate)].copy().rename(name or str(candidate))

    raise ValueError(
        "Benchmark or price data has multiple columns and no unambiguous price column was found."
    )


def normalize_price_series(prices: Any, *, name: str = "Close") -> pd.Series:
    """Normalize whatever yfinance returns into a 1D pandas Series."""
    if prices is None:
        return pd.Series(dtype=float, name=name)

    if isinstance(prices, pd.DataFrame):
        series = _as_series_from_dataframe(prices, name=name)
    elif isinstance(prices, pd.Series):
        series = prices.copy().rename(name)
    else:
        series = pd.Series(prices, name=name)

    if not isinstance(series, pd.Series):
        raise ValueError(f"Expected pandas Series, got {type(series).__name__}")

    if series.ndim != 1:
        raise ValueError(f"Data must be 1-dimensional, got ndarray of shape {series.shape} instead")

    return series


def fetch_ticker_history(ticker: str, period: str = "1y", interval: str = "1d") -> pd.Series:
    """Fetch and normalize a ticker's historical close prices."""
    if not ticker or not str(ticker).strip():
        return pd.Series(dtype=float, name="Close")

    try:
        history = yf.Ticker(str(ticker).strip()).history(period=period, interval=interval, auto_adjust=False, actions=False)
    except Exception:
        return pd.Series(dtype=float, name="Close")

    if history is None or history.empty:
        return pd.Series(dtype=float, name="Close")

    if "Close" in history.columns:
        return normalize_price_series(history["Close"], name="Close")

    return normalize_price_series(history, name="Close")


def fetch_current_price(ticker: str) -> float | None:
    if not ticker or not str(ticker).strip():
        return None

    try:
        quote = yf.Ticker(str(ticker).strip()).fast_info
        if hasattr(quote, "last_price") and quote.last_price is not None:
            return float(quote.last_price)

        info = yf.Ticker(str(ticker).strip()).info
        if info and isinstance(info, dict):
            price = info.get("regularMarketPrice") or info.get("currentPrice") or info.get("previousClose")
            if price is not None:
                return float(price)
    except Exception:
        return None

    try:
        history = yf.Ticker(str(ticker).strip()).history(period="5d", interval="1d", auto_adjust=False, actions=False)
        if history is not None and not history.empty and "Close" in history.columns:
            return float(history["Close"].dropna().iloc[-1])
    except Exception:
        return None

    return None
