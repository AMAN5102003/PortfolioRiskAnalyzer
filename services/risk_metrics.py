from __future__ import annotations

import numpy as np
import pandas as pd


def annualized_volatility(daily_returns: pd.Series | list[float] | np.ndarray | None) -> float:
    if daily_returns is None:
        return 0.0

    series = pd.Series(daily_returns).dropna()
    if series.empty or len(series) < 2:
        return 0.0

    volatility = series.std(ddof=1)
    if np.isnan(volatility):
        return 0.0
    return float(volatility * np.sqrt(252))


def max_drawdown(values: pd.Series | list[float] | np.ndarray | None) -> float:
    if values is None:
        return 0.0

    series = pd.Series(values).dropna()
    if series.empty:
        return 0.0

    running_peak = series.cummax()
    drawdown = (series / running_peak) - 1.0
    return float(drawdown.min()) if not drawdown.empty else 0.0


def sharpe_ratio(annualized_return: float, annualized_volatility_value: float, risk_free_rate: float = 0.06) -> float:
    if annualized_volatility_value in (None, 0) or pd.isna(annualized_volatility_value):
        return 0.0
    return float((annualized_return - risk_free_rate) / annualized_volatility_value)


def compute_annualized_return(daily_returns: pd.Series | list[float] | np.ndarray | None) -> float:
    if daily_returns is None:
        return 0.0

    series = pd.Series(daily_returns).dropna()
    if series.empty:
        return 0.0

    cumulative = (1.0 + series).prod()
    if cumulative <= 0 or len(series) == 0:
        return 0.0

    years = len(series) / 252.0
    if years <= 0:
        return 0.0

    return float(cumulative ** (1.0 / years) - 1.0)


def calculate_correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()

    corr = df.corr().fillna(0.0)
    return corr
