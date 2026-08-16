import numpy as np
import pandas as pd
import pytest

from services.portfolio_metrics import (
    build_holding_table,
    current_value,
    invested_value,
    portfolio_return,
    portfolio_weight,
    profit_loss,
    validate_portfolio_rows,
)


def test_invested_value():
    assert invested_value(10, 1500) == 15000.0


def test_current_portfolio_value():
    assert current_value(10, 2500) == 25000.0


def test_profit_loss():
    assert profit_loss(25000, 20000) == 5000.0


def test_portfolio_return():
    assert portfolio_return(5000, 20000) == 25.0


def test_portfolio_weight():
    assert portfolio_weight(25000, 100000) == 25.0


def test_holding_table_builds_from_valid_rows():
    rows = [{"Ticker": "RELIANCE.NS", "Quantity": 10, "Purchase Price": 2500}]
    prices = {"RELIANCE.NS": 2700.0}
    df = build_holding_table(rows, prices)
    assert len(df) == 1
    assert df["Current Value"].iloc[0] == 27000.0
    assert df["Portfolio Weight"].iloc[0] == 100.0


def test_validate_portfolio_rows_rejects_invalid_input():
    rows = [
        {"Ticker": "RELIANCE.NS", "Quantity": 10, "Purchase Price": 2500},
        {"Ticker": "", "Quantity": 2, "Purchase Price": 100},
        {"Ticker": "TCS.NS", "Quantity": 0, "Purchase Price": 100},
        {"Ticker": "INFY.NS", "Quantity": 5, "Purchase Price": -1},
    ]
    cleaned = validate_portfolio_rows(rows)
    assert len(cleaned) == 1
    assert cleaned[0]["Ticker"] == "RELIANCE.NS"


def test_benchmark_data_with_single_column_dataframe_is_normalized():
    from services.market_data import normalize_price_series

    frame = pd.DataFrame({"Close": [100.0, 101.0, 102.0]})
    series = normalize_price_series(frame, name="^NSEI")
    assert isinstance(series, pd.Series)
    assert series.ndim == 1
    assert list(series.index) == [0, 1, 2]
    assert series.name == "^NSEI"


def test_benchmark_data_with_multiindex_columns_is_handled_safely():
    from services.market_data import normalize_price_series

    columns = pd.MultiIndex.from_tuples([("A", "Close"), ("A", "Volume")])
    frame = pd.DataFrame([[101.0, 10], [102.0, 12]], columns=columns)
    series = normalize_price_series(frame, name="^NSEI")
    assert isinstance(series, pd.Series)
    assert series.ndim == 1
    assert series.shape == (2,)
    assert series.iloc[0] == 101.0


def test_app_get_benchmark_prices_handles_multilevel_yfinance_columns(monkeypatch):
    import pandas as pd

    import app

    frame = pd.DataFrame(
        [[100.0, 2000], [101.0, 2100]],
        columns=pd.MultiIndex.from_tuples(
            [("Adj Close", "^NSEI"), ("Volume", "^NSEI")], names=["Price", "Ticker"]
        ),
        index=pd.date_range("2024-01-01", periods=2, freq="D"),
    )

    monkeypatch.setattr(app.yf, "download", lambda *args, **kwargs: frame)

    series = app.get_benchmark_prices("^NSEI", period="1y")

    assert isinstance(series, pd.Series)
    assert series.ndim == 1
    assert series.iloc[0] == 100.0
    assert series.name == "^NSEI"


def test_get_period_returns_calculates_benchmark_returns_for_1m_3m_6m(monkeypatch):
    import app

    dates = pd.date_range("2024-01-01", periods=180, freq="D")
    portfolio_history = pd.DataFrame(
        {
            "date": dates,
            "portfolio_value": np.linspace(100.0, 150.0, len(dates)),
            "daily_return": [0.0] + [0.01] * (len(dates) - 1),
        }
    )
    portfolio_history["daily_return"] = portfolio_history["portfolio_value"].pct_change().fillna(0.0)
    benchmark_prices = pd.Series(np.linspace(100.0, 140.0, len(dates)), index=dates, name="^NSEI")

    monkeypatch.setattr(app, "get_historical_portfolio_data", lambda rows, period="1y": portfolio_history)
    monkeypatch.setattr(app, "get_benchmark_prices", lambda symbol, period="1y": benchmark_prices)

    result = app.get_period_returns([{"Ticker": "RELIANCE.NS", "Quantity": 1, "Purchase Price": 100}], "^NSEI")

    assert {"1M", "3M", "6M"}.issubset(set(result["Period"]))
    assert result["Benchmark Return"].notna().all()
    assert result["Difference"].notna().all()
    assert np.allclose(result["Difference"], result["Portfolio Return"] - result["Benchmark Return"])


def test_get_period_returns_uses_actual_benchmark_prices_with_trading_day_alignment():
    import app

    dates = pd.to_datetime([
        "2024-01-01",
        "2024-02-01",
        "2024-04-01",
        "2024-05-01",
        "2024-06-30",
    ])
    portfolio_history = pd.DataFrame(
        {
            "date": dates,
            "portfolio_value": [100.0, 110.0, 120.0, 110.0, 140.0],
            "daily_return": [0.0, 0.1, 0.0909090909, -0.0833333333, 0.2727272727],
        }
    )
    portfolio_history["daily_return"] = portfolio_history["portfolio_value"].pct_change().fillna(0.0)

    benchmark_prices = pd.Series(
        [100.0, 110.0, 120.0, 110.0, 140.0],
        index=dates,
        name="^NSEI",
    )

    expected_returns = {
        "1M": 140.0 / 110.0 - 1.0,
        "3M": 140.0 / 120.0 - 1.0,
        "6M": 140.0 / 100.0 - 1.0,
    }

    result = app.get_period_returns(
        [{"Ticker": "RELIANCE.NS", "Quantity": 1, "Purchase Price": 100}],
        "^NSEI",
        portfolio_history=portfolio_history,
        benchmark_prices=benchmark_prices,
    )

    assert {"1M", "3M", "6M"}.issubset(set(result["Period"]))
    for period, expected in expected_returns.items():
        row = result.loc[result["Period"] == period].iloc[0]
        value = float(row["Benchmark Return"])
        assert value == pytest.approx(expected)
        assert value != 0.0
        assert float(row["Difference"]) == pytest.approx(float(row["Portfolio Return"]) - expected)

    assert result["Benchmark Return"].notna().all()
    assert not (result["Benchmark Return"] == 0).any()


def test_benchmark_index_with_datetime64s_dtype_is_normalized_for_period_comparison():
    import app

    dates = pd.to_datetime([
        "2024-01-01",
        "2024-02-01",
        "2024-04-01",
        "2024-05-01",
        "2024-06-30",
    ]).astype("datetime64[s]")
    portfolio_history = pd.DataFrame(
        {
            "date": pd.to_datetime([
                "2024-01-01",
                "2024-02-01",
                "2024-04-01",
                "2024-05-01",
                "2024-06-30",
            ]),
            "portfolio_value": [100.0, 110.0, 120.0, 110.0, 140.0],
            "daily_return": [0.0, 0.1, 0.0909090909, -0.0833333333, 0.2727272727],
        }
    )
    portfolio_history["daily_return"] = portfolio_history["portfolio_value"].pct_change().fillna(0.0)

    benchmark_prices = pd.Series(
        [100.0, 110.0, 120.0, 110.0, 140.0],
        index=pd.DatetimeIndex(dates),
        name="^NSEI",
    )

    result = app.get_period_returns(
        [{"Ticker": "RELIANCE.NS", "Quantity": 1, "Purchase Price": 100}],
        "^NSEI",
        portfolio_history=portfolio_history,
        benchmark_prices=benchmark_prices,
    )

    assert {"1M", "3M", "6M"}.issubset(set(result["Period"]))
    assert result["Benchmark Return"].notna().all()
    assert not (result["Benchmark Return"] == 0).any()
    assert np.allclose(result["Difference"], result["Portfolio Return"] - result["Benchmark Return"])


def test_get_period_returns_handles_missing_benchmark_data(monkeypatch):
    import app

    dates = pd.date_range("2024-01-01", periods=180, freq="D")
    portfolio_history = pd.DataFrame(
        {
            "date": dates,
            "portfolio_value": np.linspace(100.0, 150.0, len(dates)),
            "daily_return": np.linspace(0.0, 0.1, len(dates)),
        }
    )

    monkeypatch.setattr(app, "get_historical_portfolio_data", lambda rows, period="1y": portfolio_history)
    monkeypatch.setattr(app, "get_benchmark_prices", lambda symbol, period="1y": pd.Series(dtype=float, name=symbol))

    result = app.get_period_returns([{"Ticker": "RELIANCE.NS", "Quantity": 1, "Purchase Price": 100}], "^NSEI")

    assert result.empty
    assert list(result.columns) == ["Period", "Portfolio Return", "Benchmark Return", "Difference"]
