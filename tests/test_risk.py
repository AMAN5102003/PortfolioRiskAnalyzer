import numpy as np
import pandas as pd

from services.risk_metrics import annualized_volatility, compute_annualized_return, max_drawdown, sharpe_ratio


def test_annualized_volatility():
    daily_returns = pd.Series([0.01, -0.02, 0.03, 0.01, -0.01])
    result = annualized_volatility(daily_returns)
    assert result > 0


def test_max_drawdown():
    values = pd.Series([100, 120, 90, 110, 80])
    result = max_drawdown(values)
    assert result < 0


def test_sharpe_ratio():
    result = sharpe_ratio(0.12, 0.20, risk_free_rate=0.06)
    assert result == 0.3


def test_compute_annualized_return():
    ret = pd.Series([0.01, 0.02, -0.01, 0.03, 0.04])
    result = compute_annualized_return(ret)
    assert result > -1.0


def test_correlation_matrix_is_numeric_and_square():
    from services.risk_metrics import calculate_correlation_matrix

    df = pd.DataFrame({
        "A": [1.0, 2.0, 3.0, 4.0],
        "B": [2.0, 1.0, 4.0, 3.0],
    })
    corr = calculate_correlation_matrix(df)
    assert corr.shape == (2, 2)
    assert np.isclose(corr.loc["A", "A"], 1.0)


def test_invalid_input_handling_for_risk_functions():
    assert annualized_volatility([]) == 0.0
    assert max_drawdown(pd.Series(dtype=float)) == 0.0
    assert sharpe_ratio(0.1, 0.0, risk_free_rate=0.06) == 0.0
