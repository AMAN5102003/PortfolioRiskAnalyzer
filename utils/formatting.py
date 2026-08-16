from __future__ import annotations

import pandas as pd


def format_currency(value) -> str:
    if value is None or pd.isna(value):
        return "N/A"
    return f"₹{value:,.2f}"


def format_pct(value) -> str:
    if value is None or pd.isna(value):
        return "N/A"
    return f"{value:.2f}%"


def format_decimal(value) -> str:
    if value is None or pd.isna(value):
        return "N/A"
    return f"{value:.4f}"
