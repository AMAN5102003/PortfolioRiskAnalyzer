from __future__ import annotations

import numpy as np
import pandas as pd


def invested_value(quantity: float, purchase_price: float) -> float:
    if quantity is None or purchase_price is None:
        return 0.0
    return float(quantity) * float(purchase_price)


def current_value(quantity: float, current_price: float | None) -> float:
    if current_price is None or np.isnan(current_price):
        return 0.0
    return float(quantity) * float(current_price)


def profit_loss(current_value_amount: float, invested_value_amount: float) -> float:
    return float(current_value_amount) - float(invested_value_amount)


def portfolio_return(total_profit_loss: float, total_invested: float) -> float:
    if total_invested in (None, 0) or pd.isna(total_invested) or total_invested == 0:
        return 0.0
    return float(total_profit_loss) / float(total_invested) * 100.0


def portfolio_weight(holding_value: float, total_portfolio_value: float) -> float:
    if total_portfolio_value in (None, 0) or pd.isna(total_portfolio_value) or total_portfolio_value == 0:
        return 0.0
    return float(holding_value) / float(total_portfolio_value) * 100.0


def validate_portfolio_rows(rows: list[dict]) -> list[dict]:
    cleaned: list[dict] = []
    for row in rows or []:
        if row is None:
            continue
        ticker = str(row.get("Ticker", "")).strip()
        quantity = row.get("Quantity")
        purchase_price = row.get("Purchase Price")

        if not ticker:
            continue

        try:
            quantity = float(quantity)
            purchase_price = float(purchase_price)
        except (TypeError, ValueError):
            continue

        if quantity <= 0 or purchase_price <= 0:
            continue

        cleaned.append(
            {
                "Ticker": ticker.upper(),
                "Quantity": quantity,
                "Purchase Price": purchase_price,
            }
        )

    if not cleaned:
        return []

    merged: dict[str, dict] = {}
    for item in cleaned:
        ticker = item["Ticker"]
        if ticker not in merged:
            merged[ticker] = {"Ticker": ticker, "Quantity": 0.0, "Purchase Price": 0.0}

        merged[ticker]["Quantity"] += float(item["Quantity"])
        merged[ticker]["Purchase Price"] = (
            (merged[ticker]["Purchase Price"] * (merged[ticker]["Quantity"] - float(item["Quantity"]))
             + float(item["Purchase Price"]) * float(item["Quantity"]))
            / merged[ticker]["Quantity"]
            if merged[ticker]["Quantity"] > 0
            else float(item["Purchase Price"])
        )

    return [{"Ticker": v["Ticker"], "Quantity": v["Quantity"], "Purchase Price": v["Purchase Price"]} for v in merged.values()]


def build_holding_table(portfolio_rows: list[dict], current_prices: dict[str, float | None]) -> pd.DataFrame:
    if not portfolio_rows:
        return pd.DataFrame(columns=["Ticker", "Quantity", "Purchase Price", "Current Price", "Invested Value", "Current Value", "Profit/Loss", "Return %", "Portfolio Weight"])

    records = []
    total_current_value = 0.0
    for row in portfolio_rows:
        ticker = row["Ticker"]
        quantity = float(row["Quantity"])
        purchase_price = float(row["Purchase Price"])
        current_price = current_prices.get(ticker)
        if current_price is None or pd.isna(current_price):
            current_price = np.nan
        invested = invested_value(quantity, purchase_price)
        current = current_value(quantity, current_price)
        total_current_value += current
        records.append({
            "Ticker": ticker,
            "Quantity": quantity,
            "Purchase Price": purchase_price,
            "Current Price": current_price,
            "Invested Value": invested,
            "Current Value": current,
            "Profit/Loss": profit_loss(current, invested),
            "Return %": (profit_loss(current, invested) / invested * 100.0) if invested else 0.0,
            "Portfolio Weight": 0.0,
        })

    for record in records:
        record["Portfolio Weight"] = portfolio_weight(record["Current Value"], total_current_value) if total_current_value else 0.0

    return pd.DataFrame(records)
