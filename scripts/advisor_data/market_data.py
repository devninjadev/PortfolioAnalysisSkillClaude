"""Combine normalized per-asset price series into an aligned return matrix.

Provider-agnostic, but assumes every `prices[symbol]` series is already
USD-denominated -- there is no per-asset currency parameter here. Wolfram
equity/ETF/index envelopes with a non-USD currency are rejected before
reaching this function (see advisor_data_cli.py's `_load_price_series`,
error code `unsupported_asset_currency`); Binance crypto envelopes are
always USD-labeled per this project's USDT-to-USD convention. Non-USD base
currencies are handled with one Wolfram FX series converting USD to the
requested base currency.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd

from . import DataGateError


@dataclass(frozen=True)
class ReturnMatrixResult:
    returns: pd.DataFrame
    normalized_prices: pd.DataFrame
    receipt: dict[str, Any]


def _align_fx(series: pd.Series | None, index: pd.DatetimeIndex, base_currency: str) -> pd.Series:
    if series is None:
        raise DataGateError(
            "fx_history_unavailable",
            f"A USD -> {base_currency} FX history is required for a non-USD base currency.",
            {"base_currency": base_currency},
        )
    fx = pd.to_numeric(series, errors="coerce").sort_index().reindex(index).ffill(limit=3)
    if fx.isna().any() or (fx <= 0).any():
        raise DataGateError(
            "fx_history_unavailable",
            f"USD -> {base_currency} FX history could not be aligned to all asset dates.",
            {"base_currency": base_currency, "missing_fx_rows": int(fx.isna().sum())},
        )
    return fx.astype(float)


def build_return_matrix(
    prices: Mapping[str, pd.Series],
    base_currency: str,
    fx_usd_to_base: pd.Series | None,
    frequency: str = "weekly",
    min_observations: int = 104,
) -> ReturnMatrixResult:
    """Align USD-denominated price series (any provider) and compute simple returns."""

    if not prices:
        raise DataGateError("price_history_unavailable", "No asset prices were supplied.")
    if min_observations < 1:
        raise DataGateError("invalid_min_observations", "Minimum observations must be positive.")

    base = base_currency.strip().upper()
    frame = pd.concat(
        [series.astype(float).rename(symbol) for symbol, series in prices.items()],
        axis=1,
    ).sort_index()
    for symbol in frame.columns:
        non_missing = frame[symbol].dropna()
        if non_missing.empty:
            raise DataGateError("price_history_unavailable", f"No usable prices were supplied for {symbol}.")
        if (non_missing <= 0).any():
            raise DataGateError("invalid_price", f"Non-positive prices were supplied for {symbol}.")

    if base != "USD":
        fx = _align_fx(fx_usd_to_base, frame.index, base)
        converted = frame.mul(fx, axis=0)
    else:
        converted = frame

    if frequency == "weekly":
        sampled = converted.resample("W-FRI").last()
        periods_per_year = 52
    elif frequency == "monthly":
        sampled = converted.resample("ME").last()
        periods_per_year = 12
    elif frequency == "daily":
        sampled = converted
        periods_per_year = 252
    else:
        raise DataGateError("unsupported_frequency", f"Unsupported return frequency: {frequency}")

    sampled = sampled.dropna(how="all")
    returns = sampled.pct_change(fill_method=None).dropna(how="any")
    if not np.isfinite(returns.to_numpy(dtype=float)).all():
        raise DataGateError("non_finite_returns", "Return matrix contains non-finite values.")
    observation_count = int(len(returns.index))
    if observation_count < min_observations:
        raise DataGateError(
            "insufficient_history",
            f"Only {observation_count} common {frequency} returns are available; {min_observations} required.",
            {
                "observation_count": observation_count,
                "min_observations": min_observations,
                "frequency": frequency,
            },
        )

    receipt = {
        "symbols": [str(column) for column in returns.columns],
        "source_currency": "USD",
        "base_currency": base,
        "frequency": frequency,
        "periods_per_year": periods_per_year,
        "observation_count": observation_count,
        "first_return_at": returns.index.min().isoformat(),
        "last_return_at": returns.index.max().isoformat(),
        "source_missing_price_counts": {
            str(column): int(frame[column].isna().sum()) for column in frame.columns
        },
    }
    return ReturnMatrixResult(returns=returns, normalized_prices=sampled, receipt=receipt)


__all__ = ["ReturnMatrixResult", "build_return_matrix"]
