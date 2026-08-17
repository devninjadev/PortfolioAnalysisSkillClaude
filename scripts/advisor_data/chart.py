"""Backtest chart rendering and evaluation-table metrics.

Replaces the original skill's "ChatGPT built-in interactive chart" contract.
A screenshot of the original ChatGPT skill's actual output showed it was
already just a static matplotlib PNG despite the SKILL.md wording, so this is
not a downgrade in fidelity, just an honest name for what it always was.
Rendered PNGs are shown to the user by having Claude Code `Read` the output
file, which displays inline in image-capable Claude Code hosts.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import DataGateError


def render_cumulative_return_chart(
    normalized_prices: pd.DataFrame,
    output_path: Path,
    title: str,
    portfolio_columns: list[str],
    benchmark_columns: list[str],
) -> dict[str, Any]:
    """Plot cumulative return (%), each series normalized to 0% at the shared first date."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if normalized_prices is None or normalized_prices.empty:
        raise DataGateError("price_history_unavailable", "No price history to chart.")
    columns = [*portfolio_columns, *benchmark_columns]
    missing = [column for column in columns if column not in normalized_prices.columns]
    if missing:
        raise DataGateError(
            "evidence_workspace_invalid",
            "Chart columns are missing from the normalized price matrix.",
            {"missing_columns": missing},
        )

    frame = normalized_prices[columns].dropna(how="any")
    if frame.empty or len(frame.index) < 2:
        raise DataGateError(
            "insufficient_history",
            "No common observation window across the portfolio and its benchmarks.",
        )
    cumulative = (frame / frame.iloc[0] - 1.0) * 100.0

    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
    for column in portfolio_columns:
        ax.plot(cumulative.index, cumulative[column], label=column, linewidth=2.2)
    for column in benchmark_columns:
        ax.plot(cumulative.index, cumulative[column], label=column, linewidth=1.2, linestyle="--")
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative return (%)")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()

    resolved_output = Path(output_path)
    resolved_output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(resolved_output)
    plt.close(fig)

    return {
        "chart_renderer": "matplotlib_static_png",
        "output_path": str(resolved_output),
        "start_at": frame.index.min().isoformat(),
        "end_at": frame.index.max().isoformat(),
        "observation_count": int(len(frame.index)),
        "columns": columns,
    }


def compute_evaluation_table(
    returns: pd.DataFrame,
    columns: list[str],
    primary_benchmark: str | None,
    periods_per_year: int,
    risk_free_rate: float | None,
    risk_free_rate_source: str | None,
) -> dict[str, Any]:
    """Cumulative/annualized return, volatility, Sharpe, Sortino, MDD, beta, correlation, alpha."""

    if returns is None or returns.empty:
        raise DataGateError("insufficient_history", "No returns are available for the evaluation table.")
    missing = [column for column in columns if column not in returns.columns]
    if missing:
        raise DataGateError(
            "evidence_workspace_invalid",
            "Evaluation-table columns are missing from the return matrix.",
            {"missing_columns": missing},
        )
    frame = returns[columns].dropna(how="any")
    if frame.empty or len(frame.index) < 2:
        raise DataGateError(
            "insufficient_history",
            "No common return observations across the requested evaluation-table columns.",
        )
    if primary_benchmark is not None and primary_benchmark not in frame.columns:
        raise DataGateError(
            "evidence_workspace_invalid",
            "The primary benchmark is not among the evaluation-table columns.",
            {"primary_benchmark": primary_benchmark},
        )

    period_count = len(frame.index)
    rf_period = risk_free_rate / periods_per_year if risk_free_rate is not None else None

    bench_series = frame[primary_benchmark] if primary_benchmark else None
    bench_annualized_return: float | None = None
    if bench_series is not None:
        bench_cumulative = float((1.0 + bench_series).prod() - 1.0)
        bench_annualized_return = float((1.0 + bench_cumulative) ** (periods_per_year / period_count) - 1.0)

    metrics: dict[str, dict[str, Any]] = {}
    for column in columns:
        series = frame[column]
        cumulative_return = float((1.0 + series).prod() - 1.0)
        annualized_return = float((1.0 + cumulative_return) ** (periods_per_year / period_count) - 1.0)
        annualized_volatility = float(series.std(ddof=1) * np.sqrt(periods_per_year))

        downside = series[series < 0]
        downside_deviation = (
            float(downside.std(ddof=1) * np.sqrt(periods_per_year)) if len(downside) > 1 else None
        )

        sharpe_ratio: float | None = None
        sortino_ratio: float | None = None
        if rf_period is not None and annualized_volatility > 0:
            excess = series - rf_period
            sharpe_ratio = float((excess.mean() * periods_per_year) / annualized_volatility)
        if rf_period is not None and downside_deviation:
            excess = series - rf_period
            sortino_ratio = float((excess.mean() * periods_per_year) / downside_deviation)

        wealth = (1.0 + series).cumprod()
        drawdown = wealth / wealth.cummax() - 1.0
        max_drawdown = float(drawdown.min())

        beta: float | None = None
        correlation: float | None = None
        alpha: float | None = None
        if bench_series is not None and column != primary_benchmark:
            covariance = float(np.cov(series, bench_series, ddof=1)[0, 1])
            bench_variance = float(bench_series.var(ddof=1))
            if bench_variance > 0:
                beta = covariance / bench_variance
            correlation = float(series.corr(bench_series))
            if beta is not None and rf_period is not None and bench_annualized_return is not None and risk_free_rate is not None:
                alpha = float(
                    annualized_return
                    - (risk_free_rate + beta * (bench_annualized_return - risk_free_rate))
                )

        metrics[column] = {
            "cumulative_return": cumulative_return,
            "annualized_return": annualized_return,
            "annualized_volatility": annualized_volatility,
            "sharpe_ratio": sharpe_ratio,
            "sortino_ratio": sortino_ratio,
            "max_drawdown": max_drawdown,
            "beta_vs_primary_benchmark": beta,
            "correlation_vs_primary_benchmark": correlation,
            "annualized_alpha": alpha,
        }

    return {
        "primary_benchmark": primary_benchmark,
        "risk_free_rate": risk_free_rate,
        "risk_free_rate_source": risk_free_rate_source,
        "periods_per_year": periods_per_year,
        "observation_count": int(period_count),
        "metrics": metrics,
    }


__all__ = ["compute_evaluation_table", "render_cumulative_return_chart"]
