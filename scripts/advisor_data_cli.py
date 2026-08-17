#!/usr/bin/env python3
"""JSON CLI for evidence-first Wolfram/Binance/web-fallback portfolio data workflows.

Every command in this CLI is a pure validator/calculator over evidence JSON
that Claude has already assembled and saved to disk: Wolfram/Treasury
envelopes from MCP tool calls, Binance envelopes from a direct public REST
call, and web-fallback envelopes from WebSearch/WebFetch. See
references/data-contract.md for the exact envelope shapes and validation
rules this CLI enforces.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import pandas as pd

from advisor_data import DataGateError
from advisor_data.binance import normalize_binance_envelope
from advisor_data.bootstrap import DependencyBootstrapError, ensure_runtime_dependencies
from advisor_data.chart import compute_evaluation_table, render_cumulative_return_chart
from advisor_data.market_data import build_return_matrix
from advisor_data.portfolio import build_portfolio_candidates
from advisor_data.treasury import normalize_treasury_envelope
from advisor_data.wolfram import normalize_wolfram_envelope
from advisor_data.wolfram_fx import normalize_wolfram_fx_envelope


def _emit(payload: dict[str, Any], stream: Any) -> None:
    json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
    stream.write("\n")


def _read_json(path: str) -> dict[str, Any]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DataGateError(
            "evidence_workspace_invalid",
            f"JSON evidence could not be read from {path}.",
            {"error_type": exc.__class__.__name__},
        ) from exc
    if not isinstance(payload, dict):
        raise DataGateError(
            "evidence_workspace_invalid",
            f"JSON evidence at {path} must contain an object.",
        )
    return payload


def _symbol_path_pair(value: str) -> tuple[str, str]:
    if "=" not in value:
        raise argparse.ArgumentTypeError(f"expected SYMBOL=path, got {value!r}")
    symbol, path = value.split("=", 1)
    symbol, path = symbol.strip(), path.strip()
    if not symbol or not path:
        raise argparse.ArgumentTypeError(f"expected SYMBOL=path, got {value!r}")
    return symbol, path


def _symbol_weight_pair(value: str) -> tuple[str, float]:
    if "=" not in value:
        raise argparse.ArgumentTypeError(f"expected SYMBOL=weight, got {value!r}")
    symbol, raw_weight = value.split("=", 1)
    symbol = symbol.strip()
    try:
        weight = float(raw_weight.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected SYMBOL=weight, got {value!r}") from exc
    if not symbol:
        raise argparse.ArgumentTypeError(f"expected SYMBOL=weight, got {value!r}")
    return symbol, weight


def _load_price_series(
    equity_inputs: Sequence[tuple[str, str]],
    crypto_inputs: Sequence[tuple[str, str]],
    *,
    start: str,
    end: str | None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    prices: dict[str, Any] = {}
    receipts: dict[str, dict[str, Any]] = {}
    for symbol, path in equity_inputs:
        history = normalize_wolfram_envelope(_read_json(path), start=start, end=end)
        if history.currency.upper() != "USD":
            # market_data.py::build_return_matrix has no per-asset currency
            # parameter -- it assumes every price series is already USD.
            # Wolfram can return a non-USD price (e.g. KRW, EUR); accepting
            # one here would silently compute a wrong return, not just an
            # incomplete one. Fail closed instead of guessing a conversion.
            raise DataGateError(
                "unsupported_asset_currency",
                f"{symbol} priced in {history.currency}, not USD; this skill "
                "does not yet convert non-USD equity/ETF/index prices.",
                {"symbol": symbol, "currency": history.currency},
            )
        prices[symbol] = history.series
        receipts[symbol] = history.receipt
    for symbol, path in crypto_inputs:
        history = normalize_binance_envelope(_read_json(path), start=start, end=end)
        prices[symbol] = history.series
        receipts[symbol] = history.receipt
    return prices, receipts


def _load_fx_series(
    fx_path: str | None, base_currency: str, *, start: str, end: str | None
) -> tuple[Any, dict[str, Any] | None]:
    base = base_currency.strip().upper()
    if base == "USD":
        return None, None
    if not fx_path:
        raise DataGateError(
            "fx_history_unavailable",
            f"--fx is required when --base-currency is not USD (got {base}).",
        )
    history = normalize_wolfram_fx_envelope(_read_json(fx_path), start=start, end=end)
    return history.series, history.receipt


_INSTRUMENT_CLASSES = {"equity", "etf", "index", "fx", "treasury", "cryptocurrency", "ambiguous"}
_CLASSIFICATION_CONFIDENCE = {"high", "medium", "low"}


def _validate_classification(payload: dict[str, Any]) -> dict[str, Any]:
    instrument_class = payload.get("instrument_class")
    if instrument_class not in _INSTRUMENT_CLASSES:
        raise DataGateError(
            "classification_schema_error",
            f"instrument_class must be one of {sorted(_INSTRUMENT_CLASSES)}.",
            {"instrument_class": instrument_class},
        )
    if not str(payload.get("user_label") or "").strip():
        raise DataGateError(
            "classification_schema_error",
            "user_label must be the non-empty text the user actually asked about.",
        )
    confidence = payload.get("confidence")
    if confidence not in _CLASSIFICATION_CONFIDENCE:
        raise DataGateError(
            "classification_schema_error",
            f"confidence must be one of {sorted(_CLASSIFICATION_CONFIDENCE)}.",
            {"confidence": confidence},
        )
    if instrument_class == "ambiguous" and not str(payload.get("ambiguity_reason") or "").strip():
        raise DataGateError(
            "classification_schema_error",
            "ambiguous classifications must state ambiguity_reason.",
        )
    if instrument_class != "ambiguous" and not str(payload.get("provider_query_description") or "").strip():
        raise DataGateError(
            "classification_schema_error",
            "Non-ambiguous classifications must state provider_query_description "
            "(what will actually be asked of the provider).",
        )
    return payload


_CONFIDENCE_TIERS = {"discovery_only", "publisher_verified", "primary_verified"}
_REPORTED_OR_CALCULATED = {"reported", "calculated"}


def _validate_retrieved_at(item: Mapping[str, Any], items_key: str, position: int) -> None:
    raw = item.get("retrieved_at")
    try:
        timestamp = pd.Timestamp(raw)
        if pd.isna(timestamp):
            raise ValueError("NaT")
    except Exception as exc:
        raise DataGateError(
            "web_fallback_schema_error",
            f"{items_key}[{position}].retrieved_at must be a valid timestamp.",
            {"value": raw, "error_type": exc.__class__.__name__},
        ) from exc


def _validate_web_fallback_items(
    payload: dict[str, Any], items_key: str, *, require_fundamentals_fields: bool = False
) -> list[dict[str, Any]]:
    items = payload.get(items_key)
    if not isinstance(items, list) or not items:
        raise DataGateError(
            "web_fallback_schema_error",
            f"Web fallback evidence must contain a non-empty {items_key!r} list.",
        )
    validated: list[dict[str, Any]] = []
    for position, item in enumerate(items):
        if not isinstance(item, dict):
            raise DataGateError(
                "web_fallback_schema_error",
                f"{items_key}[{position}] must be a JSON object.",
            )
        tier = item.get("confidence")
        if tier not in _CONFIDENCE_TIERS:
            raise DataGateError(
                "web_fallback_schema_error",
                f"{items_key}[{position}].confidence must be one of {sorted(_CONFIDENCE_TIERS)}.",
                {"confidence": tier},
            )
        if tier != "discovery_only" and not str(item.get("url") or "").strip():
            raise DataGateError(
                "web_fallback_schema_error",
                f"{items_key}[{position}] with confidence={tier!r} requires a source url.",
            )
        _validate_retrieved_at(item, items_key, position)
        if require_fundamentals_fields and tier != "discovery_only":
            for field in ("currency", "unit", "as_of", "reported_or_calculated"):
                if field not in item:
                    raise DataGateError(
                        "web_fallback_schema_error",
                        f"{items_key}[{position}] with confidence={tier!r} is missing {field}.",
                    )
            if item["reported_or_calculated"] not in _REPORTED_OR_CALCULATED:
                raise DataGateError(
                    "web_fallback_schema_error",
                    f"{items_key}[{position}].reported_or_calculated must be one of "
                    f"{sorted(_REPORTED_OR_CALCULATED)}.",
                    {"value": item["reported_or_calculated"]},
                )
        validated.append(item)
    return validated


def _build_binance_envelope(
    exchange_info_raw: dict[str, Any],
    klines_raw: list[list[Any]],
    *,
    requested_symbol: str,
    requested_quote_currency: str,
    provider_symbol: str,
    interval: str,
    start: str,
    end: str | None,
) -> dict[str, Any]:
    symbols = exchange_info_raw.get("symbols")
    if not isinstance(symbols, list):
        raise DataGateError(
            "binance_schema_error",
            "Raw exchangeInfo response has no symbols list.",
        )
    matched = [entry for entry in symbols if entry.get("symbol") == provider_symbol]
    if len(matched) != 1:
        raise DataGateError(
            "binance_symbol_unavailable",
            f"exchangeInfo response did not contain exactly one entry for {provider_symbol}.",
            {"match_count": len(matched)},
        )
    exchange_info_confirmed = {
        "symbol": matched[0].get("symbol"),
        "status": matched[0].get("status"),
        "baseAsset": matched[0].get("baseAsset"),
        "quoteAsset": matched[0].get("quoteAsset"),
    }

    if not isinstance(klines_raw, list) or not klines_raw:
        raise DataGateError(
            "binance_history_unavailable",
            "Raw klines response is empty or malformed.",
        )
    now_ms = int(time.time() * 1000)
    observations = []
    for row in klines_raw:
        if not isinstance(row, list) or len(row) < 7:
            raise DataGateError(
                "binance_schema_error",
                "Each klines row must be a list with at least 7 elements.",
            )
        open_time_ms, open_, high, low, close, volume, close_time_ms = row[:7]
        if close_time_ms >= now_ms:
            continue  # exclude the still-open, not-yet-closed current candle
        observations.append(
            {
                "open_time": pd.Timestamp(int(open_time_ms), unit="ms", tz="UTC").isoformat(),
                "open": float(open_),
                "high": float(high),
                "low": float(low),
                "close": float(close),
                "volume": float(volume),
            }
        )

    return {
        "schema_version": 1,
        "provider": "binance",
        "evidence_kind": "crypto_price_history",
        "requested_symbol": requested_symbol,
        "requested_quote_currency": requested_quote_currency,
        "provider_symbol": provider_symbol,
        "exchange_info_confirmed": exchange_info_confirmed,
        "request": {"start": start, "end": end, "interval": interval},
        "result": {"observations": observations},
        "sources": [{"name": "Binance Public REST API", "url": "https://api.binance.com"}],
        "retrieved_at": pd.Timestamp.now("UTC").isoformat(),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    classify_validate = subparsers.add_parser(
        "classify-validate",
        help="Check the LLM's asset-classification output against a closed schema before any provider is called",
    )
    classify_validate.add_argument("--input", required=True)

    wolfram_validate = subparsers.add_parser(
        "wolfram-validate", help="Validate a structured Wolfram financial evidence envelope"
    )
    wolfram_validate.add_argument("--input", required=True)
    wolfram_validate.add_argument("--start", required=True)
    wolfram_validate.add_argument("--end")

    wolfram_fx_validate = subparsers.add_parser(
        "wolfram-fx-validate", help="Validate a structured Wolfram FX evidence envelope"
    )
    wolfram_fx_validate.add_argument("--input", required=True)
    wolfram_fx_validate.add_argument("--start", required=True)
    wolfram_fx_validate.add_argument("--end")

    binance_validate = subparsers.add_parser(
        "binance-validate", help="Validate a structured Binance crypto evidence envelope"
    )
    binance_validate.add_argument("--input", required=True)
    binance_validate.add_argument("--start", required=True)
    binance_validate.add_argument("--end")

    binance_build = subparsers.add_parser(
        "binance-build-envelope",
        help="Deterministically build a Binance evidence envelope from raw exchangeInfo+klines JSON",
    )
    binance_build.add_argument("--exchange-info-input", required=True, help="Raw curl output of /api/v3/exchangeInfo")
    binance_build.add_argument("--klines-input", required=True, help="Raw curl output of /api/v3/klines")
    binance_build.add_argument("--requested-symbol", required=True, help="e.g. BTC")
    binance_build.add_argument("--requested-quote-currency", required=True, help="e.g. USDT")
    binance_build.add_argument("--provider-symbol", required=True, help="e.g. BTCUSDT")
    binance_build.add_argument("--interval", required=True, help="e.g. 1w, matching the klines request")
    binance_build.add_argument("--start", required=True)
    binance_build.add_argument("--end")
    binance_build.add_argument("--output", required=True)

    treasury_validate = subparsers.add_parser(
        "treasury-validate", help="Validate a structured Wolfram U.S. Treasury evidence envelope"
    )
    treasury_validate.add_argument("--input", required=True)

    fundamentals_validate = subparsers.add_parser(
        "fundamentals-validate",
        help="Check a web-fallback fundamentals evidence envelope's confidence-tier contract",
    )
    fundamentals_validate.add_argument("--input", required=True)

    news_validate = subparsers.add_parser(
        "news-validate",
        help="Check a web-fallback news evidence envelope's confidence-tier contract",
    )
    news_validate.add_argument("--input", required=True)

    portfolio = subparsers.add_parser("portfolio", help="Build evidence-gated MPT candidates from saved price envelopes")
    portfolio.add_argument("--equity", action="append", default=[], type=_symbol_path_pair, metavar="SYMBOL=path")
    portfolio.add_argument("--crypto", action="append", default=[], type=_symbol_path_pair, metavar="SYMBOL=path")
    portfolio.add_argument("--start", required=True)
    portfolio.add_argument("--end")
    portfolio.add_argument("--fx", help="Path to a validated Wolfram FX envelope (required if --base-currency != USD)")
    portfolio.add_argument("--base-currency", default="USD")
    portfolio.add_argument("--frequency", choices=["weekly", "monthly", "daily"], default="weekly")
    portfolio.add_argument("--min-observations", type=int, default=104)
    portfolio.add_argument("--max-weight", type=float, default=0.7)

    backtest = subparsers.add_parser(
        "backtest", help="Render a cumulative-return chart PNG and evaluation table for a requested backtest"
    )
    backtest.add_argument("--equity", action="append", default=[], type=_symbol_path_pair, metavar="SYMBOL=path")
    backtest.add_argument("--crypto", action="append", default=[], type=_symbol_path_pair, metavar="SYMBOL=path")
    backtest.add_argument("--start", required=True)
    backtest.add_argument("--end")
    backtest.add_argument("--weight", action="append", default=[], type=_symbol_weight_pair, metavar="SYMBOL=weight")
    backtest.add_argument(
        "--benchmark-equity", action="append", default=[], type=_symbol_path_pair, metavar="SYMBOL=path"
    )
    backtest.add_argument(
        "--benchmark-crypto", action="append", default=[], type=_symbol_path_pair, metavar="SYMBOL=path"
    )
    backtest.add_argument("--primary-benchmark", help="Symbol among --benchmark-* to use for beta/correlation/alpha")
    backtest.add_argument("--fx", help="Path to a validated Wolfram FX envelope (required if --base-currency != USD)")
    backtest.add_argument("--base-currency", default="USD")
    backtest.add_argument("--frequency", choices=["weekly", "monthly", "daily"], default="weekly")
    backtest.add_argument(
        "--min-observations",
        type=int,
        default=2,
        help="Backtest display has its own (low) history gate, independent of the MPT gate",
    )
    backtest.add_argument(
        "--risk-free-rate",
        type=float,
        help="Annualized decimal, e.g. 0.045 -- NOT a periodic rate; this is divided by "
        "periods_per_year internally (see chart.py). Do not pre-convert a Treasury "
        "Percent yield to a periodic rate before passing it here.",
    )
    backtest.add_argument("--risk-free-rate-source", help="Value/source/as-of/convention disclosure text")
    backtest.add_argument("--title", default="Portfolio backtest")
    backtest.add_argument("--output", required=True, help="Output PNG path")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    runtime_receipt: dict[str, Any] | None = None
    try:
        runtime_receipt = ensure_runtime_dependencies()

        if args.command == "classify-validate":
            payload = _read_json(args.input)
            validated = _validate_classification(payload)
            _emit(
                {"status": "ok", "runtime_receipt": runtime_receipt, "classification": validated},
                sys.stdout,
            )
            return 0

        if args.command == "wolfram-validate":
            history = normalize_wolfram_envelope(_read_json(args.input), start=args.start, end=args.end)
            _emit(
                {
                    "status": "ok",
                    "runtime_receipt": runtime_receipt,
                    "validation": history.receipt,
                    "normalized": {
                        "observation_count": len(history.series),
                        "first_at": history.series.index.min().isoformat(),
                        "last_at": history.series.index.max().isoformat(),
                    },
                },
                sys.stdout,
            )
            return 0

        if args.command == "wolfram-fx-validate":
            history = normalize_wolfram_fx_envelope(_read_json(args.input), start=args.start, end=args.end)
            _emit(
                {
                    "status": "ok",
                    "runtime_receipt": runtime_receipt,
                    "validation": history.receipt,
                    "normalized": {
                        "currency": history.currency,
                        "observation_count": len(history.series),
                        "first_at": history.series.index.min().isoformat(),
                        "last_at": history.series.index.max().isoformat(),
                    },
                },
                sys.stdout,
            )
            return 0

        if args.command == "binance-validate":
            history = normalize_binance_envelope(_read_json(args.input), start=args.start, end=args.end)
            _emit(
                {
                    "status": "ok",
                    "runtime_receipt": runtime_receipt,
                    "validation": history.receipt,
                    "normalized": {
                        "observation_count": len(history.series),
                        "first_at": history.series.index.min().isoformat(),
                        "last_at": history.series.index.max().isoformat(),
                    },
                },
                sys.stdout,
            )
            return 0

        if args.command == "binance-build-envelope":
            exchange_info_raw = _read_json(args.exchange_info_input)
            klines_raw = json.loads(Path(args.klines_input).read_text(encoding="utf-8"))
            envelope = _build_binance_envelope(
                exchange_info_raw,
                klines_raw,
                requested_symbol=args.requested_symbol,
                requested_quote_currency=args.requested_quote_currency,
                provider_symbol=args.provider_symbol,
                interval=args.interval,
                start=args.start,
                end=args.end,
            )
            # Round-trip through the real validator before writing anything,
            # so a malformed transform is caught here rather than later.
            normalize_binance_envelope(envelope, start=args.start, end=args.end)
            Path(args.output).write_text(
                json.dumps(envelope, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            _emit(
                {"status": "ok", "runtime_receipt": runtime_receipt, "output": args.output},
                sys.stdout,
            )
            return 0

        if args.command == "treasury-validate":
            treasury = normalize_treasury_envelope(_read_json(args.input))
            _emit(
                {
                    "status": "ok",
                    "runtime_receipt": runtime_receipt,
                    "validation": treasury.receipt,
                    "normalized": {
                        "observation_count": len(treasury.series),
                        "first_at": treasury.series.index.min().isoformat(),
                        "last_at": treasury.series.index.max().isoformat(),
                        "maturity_years": treasury.maturity_years,
                    },
                },
                sys.stdout,
            )
            return 0

        if args.command == "fundamentals-validate":
            payload = _read_json(args.input)
            items = _validate_web_fallback_items(
                payload, "fundamentals", require_fundamentals_fields=True
            )
            _emit(
                {
                    "status": "ok",
                    "runtime_receipt": runtime_receipt,
                    "fundamentals": items,
                    "missing_fields": payload.get("missing_fields", []),
                },
                sys.stdout,
            )
            return 0

        if args.command == "news-validate":
            payload = _read_json(args.input)
            items = _validate_web_fallback_items(payload, "news")
            _emit(
                {"status": "ok", "runtime_receipt": runtime_receipt, "news": items},
                sys.stdout,
            )
            return 0

        if args.command == "portfolio":
            if len(args.equity) + len(args.crypto) < 2:
                raise DataGateError("insufficient_assets", "MPT requires at least two symbols.")
            prices, price_receipts = _load_price_series(
                args.equity, args.crypto, start=args.start, end=args.end
            )
            fx_series, fx_receipt = _load_fx_series(
                args.fx, args.base_currency, start=args.start, end=args.end
            )
            matrix = build_return_matrix(
                prices,
                base_currency=args.base_currency,
                fx_usd_to_base=fx_series,
                frequency=args.frequency,
                min_observations=args.min_observations,
            )
            candidates = build_portfolio_candidates(
                matrix.returns,
                max_weight=args.max_weight,
                periods_per_year=matrix.receipt["periods_per_year"],
            )
            _emit(
                {
                    "status": "ok",
                    "runtime_receipt": runtime_receipt,
                    "price_receipts": price_receipts,
                    "fx_receipt": fx_receipt,
                    "return_receipt": matrix.receipt,
                    "portfolio_candidates": candidates,
                },
                sys.stdout,
            )
            return 0

        if args.command == "backtest":
            portfolio_equity = args.equity
            portfolio_crypto = args.crypto
            portfolio_symbols = [symbol for symbol, _ in [*portfolio_equity, *portfolio_crypto]]
            if not portfolio_symbols:
                raise DataGateError("insufficient_assets", "At least one portfolio holding is required.")
            benchmark_symbols = [symbol for symbol, _ in [*args.benchmark_equity, *args.benchmark_crypto]]
            if args.primary_benchmark and args.primary_benchmark not in benchmark_symbols:
                raise DataGateError(
                    "evidence_workspace_invalid",
                    "--primary-benchmark must be one of the --benchmark-* symbols.",
                )

            prices, price_receipts = _load_price_series(
                [*portfolio_equity, *args.benchmark_equity],
                [*portfolio_crypto, *args.benchmark_crypto],
                start=args.start,
                end=args.end,
            )
            fx_series, fx_receipt = _load_fx_series(
                args.fx, args.base_currency, start=args.start, end=args.end
            )
            matrix = build_return_matrix(
                prices,
                base_currency=args.base_currency,
                fx_usd_to_base=fx_series,
                frequency=args.frequency,
                min_observations=args.min_observations,
            )

            weight_overrides = dict(args.weight)
            unknown_weight_symbols = sorted(set(weight_overrides) - set(portfolio_symbols))
            if unknown_weight_symbols:
                raise DataGateError(
                    "evidence_workspace_invalid",
                    "--weight was supplied for a symbol outside the portfolio holdings.",
                    {"unknown_symbols": unknown_weight_symbols},
                )
            if weight_overrides:
                missing_weight_symbols = sorted(set(portfolio_symbols) - set(weight_overrides))
                if missing_weight_symbols:
                    raise DataGateError(
                        "evidence_workspace_invalid",
                        "--weight must cover every portfolio holding once any weight is supplied.",
                        {"missing_symbols": missing_weight_symbols},
                    )
                weights_array = [weight_overrides[symbol] for symbol in portfolio_symbols]
            else:
                weights_array = [1.0 / len(portfolio_symbols)] * len(portfolio_symbols)
            weight_total = sum(weights_array)
            if weight_total <= 0:
                raise DataGateError("evidence_workspace_invalid", "Portfolio weights must sum to a positive number.")
            weights_array = [weight / weight_total for weight in weights_array]

            portfolio_returns_frame = matrix.returns[portfolio_symbols]
            portfolio_period_returns = (portfolio_returns_frame * weights_array).sum(axis=1)
            portfolio_wealth = (1.0 + portfolio_period_returns).cumprod()
            first_price_date = matrix.normalized_prices.index[0]
            portfolio_level = pd.concat(
                [pd.Series({first_price_date: 1.0}), portfolio_wealth]
            ).rename("PORTFOLIO")

            chart_prices = matrix.normalized_prices[benchmark_symbols].copy() if benchmark_symbols else pd.DataFrame(index=matrix.normalized_prices.index)
            chart_prices["PORTFOLIO"] = portfolio_level
            chart_prices = chart_prices.sort_index()

            chart_receipt = render_cumulative_return_chart(
                chart_prices,
                Path(args.output),
                title=args.title,
                portfolio_columns=["PORTFOLIO"],
                benchmark_columns=benchmark_symbols,
            )

            eval_returns = matrix.returns.copy()
            eval_returns["PORTFOLIO"] = portfolio_period_returns
            eval_columns = ["PORTFOLIO", *benchmark_symbols]
            evaluation_table = compute_evaluation_table(
                eval_returns,
                eval_columns,
                primary_benchmark=args.primary_benchmark,
                periods_per_year=matrix.receipt["periods_per_year"],
                risk_free_rate=args.risk_free_rate,
                risk_free_rate_source=args.risk_free_rate_source,
            )

            _emit(
                {
                    "status": "ok",
                    "runtime_receipt": runtime_receipt,
                    "price_receipts": price_receipts,
                    "fx_receipt": fx_receipt,
                    "return_receipt": matrix.receipt,
                    "portfolio_weights": dict(zip(portfolio_symbols, weights_array)),
                    "rebalance_rule": "fixed target weights, rebalanced every observation period",
                    "chart": chart_receipt,
                    "evaluation_table": evaluation_table,
                },
                sys.stdout,
            )
            return 0
    except DependencyBootstrapError as exc:
        _emit(
            {
                "status": "error",
                "error": {"code": exc.code, "message": exc.message, "details": exc.details},
            },
            sys.stderr,
        )
        return 2
    except DataGateError as exc:
        _emit(
            {
                "status": "error",
                "runtime_receipt": runtime_receipt,
                "error": {"code": exc.code, "message": exc.message, "details": exc.details},
            },
            sys.stderr,
        )
        return 2
    except Exception as exc:
        _emit(
            {
                "status": "error",
                "runtime_receipt": runtime_receipt,
                "error": {
                    "code": "unexpected_error",
                    "message": str(exc),
                    "details": {"error_type": exc.__class__.__name__},
                },
            },
            sys.stderr,
        )
        return 3
    raise AssertionError(f"Unhandled command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
