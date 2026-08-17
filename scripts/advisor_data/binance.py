"""Validate structured crypto price evidence from Binance's public REST API."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping

import pandas as pd

from . import DataGateError


USDT_TO_USD_CONVENTION_NOTE = (
    "Provider-quoted currency was USDT; treated as USD 1:1 by project "
    "convention (decided 2026-08-17). This is a disclosed modeling "
    "convention, not a provider-confirmed USD quote."
)


@dataclass(frozen=True)
class BinanceHistory:
    series: pd.Series
    currency: str
    receipt: dict[str, Any]


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise DataGateError(
            "binance_schema_error",
            f"Binance {label} must be a JSON object.",
            {"received_type": value.__class__.__name__},
        )
    return value


def _required_text(source: Mapping[str, Any], key: str) -> str:
    value = str(source.get(key) or "").strip()
    if not value:
        raise DataGateError("binance_schema_error", f"Binance evidence is missing {key}.")
    return value


def _utc_timestamp(value: Any, label: str) -> pd.Timestamp:
    if value is None or isinstance(value, bool):
        raise DataGateError("binance_schema_error", f"Binance {label} must be a valid timestamp.")
    try:
        timestamp = pd.Timestamp(value)
        if pd.isna(timestamp):
            raise ValueError("NaT")
        if timestamp.tzinfo is None:
            timestamp = timestamp.tz_localize("UTC")
        else:
            timestamp = timestamp.tz_convert("UTC")
        return timestamp
    except Exception as exc:
        raise DataGateError(
            "binance_schema_error",
            f"Binance {label} must be a valid timestamp.",
            {"value": value, "error_type": exc.__class__.__name__},
        ) from exc


def _validate_exchange_info(
    exchange_info: Mapping[str, Any],
    *,
    provider_symbol: str,
    requested_symbol: str,
    requested_quote_currency: str,
) -> tuple[str, str]:
    """Return (base_asset, quote_asset) after independently confirming identity.

    Every field Binance is expected to confirm is checked against what was
    actually requested -- confirming only `symbol`/`status` leaves
    `baseAsset`/`quoteAsset` unverified, so a classifier-proposed pair could
    otherwise be silently accepted even if it doesn't actually match the
    requested base/quote assets.
    """

    confirmed_symbol = str(exchange_info.get("symbol") or "")
    status = str(exchange_info.get("status") or "")
    base_asset = str(exchange_info.get("baseAsset") or "")
    quote_asset = str(exchange_info.get("quoteAsset") or "")
    if confirmed_symbol != provider_symbol:
        raise DataGateError(
            "binance_symbol_unavailable",
            "Binance exchangeInfo did not confirm the requested trading pair.",
            {"requested": provider_symbol, "confirmed": confirmed_symbol},
        )
    if status != "TRADING":
        raise DataGateError(
            "binance_symbol_unavailable",
            f"Binance trading pair {provider_symbol} is not in TRADING status.",
            {"status": status},
        )
    if base_asset.upper() != requested_symbol.upper():
        raise DataGateError(
            "binance_symbol_unavailable",
            "Binance exchangeInfo baseAsset does not match the requested symbol.",
            {"requested_symbol": requested_symbol, "base_asset": base_asset},
        )
    if quote_asset.upper() != requested_quote_currency.upper():
        raise DataGateError(
            "binance_symbol_unavailable",
            "Binance exchangeInfo quoteAsset does not match the requested quote currency.",
            {
                "requested_quote_currency": requested_quote_currency,
                "quote_asset": quote_asset,
            },
        )
    return base_asset, quote_asset


def _quote_currency_label(quote_asset: str) -> tuple[str, str]:
    """Return (currency_label, note) for a confirmed quoteAsset.

    Only USDT gets the project's disclosed 1:1-to-USD convention. Any other
    quote asset (EUR, BUSD, a different stablecoin, ...) is rejected rather
    than guessed at, since this project has made no equivalent decision for
    those units.
    """

    if quote_asset.upper() != "USDT":
        raise DataGateError(
            "binance_unsupported_quote_currency",
            f"Binance quote asset {quote_asset!r} has no approved USD-equivalence "
            "convention; only USDT does.",
            {"quote_asset": quote_asset},
        )
    return "USD", USDT_TO_USD_CONVENTION_NOTE


def _validated_request_range(
    request: Mapping[str, Any], start: str, end: str | None
) -> dict[str, str | None]:
    request_start = _utc_timestamp(request.get("start"), "envelope request start")
    request_end = (
        _utc_timestamp(request.get("end"), "envelope request end")
        if request.get("end") is not None
        else None
    )
    cli_start = _utc_timestamp(start, "requested start")
    cli_end = _utc_timestamp(end, "requested end") if end is not None else None
    if request_start != cli_start or request_end != cli_end:
        raise DataGateError(
            "binance_request_mismatch",
            "Binance envelope request range does not match the CLI or workspace range.",
            {
                "envelope": {
                    "start": request_start.isoformat(),
                    "end": request_end.isoformat() if request_end is not None else None,
                },
                "caller": {
                    "start": cli_start.isoformat(),
                    "end": cli_end.isoformat() if cli_end is not None else None,
                },
            },
        )
    return {
        "start": request_start.isoformat(),
        "end": request_end.isoformat() if request_end is not None else None,
    }


def _parse_observations(value: Any) -> pd.Series:
    if not isinstance(value, list) or not value:
        raise DataGateError(
            "binance_history_unavailable",
            "Binance klines result must be a non-empty list.",
        )
    observations: dict[pd.Timestamp, float] = {}
    for position, raw_observation in enumerate(value):
        item = _mapping(raw_observation, f"observation {position}")
        timestamp = _utc_timestamp(item.get("open_time"), f"observation {position} open_time")
        raw_close = item.get("close")
        if isinstance(raw_close, bool):
            raise DataGateError(
                "binance_schema_error",
                "Binance close values must be finite positive numbers.",
                {"position": position, "value": raw_close},
            )
        try:
            numeric_close = float(raw_close)
        except (TypeError, ValueError) as exc:
            raise DataGateError(
                "binance_schema_error",
                "Binance close values must be finite positive numbers.",
                {"position": position, "value": raw_close},
            ) from exc
        if not math.isfinite(numeric_close) or numeric_close <= 0:
            raise DataGateError(
                "binance_schema_error",
                "Binance close values must be finite positive numbers.",
                {"position": position, "value": raw_close},
            )
        if timestamp in observations and observations[timestamp] != numeric_close:
            raise DataGateError(
                "binance_schema_error",
                "Binance returned conflicting observations at the same open_time.",
                {"timestamp": timestamp.isoformat()},
            )
        observations[timestamp] = numeric_close
    series = pd.Series(observations, dtype=float).sort_index()
    series.index = pd.DatetimeIndex(series.index, tz="UTC")
    return series


def _sources(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list) or not value:
        raise DataGateError(
            "binance_schema_error",
            "Binance evidence has no source metadata.",
        )
    sources: list[dict[str, Any]] = []
    for position, raw_source in enumerate(value):
        source = _mapping(raw_source, f"source {position}")
        if not str(source.get("name") or "").strip():
            raise DataGateError(
                "binance_schema_error",
                "Binance evidence sources require a non-empty name.",
                {"position": position},
            )
        sources.append(dict(source))
    return sources


def normalize_binance_envelope(
    envelope: Mapping[str, Any],
    start: str,
    end: str | None,
) -> BinanceHistory:
    """Return an evidence-gated crypto price series from an exchangeInfo-confirmed Binance envelope."""

    source = _mapping(envelope, "crypto envelope")
    if source.get("schema_version") != 1:
        raise DataGateError(
            "binance_schema_error",
            "Unsupported Binance evidence schema.",
            {"schema_version": source.get("schema_version")},
        )
    if source.get("provider") != "binance":
        raise DataGateError(
            "binance_schema_error",
            "Binance evidence has an unexpected provider.",
            {"provider": source.get("provider")},
        )
    if source.get("evidence_kind") != "crypto_price_history":
        raise DataGateError(
            "binance_schema_error",
            "Binance evidence kind must be crypto_price_history.",
            {"evidence_kind": source.get("evidence_kind")},
        )

    requested_symbol = _required_text(source, "requested_symbol")
    requested_quote_currency = _required_text(source, "requested_quote_currency")
    provider_symbol = _required_text(source, "provider_symbol")
    exchange_info = _mapping(source.get("exchange_info_confirmed"), "exchangeInfo confirmation")
    base_asset, quote_asset = _validate_exchange_info(
        exchange_info,
        provider_symbol=provider_symbol,
        requested_symbol=requested_symbol,
        requested_quote_currency=requested_quote_currency,
    )
    currency, quote_currency_note = _quote_currency_label(quote_asset)

    request = _mapping(source.get("request"), "crypto request")
    requested_range = _validated_request_range(request, start, end)

    result = _mapping(source.get("result"), "crypto result")
    series = _parse_observations(result.get("observations"))
    if len(series) < 2:
        raise DataGateError(
            "binance_history_unavailable",
            "Binance crypto history requires at least two observations.",
            {"observation_count": len(series)},
        )
    series.name = requested_symbol
    sources = _sources(source.get("sources"))
    retrieved_at = _required_text(source, "retrieved_at")

    receipt: dict[str, Any] = {
        "provider": "binance",
        "requested_symbol": requested_symbol,
        "provider_symbol": provider_symbol,
        "base_asset": base_asset,
        "quote_asset": quote_asset,
        "quote_currency": currency,
        "quote_currency_note": quote_currency_note,
        "observation_count": len(series),
        "requested_range": requested_range,
        "observed_range": {
            "start": series.index.min().isoformat(),
            "end": series.index.max().isoformat(),
        },
        "sources": sources,
        "retrieved_at": retrieved_at,
    }
    return BinanceHistory(series=series, currency=currency, receipt=receipt)


__all__ = ["BinanceHistory", "normalize_binance_envelope"]
