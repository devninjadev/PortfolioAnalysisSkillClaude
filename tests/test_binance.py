from __future__ import annotations

import sys
import unittest
from pathlib import Path

SKILL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SKILL_ROOT / "scripts"))

from advisor_data import DataGateError  # noqa: E402
from advisor_data.binance import normalize_binance_envelope  # noqa: E402


def observation(open_time: str, close: float) -> dict[str, object]:
    return {
        "open_time": open_time,
        "open": close,
        "high": close,
        "low": close,
        "close": close,
        "volume": 1000.0,
    }


_DEFAULT_OBSERVATIONS = [
    observation("2026-01-04T00:00:00Z", 63000.0),
    observation("2026-01-11T00:00:00Z", 64000.0),
    observation("2026-01-18T00:00:00Z", 65000.0),
]


def crypto_envelope(
    *,
    requested_symbol: str = "BTC",
    requested_quote_currency: str = "USDT",
    provider_symbol: str = "BTCUSDT",
    status: str = "TRADING",
    base_asset: str = "BTC",
    quote_asset: str = "USDT",
    request_start: str = "2026-01-01",
    request_end: str | None = "2026-02-01",
    interval: str = "1w",
    observations: list[dict[str, object]] | None = None,
) -> dict[str, object]:
    # NOTE: `observations if observations is not None else _DEFAULT_OBSERVATIONS`
    # is deliberate -- `observations or _DEFAULT_OBSERVATIONS` would silently
    # replace an intentionally empty `[]` with the default list, since an
    # empty list is falsy in Python.
    resolved_observations = (
        observations if observations is not None else _DEFAULT_OBSERVATIONS
    )
    return {
        "schema_version": 1,
        "provider": "binance",
        "evidence_kind": "crypto_price_history",
        "requested_symbol": requested_symbol,
        "requested_quote_currency": requested_quote_currency,
        "provider_symbol": provider_symbol,
        "exchange_info_confirmed": {
            "symbol": provider_symbol,
            "status": status,
            "baseAsset": base_asset,
            "quoteAsset": quote_asset,
        },
        "request": {"start": request_start, "end": request_end, "interval": interval},
        "result": {
            "observations": resolved_observations,
        },
        "sources": [{"name": "Binance Public REST API", "url": "https://api.binance.com"}],
        "retrieved_at": "2026-08-17T00:00:00Z",
    }


class NormalizeBinanceEnvelopeTests(unittest.TestCase):
    def test_accepts_confirmed_trading_pair(self) -> None:
        history = normalize_binance_envelope(
            crypto_envelope(), start="2026-01-01", end="2026-02-01"
        )
        self.assertEqual(history.currency, "USD")
        self.assertEqual(len(history.series), 3)
        self.assertEqual(history.receipt["provider_symbol"], "BTCUSDT")
        self.assertIn("USDT", history.receipt["quote_currency_note"])

    def test_rejects_unconfirmed_exchange_info(self) -> None:
        envelope = crypto_envelope()
        envelope["exchange_info_confirmed"]["symbol"] = "ETHUSDT"
        with self.assertRaises(DataGateError) as ctx:
            normalize_binance_envelope(envelope, start="2026-01-01", end="2026-02-01")
        self.assertEqual(ctx.exception.code, "binance_symbol_unavailable")

    def test_rejects_non_trading_status(self) -> None:
        envelope = crypto_envelope(status="BREAK")
        with self.assertRaises(DataGateError) as ctx:
            normalize_binance_envelope(envelope, start="2026-01-01", end="2026-02-01")
        self.assertEqual(ctx.exception.code, "binance_symbol_unavailable")

    def test_rejects_empty_observations(self) -> None:
        envelope = crypto_envelope(observations=[])
        self.assertEqual(envelope["result"]["observations"], [])  # guard the fixture itself
        with self.assertRaises(DataGateError) as ctx:
            normalize_binance_envelope(envelope, start="2026-01-01", end="2026-02-01")
        self.assertEqual(ctx.exception.code, "binance_history_unavailable")

    def test_rejects_non_positive_close(self) -> None:
        envelope = crypto_envelope(
            observations=[
                observation("2026-01-04T00:00:00Z", 0.0),
                observation("2026-01-11T00:00:00Z", 64000.0),
            ]
        )
        with self.assertRaises(DataGateError) as ctx:
            normalize_binance_envelope(envelope, start="2026-01-01", end="2026-02-01")
        self.assertEqual(ctx.exception.code, "binance_schema_error")

    def test_rejects_wrong_evidence_kind(self) -> None:
        envelope = crypto_envelope()
        envelope["evidence_kind"] = "financial_history"
        with self.assertRaises(DataGateError) as ctx:
            normalize_binance_envelope(envelope, start="2026-01-01", end="2026-02-01")
        self.assertEqual(ctx.exception.code, "binance_schema_error")

    def test_rejects_base_asset_mismatch(self) -> None:
        envelope = crypto_envelope()
        envelope["exchange_info_confirmed"]["baseAsset"] = "ETH"
        with self.assertRaises(DataGateError) as ctx:
            normalize_binance_envelope(envelope, start="2026-01-01", end="2026-02-01")
        self.assertEqual(ctx.exception.code, "binance_symbol_unavailable")

    def test_rejects_requested_quote_currency_mismatch(self) -> None:
        envelope = crypto_envelope(requested_quote_currency="BUSD")
        with self.assertRaises(DataGateError) as ctx:
            normalize_binance_envelope(envelope, start="2026-01-01", end="2026-02-01")
        self.assertEqual(ctx.exception.code, "binance_symbol_unavailable")

    def test_rejects_non_usdt_quote_asset_despite_usd_convention(self) -> None:
        # A BTCEUR pair must never be silently relabeled USD -- the 1:1
        # USDT-to-USD convention applies only when quoteAsset is actually USDT.
        envelope = crypto_envelope(
            requested_quote_currency="EUR", quote_asset="EUR", provider_symbol="BTCEUR"
        )
        with self.assertRaises(DataGateError) as ctx:
            normalize_binance_envelope(envelope, start="2026-01-01", end="2026-02-01")
        self.assertEqual(ctx.exception.code, "binance_unsupported_quote_currency")

    def test_rejects_requested_range_mismatch(self) -> None:
        envelope = crypto_envelope(request_start="2025-06-01")
        with self.assertRaises(DataGateError) as ctx:
            normalize_binance_envelope(envelope, start="2026-01-01", end="2026-02-01")
        self.assertEqual(ctx.exception.code, "binance_request_mismatch")


if __name__ == "__main__":
    unittest.main()
