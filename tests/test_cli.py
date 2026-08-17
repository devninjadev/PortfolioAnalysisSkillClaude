from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

SKILL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SKILL_ROOT / "scripts"))

import advisor_data_cli  # noqa: E402


def _write_json(tmp_dir: Path, name: str, payload: dict) -> str:
    path = tmp_dir / name
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


class CliWolframValidateTests(unittest.TestCase):
    def test_wolfram_validate_rejects_missing_input(self) -> None:
        exit_code = advisor_data_cli.main(["wolfram-validate", "--input", "/nonexistent.json", "--start", "2026-01-01"])
        self.assertEqual(exit_code, 2)


def _fundamentals_item(**overrides: object) -> dict[str, object]:
    item = {
        "field": "revenue",
        "value": 1000,
        "currency": "USD",
        "unit": "millions",
        "as_of": "FY2025",
        "reported_or_calculated": "reported",
        "confidence": "primary_verified",
        "url": "https://investor.example.com/10k",
        "retrieved_at": "2026-08-17T00:00:00Z",
    }
    item.update(overrides)
    return item


class CliFundamentalsValidateTests(unittest.TestCase):
    def test_fundamentals_validate_accepts_valid_envelope(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_json(
                Path(tmp),
                "fundamentals.json",
                {"fundamentals": [_fundamentals_item()], "missing_fields": ["ebitda"]},
            )
            exit_code = advisor_data_cli.main(["fundamentals-validate", "--input", path])
            self.assertEqual(exit_code, 0)

    def test_fundamentals_validate_rejects_missing_url_for_verified_tier(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            item = _fundamentals_item(confidence="publisher_verified")
            del item["url"]
            path = _write_json(Path(tmp), "fundamentals.json", {"fundamentals": [item]})
            exit_code = advisor_data_cli.main(["fundamentals-validate", "--input", path])
            self.assertEqual(exit_code, 2)

    def test_fundamentals_validate_rejects_missing_currency(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            item = _fundamentals_item()
            del item["currency"]
            path = _write_json(Path(tmp), "fundamentals.json", {"fundamentals": [item]})
            exit_code = advisor_data_cli.main(["fundamentals-validate", "--input", path])
            self.assertEqual(exit_code, 2)

    def test_fundamentals_validate_rejects_invalid_retrieved_at(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            item = _fundamentals_item(retrieved_at="not-a-timestamp")
            path = _write_json(Path(tmp), "fundamentals.json", {"fundamentals": [item]})
            exit_code = advisor_data_cli.main(["fundamentals-validate", "--input", path])
            self.assertEqual(exit_code, 2)

    def test_fundamentals_validate_allows_discovery_only_without_currency(self) -> None:
        # A bare search snippet has no confirmed currency/unit yet -- that's
        # exactly what discovery_only means, so it must not be rejected for
        # lacking fields a verified tier would require.
        with tempfile.TemporaryDirectory() as tmp:
            item = {
                "field": "revenue",
                "value": None,
                "confidence": "discovery_only",
                "retrieved_at": "2026-08-17T00:00:00Z",
            }
            path = _write_json(Path(tmp), "fundamentals.json", {"fundamentals": [item]})
            exit_code = advisor_data_cli.main(["fundamentals-validate", "--input", path])
            self.assertEqual(exit_code, 0)


def _wolfram_equity_envelope(*, currency: str, unit_name: str) -> dict[str, object]:
    """Minimal valid Wolfram financial envelope for a two-observation history.

    NOTE: `currency="KRW"` would actually be rejected earlier, inside
    `wolfram.py`'s own `_monetary_unit` check, with `wolfram_unit_mismatch`
    -- `MONETARY_UNIT_CURRENCIES` only recognizes `USDollars`->USD and
    `Euros`->EUR today, so any other unit name never reaches this CLI guard
    at all. `EUR` is the one currency that *does* pass wolfram.py's own
    check and therefore is the one that actually exercises the
    `unsupported_asset_currency` guard in advisor_data_cli.py.
    """

    identity = {
        "symbol": "SAP",
        "exchange": "XETRA",
        "issuer": "SAP SE",
        "security_type": "Equity",
        "share_class": "CommonStock",
        "currency": currency,
    }
    return {
        "schema_version": 1,
        "provider": "wolfram",
        "evidence_kind": "financial_history",
        "symbol": "SAP",
        "provider_entity": "XETRA:SAP",
        "requested_property": "AdjustedClose",
        "required_price_basis": "adjusted_total_return",
        "classification_evidence": {
            "request_identity": identity,
            "wolfram_observed": {**identity, "provider_entity": "XETRA:SAP"},
        },
        "primary_failure": None,
        "request": {"start": "2026-01-01", "end": "2026-02-01"},
        "result": {
            "entity_type": "Financial",
            "entity": "XETRA:SAP",
            **identity,
            "property": "AdjustedClose",
            "unit": {
                "name": unit_name,
                "canonical_currency": currency,
                "quantity_kind": "monetary",
            },
            "observations": [
                {"timestamp": "2026-01-05T00:00:00Z", "value": 150.0},
                {"timestamp": "2026-01-12T00:00:00Z", "value": 151.0},
            ],
        },
        "sources": [{"name": "Wolfram FinancialData"}],
        "retrieved_at": "2026-08-17T00:00:00Z",
    }


def _binance_btc_envelope(*, start: str = "2026-01-01", end: str = "2026-02-01") -> dict[str, object]:
    """Minimal valid Binance envelope, independent of test_binance.py's fixture
    (kept local rather than cross-imported, so this file's tests don't
    depend on test_binance.py's internal fixture shape staying stable)."""

    return {
        "schema_version": 1,
        "provider": "binance",
        "evidence_kind": "crypto_price_history",
        "requested_symbol": "BTC",
        "requested_quote_currency": "USDT",
        "provider_symbol": "BTCUSDT",
        "exchange_info_confirmed": {
            "symbol": "BTCUSDT",
            "status": "TRADING",
            "baseAsset": "BTC",
            "quoteAsset": "USDT",
        },
        "request": {"start": start, "end": end, "interval": "1w"},
        "result": {
            "observations": [
                {"open_time": "2026-01-04T00:00:00Z", "open": 63000.0, "high": 63500.0, "low": 62500.0, "close": 63000.0, "volume": 1000.0},
                {"open_time": "2026-01-11T00:00:00Z", "open": 63000.0, "high": 64500.0, "low": 62800.0, "close": 64000.0, "volume": 1200.0},
            ],
        },
        "sources": [{"name": "Binance Public REST API", "url": "https://api.binance.com"}],
        "retrieved_at": "2026-08-17T00:00:00Z",
    }


class CliPortfolioCurrencyGuardTests(unittest.TestCase):
    def test_portfolio_rejects_non_usd_equity_envelope(self) -> None:
        # Documents the currency guard in _load_price_series: a Wolfram
        # equity envelope priced in a non-USD currency (here EUR, which
        # passes wolfram.py's own unit check and so is the case that
        # actually reaches this guard) must fail closed with
        # unsupported_asset_currency, rather than silently mis-computing a
        # return through market_data.py's USD-only build_return_matrix.
        with tempfile.TemporaryDirectory() as tmp:
            equity_path = _write_json(
                Path(tmp), "sap.json", _wolfram_equity_envelope(currency="EUR", unit_name="Euros")
            )
            btc_path = _write_json(Path(tmp), "btc.json", _binance_btc_envelope())
            exit_code = advisor_data_cli.main(
                [
                    "portfolio",
                    "--equity",
                    f"SAP={equity_path}",
                    "--crypto",
                    f"BTC={btc_path}",
                    "--start",
                    "2026-01-01",
                    "--end",
                    "2026-02-01",
                    "--base-currency",
                    "USD",
                    "--min-observations",
                    "2",
                ]
            )
            self.assertEqual(exit_code, 2)


class CliBinanceBuildEnvelopeTests(unittest.TestCase):
    def test_builds_and_validates_envelope_from_raw_responses(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exchange_info_path = _write_json(
                Path(tmp),
                "exchange_info.json",
                {
                    "symbols": [
                        {"symbol": "BTCUSDT", "status": "TRADING", "baseAsset": "BTC", "quoteAsset": "USDT"}
                    ]
                },
            )
            klines_path = Path(tmp) / "klines.json"
            past_ms = 1700000000000  # fixed point well in the past
            klines_path.write_text(
                json.dumps(
                    [
                        [past_ms, "63000.0", "63500.0", "62500.0", "63000.0", "10.0", past_ms + 604799999],
                        [past_ms + 604800000, "63000.0", "64500.0", "62800.0", "64000.0", "12.0", past_ms + 1209599999],
                    ]
                ),
                encoding="utf-8",
            )
            output_path = str(Path(tmp) / "btc-envelope.json")
            exit_code = advisor_data_cli.main(
                [
                    "binance-build-envelope",
                    "--exchange-info-input", exchange_info_path,
                    "--klines-input", str(klines_path),
                    "--requested-symbol", "BTC",
                    "--requested-quote-currency", "USDT",
                    "--provider-symbol", "BTCUSDT",
                    "--interval", "1w",
                    "--start", "2023-11-14",
                    "--end", "2023-11-28",
                    "--output", output_path,
                ]
            )
            self.assertEqual(exit_code, 0)
            written = json.loads(Path(output_path).read_text(encoding="utf-8"))
            self.assertEqual(len(written["result"]["observations"]), 2)


class CliClassifyValidateTests(unittest.TestCase):
    def test_accepts_well_formed_equity_classification(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_json(
                Path(tmp),
                "classification.json",
                {
                    "instrument_class": "equity",
                    "user_label": "애플",
                    "confidence": "high",
                    "provider_query_description": "Resolve 'Apple Inc' as a US-listed equity via Interpreter[\"Financial\"].",
                },
            )
            exit_code = advisor_data_cli.main(["classify-validate", "--input", path])
            self.assertEqual(exit_code, 0)

    def test_rejects_unknown_instrument_class(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_json(
                Path(tmp),
                "classification.json",
                {"instrument_class": "commodity", "user_label": "gold", "confidence": "high"},
            )
            exit_code = advisor_data_cli.main(["classify-validate", "--input", path])
            self.assertEqual(exit_code, 2)

    def test_ambiguous_requires_a_reason(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_json(
                Path(tmp),
                "classification.json",
                {"instrument_class": "ambiguous", "user_label": "HYG", "confidence": "low"},
            )
            exit_code = advisor_data_cli.main(["classify-validate", "--input", path])
            self.assertEqual(exit_code, 2)


if __name__ == "__main__":
    unittest.main()
