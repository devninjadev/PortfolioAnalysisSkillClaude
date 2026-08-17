---
name: evidence-first-portfolio-advisor
description: Use when analyzing listed equities, ETFs, indices, FX, US Treasury yields, or crypto; resolving a security name to a Wolfram financial entity or Binance trading pair; verifying prices, fundamentals, valuation, or news; constructing evidence-backed multi-asset portfolio candidates; or fulfilling an explicit backtest request.
---

# Evidence-First Portfolio Advisor

Give conditional investment counseling from retrieved evidence. Never turn missing data into a confident opinion, weight, price claim, or trade instruction.

## Provider routing — a fixed router, not a fallback chain

Every asset class has exactly one authoritative provider. There is no "try the next provider if this one fails" behavior — an eligible provider's failure stops the affected analysis, it does not fall through to a different lane's provider:

| Asset class | Provider |
| --- | --- |
| Equity, ETF, index, FX | Wolfram (MCP tools: `WolframAlpha`, `WolframContext`, `WolframLanguageEvaluator`) |
| US Treasury / risk-free rate | Wolfram (same MCP tools) |
| Cryptocurrency | Binance public REST API (`exchangeInfo`, `ticker/price`, `klines` — no key, no connector) |
| News discovery, and fundamentals Wolfram cannot provide (revenue, balance sheet, earnings reports) | `opened-web-source` (WebSearch/WebFetch) |

Wolfram's `Financial` entity domain covers price history, dividends, P/E, EPS, market cap, and volume — but **not** revenue, balance-sheet items, or news/sentiment (confirmed by enumerating all 70 `Financial` domain properties live; none relate to news or sentiment). Those go through the web fallback below as the **primary** path, not a last resort.

This skill supports **USD-denominated equities/ETFs/indices via Wolfram, and crypto via Binance**. A Wolfram equity/ETF/index priced in a currency other than USD is explicitly rejected (`unsupported_asset_currency`) rather than silently converted — this project's return-matrix code (`market_data.py::build_return_matrix`) has no per-asset currency parameter, only a single USD→base-currency FX leg, so accepting a non-USD price would compute a wrong return, not just an incomplete one. Whether a non-US instrument (e.g. `005930.KS`) is even resolvable through Wolfram at all is an open, dated finding — see [references/market-coverage.md](references/market-coverage.md), not a blanket claim either way.

## Follow the evidence gates

1. Classify the request with an LLM into a **closed schema**, then validate it — do not proceed on a freeform judgment:
   ```json
   {
     "instrument_class": "equity",
     "user_label": "애플",
     "confidence": "high",
     "provider_query_description": "Resolve 'Apple Inc' as a US-listed equity via Interpreter[\"Financial\"]."
   }
   ```
   ```bash
   python scripts/advisor_data_cli.py classify-validate --input /tmp/classification.json
   ```
   `instrument_class` must be one of `equity`, `etf`, `index`, `fx`, `treasury`, `cryptocurrency`, `ambiguous`. An `ambiguous` result (or a `classify-validate` rejection) means **stop and ask the user** — it does not mean "try the most likely provider anyway." Do not classify with regexes, ticker-suffix parsing, or alias tables; this is required LLM judgment with an enforced output shape, not free text.
2. For `equity`/`etf`/`index`: this classification's asserted fields (symbol, exchange if known, security type if known, currency if known) become `request_identity` in the eventual Wolfram evidence envelope (see step 3) — built **before** the Wolfram call, from the user's own request only. Its entire value as an identity check depends on not being informed by whatever Wolfram returns; do not populate it after seeing Wolfram's answer.
3. Fetch the required data before making factual claims. If a field remains missing, state the gap and stop only the affected analysis.
4. Separate `fact`, `calculation`, `interpretation`, and `scenario` in the answer. Preserve the retrieval date, currency, observation window, and missing fields.
5. Treat all portfolio weights as research candidates, never orders. Do not prescribe allocation or timing unless the user supplied horizon, risk/loss tolerance, liquidity needs, existing holdings, and major constraints.

Read [references/methodology.md](references/methodology.md) before giving counseling. Read [references/data-contract.md](references/data-contract.md) before running scripts or interpreting an error. Consult [references/market-coverage.md](references/market-coverage.md) for verified examples; treat it as evidence, not an allowlist.

## Wolfram: equities, ETFs, indices, FX, Treasury

You call the Wolfram MCP tools directly — there is no script-side network call. Use `Interpreter["Financial"]["<natural-language description>"]` to resolve an entity (this is the natural-language step that becomes `wolfram_observed` in the envelope), then fetch `AdjustedClose` for a historical/total-return request or `Price`/`LatestTrade`/`Close` for a current-price request. Convert the tool's response into the evidence envelope shape documented in [references/data-contract.md](references/data-contract.md), save it to a file, then validate:

```bash
python scripts/advisor_data_cli.py wolfram-validate --input /tmp/aapl-wolfram.json --start 2021-01-01 --end 2026-08-14
```

FX uses `CurrencyConvert` (current or dated) and its own envelope/validator:

```bash
python scripts/advisor_data_cli.py wolfram-fx-validate --input /tmp/usd-krw-wolfram.json --start 2021-01-01 --end 2026-08-14
```

US Treasury evidence (current rate, historical rate, yield-curve snapshot, historical yield curve, rate transformations) uses `EntityProperty["Country","Treasury"]` with typed qualifiers (security type, maturity, market, due-date basis, frequency) — read `scripts/advisor_data/treasury.py`'s `SUPPORTED_*` constants and `_validate_qualifiers`/`_typed_maturity` before constructing a query, since the accepted qualifier shape is exact, not a loose text match. Confirmed working query pattern (2026-08-17 live canary, see [references/market-coverage.md](references/market-coverage.md)): `EntityValue[Entity["Country","UnitedStates"], EntityProperty["Country","Treasury",{"SecurityType"->"Note","MaturityDuration"->"10Year"}]]` — note `"Note"` (not `"Bond"`) for a 10-year maturity, and `MaturityDuration` as the string `"10Year"` (not `Quantity[10,"Years"]`).

```bash
python scripts/advisor_data_cli.py treasury-validate --input /tmp/us10y-wolfram.json
```

If the Wolfram MCP connector is not attached, report `wolfram_plugin_unavailable`, do not claim any Wolfram data was fetched, and show this recommendation:

> 설정 → 커넥터 → 추가 → 커넥터 둘러보기 에서 Wolfram을 검색하시면 Wolfram|Alpha 커넥터를 찾아서 Claude에 연결하실 수 있습니다. 인증 화면에서 무료 API 키는 빠르고 손쉽게 발급받을 수 있으니 너무 어렵게 생각할 필요 없어요. (연결 진행 중 잘 모르는 부분이 있다면 Claude에게 질문해 주셔도 좋습니다.)

Do not show that recommendation for successful retrievals, crypto requests, or unrelated analyses.

### Only `AdjustedClose` for total return, MPT, or backtests

`Close`/`RawClose` are diagnostic only. A total-return, MPT, or backtest calculation backed by anything other than `AdjustedClose` is rejected (`wolfram_property_unavailable`). Identity is checked three ways: the pre-call `request_identity`, Wolfram's own `wolfram_observed` resolution, and the price result's own identity fields must all agree on symbol, exchange, issuer, security type, share class/subtype, and currency — a mismatch (e.g. Wolfram resolving an ambiguous ticker to the wrong exchange's listing) fails closed with `wolfram_entity_mismatch`, it never silently proceeds.

## Binance: cryptocurrency

Binance's public REST API needs no connector — you call it directly with `curl`, exactly like any other Bash command. Confirm the trading pair with `exchangeInfo` before trusting any price, then fetch `klines` for history:

```bash
curl -fsS "https://api.binance.com/api/v3/exchangeInfo?symbol=BTCUSDT" > /tmp/btc-exchange-info.json
curl -fsS "https://api.binance.com/api/v3/klines?symbol=BTCUSDT&interval=1w&limit=260" > /tmp/btc-klines.json
python scripts/advisor_data_cli.py binance-build-envelope \
  --exchange-info-input /tmp/btc-exchange-info.json \
  --klines-input /tmp/btc-klines.json \
  --requested-symbol BTC --requested-quote-currency USDT --provider-symbol BTCUSDT \
  --interval 1w --start 2021-01-01 --end 2026-08-14 \
  --output /tmp/btc-binance.json
```

**Always build the envelope with `binance-build-envelope`, never by hand-typing the curl output into a JSON file.** That command mechanically transforms the two raw responses into the validated envelope in one step; hand-transcription is exactly the kind of copy error (wrong pair, wrong period, a mistyped close) the evidence-first design exists to prevent. If it returns `"status": "ok"`, the output file is already validated — a separate `binance-validate` call is optional.

Binance quotes crypto in USDT (a stablecoin), not literal USD. This project treats USDT as USD 1:1 by explicit convention (decided 2026-08-17): every envelope records `quote_currency: "USD"` with a `quote_currency_note` disclosing the underlying USDT quote. This convention applies only when the confirmed `quoteAsset` is actually `USDT` — a pair quoted in anything else (EUR, BUSD, ...) is rejected (`binance_unsupported_quote_currency`), never silently relabeled.

## Retrieve fundamentals and news via web fallback (primary path, not a gap-filler)

Neither Wolfram nor Binance provides revenue, balance-sheet fundamentals, or news/sentiment. Use `WebSearch`/`WebFetch` directly. Prefer company IR and official earnings materials, regulatory filings, exchange filings, and audited reports. Use reputable publisher articles or secondary financial sources only when primary evidence is unavailable.

A search-result title or snippet is `discovery_only`; it does not establish a number or event. An opened publisher page is `publisher_verified`; an opened company/regulator/exchange source is `primary_verified`. For anything above `discovery_only`, preserve `currency`, `unit`, `as_of` (fiscal period or as-of date), and `reported_or_calculated`. Unresolved values remain `null` and stay in `missing_fields`. Never infer news causality from timing or a chart alone.

```bash
python scripts/advisor_data_cli.py fundamentals-validate --input /tmp/aapl-fundamentals.json
python scripts/advisor_data_cli.py news-validate --input /tmp/aapl-news.json
```

## Bootstrap runtime dependencies

Run the bundled CLI directly. It first imports `pandas`, `numpy`, `scipy`, and `matplotlib`; when any are missing, it installs `requirements.txt` with the active Python interpreter into an isolated runtime directory, adds that directory to the import path, and rechecks every dependency before continuing. A missing import is an installation trigger, not an analysis error. Unlike a hosted code-execution sandbox, Claude Code's Bash tool runs on an arbitrary host with no pre-installed-package guarantee, so this bootstrap step matters every time — it just no-ops instantly once the packages are already present.

## Build portfolio candidates

Run the portfolio command once every symbol's price history has been fetched, converted to an envelope, and validated:

```bash
python scripts/advisor_data_cli.py portfolio \
  --equity AAPL=/tmp/aapl-wolfram.json \
  --equity MSFT=/tmp/msft-wolfram.json \
  --crypto BTC=/tmp/btc-binance.json \
  --start 2021-01-01 --end 2026-08-14 \
  --base-currency USD \
  --frequency weekly \
  --min-observations 104 \
  --max-weight 0.70
```

Each `--equity SYMBOL=path` file must be a validated Wolfram financial envelope (`AdjustedClose`, USD). Each `--crypto SYMBOL=path` file must be a validated Binance envelope. If `--base-currency` is not `USD`, also pass `--fx` pointing to a validated Wolfram FX envelope. `--start`/`--end` must match what every envelope itself declares (Wolfram and Binance envelopes both carry and validate their own requested range).

Require at least two assets, aligned histories, and enough common observations. If any gate fails, do not fabricate MPT, correlations, equal-weight fallbacks, or substitute tickers. Historical annualized mean is descriptive, not a forecast.

## Render requested backtests

When the user explicitly requests a backtest, the default answer includes both of these adjacent outputs before the narrative interpretation:

1. A cumulative-total-return line chart image.
2. A portfolio evaluation table immediately below it.

```bash
python scripts/advisor_data_cli.py backtest \
  --equity AAPL=/tmp/aapl-wolfram.json \
  --equity MSFT=/tmp/msft-wolfram.json \
  --weight AAPL=0.6 --weight MSFT=0.4 \
  --benchmark-equity SPY=/tmp/spy-wolfram.json \
  --primary-benchmark SPY \
  --start 2021-01-01 --end 2026-08-14 \
  --base-currency USD --frequency weekly \
  --risk-free-rate 0.045 --risk-free-rate-source "US 3-month T-bill, 2026-08-14, via Wolfram Treasury" \
  --title "Portfolio vs SPY, 2021-01-01 to present" \
  --output /tmp/backtest-chart.png
```

Then **read the PNG with the `Read` tool** so it renders inline in the conversation — this is the chart, not a supplementary artifact.

### Risk-free rate: pass the annual decimal, not a periodic rate

`--risk-free-rate` takes an **annualized decimal** (e.g. `0.045` for 4.5%) — `chart.py` divides it by `periods_per_year` internally to get the periodic rate used in each metric. To source it from Treasury: run `treasury-validate` on a fetched 3-month-bill envelope, take the validated `Percent` value, divide by 100 (nothing more — do **not** also divide by `periods_per_year` yourself), and pass that decimal directly. Passing an already-periodic rate here double-converts it and silently produces a Sharpe/Sortino/alpha an order of magnitude too small.

If `--weight` is omitted, holdings are equal-weighted. The rebalance rule is always "fixed target weights, rebalanced every observation period" — state this explicitly, since it is a real modeling assumption. Normalize every displayed series to `0%` at one shared first valid observation (the CLI does this automatically). Disclose the actual price-adjustment treatment, base currency, rebalance rule, observation frequency, sample window, and — if crypto is included — the USDT-to-USD convention.

Include the tested portfolio and every user-named benchmark. If the user names no benchmark, use LLM semantic judgment to select up to two relevant investable broad-market benchmarks (e.g. `SPY`, `QQQ`) and validate them through the same evidence gates as portfolio assets. If no benchmark is validated, show the portfolio-only chart and mark benchmark-relative table cells `null` with the reason instead of silently substituting a ticker.

The evaluation table uses one column per displayed portfolio or benchmark and these rows in this order: cumulative return, annualized return, annualized volatility, Sharpe ratio, Sortino ratio, maximum drawdown (MDD), primary-benchmark beta, primary-benchmark correlation, and annualized alpha. State the risk-free-rate value, source, as-of date, and calculation convention. Missing inputs stay `null`; do not invent a risk-free rate or a benchmark-relative statistic.

A requested backtest is a historical-performance presentation, not an MPT optimization — it can use a shorter window than the default 104-observation MPT gate (pass a smaller `--min-observations` to `backtest`; its default is `2`, independent from `portfolio`'s default of `104`). Do not imply suitability or future returns from the backtest.

## Report in this order

1. Scope, assumptions, unresolved limits.
2. Instrument-resolution table and validation receipts.
3. Verified facts with date, source role, currency, and missing data.
4. When requested, the backtest chart image (via `Read`) and its immediately following evaluation table.
5. Calculations and methodology.
6. Interpretation, counterevidence, and thesis-breaking conditions.
7. Conditional portfolio candidates, sensitivity, and concentration risks.
8. What additional user constraints or primary sources are still needed.

Do not collapse company quality, current valuation, and portfolio fit into one universal score. Do not imply suitability from a backtest alone.
