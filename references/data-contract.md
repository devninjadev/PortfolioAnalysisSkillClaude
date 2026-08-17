# 데이터 계약과 실행 조건

## 런타임 요구사항

- Python 3.10 이상.
- `requirements.txt`의 `pandas`, `numpy`, `scipy`, `matplotlib`.
- Claude Code에 연결된 **Wolfram|Alpha MCP 커넥터** (`WolframAlpha`, `WolframContext`, `WolframLanguageEvaluator`) — 주식/ETF/지수/FX/국채의 유일한 경로.
- 크립토는 커넥터가 필요 없다 — Binance 공개 REST API(`exchangeInfo`, `ticker/price`, `klines`)를 `curl`로 직접 호출한다.
- 재현 가능한 분석을 위해 저장된 JSON 응답, 실행 시각, 인수, 오류 JSON을 보존할 수 있는 파일 공간.

CLI(`scripts/advisor_data_cli.py`)는 시작할 때 네 패키지의 import를 검사한다. 하나라도 없으면 같은 Python 인터프리터로 `requirements.txt`를 격리된 런타임 디렉터리에 자동 설치하고, 그 경로를 import 경로 맨 앞에 추가한 뒤 다시 검사한다. 첫 `ModuleNotFoundError`는 오류가 아니라 설치 트리거다. 기존 패키지가 모두 import되면 설치를 생략한다.

**이 CLI는 Binance `klines`/`exchangeInfo` 원본 JSON을 봉투로 변환하는 `binance-build-envelope` 한 커맨드를 제외하면 네트워크를 전혀 쓰지 않는다.** Wolfram 데이터는 전부 Claude가 MCP 툴콜로 직접 가져와 증거 봉투로 변환한 뒤 CLI에 넘긴다. Binance는 Claude가 `curl`로 직접 가져와 원본 그대로 저장한 뒤, `binance-build-envelope`가 그 원본을 기계적으로 봉투로 바꾼다 — 손으로 옮겨 적지 않는다. CLI 자체는 검증·정규화·계산만 한다.

## 라우팅 — 폴백 체인이 아니라 고정 라우터

자산군마다 권위 있는 소스가 정확히 하나다. "이 소스가 실패하면 다음 소스로" 같은 동작은 없다 — 한 레인의 실패는 그 자산의 분석만 중단시키고, 다른 레인의 소스를 대신 부르지 않는다.

| 자산군 | 프로바이더 |
|---|---|
| 주식, ETF, 지수, FX | Wolfram MCP 툴 |
| 미 국채 / 무위험이자율 | Wolfram MCP 툴 |
| 크립토 | Binance 공개 REST API |
| 뉴스, Wolfram이 못 주는 펀더멘털(매출·재무제표) | opened-web-source |

## 분류 계약

프로바이더를 부르기 전에 LLM이 다음 닫힌 스키마로 분류하고, `classify-validate`로 검증받는다:

```json
{
  "instrument_class": "equity",
  "user_label": "애플",
  "confidence": "high",
  "provider_query_description": "Resolve 'Apple Inc' as a US-listed equity via Interpreter[\"Financial\"]."
}
```

`instrument_class`는 `equity`/`etf`/`index`/`fx`/`treasury`/`cryptocurrency`/`ambiguous` 중 하나여야 한다. `ambiguous`는 `ambiguity_reason`을 요구하고, 그 외는 `provider_query_description`을 요구한다. `confidence`는 `high`/`medium`/`low` 중 하나. `ambiguous`거나 검증 실패면 그 어떤 프로바이더도 부르지 않고 사용자에게 되묻는다.

## Wolfram 재무 증거 봉투 (주식/ETF/지수)

```json
{
  "schema_version": 1,
  "provider": "wolfram",
  "evidence_kind": "financial_history",
  "symbol": "AAPL",
  "provider_entity": "NASDAQ:AAPL",
  "requested_property": "AdjustedClose",
  "required_price_basis": "adjusted_total_return",
  "classification_evidence": {
    "request_identity": {
      "symbol": "AAPL", "exchange": "NASDAQ", "issuer": "Apple Inc.",
      "security_type": "Equity", "share_class": "CommonStock", "currency": "USD"
    },
    "wolfram_observed": {
      "provider_entity": "NASDAQ:AAPL", "symbol": "AAPL", "exchange": "NASDAQ",
      "issuer": "Apple Inc.", "security_type": "Equity",
      "share_class": "CommonStock", "currency": "USD"
    }
  },
  "primary_failure": null,
  "request": {"start": "2021-01-01", "end": "2026-08-14"},
  "result": {
    "entity_type": "Financial", "entity": "NASDAQ:AAPL", "symbol": "AAPL",
    "exchange": "NASDAQ", "issuer": "Apple Inc.", "security_type": "Equity",
    "share_class": "CommonStock", "currency": "USD", "property": "AdjustedClose",
    "unit": {"name": "USDollars", "canonical_currency": "USD", "quantity_kind": "monetary"},
    "observations": [{"timestamp": "2021-01-04T00:00:00Z", "value": 129.41}]
  },
  "sources": [{"name": "Wolfram FinancialData"}],
  "retrieved_at": "2026-08-17T00:00:00Z"
}
```

**신원 검증은 3자 대조다**, 업스트림의 `yahoo_candidate`를 그대로 쓰지 않는다:

- `request_identity` — Wolfram을 부르기 **전에**, 사용자 요청만으로 구성. 사용자가 실제로 명시한 필드만 채워도 되고, 채운 필드만 대조한다(빈 값은 비교 대상에서 빠짐 — 통상적인 요청은 거래소/발행사까지 안 밝히기 때문). 단, 최소 한 필드는 있어야 한다(비어 있으면 `wolfram_entity_mismatch`).
- `wolfram_observed` — Wolfram이 실제로 반환한 신원.
- `result`의 신원 필드 — 실제 가격 결과에 붙은 entity/property/unit/currency.

`wolfram_observed` vs `result`는 같은 응답에서 나온 것이라 베껴 쓰기 실수만 잡는다. `request_identity` vs `wolfram_observed`가 진짜 독립 검증이다 — Wolfram이 모호한 티커(예: `HYG`)를 엉뚱한 거래소 종목으로 잘못 해석해도, 사용자가 처음에 명시한 거래소/증권유형과 다르면 여기서 걸린다.

- **총수익률/MPT/백테스트는 `AdjustedClose`만 허용.** `Close`/`RawClose`는 진단용일 뿐 계산에 못 들어간다.
- 관측치는 양수·유한해야 하고, 중복 타임스탬프는 값이 일치해야 한다.
- 요청 범위(`request.start/end`)는 CLI 인자와 정확히 일치해야 한다(`wolfram_request_mismatch`).
- `AdjustedClose` 이력은 요청 시작/종료 지점에서 최대 7일까지만 어긋나도 허용(`wolfram_history_incomplete`).

## Wolfram FX 증거 봉투

`wolfram_fx.py`가 검증. Yahoo 실패를 요구하던 업스트림의 `primary_failure` 게이트는 제거됨 — 여기선 Wolfram FX가 폴백이 아니라 1차 경로이기 때문. `CurrencyConvert`로 얻은 직접/역방향 페어를 항상 "USD per 1 currency unit"으로 정규화한다.

## Wolfram 국채 증거 봉투 + 무위험이자율 계약

`treasury.py`(업스트림 그대로 승계)가 검증. `SecurityType`(`Bill`/`Note`/`Bond`/`TIPS`), `Market`(`AuctionAverage`/`SecondaryMarket`), `DueDate`(`ConstantMaturity`), `Frequency`, 타입 있는 `MaturityDuration`/`CouponRate`/`Date` 조합을 검증하며, 존재하지 않는 만기를 근처 만기로 대체하지 않는다(`Missing`은 `Missing`으로 남는다).

무위험이자율은 `align_periodic_risk_free`가 연율(Percent)을 기간별 수익률로 변환하는 공식을 갖고 있지만, **이 CLI의 `backtest` 커맨드에는 연결돼 있지 않다.** `backtest --risk-free-rate`는 그냥 연율 소수(`0.045`)를 받아서 `chart.py`가 내부적으로 `periods_per_year`로 나눈다. Treasury에서 값을 가져올 땐: `treasury-validate`로 검증된 연율 `Percent`를 100으로만 나누고, 그 값을 그대로 `--risk-free-rate`에 넘긴다 — 기간으로 또 나누면 이중 변환이 되어 샤프/소르티노/알파가 실제보다 훨씬 작게 나온다.

## Binance 크립토 증거 봉투

```json
{
  "schema_version": 1,
  "provider": "binance",
  "evidence_kind": "crypto_price_history",
  "requested_symbol": "BTC",
  "requested_quote_currency": "USDT",
  "provider_symbol": "BTCUSDT",
  "exchange_info_confirmed": {"symbol": "BTCUSDT", "status": "TRADING", "baseAsset": "BTC", "quoteAsset": "USDT"},
  "request": {"start": "2021-01-01", "end": "2026-08-14", "interval": "1w"},
  "result": {"observations": [{"open_time": "2021-01-04T00:00:00Z", "open": 0, "high": 0, "low": 0, "close": 0, "volume": 0}]},
  "sources": [{"name": "Binance Public REST API", "url": "https://api.binance.com"}],
  "retrieved_at": "2026-08-17T00:00:00Z"
}
```

- `exchange_info_confirmed`는 `symbol`뿐 아니라 `baseAsset`/`quoteAsset`도 요청값과 정확히 일치해야 한다(`binance_symbol_unavailable`). `status`는 반드시 `TRADING`.
- `quote_currency`/`quote_currency_note`는 봉투에 적힌 값을 그대로 믿지 않고, **검증기가 확인된 `quoteAsset`으로부터 직접 계산한다.** `quoteAsset`이 정확히 `USDT`일 때만 `quote_currency: "USD"` + 고정 disclosure 문구(USDT 1:1 관례, 2026-08-17 결정)를 붙인다. 그 외 quoteAsset(EUR, BUSD 등)은 `binance_unsupported_quote_currency`로 거부 — 조용히 USD로 치환하지 않는다.
- 요청 범위(`request.start/end`)도 Wolfram과 동일하게 CLI 인자와 정확히 일치해야 한다(`binance_request_mismatch`).
- `binance-build-envelope` 커맨드가 원본 `exchangeInfo`/`klines` JSON에서 이 봉투를 기계적으로 만든다 — 아직 닫히지 않은(현재 진행 중인) 캔들은 자동으로 제외된다.

## 뉴스·펀더멘털 웹 폴백 계약

원본 ChatGPT 스킬의 계약을 그대로 이식: 검색 결과 제목/스니펫은 `discovery_only`, 연 발행자 페이지는 `publisher_verified`, 연 회사/규제기관/거래소 원문은 `primary_verified`. `discovery_only`보다 높은 등급은 `currency`/`unit`/`as_of`/`reported_or_calculated`(`reported` 또는 `calculated`)를 반드시 포함해야 한다(`fundamentals-validate`가 강제). `retrieved_at`은 유효한 타임스탬프여야 한다. 미해결 값은 `null`로 남기고 `missing_fields`에 기록한다. 뉴스는 타이밍만으로 인과관계를 확정하지 않는다.

## 오류 계약

CLI 성공은 표준출력 JSON과 종료코드 0이다. 데이터 게이트 실패는 표준에러 JSON과 종료코드 2, 의존성 부트스트랩 실패도 종료코드 2, 예상하지 못한 실패는 종료코드 3이다.

의존성 오류 코드: `requirements_missing`, `dependency_install_failed`, `dependency_import_failed`.

Wolfram 오류 코드: `wolfram_plugin_unavailable`, `wolfram_interpretation_failed`, `wolfram_entity_mismatch`, `wolfram_property_unavailable`, `wolfram_history_unavailable`, `wolfram_history_incomplete`, `wolfram_schema_error`, `wolfram_request_mismatch`, `wolfram_unit_mismatch`, `wolfram_source_unavailable`, `wolfram_recent_price_stale`.

Wolfram FX 오류 코드: `wolfram_fx_schema_error`, `wolfram_fx_pair_mismatch`, `wolfram_fx_unit_mismatch`, `wolfram_fx_history_unavailable`, `wolfram_fx_history_incomplete`, `wolfram_fx_source_unavailable`.

Treasury 오류 코드: `treasury_series_unavailable`, `treasury_maturity_unavailable`, `treasury_alignment_failed`, `risk_free_rate_unavailable`.

Binance 오류 코드: `binance_schema_error`, `binance_symbol_unavailable`, `binance_history_unavailable`, `binance_unsupported_quote_currency`, `binance_request_mismatch`.

분류·웹폴백 오류 코드: `classification_schema_error`, `web_fallback_schema_error`.

계산 오류 코드: `unsupported_asset_currency`(Wolfram 자산이 USD가 아님), `insufficient_assets`, `insufficient_history`, `non_finite_returns`, `degenerate_covariance`, `infeasible_constraints`, `optimization_failed`, `evidence_workspace_invalid`.

오류가 난 분석 부분만 중단한다. 단, 신원 검증 실패는 그 자산에 의존하는 가격·포트폴리오 분석 전체를 막는다.
