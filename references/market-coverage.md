# 시장 범위와 실데이터 검증 목록

## 지원 정책

이 스킬은 **Wolfram이 다루는 USD 표시 주식/ETF/지수/FX/미 국채와, Binance가 다루는 크립토**를 지원한다. 아래는 허용 목록이 아니라 실제 도구 응답으로 확인한 경로의 영수증이다 — 여기 없다고 반드시 안 되는 것도 아니고, 여기 있다고 항상 되는 것도 아니다.

## 2026-08-17 실데이터 검증 (설계 단계)

| 항목 | 방법 | 결과 |
|---|---|---|
| 미국 주식 자연어 해석 | `Interpreter["Financial"]["AAPL stock"]` | `Entity["Financial","NASDAQ:AAPL"]`로 정상 해석 |
| 미국 주식 프로퍼티 범위 | `EntityProperties["Financial"]` 전수 확인 (70개) | `Price`/`LatestTrade`/`AdjustedClose`/`Dividend*`/`EarningsPerShare`/`PriceEarningsRatio`/`MarketCap`/`Volume`/`Range52Week` 등 확인. **`Revenue`/재무제표/뉴스/감성 관련 필드 전무** — 구조적으로 없음 |
| FX 현재가/과거 특정일 | `CurrencyConvert` | USD→KRW 현재가, 과거 특정 날짜(2020-01-02) 모두 정상 |
| 미 국채 기본 조회 | `EntityProperty["Country","Treasury"]` | 기본 조회로 실제 수익률(4.63%) 반환 확인. **정확한 qualifier 객체 문법(만기·시장·빈도 조합)은 이 시점에 미해결** — Task 10 라이브 캐너리로 재확인 필요 |
| 크립토(BTC) 구조화 해석 | `Interpreter["Financial"]["Bitcoin"]` | **명시적 `InterpretationFailure`** — Wolfram의 Financial 엔티티 체계는 순수 크립토를 다루지 않음. `WolframAlpha` 자연어 툴은 답을 주지만 텍스트+차트 이미지일 뿐 구조화 시계열이 아님 → 크립토는 Binance로 분리 |
| 한국 주식(005930.KS) 이름 조회 | `FinancialData["005930.KS","Name"]` | `"Samsung Electronics Co Ltd"` 반환 — 이름 조회는 됨 |
| 한국 주식(005930.KS) 가격 조회 | `FinancialData["005930.KS","Price"]` | `Missing` — **미해결.** 지원/미지원 단정하지 않음, Task 10에서 재확인 예정 |
| 한국 주식 통화(KRW) 계산 경로 | `wolfram.py`의 `MONETARY_UNIT_CURRENCIES` | `USDollars`→USD, `Euros`→EUR만 인식. **KRW를 포함해 그 외 통화는 가격 조회가 됐더라도 `wolfram_unit_mismatch`로 구조적으로 차단됨** (별도로 `unsupported_asset_currency` 가드까지 갈 필요도 없음) |
| Binance exchangeInfo | `GET /api/v3/exchangeInfo?symbol=BTCUSDT` | 정상 응답, `status`/`baseAsset`/`quoteAsset` 확인 |
| Binance klines | `GET /api/v3/klines?symbol=BTCUSDT&interval=1w&limit=3` | 정상 응답, OHLCV 배열 확인. 별도 API 키 불필요 |
| Binance rate limit | `exchangeInfo` 응답의 `rateLimits` | 분당 6000 request-weight — Alpha Vantage의 하루 25회보다 훨씬 넉넉함 |

## 라이브 캐너리 (2026-08-17, 구현 완료 후 실제 코드로 실행)

설계 단계 조사(위 표)와 달리 이 표는 구현이 끝난 코드(`wolfram-validate`/`binance-validate`/`binance-build-envelope`/`treasury-validate`)를 실제로 통과했는지까지 확인한 결과다.

| 항목 | 결과 |
|---|---|
| AAPL 정확한 엔티티 + `AdjustedClose` 이력 | **통과.** `FinancialData["AAPL","AdjustedClose",{날짜범위}]`로 20일치(2026-01-02~01-30) 실데이터 수신, `wolfram-validate` 정상 통과(`coverage_status: endpoint_tolerated`, 시작/종료 각 1일/2일 오차는 허용 범위 내) |
| `005930.KS` 가격 조회 가능 여부 재확인 | **미지원 확인.** `FinancialData["005930.KS","Price"]`와 `"AdjustedClose"` 둘 다 `Missing["NotAvailable"]`. `Interpreter["Financial"]["Samsung Electronics stock"]`도 `InterpretationFailure`. 이름 조회(`"Name"`)만 되고 실제 가격 데이터는 이 시점 기준 불가로 최종 확인 |
| BTCUSDT klines + exchangeInfo 확인 | **통과.** 실제 `curl`로 받은 원본 JSON을 `binance-build-envelope`에 넣어 봉투 생성 + 내부 검증 자동 통과 (별도 `binance-validate` 불필요할 정도로 한 번에 확인됨) |
| 존재하지 않는 Binance 페어 | **통과, 단 예상과 다른 코드.** `exchangeInfo?symbol=NOTAREALPAIR`는 `symbols: []`가 아니라 아예 `{"code":-1121,"msg":"Invalid symbol."}`(HTTP 400) 형태로 응답 — `symbols` 키 자체가 없어서 `binance_symbol_unavailable`이 아니라 `binance_schema_error`로 거부됨. 둘 다 "조작된 매치를 만들지 않는다"는 목표는 달성하지만, 정확한 코드는 응답 형태에 따라 갈린다는 걸 기록 |
| 명목 만기 국채 1건 + TIPS 1건 | **통과, 중요한 문법 정정 포함.** `EntityValue[Entity["Country","UnitalStates"], EntityProperty["Country","Treasury",{"SecurityType"->"Note","MaturityDuration"->"10Year"}]]` (10년물은 `"Bond"`가 아니라 `"Note"`, `MaturityDuration`은 `Quantity[10,"Years"]`가 아니라 문자열 `"10Year"`) → 4.63% 실수신. TIPS는 `"SecurityType"->"TIPS"`로 2.39% 실수신. 둘 다 `treasury-validate` 통과(`evidence_tier: provider_confirmed`, `exact_qualifier_status: confirmed`) |
| 의도적으로 존재하지 않는 국채 만기 | **통과.** `"SecurityType"->"Bill","MaturityDuration"->"2Month"`(및 `"4Month"`)는 실제로 `Missing["NotAvailable"]` 반환. 이 결과를 봉투에 넣어 `treasury-validate` 실행 시 근처 만기로 대체하지 않고 정확히 `treasury_maturity_unavailable`로 실패 |
| 모호한 티커(`HYG`) 신원 해석 | **통과 — 그리고 실제로 중요한 사례를 잡아냄.** `Interpreter["Financial"]["HYG"]`가 **런던증권거래소 상장 "Seneca Growth Capital VCT"(GBP)**로 해석됨 — 대부분의 사용자가 `HYG`로 의도하는 미국 상장 iShares 하이일드 회사채 ETF(NYSE Arca, USD)가 전혀 아니다. 더 자세한 자연어("HYG ETF", "iShares HYG")로 재시도해도 해석 자체가 실패하거나 같은 오답으로 수렴 — Wolfram 지식베이스 자체의 한계이지 표현 방식 문제가 아님. 이 실제 오답을 `wolfram-validate`에 넣어 확인한 결과, `request_identity`(exchange: NYSEArca, currency: USD)와 `wolfram_observed`(exchange: LondonStockExchange, currency: GBP)가 정확히 `wolfram_entity_mismatch`(field: exchange)로 걸려 차단됨. Yahoo 교차검증을 없앤 대신 넣은 `request_identity` 체크가 실전에서 실제로 작동함을 실증 |

## 새 종목 시도 절차

1. LLM이 분류 스키마(`instrument_class` 등)를 만들고 `classify-validate`를 통과시킨다.
2. 주식/ETF/지수는 `Interpreter["Financial"]`로 자연어 해석하고, 해석 전에 만든 `request_identity`와 대조한다.
3. 크립토는 `exchangeInfo`로 `baseAsset`/`quoteAsset`/`status`를 독립 확인한다.
4. 두 자산 이상의 작은 포트폴리오로 가격 정렬과 공통 관측치 계산을 확인한다.
5. 성공 영수증이 있을 때만 "검증 완료"로 표기한다. `Missing`이나 신원 불일치가 나오면 그 자산만 빼고, 근처 값으로 대체하지 않는다.
