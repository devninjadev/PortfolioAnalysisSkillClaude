# evidence-first-portfolio-advisor (Claude Code port)

A Claude Code port of [devninjadev/PortfolioAnalysisSkillChatGPT](https://github.com/devninjadev/PortfolioAnalysisSkillChatGPT), adapted for Claude Code's chat-based agent environment instead of ChatGPT.

## What changed from the ChatGPT version

- **Data providers**: Yahoo Finance + Alpaca (ChatGPT plugins with no Claude equivalent) replaced with:
  - **Wolfram** (`WolframAlpha`/`WolframContext`/`WolframLanguageEvaluator` MCP tools) for equities, ETFs, indices, FX, and US Treasury yields.
  - **Binance's public REST API** (`exchangeInfo`, `ticker/price`, `klines` — no key required) for cryptocurrency.
  - **Web search/fetch** as the primary path (not a fallback) for news and any fundamentals Wolfram doesn't provide (revenue, balance-sheet items).
- **Routing**: a fixed per-asset-class router instead of a fallback chain — each asset class has exactly one authoritative provider.
- **Identity verification**: a three-way check (`request_identity`, established from the user's own request *before* any provider call; the provider's own resolved identity; and the price result's identity) replaces the original's Yahoo-candidate cross-check, since there is no second independent provider in this port. Verified against a real Wolfram misresolution during testing (a bare `HYG` query resolved to an unrelated London-listed vehicle instead of the intended NYSE Arca ETF) — the check caught it.
- **Charts**: matplotlib PNG rendered inline via Claude Code's `Read` tool, same fidelity as the original ChatGPT skill's actual output (which was also a static matplotlib image despite its "built-in interactive chart" description).

See [SKILL.md](SKILL.md) for the full skill definition and [references/](references/) for the data contracts, methodology, and dated market-coverage findings.

## Install

Copy this repository's contents into `.claude/skills/evidence-first-portfolio-advisor/` in a Claude Code project. Requires a Wolfram|Alpha MCP connector for equity/ETF/index/FX/Treasury data; crypto via Binance needs no connector (plain HTTPS).

## Tests

```bash
cd .claude/skills/evidence-first-portfolio-advisor
python3 -m unittest discover -s tests -v
```
