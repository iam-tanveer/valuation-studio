# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

- **Primary (Personal Research Workbench):** Fundamental equity analyst / value investor running local live Gemini + SEC EDGAR valuations, auditing 10-year Ginzu DCF schedules, stress-testing drivers in real time, and monitoring falsifiable signposts across quarters.
- **Secondary (Public Showcase Visitors):** Peers, hiring managers, recruiters, and fellow investors exploring the deployed Vercel Public Showcase (`VALUATION_SHOWCASE_MODE=1`) to evaluate the 347+ pre-computed studies, interactive What-If & Reverse-DCF heatmaps, and 110-equity anonymized Blind Backtest Lab.

## Product Purpose

Damodaran Valuation Studio automates intrinsic equity valuation around Aswath Damodaran's *Story -> Numbers -> Value* FCFF Ginzu framework. Success means an analyst or showcase visitor can inspect a company's intrinsic value verdict, audit the SEC-filing narrative and 3P guardrails behind every driver, stress-test growth/margin/WACC/reinvestment assumptions in under 5ms, review blind historical backtest evidence, and screen the full equity universe without friction.

## Positioning

Unlike black-box stock screeners or generic AI chat summaries, Valuation Studio grounds Bear, Base, and Bull operating assumptions in point-in-time SEC 10-K, 10-Q, and 8-K evidence, executes deterministic cell-for-cell Damodaran FCFF Ginzu math locally (R&D capitalization, operating leases, synthetic credit ratings, NOL carryforwards, employee option dilution, and 5,000-draw correlated Monte Carlo), checks every valuation against automated Possible/Plausible/Probable (3P) diagnostics, and proves out-of-sample discipline via a de-identified multi-cohort Blind Backtest Lab.

## Operating Context

- **Dual environment:** Runs locally (`python app.py` at `http://localhost:8050` with live 7-stage SSE pipeline) and on Vercel (`vercel_app.py` FastAPI ASGI entrypoint in Public Showcase mode).
- **Lighting & session length:** Used across both daytime office/desktop research sessions and extended low-light / evening analysis sessions, requiring first-class daylight and low-light themes that keep dense financial tables, Plotly charts, and long-form filing theses legible.
- **Core workflows (4 tabs):**
  1. Company Valuation Studio (executive verdict, scenario switching, narrative/filing evidence, 3P diagnostics, driver hypotheses, scenario theses, falsifiable signposts, market story synthesis, industry quartile benchmarks, valuation charts, Monte Carlo distribution, 10-year Ginzu DCF schedule, and ticker valuation history)
  2. Interactive What-If & Heatmaps (7 real-time DCF driver sliders, 5x5 Growth-vs-Margin and WACC-vs-Sales/Cap sensitivity grids, and dynamic FCFF/ROIC trajectory)
  3. Blind Backtest Lab (multi-cohort anonymized backtest scorecard, MAE/Spearman Rank IC/Alpha Hit metrics, comparative bar charts, and company-by-company results table)
  4. S&P 500 Universe Screener (cross-sectional upside vs. margin scatter plot, searchable/filterable universe table, and one-click hydration into Tab 1)

## Capabilities and Constraints

- **Single-file web template:** Served directly from `templates/index.html` by both `app.py` and `vercel_app.py`, using Plotly.js (`2.35.2`) for interactive charts and zero frontend build step.
- **Domain terminology (`GLOSSARY.md`):** Preserve exact domain vocabulary (Company Snapshot, Valuation Policy, Scenario Assumptions, Valuation Result, Valuation Study, Evidence Dossier, Historical DNA, Driver Hypotheses, Falsifiable Signposts, 3P Diagnostic Card, Market Story Synthesis).
- **Test & API contracts:** Preserve all existing element IDs, JS functions, SSE streaming protocol (`/api/value`), What-If simulation endpoint (`/api/simulate`), history endpoint (`/api/history`), XSS escaping, showcase-mode behaviors, and assertions in `tests/test_frontend_template.py`, `tests/test_e2e_dashboard.py`, and `tests/test_backtester_and_ui.py`.
- **No fabricated claims:** Never invent financial metrics, accuracy numbers, or data outside the live/saved backend payloads; never display legacy "DeepSeek" or "Gemini Storyteller" strings.

## Brand Commitments

- **Product Name:** Damodaran Valuation Studio (subtitle: Story -> Numbers -> Value / Cell-for-Cell Ginzu FCFF Engine).
- **Tone:** Rigorous, transparent, evidence-grounded, institutional equity research — never promotional hype, retail trading gamification, or vague AI buzzwords.

## Evidence on Hand

- `valuation_studio.db` / `data/valuation_studio.db.gz`: 347+ pre-computed Valuation Studies across Damodaran US industries.
- `historical_backtest_results.csv`: Multi-cohort anonymized blind backtest records.
- `ginzu_demo_study()`: Damodaran `fcffsimpleginzu.xlsx` course reference study.
- Automated Python + Node.js test suite under `tests/`.

## Product Principles

1. **Verdict first, auditability one scroll away:** Surface intrinsic value, upside/downside, market-implied expectations, and scenario range immediately, backed by transparent cell-for-cell math and SEC evidence.
2. **Numbers earn precision:** Every monetary value, ratio, percentage, and financial schedule aligns with tabular numerals, explicit units, clear positive/negative sign cues, and non-color-only encoding.
3. **Zero-friction universe navigation:** Jumping across 347+ saved tickers, sorting/filtering the screener or backtest cohort, and tweaking What-If sliders should feel instantaneous and keyboard-accessible.
4. **Composed for long research sessions:** Both daylight and low-light themes must be deliberately crafted (including every Plotly chart and heatmap) to minimize eye fatigue while maintaining crisp WCAG AA contrast.

## Accessibility & Inclusion

- Meet WCAG 2.1/2.2 AA contrast (>=4.5:1 normal text, >=3:1 large text and UI controls) in both light and dark modes.
- Full keyboard navigation, visible `:focus-visible` indicators, proper form labels and ARIA tab/live-region semantics, non-color-only status/chart cues, and `prefers-reduced-motion` support.
