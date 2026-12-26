# Valuation Studio

Intrinsic equity valuation tool built around Aswath Damodaran's FCFF Ginzu model.

It pulls financial statements from Yahoo Finance and SEC filings (10-K, 10-Q, 8-K) from EDGAR, maps each company to Damodaran's US industry averages, and uses Gemini to produce price-blind Bear, Base, and Bull assumptions. The math runs in a local Python DCF engine (`valuation_logic.py`) with R&D capitalization, operating lease adjustments, synthetic credit ratings, NOL carryforwards, and Black-Scholes employee option dilution.

## Setup

Python 3.12+ is recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and fill in your values:

- `GEMINI_API_KEY` (or `GCP_PROJECT_ID` and `GCP_LOCATION` if using Vertex AI)
- `SEC_IDENTITY` in the format `Your Name your.email@example.com` (required by SEC EDGAR)
- `GEMINI_MODEL` (optional, overrides the default in `config.py`)

## Usage

Start the local dashboard at `http://localhost:8050`:

```bash
python app.py
```

On Windows, you can also run `run_app.ps1` or `run_app.bat`.

Value a single ticker from the command line:

```bash
python main.py CRM
```

Run a batch of tickers into SQLite (`valuation_studio.db`) and optionally export a screener CSV:

```bash
python batch_processor.py --test
python batch_processor.py --top-mcap --limit 500 --workers 6 --export-csv
```

Run the blind historical backtester (anonymizes filings before the LLM sees them and checks forecasts against realized fundamentals and SPY):

```bash
python backtester.py
python backtester.py --ab
```

## Tests

```bash
python -m unittest discover -s tests
```

## Layout

- `valuation_logic.py`: Damodaran FCFF DCF engine, sensitivity grids, Monte Carlo, and 3P checks
- `main.py`: data ingestion, SEC evidence extraction, assumption generation, and valuation pipeline
- `app.py` and `templates/index.html`: local web dashboard and What-If simulator
- `storage.py`: SQLite persistence for saved studies and valuation history
- `batch_processor.py` and `json_to_csv.py`: multi-ticker runner and CSV screener export
- `backtester.py`: point-in-time anonymized backtester (`historical_backtest_results.csv`, `ab_backtest_results.csv`, `ab_backtest_summary.json`)
- `config.py`: macro defaults (equity risk premium, marginal tax rate, 10Y Treasury lookup) and Gemini client
- `US Industry averages.csv` and `industry_distributions.csv`: Damodaran industry benchmark tables
