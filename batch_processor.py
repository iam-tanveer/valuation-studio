"""
Batch runner: values a universe of tickers and persists results atomically to SQLite (`valuation_studio.db`).

    .venv\\Scripts\\python.exe batch_processor.py                                   # S&P 500 + Nasdaq-100
    .venv\\Scripts\\python.exe batch_processor.py --top-mcap --limit 500 --workers 6 --fresh --export-csv
    .venv\\Scripts\\python.exe batch_processor.py --test                            # small sample
    .venv\\Scripts\\python.exe batch_processor.py --retry                           # re-run failed tickers
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import json
import logging
import os
import re
import sys
import threading
import time

import pandas as pd
import requests

import config
import json_to_csv
import main
from main import SkipTicker, value_company
from storage import DEFAULT_DB_FILE, ValuationStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler("batch_valuation.log", encoding="utf-8"), logging.StreamHandler(sys.stdout)],
)

OUTPUT_FILE = "valuation_results_matrix.json"
CHECKPOINT_FILE = "batch_checkpoint.json"
DB_FILE = None
DELAY_BETWEEN_TICKERS = 2.0
SEC_MIN_INTERVAL_SECONDS = 0.25

_BAD_SECURITY_NAME_RE = re.compile(
    r"\b(warrant|preferred|depositary shares representing|subordinated|debenture|notes due|etf|exchange traded|rights|unit[s]?)\b",
    re.IGNORECASE,
)


def _norm_company_key(name):
    """Normalize a security name to deduplicate multiple share classes of the same company."""
    s = re.sub(
        r"\b(class\s+[a-z0-9]+|common\s+stock|capital\s+stock|ordinary\s+shares?|"
        r"american\s+depositary\s+shares?|ads|adr|new\s+york\s+registry\s+shares?|"
        r"series\s+[a-z0-9]+|\(the\)|\(de\))\b",
        "",
        name or "",
        flags=re.IGNORECASE,
    )
    s = re.sub(
        r"\b(inc\.?|corp\.?|corporation|company|co\.?|ltd\.?|limited|plc|n\.v\.|s\.a\.|ag|se|nv|holdings?|group)\b",
        "",
        s,
        flags=re.IGNORECASE,
    )
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


# ---------------------------------------------------------
# 1. TICKER UNIVERSE
# ---------------------------------------------------------
def fetch_top_market_cap_universe(limit=500):
    """Fetch top `limit` distinct US-listed companies strictly ranked by live market cap (NASDAQ Screener API)."""
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
        "Accept": "application/json",
    }
    try:
        resp = requests.get(
            "https://api.nasdaq.com/api/screener/stocks?tableonly=true&limit=10000&download=true",
            headers=headers,
            timeout=30,
        )
        resp.raise_for_status()
        rows = (resp.json().get("data") or {}).get("rows") or []
    except Exception as e:
        logging.error(f"Top market-cap screener fetch failed ({e}); falling back to S&P 500 + Nasdaq-100.")
        return fetch_ticker_universe(limit=limit)

    parsed = []
    for row in rows:
        sym = str(row.get("symbol") or "").strip()
        name = str(row.get("name") or "").strip()
        mc_str = str(row.get("marketCap") or "").replace(",", "").strip()
        try:
            mc = float(mc_str) if mc_str else 0.0
        except ValueError:
            mc = 0.0
        if not sym or mc <= 0:
            continue
        if "^" in sym or any(sym.endswith(suf) for suf in (".WS", ".W", ".U", ".R")):
            continue
        if _BAD_SECURITY_NAME_RE.search(name):
            continue
        yf_sym = sym.replace("/", "-").replace(".", "-")
        parsed.append((mc, yf_sym, name))

    parsed.sort(key=lambda item: item[0], reverse=True)
    seen_companies = set()
    universe = []
    for mc, yf_sym, name in parsed:
        key = _norm_company_key(name) or yf_sym
        if key in seen_companies:
            continue
        seen_companies.add(key)
        universe.append(yf_sym)
        if len(universe) >= limit:
            break

    if not universe:
        logging.error("Top market-cap screener returned empty universe; falling back to S&P 500 + Nasdaq-100.")
        return fetch_ticker_universe(limit=limit)

    logging.info(
        f"Top market-cap universe: {len(universe)} distinct companies "
        f"(#1 {universe[0]} .. #{len(universe)} {universe[-1]})"
    )
    return universe


def fetch_ticker_universe(limit=1000):
    """S&P 500 + Nasdaq-100 from Wikipedia. Falls back to a hardcoded list (NOT the full SEC list,
    which is full of foreign ADRs and micro-caps)."""
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    tickers = []
    try:
        sp = requests.get("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", headers=headers, timeout=30)
        sp.raise_for_status()
        tickers += pd.read_html(io.StringIO(sp.text))[0]["Symbol"].tolist()
    except Exception as e:
        logging.error(f"S&P 500 scrape failed: {e}")
    try:
        ndx = requests.get("https://en.wikipedia.org/wiki/Nasdaq-100", headers=headers, timeout=30)
        ndx.raise_for_status()
        for table in pd.read_html(io.StringIO(ndx.text)):   # find the table instead of trusting index 4
            col = next((c for c in table.columns if str(c).lower() in ("ticker", "symbol")), None)
            if col is not None and len(table) > 90:
                tickers += table[col].tolist()
                break
    except Exception as e:
        logging.error(f"Nasdaq-100 scrape failed: {e}")

    if not tickers:
        logging.error("Universe scrape failed entirely; using fallback list.")
        tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA", "NFLX", "AMD", "INTC"]
    universe = sorted({str(t).replace(".", "-") for t in tickers})
    logging.info(f"Universe: {len(universe)} tickers")
    return universe[:limit]


# ---------------------------------------------------------
# 2. STATE (SQLite via ValuationStore)
# ---------------------------------------------------------
def _active_db_path(db_path=None):
    if db_path:
        return db_path
    if DB_FILE:
        return DB_FILE
    if OUTPUT_FILE and os.path.dirname(OUTPUT_FILE):
        return os.path.join(os.path.dirname(os.path.abspath(OUTPUT_FILE)), "valuation_studio.db")
    return DEFAULT_DB_FILE


def _get_store(db_path=None, *, import_legacy=True):
    store = ValuationStore(_active_db_path(db_path))
    if import_legacy:
        store.import_legacy_matrix_json(OUTPUT_FILE)
        store.import_legacy_checkpoint_json(CHECKPOINT_FILE)
    return store


# ---------------------------------------------------------
# 3. BATCH LOOP
# ---------------------------------------------------------
def execute_batch(tickers, *, db_path=None, fresh=False, workers=1, export_csv=False):
    max_workers = max(1, int(workers or 1))
    with _get_store(db_path, import_legacy=not fresh) as store:
        if fresh:
            store.clear_batch_state(skip_checkpoint_path=CHECKPOINT_FILE)
        state = store.get_batch_state()
        todo = [t for t in tickers if t not in state["done"] and t not in state["skipped"]]
        logging.info(
            f"{len(todo)} tickers to process ({len(state['done'])} done, "
            f"{len(state['skipped'])} skipped earlier) | workers={max_workers}"
        )

        if max_workers == 1:
            for idx, ticker in enumerate(todo, 1):
                logging.info(f"[{idx}/{len(todo)}] {ticker}")
                try:
                    res = value_company(ticker, verbose=False)
                    store.save_study(ticker, res, source="batch", record_history=True)
                    store.set_batch_status(ticker, "done", "")
                    base = res["valuations"]["Base"]
                    logging.info(f"  OK  base ${base['intrinsic_value']:,.2f} ({base['upside_downside']:+.1%})")
                except SkipTicker as e:
                    store.set_batch_status(ticker, "skipped", str(e))
                    logging.info(f"  SKIP {e}")
                except Exception as e:
                    store.set_batch_status(ticker, "failed", f"{type(e).__name__}: {e}")   # kept for --retry
                    logging.error(f"  FAIL {type(e).__name__}: {e}")
                time.sleep(DELAY_BETWEEN_TICKERS)
        else:
            # Pre-warm shared caches before launching worker threads
            try:
                config.get_risk_free_rate()
                main.load_industry_table()
            except Exception as e:
                logging.warning(f"Cache pre-warm warning: {e}")

            sec_lock = threading.Lock()
            last_sec_ts = [0.0]
            counter_lock = threading.Lock()
            completed = [0]

            def _process_one(rank_idx, ticker):
                try:
                    company = main.fetch_company_data(ticker)
                    with sec_lock:
                        wait = SEC_MIN_INTERVAL_SECONDS - (time.monotonic() - last_sec_ts[0])
                        if wait > 0:
                            time.sleep(wait)
                        prefetched_sec = main._extract_sec_filings(ticker, company)
                        last_sec_ts[0] = time.monotonic()

                    res = value_company(
                        ticker,
                        verbose=False,
                        prefetched_company=company,
                        prefetched_sec=prefetched_sec,
                    )
                    store.save_study(ticker, res, source="batch", record_history=True)
                    store.set_batch_status(ticker, "done", "")
                    base = res["valuations"]["Base"]
                    with counter_lock:
                        completed[0] += 1
                        c_now = completed[0]
                    logging.info(
                        f"[{c_now}/{len(todo)} | #{rank_idx}] {ticker} OK "
                        f"base ${base['intrinsic_value']:,.2f} ({base['upside_downside']:+.1%}) "
                        f"| {res.get('industry', '')}"
                    )
                except SkipTicker as e:
                    store.set_batch_status(ticker, "skipped", str(e))
                    with counter_lock:
                        completed[0] += 1
                        c_now = completed[0]
                    logging.info(f"[{c_now}/{len(todo)} | #{rank_idx}] {ticker} SKIP {e}")
                except Exception as e:
                    store.set_batch_status(ticker, "failed", f"{type(e).__name__}: {e}")
                    with counter_lock:
                        completed[0] += 1
                        c_now = completed[0]
                    logging.error(f"[{c_now}/{len(todo)} | #{rank_idx}] {ticker} FAIL {type(e).__name__}: {e}")

            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = [executor.submit(_process_one, idx, t) for idx, t in enumerate(todo, 1)]
                for fut in as_completed(futures):
                    fut.result()

        final_state = store.get_batch_state()
        logging.info(
            f"Finished. done={len(final_state['done'])} "
            f"skipped={len(final_state['skipped'])} failed={len(final_state['failed'])}"
        )
        if final_state["failed"]:
            logging.info("Re-run failed tickers with: python batch_processor.py --retry")

    if export_csv:
        try:
            json_to_csv.export_screener(db_path=_active_db_path(db_path))
        except Exception as e:
            logging.error(f"Screener CSV export failed: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true", help="Run a small multi-sector sample")
    parser.add_argument("--retry", action="store_true", help="Retry previously failed tickers")
    parser.add_argument("--top-mcap", action="store_true", help="Select top N distinct companies by live market cap")
    parser.add_argument("--fresh", action="store_true", help="Clear batch_state and ignore legacy batch_checkpoint.json")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent worker threads (e.g. 6)")
    parser.add_argument("--export-csv", action="store_true", help="Export valuation_master_screener.csv on completion")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    logging.info(f"Model {config.GEMINI_MODEL} | ERP {config.EQUITY_RISK_PREMIUM:.2%} | workers={args.workers}")
    if args.retry:
        with _get_store(import_legacy=not args.fresh) as store:
            failed = list(store.get_batch_state().get("failed", {}).keys())
        execute_batch(failed, fresh=False, workers=args.workers, export_csv=args.export_csv)
    elif args.test:
        execute_batch(
            ["AAPL", "GOOGL", "JPM", "F", "TLK", "O", "AMGN"],
            fresh=args.fresh,
            workers=args.workers,
            export_csv=args.export_csv,
        )
    elif args.top_mcap:
        lim = args.limit if args.limit is not None else 500
        execute_batch(
            fetch_top_market_cap_universe(limit=lim),
            fresh=args.fresh,
            workers=args.workers,
            export_csv=args.export_csv,
        )
    else:
        lim = args.limit if args.limit is not None else 1000
        execute_batch(
            fetch_ticker_universe(lim),
            fresh=args.fresh,
            workers=args.workers,
            export_csv=args.export_csv,
        )