"""
Tests for R2: Backtester point-in-time fixes, Spearman Rank IC, strict excess-return hit rate,
resumable multi-cohort A/B runner, `app.load_overview_data()` Tab 3 metrics, and `templates/index.html` Tab 3 UI.

Run:  $env:NO_PROXY="127.0.0.1,localhost"; .venv\\Scripts\\python.exe -m unittest tests.test_backtester_and_ui -v
"""
import contextlib
import csv
import io
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app
import backtester
from tests.test_frontend_template import _load_template, _run_template_action


def _fake_value_result(ticker, industry, base_val, pred_g=0.06, pred_m=0.18, mkt_g=0.09, rev_then=1000.0):
    return {
        "ticker": ticker,
        "industry": industry,
        "valuations": {
            "Bear": {"intrinsic_value": base_val * 0.75},
            "Base": {
                "intrinsic_value": base_val,
                "assigned_growth": pred_g,
                "assigned_margin": pred_m,
            },
            "Bull": {"intrinsic_value": base_val * 1.25},
        },
        "market_implied_growth": mkt_g,
        "fundamentals": {
            "base_revenue": rev_then,
            "current_adj_margin": 0.16,
            "rnd_life": 5,
        },
    }


def _fake_company_data(ticker, as_of, rev=1000.0, ebit=180.0):
    return {
        "ticker": ticker,
        "name": f"{ticker} Corp",
        "summary": "Industrial operating business.",
        "yf_sector": "Industrials",
        "yf_industry": "Specialty Industrial Machinery",
        "as_of": as_of,
        "base_revenue": rev,
        "base_ebit": ebit,
        "rnd_history": [20.0, 18.0, 15.0],
        "effective_tax_rate": 0.21,
        "shares_outstanding": 100.0,
        "current_price": 50.0,
    }


class TestSpearmanAndStrictHitRate(unittest.TestCase):
    def test_spearman_rank_ic_edge_cases_and_ties(self):
        self.assertAlmostEqual(backtester._spearman_rank_ic([1, 2, 3, 4], [10, 20, 30, 40]), 1.0, places=9)
        self.assertAlmostEqual(backtester._spearman_rank_ic([1, 2, 3, 4], [40, 30, 20, 10]), -1.0, places=9)
        self.assertIsNone(backtester._spearman_rank_ic([1], [2]))
        self.assertIsNone(backtester._spearman_rank_ic([], []))
        self.assertIsNone(backtester._spearman_rank_ic([1, 1, 1], [1, 2, 3]))
        self.assertIsNone(backtester._spearman_rank_ic([1, 2, 3], [5, 5, 5]))
        self.assertIsNone(backtester._spearman_rank_ic([1, None, float("nan")], [1, 2, 3]))

        # Tied ranks check: xs=[10, 20, 20, 40] -> ranks [1, 2.5, 2.5, 4]; ys=[1, 3, 2, 4] -> ranks [1, 3, 2, 4]
        ic = backtester._spearman_rank_ic([10, 20, 20, 40], [1, 3, 2, 4])
        # cov = (-1.5*-1.5) + (0*0.5) + (0*-0.5) + (1.5*1.5) = 4.5
        # var_x = 2.25 + 0 + 0 + 2.25 = 4.5; var_y = 2.25 + 0.25 + 0.25 + 2.25 = 5.0
        expected = 4.5 / ((4.5 * 5.0) ** 0.5)
        self.assertAlmostEqual(ic, expected, places=9)

    def test_strict_excess_return_hit_rules(self):
        self.assertTrue(backtester._strict_excess_return_hit(0.15, 0.05))
        self.assertFalse(backtester._strict_excess_return_hit(0.15, -0.02))
        self.assertFalse(backtester._strict_excess_return_hit(0.15, 0.0))
        self.assertTrue(backtester._strict_excess_return_hit(-0.10, -0.25))
        self.assertFalse(backtester._strict_excess_return_hit(-0.10, 0.01))
        self.assertFalse(backtester._strict_excess_return_hit(-0.10, 0.0))
        self.assertFalse(backtester._strict_excess_return_hit(0.0, 0.10))
        self.assertFalse(backtester._strict_excess_return_hit(0.0, -0.10))
        self.assertFalse(backtester._strict_excess_return_hit(None, 0.10))
        self.assertFalse(backtester._strict_excess_return_hit(float("nan"), 0.10))


class TestBacktesterHistoricalAndAB(unittest.TestCase):
    def test_run_historical_backtest_uses_as_of_forward_and_writes_strict_metrics(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out_csv = os.path.join(tmpdir, "historical_backtest_results.csv")
            fetch_calls = []

            def fake_fetch(ticker, as_of=None):
                fetch_calls.append((ticker, as_of))
                return _fake_company_data(ticker, as_of=as_of, rev=1250.0, ebit=250.0)

            prices = {
                ("SPY", "2024-05-01"): 100.0,
                ("SPY", "2026-10-30"): 150.0,  # SPY +50%
                ("AAA", "2024-05-01"): 100.0,
                ("AAA", "2026-10-30"): 180.0,  # +80% -> alpha +30%
                ("BBB", "2024-05-01"): 100.0,
                ("BBB", "2026-10-30"): 120.0,  # +20% -> alpha -30% (positive return, negative alpha!)
                ("CCC", "2024-05-01"): 100.0,
                ("CCC", "2026-10-30"): 125.0,  # +25% -> alpha -25%
            }

            def fake_price_on(stock, date):
                return prices[(stock.ticker, date)]

            def fake_ticker(sym):
                m = mock.MagicMock()
                m.ticker = sym
                return m

            vals = {
                "AAA": _fake_value_result("AAA", "Machinery", base_val=130.0),   # +30% UNDERVALUED, alpha +30% -> Hit True
                "BBB": _fake_value_result("BBB", "Machinery", base_val=102.0),   # +2% FAIR_VALUE, alpha -30% -> Strict Hit False (Dir Hit True)
                "CCC": _fake_value_result("CCC", "Software (System & Application)", base_val=80.0),  # -20% OVERVALUED, alpha -25% -> Hit True
            }

            stdout_buf = io.StringIO()
            with (
                mock.patch.object(backtester, "OUTPUT_FILE", out_csv),
                mock.patch.object(backtester.yf, "Ticker", side_effect=fake_ticker),
                mock.patch.object(backtester, "_price_on", side_effect=fake_price_on),
                mock.patch.object(backtester, "value_company", side_effect=lambda t, **kw: vals[t]),
                mock.patch.object(backtester, "fetch_company_data", side_effect=fake_fetch),
                mock.patch.object(backtester.time, "sleep"),
                contextlib.redirect_stdout(stdout_buf),
            ):
                backtester.run_historical_backtest(
                    ["AAA", "BBB", "CCC"],
                    as_of="2024-05-01",
                    forward="2026-10-30",
                    anonymize=True,
                    fresh=True,
                )

            # Line 181 fix: realized fundamentals MUST be fetched with as_of=forward, NEVER as_of=None
            self.assertEqual(
                fetch_calls,
                [("AAA", "2026-10-30"), ("BBB", "2026-10-30"), ("CCC", "2026-10-30")],
            )

            df = pd.read_csv(out_csv)
            self.assertEqual(list(df["Ticker"]), ["AAA", "BBB", "CCC"])
            self.assertIn("Directional_Hit", df.columns)
            self.assertIn("Excess_Return_Hit", df.columns)
            self.assertEqual(list(df["Signal"]), ["UNDERVALUED", "FAIR_VALUE", "OVERVALUED"])
            self.assertEqual(list(df["Directional_Hit"]), [True, True, True])
            self.assertEqual(list(df["Excess_Return_Hit"]), [True, False, True])

            out_txt = stdout_buf.getvalue()
            self.assertIn("Spearman Rank IC (Pred Upside vs Alpha)", out_txt)
            self.assertIn("Strict Excess-Return Hit Rate", out_txt)

    def test_ab_universe_and_cohorts_meet_requirements(self):
        self.assertGreaterEqual(len(backtester.DEFAULT_AB_UNIVERSE), 36)
        self.assertLessEqual(len(backtester.DEFAULT_AB_UNIVERSE), 40)
        self.assertEqual(len(set(backtester.DEFAULT_AB_UNIVERSE)), len(backtester.DEFAULT_AB_UNIVERSE))
        for t in backtester.DEFAULT_MIDCAP_UNIVERSE:
            self.assertIn(t, backtester.DEFAULT_AB_UNIVERSE)

        self.assertEqual(backtester.DEFAULT_AB_COHORTS, ["2023-05-01", "2024-05-01", "2025-05-01"])

        cache_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "industry_map_cache.json")
        with open(cache_path, "r", encoding="utf-8") as f:
            ind_cache = json.load(f)
        industries = {ind_cache.get(t) for t in backtester.DEFAULT_AB_UNIVERSE if ind_cache.get(t)}
        self.assertGreaterEqual(len(industries), 10)
        for bad_kw in ("Bank", "Insurance", "R.E.I.T.", "Brokerage", "Investments & Asset"):
            self.assertFalse(any(bad_kw in ind for ind in industries), f"Financial industry found: {industries}")

    def test_ab_runner_shared_prefetch_resumable_and_dashboard_only_upgraded(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ab_csv = os.path.join(tmpdir, "ab_backtest_results.csv")
            ab_json = os.path.join(tmpdir, "ab_backtest_summary.json")
            dash_csv = os.path.join(tmpdir, "historical_backtest_results.csv")

            fetch_calls = []
            sec_calls = []
            value_calls = []

            def fake_fetch(ticker, as_of=None):
                fetch_calls.append((ticker, as_of))
                rev = 1000.0 if as_of != "2026-10-30" else 1300.0
                return _fake_company_data(ticker, as_of=as_of, rev=rev, ebit=rev * 0.2)

            def fake_sec(ticker, company, as_of=None, anonymize=False):
                sec_calls.append((ticker, as_of, anonymize))
                return {"item1": "text", "item1a": "", "item7": "text", "tenq_mda": "", "eightk_text": "", "sources_used": ["10-K"]}

            def fake_value(ticker, **kwargs):
                value_calls.append((ticker, kwargs.get("as_of"), kwargs.get("use_r1_upgrades"), kwargs.get("prefetched_company") is not None, kwargs.get("prefetched_sec") is not None))
                use_r1 = kwargs.get("use_r1_upgrades", True)
                # Make upgraded more accurate & better ranked than baseline
                if use_r1:
                    base_val = 140.0 if ticker == "GGG" else 70.0
                    pred_g = 0.08 if ticker == "GGG" else 0.04
                else:
                    base_val = 85.0 if ticker == "GGG" else 120.0
                    pred_g = 0.03 if ticker == "GGG" else 0.12
                return _fake_value_result(ticker, "Machinery", base_val=base_val, pred_g=pred_g)

            def fake_price_on(stock, date):
                if stock.ticker == "SPY":
                    return {"2023-05-01": 100.0, "2024-05-01": 110.0, "2026-10-30": 150.0}[date]
                if stock.ticker == "GGG":
                    return {"2023-05-01": 100.0, "2024-05-01": 100.0, "2026-10-30": 190.0}[date]
                return {"2023-05-01": 100.0, "2024-05-01": 100.0, "2026-10-30": 110.0}[date]

            def fake_ticker(sym):
                m = mock.MagicMock()
                m.ticker = sym
                return m

            with (
                mock.patch.object(backtester.yf, "Ticker", side_effect=fake_ticker),
                mock.patch.object(backtester, "_price_on", side_effect=fake_price_on),
                mock.patch.object(backtester, "fetch_company_data", side_effect=fake_fetch),
                mock.patch.object(backtester, "_extract_sec_filings", side_effect=fake_sec),
                mock.patch.object(backtester, "value_company", side_effect=fake_value),
                mock.patch.object(backtester.time, "sleep"),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                # 1. Full fresh run over 2 tickers x 2 cohorts = 4 pairs -> 8 A/B rows
                summary1 = backtester.run_ab_backtest(
                    tickers=["GGG", "SON"],
                    cohorts=["2023-05-01", "2024-05-01"],
                    forward="2026-10-30",
                    fresh=True,
                    output_file=ab_csv,
                    summary_file=ab_json,
                    dashboard_file=dash_csv,
                    update_dashboard=True,
                )

            # Shared fetch: 4 pairs -> 4 as_of + 4 forward = 8 fetch_company_data calls & 4 SEC calls
            self.assertEqual(len(fetch_calls), 8)
            self.assertEqual(len(sec_calls), 4)
            self.assertEqual(len(value_calls), 8)
            for _, _, _, has_co, has_sec in value_calls:
                self.assertTrue(has_co)
                self.assertTrue(has_sec)

            df_ab = pd.read_csv(ab_csv)
            self.assertEqual(len(df_ab), 8)
            self.assertEqual(set(df_ab["Variant"]), {"baseline", "upgraded"})

            # Dashboard CSV must ONLY contain upgraded rows and NO Variant column
            df_dash = pd.read_csv(dash_csv)
            self.assertEqual(len(df_dash), 4)
            self.assertNotIn("Variant", df_dash.columns)
            self.assertEqual(list(df_dash.columns), backtester.BACKTEST_HEADERS)

            # Summary JSON structure
            with open(ab_json, "r", encoding="utf-8") as f:
                saved_summary = json.load(f)
            self.assertEqual(saved_summary["overall"]["upgraded"]["count"], 4)
            self.assertEqual(saved_summary["overall"]["baseline"]["count"], 4)
            self.assertIn("2023-05-01", saved_summary["by_cohort"])
            self.assertIn("2024-05-01", saved_summary["by_cohort"])
            self.assertGreater(
                saved_summary["overall"]["upgraded"]["excess_hit_rate"],
                saved_summary["overall"]["baseline"]["excess_hit_rate"],
            )
            self.assertEqual(summary1["overall"]["upgraded"]["count"], 4)

            # 2. Resume test: remove last 3 rows from ab_csv and re-run without fresh=True
            df_partial = df_ab.iloc[:5].copy()  # Keeps GGG 2023 (both), SON 2023 (both), GGG 2024 (baseline only)
            df_partial.to_csv(ab_csv, index=False)

            fetch_calls.clear()
            sec_calls.clear()
            value_calls.clear()
            with (
                mock.patch.object(backtester.yf, "Ticker", side_effect=fake_ticker),
                mock.patch.object(backtester, "_price_on", side_effect=fake_price_on),
                mock.patch.object(backtester, "fetch_company_data", side_effect=fake_fetch),
                mock.patch.object(backtester, "_extract_sec_filings", side_effect=fake_sec),
                mock.patch.object(backtester, "value_company", side_effect=fake_value),
                mock.patch.object(backtester.time, "sleep"),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                backtester.run_ab_backtest(
                    tickers=["GGG", "SON"],
                    cohorts=["2023-05-01", "2024-05-01"],
                    forward="2026-10-30",
                    fresh=False,
                    output_file=ab_csv,
                    summary_file=ab_json,
                    dashboard_file=dash_csv,
                    update_dashboard=True,
                )

            # Only 2 pairs needed (GGG 2024 upgraded only + SON 2024 both) -> 3 value_calls, 2 sec_calls
            self.assertEqual(len(sec_calls), 2)
            self.assertEqual(len(value_calls), 3)
            self.assertEqual(
                [(t, c, u) for t, c, u, _, _ in value_calls],
                [("GGG", "2024-05-01", True), ("SON", "2024-05-01", False), ("SON", "2024-05-01", True)],
            )
            df_resumed = pd.read_csv(ab_csv)
            self.assertEqual(len(df_resumed), 8)

    def test_sec_rate_limit_backoff_retries_on_429(self):
        attempts = []

        def flaky_sec(ticker, company, as_of=None, anonymize=False):
            attempts.append(len(attempts) + 1)
            if len(attempts) == 1:
                raise RuntimeError("HTTP 429 Too Many Requests")
            return {"item1": "ok", "item1a": "", "item7": "", "tenq_mda": "", "eightk_text": "", "extraction_warnings": []}

        with (
            mock.patch.object(backtester, "_extract_sec_filings", side_effect=flaky_sec),
            mock.patch.object(backtester.time, "sleep") as mock_sleep,
        ):
            sec = backtester._extract_sec_with_rate_limit("GGG", {"ticker": "GGG"}, "2024-05-01", True, [0.0], max_retries=2)
        self.assertEqual(sec["item1"], "ok")
        self.assertEqual(len(attempts), 2)
        mock_sleep.assert_called()

    def test_ab_parallel_workers_serializes_sec_and_writes_clean_csv(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ab_csv = os.path.join(tmpdir, "ab_parallel.csv")
            ab_json = os.path.join(tmpdir, "ab_parallel_summary.json")
            dash_csv = os.path.join(tmpdir, "dash_parallel.csv")

            probe_lock = threading.Lock()
            sec_timestamps = []
            active_sec = [0]
            max_concurrent_sec = [0]
            active_val = [0]
            max_concurrent_val = [0]

            def fake_fetch(ticker, as_of=None):
                rev = 1000.0 if as_of != "2026-10-30" else 1250.0
                return _fake_company_data(ticker, as_of=as_of, rev=rev, ebit=rev * 0.2)

            def fake_sec(ticker, company, as_of=None, anonymize=False):
                with probe_lock:
                    active_sec[0] += 1
                    max_concurrent_sec[0] = max(max_concurrent_sec[0], active_sec[0])
                    sec_timestamps.append(time.monotonic())
                try:
                    time.sleep(0.02)
                    return {"item1": "text", "item1a": "", "item7": "text", "tenq_mda": "", "eightk_text": "", "sources_used": ["10-K"]}
                finally:
                    with probe_lock:
                        active_sec[0] -= 1

            def fake_value(ticker, **kwargs):
                with probe_lock:
                    active_val[0] += 1
                    max_concurrent_val[0] = max(max_concurrent_val[0], active_val[0])
                try:
                    time.sleep(0.12)
                    use_r1 = kwargs.get("use_r1_upgrades", True)
                    base_val = 135.0 if use_r1 else 95.0
                    return _fake_value_result(ticker, "Machinery", base_val=base_val)
                finally:
                    with probe_lock:
                        active_val[0] -= 1

            def fake_price_on(stock, date):
                if stock.ticker == "SPY":
                    return {"2024-05-01": 100.0, "2026-10-30": 130.0}[date]
                return {"2024-05-01": 100.0, "2026-10-30": 150.0}[date]

            def fake_ticker(sym):
                m = mock.MagicMock()
                m.ticker = sym
                return m

            tickers = ["GGG", "SON", "FUL", "TTC"]
            with (
                mock.patch.object(backtester, "SEC_DELAY_SECONDS", 0.08),
                mock.patch.object(backtester.yf, "Ticker", side_effect=fake_ticker),
                mock.patch.object(backtester, "_price_on", side_effect=fake_price_on),
                mock.patch.object(backtester, "fetch_company_data", side_effect=fake_fetch),
                mock.patch.object(backtester, "_extract_sec_filings", side_effect=fake_sec),
                mock.patch.object(backtester, "value_company", side_effect=fake_value),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                summary = backtester.run_ab_backtest(
                    tickers=tickers,
                    cohorts=["2024-05-01"],
                    forward="2026-10-30",
                    fresh=True,
                    workers=4,
                    output_file=ab_csv,
                    summary_file=ab_json,
                    dashboard_file=dash_csv,
                    update_dashboard=True,
                )

            # SEC calls must be strictly serialized with >= SEC_DELAY_SECONDS spacing
            self.assertEqual(len(sec_timestamps), 4)
            self.assertEqual(max_concurrent_sec[0], 1)
            for t0, t1 in zip(sec_timestamps, sec_timestamps[1:]):
                self.assertGreaterEqual(t1 - t0, 0.07)

            # Value calls actually ran concurrently across worker threads
            self.assertGreaterEqual(max_concurrent_val[0], 2)

            # All 8 rows (4 tickers x 2 variants) written cleanly with zero CSV corruption or duplicates
            df_ab = pd.read_csv(ab_csv)
            self.assertEqual(len(df_ab), 8)
            self.assertEqual(list(df_ab.columns), backtester.AB_HEADERS)
            self.assertEqual(
                set(zip(df_ab["Variant"], df_ab["Ticker"], df_ab["As_Of_Date"])),
                {(v, t, "2024-05-01") for v in ("baseline", "upgraded") for t in tickers},
            )
            self.assertFalse(df_ab["Ticker"].isna().any())
            self.assertFalse(df_ab["Model_Base_Intrinsic"].isna().any())

            df_dash = pd.read_csv(dash_csv)
            self.assertEqual(len(df_dash), 4)
            self.assertEqual(set(df_dash["Ticker"]), set(tickers))
            self.assertEqual(summary["overall"]["upgraded"]["count"], 4)
            self.assertEqual(summary["overall"]["baseline"]["count"], 4)


class TestAppBacktestSummaryAndTab3UI(unittest.TestCase):
    def _write_backtest_csv(self, path, rows, headers=None):
        cols = headers or backtester.BACKTEST_HEADERS
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(cols)
            writer.writerows(rows)

    def test_load_overview_data_computes_spearman_excess_hit_and_multi_cohort_metadata(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            bt_path = os.path.join(tmpdir, "bt.csv")
            mat_path = os.path.join(tmpdir, "matrix.json")
            ind_path = os.path.join(tmpdir, "ind.json")

            # Legacy CSV without Excess_Return_Hit column + multi-cohort rows + FAIR_VALUE row
            rows = [
                # Cohort 2023-05-01
                ["GGG", "Machinery", "2023-05-01", "2026-10-30", True, 70.0, 140.0, 60.0, 90.0, 110.0,
                 "UNDERVALUED", 0.2857, 1.00, 0.70, 0.30, True, 0.06, 0.02, 0.05, True, 0.25, 0.26, 0.27],
                ["FUL", "Chemical (Specialty)", "2023-05-01", "2026-10-30", True, 65.0, 70.0, 50.0, 66.0, 80.0,
                 "FAIR_VALUE", 0.0154, 0.0769, 0.70, -0.6231, True, 0.04, 0.06, 0.03, True, 0.11, 0.12, 0.11],
                # Cohort 2024-05-01
                ["SANM", "Electronics (General)", "2024-05-01", "2026-10-30", True, 60.0, 120.0, 55.0, 80.0, 100.0,
                 "UNDERVALUED", 0.3333, 1.00, 0.50, 0.50, True, 0.05, -0.02, 0.08, True, 0.05, 0.06, 0.06],
                ["SNX", "Retail (Distributors)", "2024-05-01", "2026-10-30", True, 100.0, 110.0, 60.0, 80.0, 95.0,
                 "OVERVALUED", -0.2000, 0.10, 0.50, -0.40, True, 0.03, 0.08, 0.04, True, 0.03, 0.03, 0.03],
            ]
            self._write_backtest_csv(bt_path, rows, headers=backtester.LEGACY_BACKTEST_HEADERS)

            with (
                mock.patch.object(app, "BACKTEST_FILE", bt_path),
                mock.patch.object(app, "MATRIX_FILE", mat_path),
                mock.patch.object(app, "INDUSTRY_CACHE_FILE", ind_path),
            ):
                overview = app.load_overview_data()

            s = overview["backtest_summary"]
            self.assertEqual(s["count"], 4)
            self.assertEqual(s["unique_tickers"], 4)
            self.assertEqual(s["as_of"], "2023-05-01 to 2024-05-01")
            self.assertEqual(s["forward"], "2026-10-30")
            # Excess_Return_Hit derived strictly: GGG(True), FUL(+0.0154 pred vs -0.6231 alpha -> False), SANM(True), SNX(True) => 3/4 = 0.75
            self.assertAlmostEqual(s["excess_hit_rate"], 0.75, places=6)
            self.assertAlmostEqual(s["directional_hit_rate"], 1.0, places=6)
            # Upsides: [0.2857, 0.0154, 0.3333, -0.2000] ranks [3, 2, 4, 1]
            # Alphas:  [0.30,   -0.6231, 0.50,  -0.40]  ranks [3, 1, 4, 2]
            expected_ic = backtester._spearman_rank_ic(
                [0.2857, 0.0154, 0.3333, -0.2000],
                [0.30, -0.6231, 0.50, -0.40],
            )
            self.assertAlmostEqual(s["spearman_rank_ic"], expected_ic, places=6)

            cohorts = s["cohorts"]
            self.assertTrue(cohorts["is_multi_cohort"])
            self.assertEqual(len(cohorts["windows"]), 2)
            self.assertEqual(cohorts["windows"][0]["as_of"], "2023-05-01")
            self.assertEqual(cohorts["windows"][0]["count"], 2)
            self.assertAlmostEqual(cohorts["windows"][0]["spy_return"], 0.70, places=6)
            self.assertEqual(cohorts["windows"][1]["as_of"], "2024-05-01")
            self.assertEqual(cohorts["windows"][1]["count"], 2)
            self.assertAlmostEqual(cohorts["windows"][1]["spy_return"], 0.50, places=6)
            self.assertGreater(cohorts["years_span"], 3.0)

    def test_template_tab3_has_no_hardcoded_cohort_strings_and_renders_fair_value_amber_and_dynamic_cohorts(self):
        html, _ = _load_template()
        for stale in (
            "Blind Backtest Lab (10 Mid-Caps)",
            "Historical Cutoff: <strong>2024-05-01</strong>",
            "Realized 2.5-Year Returns",
            "Model Predicted Upside (May 2024)",
            "Signal (2024)",
            "2024 Price",
            "10 mid-cap industrial",
        ):
            self.assertNotIn(stale, html, f"Found stale hardcoded Tab 3 string: {stale!r}")

        single_rows = [
            {
                "Ticker": "AAA",
                "Industry": "Machinery",
                "As_Of_Date": "2025-05-01",
                "Forward_Date": "2026-10-30",
                "Historical_Price": 100.0,
                "Model_Base_Intrinsic": 125.0,
                "Signal": "UNDERVALUED",
                "Model_Predicted_Upside": 0.25,
                "Realized_Return_Pct": 0.35,
                "Excess_Return_vs_SPY": 0.15,
                "Model_Pred_Growth": 0.08,
                "Market_Implied_Growth": 0.04,
                "Actual_Realized_Rev_CAGR": 0.09,
                "Model_Pred_Margin": 0.20,
                "Actual_Realized_Margin": 0.21,
            },
            {
                "Ticker": "BBB",
                "Industry": "Software <script>alert(1)</script>",
                "As_Of_Date": "2025-05-01",
                "Forward_Date": "2026-10-30",
                "Historical_Price": 50.0,
                "Model_Base_Intrinsic": 51.0,
                "Signal": "FAIR_VALUE",
                "Model_Predicted_Upside": 0.02,
                "Realized_Return_Pct": 0.12,
                "Excess_Return_vs_SPY": -0.08,
                "Model_Pred_Growth": 0.05,
                "Market_Implied_Growth": 0.05,
                "Actual_Realized_Rev_CAGR": 0.05,
                "Model_Pred_Margin": 0.15,
                "Actual_Realized_Margin": 0.15,
            },
            {
                "Ticker": "CCC",
                "Industry": "Packaging & Container",
                "As_Of_Date": "2025-05-01",
                "Forward_Date": "2026-10-30",
                "Historical_Price": 80.0,
                "Model_Base_Intrinsic": 60.0,
                "Signal": "OVERVALUED",
                "Model_Predicted_Upside": -0.25,
                "Realized_Return_Pct": -0.05,
                "Excess_Return_vs_SPY": -0.25,
                "Model_Pred_Growth": 0.03,
                "Market_Implied_Growth": 0.10,
                "Actual_Realized_Rev_CAGR": 0.02,
                "Model_Pred_Margin": 0.10,
                "Actual_Realized_Margin": 0.09,
            },
        ]
        single_summary = {
            "count": 3,
            "unique_tickers": 3,
            "as_of": "2025-05-01",
            "forward": "2026-10-30",
            "spy_return": 0.20,
            "model_growth_mae": 0.01,
            "mkt_growth_mae": 0.04,
            "beat_mkt_pct": 1.0,
            "margin_mae": 0.007,
            "undervalued_count": 1,
            "overvalued_count": 2,
            "undervalued_avg_return": 0.35,
            "overvalued_avg_return": 0.035,
            "long_short_spread": 0.315,
            "directional_hit_rate": 1.0,
            "excess_hit_rate": 0.6667,
            "spearman_rank_ic": 0.50,
            "cohorts": {
                "windows": [{"as_of": "2025-05-01", "forward": "2026-10-30", "count": 3, "spy_return": 0.20, "years_span": 1.5}],
                "years_span": 1.5,
                "is_multi_cohort": False,
                "unique_tickers": 3,
            },
        }

        multi_rows = [
            single_rows[0],
            {**single_rows[1], "Ticker": "AAA", "As_Of_Date": "2024-05-01", "Signal": "FAIR_VALUE"},
        ]
        multi_summary = {
            **single_summary,
            "count": 2,
            "unique_tickers": 1,
            "as_of": "2024-05-01 to 2025-05-01",
            "cohorts": {
                "windows": [
                    {"as_of": "2024-05-01", "forward": "2026-10-30", "count": 1, "spy_return": 0.35, "years_span": 2.5},
                    {"as_of": "2025-05-01", "forward": "2026-10-30", "count": 1, "spy_return": 0.20, "years_span": 1.5},
                ],
                "years_span": 2.5,
                "is_multi_cohort": True,
                "unique_tickers": 1,
            },
        }

        out = _run_template_action(
            """
            STATE.backtest_rows = __inputs.singleRows;
            STATE.backtest_summary = __inputs.singleSummary;
            renderBacktestTab();
            const single = {
              tabBtn: document.getElementById('tabBtnBacktest').textContent,
              heroTitle: document.getElementById('btHeroTitle').textContent,
              heroWindow: document.getElementById('btHeroWindow').innerHTML,
              kpiHtml: document.getElementById('btKpiGrid').innerHTML,
              tableHtml: document.getElementById('btTable').innerHTML,
              returnsSub: document.getElementById('btReturnsSubtitle').textContent,
              chartX: __plotlyCalls.chartBtReturns.data[0].x,
            };

            STATE.backtest_rows = __inputs.multiRows;
            STATE.backtest_summary = __inputs.multiSummary;
            renderBacktestTab();
            const multi = {
              tabBtn: document.getElementById('tabBtnBacktest').textContent,
              heroTitle: document.getElementById('btHeroTitle').textContent,
              heroWindow: document.getElementById('btHeroWindow').innerHTML,
              tableHtml: document.getElementById('btTable').innerHTML,
              chartX: __plotlyCalls.chartBtReturns.data[0].x,
            };

            return { single, multi };
            """,
            inputs={
                "singleRows": single_rows,
                "singleSummary": single_summary,
                "multiRows": multi_rows,
                "multiSummary": multi_summary,
            },
        )["result"]

        s_res = out["single"]
        self.assertEqual(s_res["tabBtn"], "3. Blind Backtest Lab (3 Stocks)")
        self.assertIn("2025-05-01", s_res["heroWindow"])
        self.assertIn("2026-10-30", s_res["heroWindow"])
        self.assertIn("1.5 Years", s_res["heroWindow"])
        self.assertIn("2025-05-01", s_res["returnsSub"])

        # Badge classes & XSS escaping
        self.assertIn('<span class="badge green">UNDERVALUED</span>', s_res["tableHtml"])
        self.assertIn('<span class="badge amber">FAIR_VALUE</span>', s_res["tableHtml"])
        self.assertIn('<span class="badge red">OVERVALUED</span>', s_res["tableHtml"])
        self.assertNotIn('<span class="badge red">FAIR_VALUE</span>', s_res["tableHtml"])
        self.assertNotIn("<script>alert(1)</script>", s_res["tableHtml"])
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", s_res["tableHtml"])

        # KPI grid shows Spearman Rank IC and Excess-Return Hit Rate
        self.assertIn("Spearman Rank IC", s_res["kpiHtml"])
        self.assertIn("+0.500", s_res["kpiHtml"])
        self.assertIn("66.7% Alpha Hit", s_res["kpiHtml"])

        # Multi-cohort rendering shows Cutoff column and distinct bar labels
        m_res = out["multi"]
        self.assertEqual(m_res["tabBtn"], "3. Blind Backtest Lab (1 Stocks × 2 Cohorts)")
        self.assertIn("2024-05-01", m_res["heroWindow"])
        self.assertIn("2025-05-01", m_res["heroWindow"])
        self.assertIn("<th>Cutoff</th>", m_res["tableHtml"])
        self.assertIn("<td>2024-05-01</td>", m_res["tableHtml"])
        self.assertEqual(m_res["chartX"], ["AAA (2025-05-01)", "AAA (2024-05-01)"])


if __name__ == "__main__":
    unittest.main()
