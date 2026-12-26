"""
Full-stack end-to-end tests spinning up a real `DashboardHandler` HTTP server backed by
isolated SQLite storage, executing `templates/index.html` client JS in Node.js against
live HTTP endpoints (`/`, `/api/overview`, `/api/company`, `/api/value` SSE & JSON,
`/api/history`, `/api/simulate`).

Run:
    $env:NO_PROXY="127.0.0.1,localhost"; .venv\\Scripts\\python.exe -m unittest tests.test_e2e_dashboard -v
"""
import contextlib
import csv
import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app
import backtester
import config
import main
from storage import ValuationStore
from tests.test_frontend_template import _run_template_action
from tests.test_sse_streaming import _emit_all_7_stages
from valuation_logic import (
    CompanySnapshot,
    IndustryBenchmarks,
    NarrativeStory,
    ScenarioAssumptions,
    StudyContext,
    ValuationModel,
)


def _build_study_dict(ticker="E2ECO", *, price=60.0, base_g=0.12, base_m=0.26, signposts=None):
    snap = CompanySnapshot(
        base_revenue=5000.0,
        base_ebit=1100.0,
        shares_outstanding=200.0,
        current_price=price,
        risk_free_rate=0.043,
        unlevered_beta=1.05,
        effective_tax_rate=0.19,
        interest_expense=25.0,
        total_debt=400.0,
        cash=600.0,
        book_equity=2000.0,
        rnd_history=[400.0, 350.0, 300.0],
        rnd_amortization_years=3,
    )
    ctx = StudyContext(
        ticker=ticker,
        name=f"{ticker} Platform Corp",
        industry_benchmarks=IndustryBenchmarks(
            "Software (System & Application)",
            unlevered_beta=1.05,
            operating_margin=0.22,
            sales_to_capital=2.2,
            revenue_growth_5y=0.14,
            growth_quartiles=(0.05, 0.12, 0.20),
            margin_quartiles=(0.10, 0.18, 0.28),
            s2c_quartiles=(1.1, 2.0, 3.0),
        ),
        narrative=NarrativeStory(
            lifecycle="",
            tam_growth="",
            moat_class="",
            capital_intensity="",
            reasoning="Embedded workflow lock-in sustains compounding returns.",
            has_sustainable_advantage=True,
            numbers_rationale=f"Base case models {base_g:.1%} CAGR and {base_m:.1%} operating margin.",
            driver_hypotheses={
                "growth_thesis": "Enterprise seat expansion plus AI module attach.",
                "margin_thesis": "Gross margin expansion and operating leverage.",
                "reinvestment_thesis": "Capital-light reinvestment at 2.4x sales-to-capital.",
            },
            signposts=tuple(
                signposts
                or (
                    "Net dollar retention >= 112%",
                    "R&D-adjusted operating margin >= 26%",
                )
            ),
            scenario_narratives={
                "Bear": "Seat optimization slows expansion.",
                "Base": "Workflow lock-in sustains pricing.",
                "Bull": "AI attach accelerates net expansion.",
            },
        ),
        evidence_dossier={"sources_used": ["10-K", "8-K Item 2.02"]},
        market_story_synthesis={
            "market_implied_narrative": "Market prices in ~9% growth.",
            "divergence_thesis": "Filing evidence supports durable 12%+ growth.",
            "what_would_change_our_mind": "Net retention dropping below 105%.",
        },
    )
    bear = ScenarioAssumptions(0.06, 0.20, 2.0, has_sustainable_advantage=False)
    base = ScenarioAssumptions(base_g, base_m, 2.4, has_sustainable_advantage=True)
    bull = ScenarioAssumptions(0.17, 0.30, 2.8, has_sustainable_advantage=True)
    return ValuationModel(snap, config.VALUATION_POLICY).study(
        bear=bear,
        base=base,
        bull=bull,
        context=ctx,
        include_sensitivity=False,
        include_diagnostics=True,
    ).to_dict(include_sensitivity=False)


class TestDashboardEndToEnd(unittest.TestCase):
    def setUp(self):
        self._stack = contextlib.ExitStack()
        self.tmpdir = self._stack.enter_context(tempfile.TemporaryDirectory())
        self.matrix_path = os.path.join(self.tmpdir, "valuation_results_matrix.json")
        self.backtest_path = os.path.join(self.tmpdir, "historical_backtest_results.csv")
        self.ind_cache_path = os.path.join(self.tmpdir, "industry_map_cache.json")

        self._stack.enter_context(mock.patch.object(app, "MATRIX_FILE", self.matrix_path))
        self._stack.enter_context(mock.patch.object(app, "BACKTEST_FILE", self.backtest_path))
        self._stack.enter_context(mock.patch.object(app, "INDUSTRY_CACHE_FILE", self.ind_cache_path))
        self._stack.enter_context(mock.patch.object(main, "INDUSTRY_CACHE_FILE", self.ind_cache_path))

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), app.DashboardHandler)
        self.port = self.server.server_address[1]
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()
        self.base_url = f"http://127.0.0.1:{self.port}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(timeout=2)
        self._stack.close()

    def test_e2e_overview_auto_import_company_hydration_and_tab3_tab4_ui(self):
        crm_study = _build_study_dict("CRM", price=60.0, signposts=("cRPO >= 10%", "Margin >= 26%"))
        with open(self.matrix_path, "w", encoding="utf-8") as f:
            json.dump({"CRM": crm_study}, f)

        bt_rows = [
            ["GGG", "Machinery", "2023-05-01", "2026-10-30", True, 70.0, 140.0, 60.0, 90.0, 110.0,
             "UNDERVALUED", 0.2857, 1.00, 0.70, 0.30, True, True, 0.06, 0.02, 0.05, True, 0.25, 0.26, 0.27],
            ["FUL", "Chemical (Specialty)", "2024-05-01", "2026-10-30", True, 65.0, 67.0, 50.0, 66.0, 80.0,
             "FAIR_VALUE", 0.0308, 0.15, 0.50, -0.35, True, False, 0.04, 0.06, 0.03, True, 0.11, 0.12, 0.11],
        ]
        with open(self.backtest_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(backtester.BACKTEST_HEADERS)
            w.writerows(bt_rows)

        with urllib.request.urlopen(self.base_url + "/", timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            served_html = resp.read().decode("utf-8")
        self.assertIn('id="livePipelineProgress"', served_html)
        self.assertIn('id="monteCarloSection"', served_html)
        self.assertIn('id="historySection"', served_html)

        out = _run_template_action(
            """
            await initDashboard();
            // Wait for async fetchTickerHistory('CRM') triggered by setCompanyData inside loadSelectedTicker
            await new Promise(r => setTimeout(r, 80));
            return {
              title: document.getElementById('compTitle').textContent,
              savedVal: document.getElementById('savedSelect').value,
              mcSecDisplay: document.getElementById('monteCarloSection').style.display,
              mcContentDisplay: document.getElementById('monteCarloContent').style.display,
              mcDraws: document.getElementById('mcDraws').textContent,
              mcP50: document.getElementById('mcP50').textContent,
              mcPlotCounts: __plotlyCalls.chartMonteCarlo.data[0].y,
              histSecDisplay: document.getElementById('historySection').style.display,
              histChartDisplay: document.getElementById('chartHistory').style.display,
              histBadge: document.getElementById('historyCountBadge').textContent,
              histTableHtml: document.getElementById('historyTable').innerHTML,
              btTabBtn: document.getElementById('tabBtnBacktest').textContent,
              btKpiHtml: document.getElementById('btKpiGrid').innerHTML,
              btTableHtml: document.getElementById('btTable').innerHTML,
              screenerHtml: document.getElementById('screenerTable').innerHTML,
              statusDisplay: document.getElementById('statusBanner').style.display,
            };
            """,
            base_url=self.base_url,
        )["result"]

        self.assertIn("CRM", out["title"])
        self.assertEqual(out["savedVal"], "CRM")
        self.assertEqual(out["statusDisplay"], "none")
        self.assertEqual(out["mcSecDisplay"], "block")
        self.assertEqual(out["mcContentDisplay"], "block")
        self.assertEqual(out["mcDraws"], "5,000")
        self.assertIn("$", out["mcP50"])
        self.assertEqual(sum(out["mcPlotCounts"]), 5000)

        self.assertEqual(out["histSecDisplay"], "block")
        self.assertEqual(out["histChartDisplay"], "none")
        self.assertEqual(out["histBadge"], "1 snapshot")
        self.assertIn("cRPO &gt;= 10%", out["histTableHtml"])

        self.assertEqual(out["btTabBtn"], "3. Blind Backtest Lab (2 Stocks × 2 Cohorts)")
        self.assertIn('<span class="badge amber">FAIR_VALUE</span>', out["btTableHtml"])
        self.assertNotIn('<span class="badge red">FAIR_VALUE</span>', out["btTableHtml"])
        self.assertIn("Spearman Rank IC", out["btKpiHtml"])
        self.assertIn("CRM", out["screenerHtml"])

        with ValuationStore(app._active_db_path()) as store:
            self.assertIsNotNone(store.get_study("CRM"))
            hist = store.get_history("CRM")
            self.assertEqual(len(hist), 1)
            self.assertEqual(hist[0]["source"], "import")

    def test_e2e_live_sse_valuation_persists_sqlite_and_renders_history_chart(self):
        run_counter = [0]
        study1 = _build_study_dict(
            "E2ECO",
            price=60.0,
            base_g=0.11,
            base_m=0.25,
            signposts=("Checkpoint Q1: NDR >= 112%", "Margin >= 25%"),
        )
        study2 = _build_study_dict(
            "E2ECO",
            price=64.0,
            base_g=0.14,
            base_m=0.28,
            signposts=("Checkpoint Q2: NDR >= 115%", "AI attach >= 20%"),
        )

        def fake_val(ticker, as_of=None, verbose=True, on_stage=None):
            run_counter[0] += 1
            self.assertEqual(ticker, "E2ECO")
            self.assertIsNotNone(on_stage)
            _emit_all_7_stages(on_stage, as_of=as_of)
            return study1 if run_counter[0] == 1 else study2

        with mock.patch.object(app, "value_company", side_effect=fake_val):
            out = _run_template_action(
                """
                await initDashboard();
                document.getElementById('liveTickerInput').value = 'E2ECO';
                await runLiveValuation();
                await new Promise(r => setTimeout(r, 80));

                const afterFirst = {
                  progressDisplay: document.getElementById('livePipelineProgress').style.display,
                  counter: document.getElementById('pipelineCounter').textContent,
                  fetchPill: document.getElementById('stagePill-fetch_financials').textContent,
                  critiquePill: document.getElementById('stagePill-critique_refine').textContent,
                  marketPill: document.getElementById('stagePill-market_story').textContent,
                  title: document.getElementById('compTitle').textContent,
                  savedVal: document.getElementById('savedSelect').value,
                  mcDraws: document.getElementById('mcDraws').textContent,
                  mcP50: document.getElementById('mcP50').textContent,
                  histBadge: document.getElementById('historyCountBadge').textContent,
                  histChartDisplay: document.getElementById('chartHistory').style.display,
                  histTableHtml: document.getElementById('historyTable').innerHTML,
                  statusDisplay: document.getElementById('statusBanner').style.display,
                };

                // Second live valuation for same ticker -> 2 snapshots -> chartHistory renders
                await runLiveValuation();
                await new Promise(r => setTimeout(r, 80));

                const afterSecond = {
                  histBadge: document.getElementById('historyCountBadge').textContent,
                  histChartDisplay: document.getElementById('chartHistory').style.display,
                  histTableHtml: document.getElementById('historyTable').innerHTML,
                  histTraces: __plotlyCalls.chartHistory.data.map(t => ({ name: t.name, y: t.y })),
                  screenerHtml: document.getElementById('screenerTable').innerHTML,
                  statusDisplay: document.getElementById('statusBanner').style.display,
                };

                return { afterFirst, afterSecond };
                """,
                base_url=self.base_url,
            )["result"]

        first = out["afterFirst"]
        self.assertEqual(first["progressDisplay"], "block")
        self.assertEqual(first["counter"], "7 / 7")
        self.assertEqual(first["fetchPill"], "Done")
        self.assertEqual(first["critiquePill"], "Skipped")
        self.assertEqual(first["marketPill"], "Done")
        self.assertIn("E2ECO", first["title"])
        self.assertEqual(first["savedVal"], "E2ECO")
        self.assertEqual(first["mcDraws"], "5,000")
        self.assertEqual(first["histBadge"], "1 snapshot")
        self.assertEqual(first["histChartDisplay"], "none")
        self.assertIn("Checkpoint Q1: NDR &gt;= 112%", first["histTableHtml"])
        self.assertEqual(first["statusDisplay"], "none")

        second = out["afterSecond"]
        self.assertEqual(second["histBadge"], "2 snapshots")
        self.assertEqual(second["histChartDisplay"], "block")
        self.assertIn("Checkpoint Q1: NDR &gt;= 112%", second["histTableHtml"])
        self.assertIn("Checkpoint Q2: NDR &gt;= 115%", second["histTableHtml"])
        self.assertIn("E2ECO", second["screenerHtml"])
        self.assertEqual(second["statusDisplay"], "none")

        base_trace = next(t for t in second["histTraces"] if t["name"] == "Base Intrinsic Value ($)")
        self.assertEqual(len(base_trace["y"]), 2)
        self.assertAlmostEqual(base_trace["y"][0], study1["valuations"]["Base"]["intrinsic_value"], delta=1e-6)
        self.assertAlmostEqual(base_trace["y"][1], study2["valuations"]["Base"]["intrinsic_value"], delta=1e-6)

        with ValuationStore(app._active_db_path()) as store:
            saved = store.get_study("E2ECO")
            hist = store.get_history("E2ECO")
        self.assertIsNotNone(saved)
        self.assertNotIn("sensitivity", saved)
        self.assertIn("monte_carlo", saved)
        self.assertEqual(len(hist), 2)
        self.assertEqual(hist[0]["signposts"], ["Checkpoint Q2: NDR >= 115%", "AI attach >= 20%"])
        self.assertEqual(hist[1]["signposts"], ["Checkpoint Q1: NDR >= 112%", "Margin >= 25%"])

    def test_e2e_value_json_mode_and_sse_error_handling(self):
        study = _build_study_dict("JSONE2E")
        with mock.patch.object(app, "value_company", return_value=study):
            req = urllib.request.Request(
                self.base_url + "/api/value",
                data=json.dumps({"ticker": "JSONE2E"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                self.assertEqual(resp.status, 200)
                self.assertIn("application/json", resp.headers.get("Content-Type", "").lower())
                json_body = json.loads(resp.read().decode("utf-8"))
        self.assertEqual(json_body["ticker"], "JSONE2E")
        self.assertIn("monte_carlo", json_body)
        self.assertIn("sensitivity", json_body)

        def fake_skip(ticker, as_of=None, verbose=True, on_stage=None):
            on_stage({
                "stage": "fetch_financials",
                "label": "Fetching Market & Financial Data",
                "status": "running",
                "step": 1,
                "total": 7,
                "message": "Starting...",
            })
            raise main.SkipTicker("Financial firm")

        with mock.patch.object(app, "value_company", side_effect=fake_skip):
            err_out = _run_template_action(
                """
                document.getElementById('liveTickerInput').value = 'JPM';
                await runLiveValuation();
                return {
                  pill: document.getElementById('stagePill-fetch_financials').textContent,
                  cls: document.getElementById('stage-fetch_financials').className,
                  statusDisplay: document.getElementById('statusBanner').style.display,
                  statusCls: document.getElementById('statusBanner').className,
                  statusText: document.getElementById('statusText').textContent,
                };
                """,
                base_url=self.base_url,
            )["result"]

        self.assertEqual(err_out["pill"], "Error")
        self.assertIn("error", err_out["cls"])
        self.assertEqual(err_out["statusDisplay"], "flex")
        self.assertEqual(err_out["statusCls"], "status-banner error")
        self.assertIn("Skipped JPM", err_out["statusText"])


if __name__ == "__main__":
    unittest.main()
