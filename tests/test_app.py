"""
Integration tests for the web dashboard HTTP server and saved-study hydration.

Run:  .venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""
import contextlib
import inspect
import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from unittest import mock

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app
import batch_processor
import config
import json_to_csv
import main
from storage import ValuationStore
from valuation_logic import (
    CompanySnapshot,
    IndustryBenchmarks,
    NarrativeStory,
    ScenarioAssumptions,
    StudyContext,
    ValuationModel,
    ValuationPolicy,
    ginzu_demo_study,
    shift_legacy_gaap_margin,
)


class TestDashboardServer(unittest.TestCase):
    """HTTP server and hydration tests isolated from real disk state and network."""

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

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(timeout=2)
        self._stack.close()

    def _request_json(self, method, path, payload=None):
        url = f"http://127.0.0.1:{self.port}{path}"
        data = None
        headers = {}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))

    def test_ginzu_demo_company_and_overview_expose_unified_study_fields(self):
        expected = ginzu_demo_study().to_dict(include_sensitivity=True)

        status_demo, demo_body = self._request_json("GET", "/api/company?ticker=GINZU_DEMO")
        status_default, default_body = self._request_json("GET", "/api/company")
        status_overview, overview_body = self._request_json("GET", "/api/overview")

        self.assertEqual(status_demo, 200)
        self.assertEqual(status_default, 200)
        self.assertEqual(status_overview, 200)

        for study_dict in (demo_body, default_body, overview_body["ginzu_demo"]):
            self.assertAlmostEqual(study_dict["marginal_tax_rate"], 0.25, delta=1e-9)
            self.assertAlmostEqual(study_dict["moat_excess_return"], 0.04, delta=1e-9)
            self.assertIn("sensitivity", study_dict)
            self.assertIn("growth_margin", study_dict["sensitivity"])
            self.assertIn("wacc_s2c", study_dict["sensitivity"])

            fund = study_dict["fundamentals"]
            self.assertAlmostEqual(fund["base_nopat"], 3060.9 * (1.0 - 0.175), delta=1e-6)
            self.assertEqual(fund["lease_debt"], 0.0)

            base_v = study_dict["valuations"]["Base"]
            self.assertAlmostEqual(base_v["base_nopat"], 3060.9 * (1.0 - 0.175), delta=1e-6)
            self.assertAlmostEqual(base_v["marginal_tax_rate"], 0.25, delta=1e-9)
            self.assertAlmostEqual(base_v["moat_excess_return"], 0.04, delta=1e-9)
            self.assertAlmostEqual(base_v["terminal_year"]["tax_rate"], 0.25, delta=1e-9)
            self.assertIn("equity_bridge", base_v)
            self.assertAlmostEqual(
                base_v["equity_bridge"]["value_per_share"],
                base_v["intrinsic_value"],
                delta=1e-9,
            )
            self.assertAlmostEqual(
                base_v["intrinsic_value"],
                expected["valuations"]["Base"]["intrinsic_value"],
                delta=1e-9,
            )

    def test_simulate_allows_terminal_growth_above_rf_and_returns_explicit_fields(self):
        demo = ginzu_demo_study().to_dict(include_sensitivity=False)
        base_payload = demo["base_payload"]
        rf = base_payload["risk_free_rate"]
        self.assertAlmostEqual(rf, 0.0458, delta=1e-9)

        status_rf, body_rf = self._request_json(
            "POST",
            "/api/simulate",
            {"base_payload": base_payload, "overrides": {"terminal_growth_rate": rf}},
        )
        status_hi, body_hi = self._request_json(
            "POST",
            "/api/simulate",
            {"base_payload": base_payload, "overrides": {"terminal_growth_rate": 0.055}},
        )

        self.assertEqual(status_rf, 200)
        self.assertEqual(status_hi, 200)

        res_rf = body_rf["result"]
        res_hi = body_hi["result"]
        self.assertGreater(res_hi["intrinsic_value"], res_rf["intrinsic_value"])
        self.assertAlmostEqual(res_hi["terminal_year"]["growth"], 0.055, delta=1e-9)
        self.assertAlmostEqual(res_hi["base_nopat"], 3060.9 * (1.0 - 0.175), delta=1e-6)
        self.assertAlmostEqual(res_hi["marginal_tax_rate"], 0.25, delta=1e-9)
        self.assertAlmostEqual(res_hi["moat_excess_return"], 0.04, delta=1e-9)
        self.assertAlmostEqual(res_hi["terminal_year"]["tax_rate"], 0.25, delta=1e-9)
        self.assertIn("equity_bridge", res_hi)
        self.assertAlmostEqual(
            res_hi["equity_bridge"]["value_per_share"],
            res_hi["intrinsic_value"],
            delta=1e-9,
        )
        self.assertIn("market_implied_growth", res_hi)
        self.assertIsNotNone(res_hi["market_implied_growth"])
        self.assertIn("sensitivity", body_hi)
        self.assertIn("growth_margin", body_hi["sensitivity"])
        self.assertIn("wacc_s2c", body_hi["sensitivity"])

    def test_simulate_rejects_terminal_growth_at_or_above_terminal_wacc_with_400(self):
        base_payload = ginzu_demo_study().to_dict(include_sensitivity=False)["base_payload"]
        self.assertAlmostEqual(base_payload["terminal_cost_of_capital"], 0.0881, delta=1e-9)

        for bad_g in (0.0881, 0.09, "not-a-float"):
            status, body = self._request_json(
                "POST",
                "/api/simulate",
                {"base_payload": base_payload, "overrides": {"terminal_growth_rate": bad_g}},
            )
            self.assertEqual(status, 400)
            self.assertIn("error", body)
            self.assertTrue(body["error"])

    def test_cached_modern_study_hydrates_without_network_and_populates_explicit_fields(self):
        # Build a realistic pre-migration modern saved study (has fundamentals, base_payload, projection;
        # lacks sensitivity, base_nopat, marginal_tax_rate, moat_excess_return, terminal_year.tax_rate, equity_bridge)
        snap = CompanySnapshot(
            base_revenue=1000.0,
            base_ebit=180.0,
            shares_outstanding=50.0,
            current_price=40.0,
            risk_free_rate=0.045,
            unlevered_beta=0.95,
            effective_tax_rate=0.18,
            interest_expense=10.0,
            total_debt=200.0,
            cash=150.0,
            book_equity=500.0,
            rnd_history=[80.0, 70.0, 60.0],
            rnd_amortization_years=3,
        )
        ctx = StudyContext(
            ticker="MODRN",
            name="Modern Saved Corp",
            industry_benchmarks=IndustryBenchmarks("Software (System & Application)", unlevered_beta=0.95),
            narrative=NarrativeStory(lifecycle="mature_stable", moat_class="strong_moat", has_sustainable_advantage=True),
        )
        base_scen = ScenarioAssumptions(revenue_cagr_2_5=0.10, target_operating_margin=0.24, sales_to_capital_ratio=2.0)
        study = ValuationModel(snap, config.VALUATION_POLICY).study(
            bear=base_scen.with_overrides(revenue_cagr_2_5=0.05, target_operating_margin=0.18),
            base=base_scen,
            bull=base_scen.with_overrides(revenue_cagr_2_5=0.15, target_operating_margin=0.28),
            context=ctx,
            include_sensitivity=False,
        )
        cached_study = study.to_dict(include_sensitivity=False)
        for key in ("marginal_tax_rate", "moat_excess_return", "sensitivity"):
            cached_study.pop(key, None)
        for fk in ("base_nopat", "lease_debt"):
            cached_study["fundamentals"].pop(fk, None)
        for sv in cached_study["valuations"].values():
            for sk in ("base_nopat", "marginal_tax_rate", "moat_excess_return", "equity_bridge"):
                sv.pop(sk, None)
            sv["terminal_year"].pop("tax_rate", None)

        with open(self.matrix_path, "w", encoding="utf-8") as f:
            json.dump({"MODRN": cached_study}, f)
        original_snapshot_text = json.dumps(cached_study, sort_keys=True)

        with (
            mock.patch.object(app, "fetch_company_data", side_effect=AssertionError("network fetch forbidden")) as mock_fetch,
            mock.patch.object(app, "get_risk_free_rate", side_effect=AssertionError("rf fetch forbidden")) as mock_rf,
            mock.patch.object(app, "load_industry_table", side_effect=AssertionError("industry load forbidden")) as mock_ind,
        ):
            status, http_body = self._request_json("GET", "/api/company?ticker=MODRN")
            direct_body = app.hydrate_saved_company("MODRN", cached_study)

        self.assertEqual(status, 200)
        mock_fetch.assert_not_called()
        mock_rf.assert_not_called()
        mock_ind.assert_not_called()
        # Cached Valuation Study on disk and in-memory dict were not overwritten/mutated
        self.assertEqual(json.dumps(cached_study, sort_keys=True), original_snapshot_text)
        with open(self.matrix_path, "r", encoding="utf-8") as f:
            self.assertNotIn("sensitivity", json.load(f)["MODRN"])

        for body in (http_body, direct_body):
            self.assertAlmostEqual(body["marginal_tax_rate"], config.VALUATION_POLICY.marginal_tax_rate, delta=1e-9)
            self.assertAlmostEqual(body["moat_excess_return"], config.VALUATION_POLICY.moat_excess_return, delta=1e-9)
            self.assertIn("sensitivity", body)
            self.assertIn("growth_margin", body["sensitivity"])
            self.assertIn("wacc_s2c", body["sensitivity"])

            expected_nopat = study.base.base_nopat
            self.assertAlmostEqual(body["fundamentals"]["base_nopat"], expected_nopat, delta=1e-6)
            self.assertEqual(body["fundamentals"]["lease_debt"], 0.0)

            base_v = body["valuations"]["Base"]
            self.assertAlmostEqual(base_v["base_nopat"], expected_nopat, delta=1e-6)
            self.assertAlmostEqual(base_v["marginal_tax_rate"], config.VALUATION_POLICY.marginal_tax_rate, delta=1e-9)
            self.assertAlmostEqual(base_v["moat_excess_return"], config.VALUATION_POLICY.moat_excess_return, delta=1e-9)
            self.assertAlmostEqual(base_v["terminal_year"]["tax_rate"], config.VALUATION_POLICY.marginal_tax_rate, delta=1e-9)
            self.assertIn("equity_bridge", base_v)
            self.assertAlmostEqual(
                base_v["equity_bridge"]["value_per_share"],
                study.base.intrinsic_value_per_share,
                delta=1e-9,
            )

    def _make_industry_df(self, industry_name="Software (System & Application)", unlevered_beta=1.4):
        rows = {
            industry_name: {
                "Unlevered Beta": unlevered_beta,
                "Sales/Capital": 2.0,
                "Pre-tax Operating Margin (Lease & R&D adjusted)": "20.0%",
                "Annual Average Revenue growth - Last 5 years": "12.0%",
                "Growth_Q1": "5.0%",
                "Growth_Median": "10.0%",
                "Growth_Q3": "18.0%",
                "Margin_Q1": "10.0%",
                "Margin_Median": "18.0%",
                "Margin_Q3": "28.0%",
                "SalesToCap_Q1": 1.1,
                "SalesToCap_Median": 1.9,
                "SalesToCap_Q3": 2.8,
            },
            "Total Market (without financials)": {
                "Unlevered Beta": 1.0,
                "Sales/Capital": 1.5,
                "Pre-tax Operating Margin (Lease & R&D adjusted)": "12.0%",
                "Annual Average Revenue growth - Last 5 years": "6.0%",
            },
        }
        return pd.DataFrame.from_dict(rows, orient="index")

    def test_legacy_study_hydration_applies_policy_rules_and_shifts_margin_and_persists_without_sensitivity(self):
        policy = ValuationPolicy(
            equity_risk_premium=0.045,
            marginal_tax_rate=0.26,
            moat_excess_return=0.04,
            young_lossmaker_failure_prob=0.12,
            distress_proceeds_pct=0.50,
            mega_cap_beta_blend=True,
            mega_cap_threshold=500e9,
            default_debt_maturity=4.5,
        )
        rf = 0.042
        ind_name = "Software (System & Application)"
        ind_df = self._make_industry_df(ind_name, unlevered_beta=1.4)

        mega_company = {
            "ticker": "MEGAOLD",
            "name": "Mega Legacy R&D Corp",
            "as_of": None,
            "base_revenue": 200e9,
            "base_ebit": 40e9,
            "interest_expense": 2e9,
            "effective_tax_rate": 0.18,
            "rnd_history": [20e9, 16e9, 12e9],
            "total_debt": 50e9,
            "cash": 30e9,
            "non_operating_assets": 0.0,
            "minority_interests": 0.0,
            "book_equity": 80e9,
            "shares_outstanding": 1_000_000_000.0,
            "current_price": 800.0,  # $800B > $500B threshold
            "market_cap": 800e9,
            "hist_revenue_cagr": 0.14,
            "hist_avg_margin": 0.19,
            "fcf_margin": 0.16,
            "invested_capital": 100e9,
        }
        mega_study = {
            "ticker": "MEGAOLD",
            "market_price": 800.0,
            "industry": ind_name,
            "narrative": {
                "lifecycle": "mature_stable",
                "tam_growth": "moderate_growth",
                "moat_class": "strong_moat",
                "capital_intensity": "moderate_capex",
            },
            "valuations": {
                "Bear": {"assigned_growth": 0.05, "assigned_margin": 0.18, "assigned_sales_to_cap": 1.6},
                "Base": {"assigned_growth": 0.10, "assigned_margin": 0.22, "assigned_sales_to_cap": 2.0},
                "Bull": {"assigned_growth": 0.15, "assigned_margin": 0.26, "assigned_sales_to_cap": 2.4},
            },
        }

        ylg_company = {
            "ticker": "YLGOLD",
            "name": "Young Lossmaker Legacy",
            "as_of": None,
            "base_revenue": 500.0,
            "base_ebit": -80.0,
            "interest_expense": 5.0,
            "effective_tax_rate": 0.20,
            "rnd_history": [],
            "total_debt": 50.0,
            "cash": 80.0,
            "non_operating_assets": 0.0,
            "minority_interests": 0.0,
            "book_equity": 100.0,
            "shares_outstanding": 100.0,
            "current_price": 15.0,
            "market_cap": 1500.0,
            "hist_revenue_cagr": 0.30,
            "hist_avg_margin": -0.20,
            "fcf_margin": -0.15,
            "invested_capital": 70.0,
        }
        ylg_study = {
            "ticker": "YLGOLD",
            "market_price": 15.0,
            "industry": ind_name,
            "narrative": {
                "lifecycle": "young_growth",
                "tam_growth": "large_growing",
                "moat_class": "narrow_moat",
                "capital_intensity": "asset_light",
            },
            "valuations": {
                "Base": {"assigned_growth": 0.25, "assigned_margin": 0.15, "assigned_sales_to_cap": 2.0, "probability_of_failure": 0.0},
            },
        }

        with open(self.matrix_path, "w", encoding="utf-8") as f:
            json.dump({"MEGAOLD": mega_study, "YLGOLD": ylg_study}, f)

        # Build live-equivalent reference studies via ValuationModel
        mega_snap = CompanySnapshot(
            base_revenue=mega_company["base_revenue"],
            base_ebit=mega_company["base_ebit"],
            shares_outstanding=mega_company["shares_outstanding"],
            current_price=mega_company["current_price"],
            risk_free_rate=rf,
            unlevered_beta=1.4,
            effective_tax_rate=mega_company["effective_tax_rate"],
            interest_expense=mega_company["interest_expense"],
            total_debt=mega_company["total_debt"],
            cash=mega_company["cash"],
            book_equity=mega_company["book_equity"],
            rnd_history=mega_company["rnd_history"],
            rnd_amortization_years=3,
        )
        mega_live_model = ValuationModel(mega_snap, policy)
        shifted_base_margin = shift_legacy_gaap_margin(0.22, mega_live_model.base)
        self.assertGreater(shifted_base_margin, 0.22)
        mega_ctx = StudyContext(
            ticker="MEGAOLD",
            name=mega_company["name"],
            industry_benchmarks=IndustryBenchmarks(ind_name, unlevered_beta=1.4),
            narrative=NarrativeStory(lifecycle="mature_stable", moat_class="strong_moat", has_sustainable_advantage=True),
        )
        mega_live_study = mega_live_model.study(
            bear=ScenarioAssumptions(0.05, shift_legacy_gaap_margin(0.18, mega_live_model.base), 1.6),
            base=ScenarioAssumptions(0.10, shifted_base_margin, 2.0),
            bull=ScenarioAssumptions(0.15, shift_legacy_gaap_margin(0.26, mega_live_model.base), 2.4),
            context=mega_ctx,
            include_sensitivity=True,
        )

        ylg_snap = CompanySnapshot(
            base_revenue=ylg_company["base_revenue"],
            base_ebit=ylg_company["base_ebit"],
            shares_outstanding=ylg_company["shares_outstanding"],
            current_price=ylg_company["current_price"],
            risk_free_rate=rf,
            unlevered_beta=1.4,
            effective_tax_rate=ylg_company["effective_tax_rate"],
            interest_expense=ylg_company["interest_expense"],
            total_debt=ylg_company["total_debt"],
            cash=ylg_company["cash"],
            book_equity=ylg_company["book_equity"],
            rnd_amortization_years=3,
        )
        ylg_ctx = StudyContext(
            ticker="YLGOLD",
            name=ylg_company["name"],
            industry_benchmarks=IndustryBenchmarks(ind_name, unlevered_beta=1.4),
            narrative=NarrativeStory(lifecycle="young_growth", moat_class="narrow_moat", has_sustainable_advantage=False),
        )
        ylg_scen = ScenarioAssumptions(0.25, 0.15, 2.0)
        ylg_live_study = ValuationModel(ylg_snap, policy).study(
            bear=ylg_scen, base=ylg_scen, bull=ylg_scen, context=ylg_ctx, include_sensitivity=True,
        )

        companies = {"MEGAOLD": mega_company, "YLGOLD": ylg_company}
        with (
            mock.patch.object(config, "VALUATION_POLICY", policy),
            mock.patch.object(app, "fetch_company_data", side_effect=lambda t, as_of=None: companies[t]),
            mock.patch.object(app, "get_risk_free_rate", return_value=rf),
            mock.patch.object(app, "load_industry_table", return_value=ind_df),
        ):
            status_m, body_m = self._request_json("GET", "/api/company?ticker=MEGAOLD")
            status_y, body_y = self._request_json("GET", "/api/company?ticker=YLGOLD")

        self.assertEqual(status_m, 200)
        self.assertEqual(status_y, 200)

        # Mega-cap parity: R&D margin shift, mega-cap beta blend, default debt maturity, moat excess return
        base_m = body_m["valuations"]["Base"]
        self.assertAlmostEqual(base_m["assigned_margin"], shifted_base_margin, delta=1e-9)
        self.assertAlmostEqual(body_m["base_payload"]["unlevered_beta"], 1.4, delta=1e-9)
        self.assertAlmostEqual(base_m["levered_beta"], mega_live_study.base.cost_of_capital.levered_beta, delta=1e-9)
        self.assertAlmostEqual(base_m["market_value_of_debt"], mega_live_study.base.cost_of_capital.market_value_of_debt, delta=1e-6)
        self.assertAlmostEqual(
            base_m["terminal_year"]["roc"],
            base_m["terminal_year"]["cost_of_capital"] + policy.moat_excess_return,
            delta=1e-9,
        )
        self.assertAlmostEqual(base_m["intrinsic_value"], mega_live_study.base.intrinsic_value_per_share, delta=1e-6)
        self.assertAlmostEqual(base_m["base_nopat"], mega_live_study.base.base_nopat, delta=1e-6)
        self.assertAlmostEqual(base_m["marginal_tax_rate"], policy.marginal_tax_rate, delta=1e-9)
        self.assertAlmostEqual(base_m["moat_excess_return"], policy.moat_excess_return, delta=1e-9)
        self.assertAlmostEqual(base_m["terminal_year"]["tax_rate"], policy.marginal_tax_rate, delta=1e-9)
        self.assertIn("equity_bridge", base_m)
        self.assertEqual(body_m["fundamentals"]["lease_debt"], 0.0)
        self.assertIn("sensitivity", body_m)

        # Young loss-maker parity: failure probability from VALUATION_POLICY applies identically to live run
        base_y = body_y["valuations"]["Base"]
        self.assertAlmostEqual(base_y["probability_of_failure"], policy.young_lossmaker_failure_prob, delta=1e-9)
        self.assertAlmostEqual(base_y["intrinsic_value"], ylg_live_study.base.intrinsic_value_per_share, delta=1e-6)
        self.assertIn("sensitivity", body_y)

        # Persisted Valuation Studies in SQLite must omit sensitivity while containing updated study data
        with ValuationStore(app._active_db_path()) as store:
            saved_mega = store.get_study("MEGAOLD")
            saved_ylg = store.get_study("YLGOLD")
            self.assertEqual(len(store.get_history("MEGAOLD")), 1)
        self.assertIsNotNone(saved_mega)
        self.assertIsNotNone(saved_ylg)
        self.assertNotIn("sensitivity", saved_mega)
        self.assertNotIn("sensitivity", saved_ylg)
        self.assertIn("equity_bridge", saved_mega["valuations"]["Base"])
        self.assertAlmostEqual(
            saved_ylg["valuations"]["Base"]["probability_of_failure"],
            policy.young_lossmaker_failure_prob,
            delta=1e-9,
        )

    def test_non_legacy_unhydrated_study_does_not_apply_legacy_margin_shift(self):
        rf = 0.042
        ind_name = "Software (System & Application)"
        ind_df = self._make_industry_df(ind_name, unlevered_beta=1.1)
        company = {
            "ticker": "NONLEG",
            "name": "Non-Legacy Unhydrated Corp",
            "as_of": None,
            "base_revenue": 1000.0,
            "base_ebit": 150.0,
            "interest_expense": 5.0,
            "effective_tax_rate": 0.20,
            "rnd_history": [120.0, 100.0, 80.0],
            "total_debt": 100.0,
            "cash": 200.0,
            "non_operating_assets": 0.0,
            "minority_interests": 0.0,
            "book_equity": 400.0,
            "shares_outstanding": 50.0,
            "current_price": 45.0,
            "market_cap": 2250.0,
            "hist_revenue_cagr": 0.10,
            "hist_avg_margin": 0.14,
            "fcf_margin": 0.12,
            "invested_capital": 300.0,
        }
        # Has `fundamentals` present, so NOT a legacy Valuation Study, even though projection & base_payload are missing
        non_legacy_study = {
            "ticker": "NONLEG",
            "market_price": 45.0,
            "industry": ind_name,
            "fundamentals": {"rnd_life": 3},
            "narrative": {"lifecycle": "mature_stable", "has_sustainable_advantage": False},
            "valuations": {
                "Bear": {"assigned_growth": 0.05, "assigned_margin": 0.20, "assigned_sales_to_cap": 1.8},
                "Base": {"assigned_growth": 0.08, "assigned_margin": 0.25, "assigned_sales_to_cap": 2.0},
                "Bull": {"assigned_growth": 0.12, "assigned_margin": 0.30, "assigned_sales_to_cap": 2.2},
            },
        }
        with open(self.matrix_path, "w", encoding="utf-8") as f:
            json.dump({"NONLEG": non_legacy_study}, f)

        with (
            mock.patch.object(app, "fetch_company_data", return_value=company),
            mock.patch.object(app, "get_risk_free_rate", return_value=rf),
            mock.patch.object(app, "load_industry_table", return_value=ind_df),
        ):
            status, body = self._request_json("GET", "/api/company?ticker=NONLEG")

        self.assertEqual(status, 200)
        # Non-legacy Valuation Study keeps raw target operating margin without R&D boost shift
        self.assertAlmostEqual(body["valuations"]["Base"]["assigned_margin"], 0.25, delta=1e-9)
        self.assertAlmostEqual(body["valuations"]["Bear"]["assigned_margin"], 0.20, delta=1e-9)
        self.assertAlmostEqual(body["valuations"]["Bull"]["assigned_margin"], 0.30, delta=1e-9)
        self.assertIn("sensitivity", body)
        self.assertIn("equity_bridge", body["valuations"]["Base"])

    def test_post_value_saves_without_sensitivity_and_returns_enriched_study(self):
        snap = CompanySnapshot(
            base_revenue=2000.0,
            base_ebit=300.0,
            shares_outstanding=100.0,
            current_price=50.0,
            risk_free_rate=0.045,
            unlevered_beta=1.0,
            effective_tax_rate=0.20,
            interest_expense=15.0,
            total_debt=300.0,
            cash=200.0,
            book_equity=700.0,
        )
        ctx = StudyContext(
            ticker="VALU",
            name="Value Corp",
            industry_benchmarks=IndustryBenchmarks("Software (System & Application)", unlevered_beta=1.0),
            narrative=NarrativeStory(lifecycle="mature_stable", has_sustainable_advantage=True),
        )
        scen = ScenarioAssumptions(revenue_cagr_2_5=0.08, target_operating_margin=0.18, sales_to_capital_ratio=2.0)
        study_dict = ValuationModel(snap, config.VALUATION_POLICY).study(
            bear=scen.with_overrides(revenue_cagr_2_5=0.04),
            base=scen,
            bull=scen.with_overrides(revenue_cagr_2_5=0.12),
            context=ctx,
            include_sensitivity=False,
        ).to_dict(include_sensitivity=False)

        # Simulate main.value_company output prior to Ticket 05 (without sensitivity or new explicit fields)
        raw_res = json.loads(json.dumps(study_dict))
        for k in ("marginal_tax_rate", "moat_excess_return"):
            raw_res.pop(k, None)
        for fk in ("base_nopat", "lease_debt"):
            raw_res["fundamentals"].pop(fk, None)
        for sv in raw_res["valuations"].values():
            for sk in ("base_nopat", "marginal_tax_rate", "moat_excess_return", "equity_bridge"):
                sv.pop(sk, None)
            sv["terminal_year"].pop("tax_rate", None)

        with mock.patch.object(app, "value_company", return_value=raw_res) as mock_val:
            status_live, body_live = self._request_json("POST", "/api/value", {"ticker": "VALU"})
            status_hist, body_hist = self._request_json(
                "POST", "/api/value", {"ticker": "VALU_HIST", "as_of": "2024-05-01"}
            )
            status_empty, body_empty = self._request_json("POST", "/api/value", {"ticker": ""})

        self.assertEqual(status_live, 200)
        self.assertEqual(status_hist, 200)
        self.assertEqual(status_empty, 400)
        self.assertIn("error", body_empty)
        self.assertEqual(mock_val.call_count, 2)

        with ValuationStore(app._active_db_path()) as store:
            saved = store.get_all_studies()
            valu_hist = store.get_history("VALU")
        self.assertIn("VALU", saved)
        self.assertNotIn("VALU_HIST", saved)
        self.assertNotIn("sensitivity", saved["VALU"])
        self.assertEqual(len(valu_hist), 1)
        self.assertEqual(valu_hist[0]["source"], "live")

        for body in (body_live, body_hist):
            self.assertIn("sensitivity", body)
            self.assertAlmostEqual(body["marginal_tax_rate"], config.VALUATION_POLICY.marginal_tax_rate, delta=1e-9)
            self.assertAlmostEqual(body["moat_excess_return"], config.VALUATION_POLICY.moat_excess_return, delta=1e-9)
            self.assertIn("base_nopat", body["fundamentals"])
            self.assertIn("lease_debt", body["fundamentals"])
            base_v = body["valuations"]["Base"]
            self.assertIn("equity_bridge", base_v)
            self.assertIn("base_nopat", base_v)
            self.assertIn("tax_rate", base_v["terminal_year"])

    def test_main_exports_shared_snapshot_and_benchmark_builders_used_by_app(self):
        company = {
            "base_revenue": 1500.0,
            "base_ebit": 225.0,
            "shares_outstanding": 75.0,
            "current_price": 40.0,
            "effective_tax_rate": 0.19,
            "interest_expense": 12.0,
            "total_debt": 180.0,
            "cash": 90.0,
            "book_equity": 450.0,
            "non_operating_assets": 15.0,
            "minority_interests": 5.0,
            "rnd_history": [60.0, 50.0, 40.0],
        }
        industry = {
            "industry": "Software (System & Application)",
            "unlevered_beta": 1.15,
            "operating_margin": 0.22,
            "sales_to_capital": 2.1,
            "revenue_growth_5y": 0.14,
            "rnd_life": 3,
            "growth_quartiles": (0.05, 0.12, 0.20),
            "margin_quartiles": None,
            "s2c_quartiles": (1.2, 2.0, 3.0),
        }

        snap = main.company_snapshot_from_data(company, industry, 0.045)
        self.assertIsInstance(snap, CompanySnapshot)
        self.assertEqual(snap.base_revenue, 1500.0)
        self.assertEqual(snap.base_ebit, 225.0)
        self.assertEqual(snap.shares_outstanding, 75.0)
        self.assertEqual(snap.current_price, 40.0)
        self.assertEqual(snap.risk_free_rate, 0.045)
        self.assertEqual(snap.unlevered_beta, 1.15)
        self.assertEqual(snap.effective_tax_rate, 0.19)
        self.assertEqual(snap.rnd_history, (60.0, 50.0, 40.0))
        self.assertEqual(snap.rnd_amortization_years, 3)

        benchmarks = main.industry_benchmarks_from_stats(industry)
        self.assertIsInstance(benchmarks, IndustryBenchmarks)
        self.assertEqual(benchmarks.industry, "Software (System & Application)")
        self.assertEqual(benchmarks.unlevered_beta, 1.15)
        self.assertEqual(benchmarks.operating_margin, 0.22)
        self.assertEqual(benchmarks.sales_to_capital, 2.1)
        self.assertEqual(benchmarks.revenue_growth_5y, 0.14)
        self.assertEqual(benchmarks.growth_quartiles, (0.05, 0.12, 0.20))
        self.assertEqual(benchmarks.margin_quartiles, (None, None, None))
        self.assertEqual(benchmarks.s2c_quartiles, (1.2, 2.0, 3.0))

        self.assertIs(app.company_snapshot_from_data, main.company_snapshot_from_data)
        self.assertIs(app.industry_benchmarks_from_stats, main.industry_benchmarks_from_stats)
        self.assertFalse(hasattr(app, "_snapshot_from_company_data"))
        self.assertNotIn("IndustryBenchmarks(", inspect.getsource(app))

    def _make_new_schema_study_dict(self, ticker="NEWCO"):
        snap = CompanySnapshot(
            base_revenue=5000.0,
            base_ebit=1100.0,
            shares_outstanding=200.0,
            current_price=60.0,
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
            name="New Schema Platform Corp",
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
                reasoning="Switching costs and workflow lock-in sustain high incremental returns.",
                has_sustainable_advantage=True,
                numbers_rationale="Base case models 12% 5Y CAGR and 26% R&D-adjusted margin.",
                driver_hypotheses={
                    "growth_thesis": "Enterprise seat expansion plus AI add-on ARPU lift.",
                    "margin_thesis": "Cloud gross margin expansion and R&D leverage.",
                    "reinvestment_thesis": "Capital-light software reinvestment at 2.4x sales-to-capital.",
                },
                signposts=(
                    "Net dollar retention stays >= 112% over the next 4 quarters.",
                    "R&D-adjusted operating margin expands >= 100 bps YoY.",
                    "Organic CapEx remains <= 5% of revenue.",
                ),
                scenario_narratives={
                    "Bear": "Seat optimization compresses net retention and erodes terminal moat.",
                    "Base": "Workflow lock-in defends pricing and sustains 12% top-line compounding.",
                    "Bull": "AI module attach doubles enterprise expansion velocity.",
                },
            ),
            evidence_dossier={
                "revenue_segments": [
                    {
                        "segment_name": "Cloud Subscriptions",
                        "revenue_share_or_amount": "85%",
                        "growth_and_margin_mix": "16% YoY, 78% gross margin",
                    }
                ],
                "guidance_and_capex_outlook": "Management guided 11-13% FY revenue growth.",
                "one_time_charges_and_cyclicality": "Minor restructuring charge excluded.",
                "goodwill_and_intangibles_share": "18% of invested capital.",
                "competitive_threats_and_moats": [
                    {
                        "category": "moat_mechanism",
                        "entity_or_mechanism": "Enterprise workflow switching costs",
                        "evidence_summary": "Deep ERP integration keeps gross retention above 95%.",
                        "filing_quote": "Our platform is embedded across mission-critical finance workflows.",
                    }
                ],
                "extraction_warnings": [],
                "sources_used": ["10-K (2026-02-15)", "8-K Item 2.02 (2026-04-28)"],
            },
            historical_dna={
                "periods": ["FY2022", "FY2023", "FY2024", "FY2025", "TTM"],
                "revenue_growth": [0.18, 0.15, 0.14, 0.13, 0.135],
                "hist_roic": [0.21, 0.22, 0.24, 0.25, 0.26],
            },
            consensus_estimates={
                "revenue_estimate": {"0y": {"avg": 5600.0, "growth": 0.12}},
                "earnings_estimate": {"0y": {"avg": 5.2, "growth": 0.15}},
            },
            critique_revision={
                "triggered": True,
                "revised": False,
                "critique_summary": "Flagged margin > p75 is justified by sustained 26% ROIC.",
                "initial_flags": ["margin_above_p75"],
                "final_flags": ["margin_above_p75"],
            },
            market_story_synthesis={
                "market_implied_narrative": "Market prices in ~9% revenue growth with fading margins.",
                "divergence_thesis": "Our filing evidence supports 12% growth and durable switching-cost moat.",
                "what_would_change_our_mind": "Net retention dropping below 105% or gross margin compression >200 bps.",
            },
        )
        bear = ScenarioAssumptions(0.06, 0.20, 2.0, has_sustainable_advantage=False)
        base = ScenarioAssumptions(0.12, 0.26, 2.4, has_sustainable_advantage=True)
        bull = ScenarioAssumptions(0.17, 0.30, 2.8, has_sustainable_advantage=True)
        return ValuationModel(snap, config.VALUATION_POLICY).study(
            bear=bear,
            base=base,
            bull=bull,
            context=ctx,
            include_sensitivity=False,
            include_diagnostics=True,
        ).to_dict(include_sensitivity=False)

    def test_no_deepseek_labels_in_app_or_rendered_html(self):
        self.assertNotIn("deepseek", inspect.getsource(app).lower())
        url = f"http://127.0.0.1:{self.port}/"
        with urllib.request.urlopen(url, timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            html = resp.read().decode("utf-8")
        self.assertNotIn("deepseek", html.lower())
        self.assertNotIn("agent 2 (deepseek", html.lower())
        self.assertNotIn("gemini storyteller + deepseek quant", html.lower())

    def test_new_schema_study_roundtrips_through_company_value_simulate_without_mutating_matrix(self):
        saved_new = self._make_new_schema_study_dict("NEWCO")
        with open(self.matrix_path, "w", encoding="utf-8") as f:
            json.dump({"NEWCO": saved_new}, f)
        original_text = json.dumps(saved_new, sort_keys=True)

        with (
            mock.patch.object(app, "fetch_company_data", side_effect=AssertionError("network fetch forbidden")) as mf,
            mock.patch.object(app, "get_risk_free_rate", side_effect=AssertionError("rf fetch forbidden")) as mrf,
            mock.patch.object(app, "load_industry_table", side_effect=AssertionError("ind fetch forbidden")) as mind,
        ):
            status_c, body_c = self._request_json("GET", "/api/company?ticker=NEWCO")
            direct = app.hydrate_saved_company("NEWCO", saved_new)

        self.assertEqual(status_c, 200)
        mf.assert_not_called()
        mrf.assert_not_called()
        mind.assert_not_called()

        # Disk matrix record was not mutated
        self.assertEqual(json.dumps(saved_new, sort_keys=True), original_text)
        with open(self.matrix_path, "r", encoding="utf-8") as f:
            on_disk = json.load(f)["NEWCO"]
        self.assertNotIn("sensitivity", on_disk)

        for hydrated in (body_c, direct):
            self.assertIn("sensitivity", hydrated)
            self.assertEqual(hydrated["narrative"]["lifecycle"], "")
            self.assertEqual(hydrated["narrative"]["tam_growth"], "")
            self.assertEqual(hydrated["narrative"]["moat_class"], "")
            self.assertEqual(hydrated["narrative"]["capital_intensity"], "")
            self.assertEqual(hydrated["narrative"]["driver_hypotheses"], saved_new["narrative"]["driver_hypotheses"])
            self.assertEqual(hydrated["narrative"]["signposts"], saved_new["narrative"]["signposts"])
            self.assertEqual(hydrated["narrative"]["scenario_narratives"], saved_new["narrative"]["scenario_narratives"])
            self.assertEqual(hydrated["evidence_dossier"], saved_new["evidence_dossier"])
            self.assertEqual(hydrated["historical_dna"], saved_new["historical_dna"])
            self.assertEqual(hydrated["consensus_estimates"], saved_new["consensus_estimates"])
            self.assertEqual(hydrated["diagnostics"], saved_new["diagnostics"])
            self.assertEqual(hydrated["critique_revision"], saved_new["critique_revision"])
            self.assertEqual(hydrated["market_story_synthesis"], saved_new["market_story_synthesis"])
            self.assertIs(hydrated["valuations"]["Bear"]["has_sustainable_advantage"], False)
            self.assertIs(hydrated["valuations"]["Base"]["has_sustainable_advantage"], True)
            self.assertIs(hydrated["valuations"]["Bull"]["has_sustainable_advantage"], True)

        # POST /api/value passes through all Tier 1-3 fields + sensitivity
        live_payload = self._make_new_schema_study_dict("LIVECO")
        with mock.patch.object(app, "value_company", return_value=live_payload):
            status_v, body_v = self._request_json("POST", "/api/value", {"ticker": "LIVECO"})
        self.assertEqual(status_v, 200)
        self.assertIn("sensitivity", body_v)
        self.assertEqual(body_v["diagnostics"], live_payload["diagnostics"])
        self.assertEqual(body_v["market_story_synthesis"], live_payload["market_story_synthesis"])
        self.assertEqual(body_v["narrative"]["signposts"], live_payload["narrative"]["signposts"])

        # POST /api/simulate works on new-schema base_payload and preserves moat flag
        status_s, body_s = self._request_json(
            "POST",
            "/api/simulate",
            {"base_payload": body_v["base_payload"], "overrides": {"target_operating_margin": 0.28}},
        )
        self.assertEqual(status_s, 200)
        self.assertIs(body_s["result"]["has_sustainable_advantage"], True)
        self.assertIn("sensitivity", body_s)

    def test_overview_screener_supports_legacy_modern_and_new_schema_records(self):
        legacy_rec = {
            "ticker": "LEGX",
            "market_price": 50.0,
            "industry": "Machinery",
            "narrative": {"lifecycle": "mature_stable", "moat_class": "narrow_moat"},
            "valuations": {
                "Bear": {"intrinsic_value": 40.0},
                "Base": {"intrinsic_value": 55.0, "upside_downside": 0.10, "assigned_growth": 0.05, "assigned_margin": 0.12, "assigned_sales_to_cap": 1.5},
                "Bull": {"intrinsic_value": 70.0},
            },
        }
        modern_rec = {
            "ticker": "MODX",
            "name": "Modern Pre-Upgrade",
            "market_price": 100.0,
            "industry": "Software (System & Application)",
            "fundamentals": {"base_revenue": 1000.0},
            "base_payload": {"base_revenue": 1000.0},
            "narrative": {"lifecycle": "high_growth", "moat_class": "strong_moat", "has_sustainable_advantage": True},
            "valuations": {
                "Bear": {"intrinsic_value": 90.0},
                "Base": {"intrinsic_value": 120.0, "upside_downside": 0.20, "assigned_growth": 0.15, "assigned_margin": 0.25, "assigned_sales_to_cap": 2.2, "projection": [{"year": 1}]},
                "Bull": {"intrinsic_value": 150.0},
            },
        }
        new_rec = self._make_new_schema_study_dict("NEWX")
        with open(self.matrix_path, "w", encoding="utf-8") as f:
            json.dump({"LEGX": legacy_rec, "MODX": modern_rec, "NEWX": new_rec}, f)

        status, body = self._request_json("GET", "/api/overview")
        self.assertEqual(status, 200)
        by_t = {row["ticker"]: row for row in body["screener"]}
        self.assertEqual(set(by_t.keys()), {"LEGX", "MODX", "NEWX"})

        self.assertFalse(by_t["LEGX"]["has_full_table"])
        self.assertEqual(by_t["LEGX"]["moat"], "narrow_moat")
        self.assertEqual(by_t["LEGX"]["lifecycle"], "mature_stable")

        self.assertTrue(by_t["MODX"]["has_full_table"])
        self.assertEqual(by_t["MODX"]["moat"], "strong_moat")
        self.assertTrue(by_t["MODX"]["has_sustainable_advantage"])

        self.assertTrue(by_t["NEWX"]["has_full_table"])
        self.assertEqual(by_t["NEWX"]["moat"], "")
        self.assertEqual(by_t["NEWX"]["lifecycle"], "")
        self.assertIs(by_t["NEWX"]["has_sustainable_advantage"], True)

    def test_legacy_matrix_auto_import_and_api_history_endpoint(self):
        legacy_study = self._make_new_schema_study_dict("HISTCO")
        with open(self.matrix_path, "w", encoding="utf-8") as f:
            json.dump({"HISTCO": legacy_study}, f)

        # Missing ticker -> 400
        status_bad, body_bad = self._request_json("GET", "/api/history")
        self.assertEqual(status_bad, 400)
        self.assertIn("error", body_bad)

        # Repeated GET /api/overview + GET /api/history remain idempotent (1 import row)
        status_ov1, _ = self._request_json("GET", "/api/overview")
        status_h1, body_h1 = self._request_json("GET", "/api/history?ticker=histco")
        status_h2, body_h2 = self._request_json("GET", "/api/history?ticker=HISTCO")
        self.assertEqual(status_ov1, 200)
        self.assertEqual(status_h1, 200)
        self.assertEqual(status_h2, 200)
        self.assertEqual(body_h1["ticker"], "HISTCO")
        self.assertEqual(len(body_h1["history"]), 1)
        self.assertEqual(len(body_h2["history"]), 1)
        self.assertEqual(body_h1["history"][0]["source"], "import")
        self.assertEqual(
            body_h1["history"][0]["signposts"],
            legacy_study["narrative"]["signposts"],
        )

        # Live valuation appends a second history entry newest-first with Monte Carlo + signposts
        updated_study = self._make_new_schema_study_dict("HISTCO")
        updated_study["valuations"]["Base"]["intrinsic_value"] = 115.0
        with mock.patch.object(app, "value_company", return_value=updated_study):
            status_val, val_body = self._request_json("POST", "/api/value", {"ticker": "HISTCO"})
        self.assertEqual(status_val, 200)
        self.assertIn("monte_carlo", val_body)

        status_h3, body_h3 = self._request_json("GET", "/api/history?ticker=HISTCO")
        self.assertEqual(status_h3, 200)
        self.assertEqual(len(body_h3["history"]), 2)
        self.assertEqual(body_h3["history"][0]["source"], "live")
        self.assertEqual(body_h3["history"][0]["base_value"], 115.0)
        self.assertEqual(body_h3["history"][1]["source"], "import")

    def test_batch_processor_and_json_to_csv_sqlite_integration(self):
        legacy_matrix = self._make_new_schema_study_dict("LEGIMP")
        checkpoint_path = os.path.join(self.tmpdir, "batch_checkpoint.json")
        db_path = os.path.join(self.tmpdir, "batch_studio.db")
        csv_path = os.path.join(self.tmpdir, "screener.csv")

        with open(self.matrix_path, "w", encoding="utf-8") as f:
            json.dump({"LEGIMP": legacy_matrix}, f)
        with open(checkpoint_path, "w", encoding="utf-8") as f:
            json.dump({"done": ["LEGIMP"], "skipped": {"JPM": "Financial"}, "failed": {"FAILCO": "Transient"}}, f)

        ok_study = self._make_new_schema_study_dict("OKCO")

        def fake_val(ticker, verbose=False):
            if ticker == "SKIPCO":
                raise main.SkipTicker("REIT")
            if ticker == "ERRCO":
                raise RuntimeError("boom")
            if ticker == "FAILCO":
                return self._make_new_schema_study_dict("FAILCO")
            return ok_study

        with (
            mock.patch.object(batch_processor, "OUTPUT_FILE", self.matrix_path),
            mock.patch.object(batch_processor, "CHECKPOINT_FILE", checkpoint_path),
            mock.patch.object(batch_processor, "DB_FILE", db_path),
            mock.patch.object(batch_processor, "DELAY_BETWEEN_TICKERS", 0.0),
            mock.patch.object(batch_processor, "value_company", side_effect=fake_val),
        ):
            batch_processor.execute_batch(["LEGIMP", "JPM", "OKCO", "SKIPCO", "ERRCO", "FAILCO"])

        with ValuationStore(db_path) as store:
            state = store.get_batch_state()
            all_studies = store.get_all_studies()
            self.assertEqual(set(state["done"]), {"LEGIMP", "OKCO", "FAILCO"})
            self.assertEqual(state["skipped"], {"JPM": "Financial", "SKIPCO": "REIT"})
            self.assertIn("ERRCO", state["failed"])
            self.assertEqual(set(all_studies.keys()), {"LEGIMP", "OKCO", "FAILCO"})
            self.assertEqual(store.get_history("OKCO")[0]["source"], "batch")

        df = json_to_csv.export_screener(output_path=csv_path, db_path=db_path)
        self.assertEqual(set(df["Ticker"]), {"LEGIMP", "OKCO", "FAILCO"})
        self.assertTrue(os.path.exists(csv_path))

        nonexistent_custom_path = os.path.join(self.tmpdir, "does_not_exist.json")
        with mock.patch.object(json_to_csv, "DEFAULT_DB_FILE", db_path):
            self.assertTrue(os.path.exists(json_to_csv.DEFAULT_DB_FILE))
            with self.assertRaises(FileNotFoundError):
                json_to_csv.export_screener(
                    input_path=nonexistent_custom_path,
                    output_path=csv_path,
                )


if __name__ == "__main__":
    unittest.main()
