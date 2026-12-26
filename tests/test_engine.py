"""
Regression tests: the Python engine must reproduce Damodaran's own spreadsheets cell-for-cell.

Run:  .venv\\Scripts\\python.exe -m tests.test_engine
"""
import ast
import dataclasses
import json
import math
import os
import pathlib
import random
import sys
import time
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import valuation_logic
from valuation_logic import (
    DEFAULT_POLICY,
    CompanySnapshot,
    DiagnosticCard,
    DiagnosticCheck,
    EmployeeOptions,
    GrowthMarginGrid,
    IndustryBenchmarks,
    MonteCarloResult,
    NarrativeStory,
    OperatingLeases,
    RndAdjustment,
    ScenarioAssumptions,
    SensitivityGrids,
    SimulationResult,
    StudyContext,
    ValuationModel,
    ValuationPolicy,
    ValuationStudy,
    WaccSalesToCapGrid,
    capitalize_rnd,
    evaluate_3p_diagnostics,
    ginzu_demo_study,
    shift_legacy_gaap_margin,
    simulate_what_if,
)


class TestPublicContract(unittest.TestCase):
    """Public Valuation Engine export boundary and stdlib-only purity checks."""

    EXPECTED_EXPORTS = (
        "CompanySnapshot",
        "OperatingLeases",
        "EmployeeOptions",
        "ValuationPolicy",
        "DEFAULT_POLICY",
        "ScenarioAssumptions",
        "RndAdjustment",
        "LeaseAdjustment",
        "AccountingAdjustments",
        "CostOfCapital",
        "BaseYearSummary",
        "ProjectionYear",
        "TerminalYear",
        "EquityBridge",
        "ValuationResult",
        "IndustryBenchmarks",
        "NarrativeStory",
        "StudyContext",
        "DiagnosticCheck",
        "DiagnosticCard",
        "GrowthMarginGrid",
        "WaccSalesToCapGrid",
        "SensitivityGrids",
        "MonteCarloResult",
        "SimulationResult",
        "ValuationStudy",
        "ValuationModel",
        "capitalize_rnd",
        "shift_legacy_gaap_margin",
        "evaluate_3p_diagnostics",
        "ginzu_demo_study",
        "simulate_what_if",
    )

    LEGACY_OR_INTERNAL_SYMBOLS = (
        "ValuationPipeline",
        "GinzuDCF",
        "solve_implied_growth",
        "estimate_synthetic_rating",
        "estimate_market_value_of_debt",
        "relever_beta",
        "calculate_wacc",
        "convert_operating_leases",
        "value_employee_options",
        "equity_bridge",
        "RATING_SPREADS",
        "LARGE_FIRM_COVERAGE",
        "SMALL_FIRM_COVERAGE",
        "SMALL_FIRM_MARKET_CAP",
    )

    def test_public_exports_and_no_legacy_symbols(self):
        self.assertTrue(hasattr(valuation_logic, "__all__"))
        self.assertEqual(tuple(valuation_logic.__all__), self.EXPECTED_EXPORTS)
        for name in self.EXPECTED_EXPORTS:
            self.assertTrue(hasattr(valuation_logic, name), f"Missing export: {name}")
        for removed in self.LEGACY_OR_INTERNAL_SYMBOLS:
            self.assertFalse(hasattr(valuation_logic, removed), f"Legacy symbol still exported: {removed}")

    def test_valuation_logic_imports_only_pure_stdlib(self):
        tree = ast.parse(pathlib.Path(valuation_logic.__file__).read_text(encoding="utf-8"))
        imported_modules = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported_modules.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported_modules.add(node.module)
        self.assertLessEqual(
            imported_modules,
            {"collections.abc", "dataclasses", "math", "random", "types", "typing"},
        )


class TestGinzuReference(unittest.TestCase):
    """Damodaran Ginzu & Amgen spreadsheet checks via the public ValuationModel seam."""

    def test_ginzu_worked_example_and_diagnostics(self):
        snapshot = CompanySnapshot(
            base_revenue=21765.4,
            base_ebit=3060.9,
            shares_outstanding=4315,
            current_price=72.28,
            risk_free_rate=0.0458,
            unlevered_beta=0.469409,
            effective_tax_rate=0.175,
            interest_expense=493.4,
            total_debt=45063,
            cash=19000,
            book_equity=10667.8,
            non_operating_assets=21119,
            minority_interests=1558,
            actual_rating="A1/A+",
        )
        policy = ValuationPolicy(equity_risk_premium=0.055825, marginal_tax_rate=0.25)
        model = ValuationModel(snapshot, policy)

        coc = model.base.cost_of_capital
        self.assertAlmostEqual(coc.market_value_of_straight_debt, 39953.6446, delta=0.01)
        self.assertAlmostEqual(coc.market_value_of_debt, 39953.6446, delta=0.01)
        self.assertAlmostEqual(coc.levered_beta, 0.5145, delta=1e-3)
        self.assertAlmostEqual(coc.cost_of_equity, 0.0745, delta=1e-3)
        self.assertAlmostEqual(coc.after_tax_cost_of_debt, 0.0396, delta=1e-4)
        self.assertAlmostEqual(coc.wacc, 0.07055, delta=1e-4)

        scenario = ScenarioAssumptions(
            revenue_cagr_2_5=0.05,
            target_operating_margin=3060.9 / 21765.4,
            sales_to_capital_ratio=1.708537671031893,
            revenue_growth_next_year=0.05,
            operating_margin_next_year=3060.9 / 21765.4,
            year_of_convergence=5,
            initial_cost_of_capital=0.0705501574064654,
            terminal_cost_of_capital=0.0881,
        )
        res = model.evaluate(scenario)

        self.assertEqual(len(res.projection), 10)
        self.assertAlmostEqual(res.projection[0].revenue, 22853.67, delta=0.01)
        self.assertAlmostEqual(res.projection[0].reinvestment, 668.8079, delta=0.01)
        self.assertAlmostEqual(res.projection[5].tax_rate, 0.19, delta=1e-6)
        self.assertAlmostEqual(res.projection[9].wacc, 0.0881, delta=1e-6)
        self.assertAlmostEqual(res.projection[0].roic, 0.072188, delta=1e-5)
        self.assertAlmostEqual(res.projection[9].roic, 0.084244, delta=1e-5)
        self.assertAlmostEqual(res.projection[9].ending_invested_capital, 44796.6042, delta=0.01)
        self.assertAlmostEqual(res.terminal_year.fcff, 1855.228, delta=0.01)
        self.assertAlmostEqual(res.terminal_year.tax_rate, 0.25, delta=1e-9)
        self.assertAlmostEqual(res.terminal_value, 43858.8187, delta=0.01)
        self.assertAlmostEqual(res.pv_cash_flows, 16394.5389, delta=0.01)
        self.assertAlmostEqual(res.equity_bridge.operating_assets, 37517.5308, delta=0.01)
        self.assertAlmostEqual(res.equity_bridge.value_per_share, 7.1878, delta=1e-4)
        self.assertAlmostEqual(res.intrinsic_value_per_share, 7.1878, delta=1e-4)
        self.assertAlmostEqual(res.year10_roic, 0.084244, delta=1e-5)
        self.assertAlmostEqual(res.marginal_roic, 0.1450, delta=1e-3)
        self.assertEqual(res.model_used, "High growth (10-yr fade)")

        # End-to-end with derived bottom-up WACC (no initial_cost_of_capital override)
        derived_res = model.evaluate(scenario.with_overrides(initial_cost_of_capital=None))
        self.assertAlmostEqual(derived_res.intrinsic_value_per_share, 7.1878, delta=0.01)

    def test_ginzu_and_amgen_rnd_capitalization(self):
        # Ginzu 3-year example
        g_model = ValuationModel(CompanySnapshot(
            base_revenue=1_000_000.0,
            base_ebit=0.0,
            shares_outstanding=100.0,
            current_price=10.0,
            risk_free_rate=0.04,
            unlevered_beta=1.0,
            effective_tax_rate=0.20,
            rnd_history=[85622, 73213, 56052, 42740],
            rnd_amortization_years=3,
        ))
        g_rnd = g_model.base.accounting.rnd
        self.assertAlmostEqual(g_rnd.research_asset, 153114.6667, delta=0.01)
        self.assertAlmostEqual(g_rnd.amortization, 57335.0, delta=0.01)
        self.assertAlmostEqual(g_rnd.ebit_adjustment, 28287.0, delta=0.01)
        self.assertAlmostEqual(g_rnd.adjusted_ebit, 28287.0, delta=0.01)

        # Amgen 10-year example (must not mutate caller history)
        history = [3030, 3266, 3366, 2314, 2028, 1655, 1117, 864, 845, 823, 663]
        original = list(history)
        a_snap = CompanySnapshot(
            base_revenue=100_000.0,
            base_ebit=0.0,
            shares_outstanding=100.0,
            current_price=10.0,
            risk_free_rate=0.04,
            unlevered_beta=1.0,
            effective_tax_rate=0.20,
            rnd_history=history,
            rnd_amortization_years=10,
        )
        a_rnd = ValuationModel(a_snap).base.accounting.rnd
        self.assertAlmostEqual(a_rnd.research_asset, 13283.6, delta=0.05)
        self.assertAlmostEqual(a_rnd.amortization, 1694.1, delta=0.05)
        self.assertAlmostEqual(a_rnd.ebit_adjustment, 1335.9, delta=0.05)
        self.assertEqual(history, original)
        self.assertIsInstance(a_snap.rnd_history, tuple)

    def test_standalone_capitalize_rnd_returns_typed_adjustment(self):
        # Ginzu 3-year example
        g_rnd = capitalize_rnd(0.0, [85622, 73213, 56052, 42740], amort_period=3)
        self.assertIsInstance(g_rnd, RndAdjustment)
        self.assertTrue(dataclasses.is_dataclass(g_rnd))
        self.assertAlmostEqual(g_rnd.research_asset, 153114.6667, delta=0.01)
        self.assertAlmostEqual(g_rnd.amortization, 57335.0, delta=0.01)
        self.assertAlmostEqual(g_rnd.ebit_adjustment, 28287.0, delta=0.01)
        self.assertAlmostEqual(g_rnd.adjusted_ebit, 28287.0, delta=0.01)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            g_rnd.research_asset = 0.0  # type: ignore[misc]

        # Amgen 10-year example with non-zero base_ebit and non-mutated input sequence
        history = [3030, 3266, 3366, 2314, 2028, 1655, 1117, 864, 845, 823, 663]
        original = list(history)
        a_rnd = capitalize_rnd(1000.0, history, amort_period=10)
        self.assertEqual(history, original)
        self.assertAlmostEqual(a_rnd.research_asset, 13283.6, delta=0.05)
        self.assertAlmostEqual(a_rnd.amortization, 1694.1, delta=0.05)
        self.assertAlmostEqual(a_rnd.ebit_adjustment, 1335.9, delta=0.05)
        self.assertAlmostEqual(a_rnd.adjusted_ebit, 2335.9, delta=0.05)

        # Exact parity with ValuationModel R&D capitalization (including tuple input)
        model_rnd = ValuationModel(CompanySnapshot(
            base_revenue=100_000.0,
            base_ebit=1000.0,
            shares_outstanding=100.0,
            current_price=10.0,
            risk_free_rate=0.04,
            unlevered_beta=1.0,
            effective_tax_rate=0.20,
            rnd_history=tuple(history),
            rnd_amortization_years=10,
        )).base.accounting.rnd
        self.assertEqual(capitalize_rnd(1000.0, tuple(history), 10), model_rnd)

        # Empty / None / zero-sum / non-positive amort_period cases
        for bad_hist, period in (
            (None, 5),
            ([], 5),
            ((), 5),
            ([0.0, 0.0], 5),
            ([100.0, 80.0], 0),
            ([100.0, 80.0], -2),
        ):
            zero_rnd = capitalize_rnd(250, bad_hist, period)
            self.assertEqual(zero_rnd, RndAdjustment(0.0, 0.0, 0.0, 250.0))
            self.assertIsInstance(zero_rnd.adjusted_ebit, float)

    def test_ginzu_operating_leases_and_damodaran_order(self):
        snap = CompanySnapshot(
            base_revenue=21765.4,
            base_ebit=3060.9,
            shares_outstanding=4315,
            current_price=72.28,
            risk_free_rate=0.0458,
            unlevered_beta=0.469409,
            effective_tax_rate=0.175,
            interest_expense=493.4,
            total_debt=45063,
            cash=19000,
            book_equity=10667.8,
            rnd_history=[1000.0, 900.0, 800.0, 700.0, 600.0, 500.0],
            leases=OperatingLeases(
                commitments=[287, 235, 194, 151, 98, 605],
                current_expense=295,
                discount_rate=0.052803,
            ),
        )
        model = ValuationModel(snap)
        acct = model.base.accounting
        self.assertAlmostEqual(acct.leases.debt_value, 1271.9380, delta=0.01)
        self.assertAlmostEqual(acct.leases.depreciation, 158.9923, delta=0.01)
        self.assertAlmostEqual(acct.leases.ebit_adjustment, 136.0077, delta=0.01)
        # Rating EBIT includes lease EBIT adjustment, EXCLUDES R&D adjustment
        self.assertAlmostEqual(acct.ebit_for_rating, 3060.9 + acct.leases.ebit_adjustment, delta=1e-6)
        self.assertAlmostEqual(
            acct.adjusted_ebit,
            3060.9 + acct.rnd.ebit_adjustment + acct.leases.ebit_adjustment,
            delta=1e-6,
        )
        self.assertAlmostEqual(acct.total_book_debt, 45063 + acct.leases.debt_value, delta=1e-6)
        self.assertAlmostEqual(
            model.base.cost_of_capital.market_value_of_debt,
            model.base.cost_of_capital.market_value_of_straight_debt + acct.leases.debt_value,
            delta=1e-6,
        )

        # Default lease discount rate uses risk_free_rate + 0.02 when None
        snap_default_rate = CompanySnapshot(
            base_revenue=10000.0,
            base_ebit=1000.0,
            shares_outstanding=100.0,
            current_price=50.0,
            risk_free_rate=0.04,
            unlevered_beta=1.0,
            effective_tax_rate=0.20,
            leases=OperatingLeases(commitments=[100.0, 100.0, 100.0, 100.0, 100.0]),
        )
        pv_at_6pct = sum(100.0 / (1.06 ** t) for t in range(1, 6))
        self.assertAlmostEqual(ValuationModel(snap_default_rate).base.accounting.leases.debt_value, pv_at_6pct, delta=0.01)

    def test_ginzu_and_amgen_employee_options(self):
        ginzu_model = ValuationModel(CompanySnapshot(
            base_revenue=21765.4,
            base_ebit=3060.9,
            shares_outstanding=4315,
            current_price=72.28,
            risk_free_rate=0.0458,
            unlevered_beta=0.469409,
            effective_tax_rate=0.175,
            options=EmployeeOptions(
                options_outstanding=7.72,
                strike_price=1.29,
                expiration_years=7,
                volatility=0.45,
                dividend_yield=0.0,
            ),
        ))
        self.assertAlmostEqual(ginzu_model.base.options_value, 550.7635, delta=0.05)

        amgen_model = ValuationModel(CompanySnapshot(
            base_revenue=10000.0,
            base_ebit=2000.0,
            shares_outstanding=712.0,
            current_price=41.96,
            risk_free_rate=0.0447,
            unlevered_beta=1.0,
            effective_tax_rate=0.20,
            options=EmployeeOptions(
                options_outstanding=8.267,
                strike_price=3.66,
                expiration_years=2.85,
                volatility=0.59,
                dividend_yield=0.0,
            ),
        ))
        self.assertAlmostEqual(amgen_model.base.options_value, 320.0731, delta=0.05)

    def test_synthetic_ratings_and_overrides(self):
        def _coc(ebit, interest, *, price=100.0, shares=100.0, rf=0.04, country=0.0, kd_override=None):
            snap = CompanySnapshot(
                base_revenue=1000.0,
                base_ebit=ebit,
                shares_outstanding=shares,
                current_price=price,
                risk_free_rate=rf,
                unlevered_beta=1.0,
                effective_tax_rate=0.20,
                interest_expense=interest,
                country_default_spread=country,
                pre_tax_cost_of_debt_override=kd_override,
            )
            return ValuationModel(snap).base.cost_of_capital

        self.assertEqual(_coc(100, 0).rating, "Aaa/AAA")
        # Large firm (market_cap >= $5B) vs small firm (market_cap < $5B) at 1.0x coverage
        large = dict(price=500.0, shares=100_000_000.0)
        small = dict(price=10.0, shares=100_000_000.0)
        self.assertEqual(_coc(100, 100, **large).rating, "Caa/CCC")
        self.assertEqual(_coc(100, 100, **small).rating, "Ca2/CC")
        self.assertAlmostEqual(_coc(100, 100, **large).pre_tax_cost_of_debt, 0.04 + 0.0885, delta=1e-9)
        self.assertAlmostEqual(_coc(100, 100, country=0.015, **large).pre_tax_cost_of_debt, 0.04 + 0.0885 + 0.015, delta=1e-9)
        self.assertEqual(_coc(-50, 100).rating, "D2/D")
        self.assertEqual(_coc(-50, 100).interest_coverage, -100_000.0)
        # Large vs small firm threshold ($5B) at 5.0x coverage
        self.assertEqual(_coc(500, 100, **large).rating, "A2/A")
        self.assertEqual(_coc(500, 100, **small).rating, "A3/A-")
        # Boundary (> lower, <= upper): coverage == 2.00 is B1/B+
        self.assertEqual(_coc(200, 100, **large).rating, "B1/B+")
        # Zero override must be respected (not treated as falsy!)
        self.assertEqual(_coc(100, 100, kd_override=0.0).pre_tax_cost_of_debt, 0.0)

    def test_nol_blocks_tax_refunds_through_evaluate(self):
        snap = CompanySnapshot(
            base_revenue=1000.0,
            base_ebit=-100.0,
            shares_outstanding=100.0,
            current_price=10.0,
            risk_free_rate=0.04,
            unlevered_beta=1.0,
            effective_tax_rate=0.25,
        )
        policy = ValuationPolicy(marginal_tax_rate=0.25)
        scenario = ScenarioAssumptions(
            revenue_growth_next_year=0.0,
            revenue_cagr_2_5=0.0,
            terminal_growth_rate=0.0,
            operating_margin_next_year=-0.10,
            target_operating_margin=0.06,
            year_of_convergence=2,
            sales_to_capital_ratio=2.0,
        )
        proj = ValuationModel(snap, policy).evaluate(scenario).projection
        # Year 1: -100 EBIT -> no tax refund, NOL grows to 100
        self.assertAlmostEqual(proj[0].ebit, -100.0, delta=1e-9)
        self.assertAlmostEqual(proj[0].ebit_after_tax, -100.0, delta=1e-9)
        self.assertAlmostEqual(proj[0].nol, 100.0, delta=1e-9)
        # Year 2: +60 EBIT <= 100 NOL -> fully shielded, NOL drops to 40
        self.assertAlmostEqual(proj[1].ebit, 60.0, delta=1e-9)
        self.assertAlmostEqual(proj[1].ebit_after_tax, 60.0, delta=1e-9)
        self.assertAlmostEqual(proj[1].nol, 40.0, delta=1e-9)
        # Year 3: +60 EBIT > 40 NOL -> 20 taxable at 25% (= 5 tax), NOL exhausted
        self.assertAlmostEqual(proj[2].ebit, 60.0, delta=1e-9)
        self.assertAlmostEqual(proj[2].ebit_after_tax, 55.0, delta=1e-9)
        self.assertAlmostEqual(proj[2].nol, 0.0, delta=1e-9)

        # Non-zero starting_nol carries into Year 1
        snap_nol = CompanySnapshot(
            base_revenue=1000.0,
            base_ebit=-100.0,
            shares_outstanding=100.0,
            current_price=10.0,
            risk_free_rate=0.04,
            unlevered_beta=1.0,
            effective_tax_rate=0.25,
            starting_nol=50.0,
        )
        proj2 = ValuationModel(snap_nol, policy).evaluate(scenario).projection
        self.assertAlmostEqual(proj2[0].nol, 150.0, delta=1e-9)
        self.assertAlmostEqual(proj2[2].ebit_after_tax, 60.0, delta=1e-9)
        self.assertAlmostEqual(proj2[2].nol, 30.0, delta=1e-9)
        self.assertAlmostEqual(proj2[3].ebit_after_tax, 52.5, delta=1e-9)
        self.assertAlmostEqual(proj2[3].nol, 0.0, delta=1e-9)

    def test_failure_probability_blend_and_distress_tie(self):
        snap = CompanySnapshot(
            base_revenue=1000.0,
            base_ebit=100.0,
            shares_outstanding=100.0,
            current_price=10.0,
            risk_free_rate=0.04,
            unlevered_beta=1.0,
            effective_tax_rate=0.25,
            total_debt=200.0,
            book_equity=400.0,
        )
        model = ValuationModel(snap, ValuationPolicy(marginal_tax_rate=0.25))
        base_scen = ScenarioAssumptions(
            revenue_cagr_2_5=0.05,
            target_operating_margin=0.10,
            sales_to_capital_ratio=2.0,
            initial_cost_of_capital=0.08,
            terminal_cost_of_capital=0.08,
        )
        r0 = model.evaluate(base_scen)
        r_v = model.evaluate(base_scen.with_overrides(probability_of_failure=0.2, distress_proceeds_pct=0.5, distress_proceeds_tie="V"))
        self.assertAlmostEqual(
            r_v.equity_bridge.operating_assets,
            r0.equity_bridge.sum_of_pv * 0.8 + 0.5 * r0.equity_bridge.sum_of_pv * 0.2,
            delta=1e-6,
        )
        self.assertAlmostEqual(
            r_v.equity_bridge.failure_risk_adjustment,
            r_v.equity_bridge.operating_assets - r_v.equity_bridge.sum_of_pv,
            delta=1e-9,
        )

        # Tie to book capital ('B') = book_equity + total_debt = 600
        r_b = model.evaluate(base_scen.with_overrides(probability_of_failure=0.2, distress_proceeds_pct=0.5, distress_proceeds_tie="B"))
        self.assertAlmostEqual(
            r_b.equity_bridge.operating_assets,
            r0.equity_bridge.sum_of_pv * 0.8 + (0.5 * 600.0) * 0.2,
            delta=1e-6,
        )

    def test_negative_ebit_base_nopat_has_no_tax_shield(self):
        snap = CompanySnapshot(
            base_revenue=1000.0,
            base_ebit=-200.0,
            shares_outstanding=100.0,
            current_price=10.0,
            risk_free_rate=0.04,
            unlevered_beta=1.0,
            effective_tax_rate=0.25,
        )
        model = ValuationModel(snap)
        self.assertEqual(model.base.base_nopat, -200.0)
        res = model.evaluate(ScenarioAssumptions(
            revenue_cagr_2_5=0.10,
            target_operating_margin=0.10,
            sales_to_capital_ratio=2.0,
        ))
        self.assertEqual(res.base_nopat, -200.0)


class TestValidationAndImmutability(unittest.TestCase):
    """Fail-fast ValueError checks and frozen immutability on all input dataclasses."""

    @staticmethod
    def _valid_snapshot(**overrides):
        defaults = dict(
            base_revenue=1000.0,
            base_ebit=100.0,
            shares_outstanding=100.0,
            current_price=10.0,
            risk_free_rate=0.04,
            unlevered_beta=1.0,
            effective_tax_rate=0.20,
        )
        defaults.update(overrides)
        return CompanySnapshot(**defaults)

    @staticmethod
    def _valid_scenario(**overrides):
        defaults = dict(
            revenue_cagr_2_5=0.05,
            target_operating_margin=0.15,
            sales_to_capital_ratio=2.0,
        )
        defaults.update(overrides)
        return ScenarioAssumptions(**defaults)

    def test_operating_leases_validation(self):
        leases = OperatingLeases(commitments=[100, 90, 80], current_expense=0.0, discount_rate=0.05)
        self.assertIsInstance(leases.commitments, tuple)
        self.assertEqual(leases.commitments, (100.0, 90.0, 80.0))

        for bad in (
            dict(commitments=[]),
            dict(commitments=[10.0] * 7),
            dict(commitments=[0.0, 0.0]),
            dict(commitments=[100.0, -1.0]),
            dict(commitments=[100.0, float("nan")]),
            dict(commitments=[100.0, True]),
            dict(commitments="123"),
            dict(commitments=[100.0], current_expense=-1.0),
            dict(commitments=[100.0], discount_rate=0.0),
            dict(commitments=[100.0], discount_rate=float("inf")),
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    OperatingLeases(**bad)

    def test_employee_options_validation(self):
        opts = EmployeeOptions(10, 5, 3, 0.4, dividend_yield=0.0)
        self.assertEqual(opts.dividend_yield, 0.0)

        for bad in (
            dict(options_outstanding=0.0, strike_price=5, expiration_years=3, volatility=0.4),
            dict(options_outstanding=10, strike_price=0.0, expiration_years=3, volatility=0.4),
            dict(options_outstanding=10, strike_price=5, expiration_years=-1.0, volatility=0.4),
            dict(options_outstanding=10, strike_price=5, expiration_years=3, volatility=0.0),
            dict(options_outstanding=10, strike_price=5, expiration_years=3, volatility=0.4, dividend_yield=-0.01),
            dict(options_outstanding=True, strike_price=5, expiration_years=3, volatility=0.4),
            dict(options_outstanding=10, strike_price=float("nan"), expiration_years=3, volatility=0.4),
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    EmployeeOptions(**bad)

    def test_valuation_policy_validation(self):
        for bad in (
            dict(equity_risk_premium=-0.01),
            dict(marginal_tax_rate=-0.01),
            dict(marginal_tax_rate=1.01),
            dict(moat_excess_return=-0.001),
            dict(young_lossmaker_failure_prob=1.5),
            dict(distress_proceeds_pct=-0.1),
            dict(mega_cap_beta_blend="false"),
            dict(mega_cap_threshold=0.0),
            dict(default_debt_maturity=-1.0),
            dict(equity_risk_premium=float("inf")),
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    ValuationPolicy(**bad)

    def test_company_snapshot_validation_and_signed_items(self):
        # Negative book_equity, minority_interests, base_ebit, risk_free_rate, non_operating_assets are valid
        signed = self._valid_snapshot(
            base_ebit=-50.0,
            risk_free_rate=-0.005,
            book_equity=-250.0,
            minority_interests=-40.0,
            non_operating_assets=-15.0,
        )
        self.assertEqual(signed.book_equity, -250.0)
        self.assertEqual(signed.minority_interests, -40.0)
        self.assertAlmostEqual(signed.market_cap, 1000.0)

        for bad in (
            dict(base_revenue=0.0),
            dict(base_revenue=-10.0),
            dict(base_ebit=float("nan")),
            dict(base_ebit=True),
            dict(shares_outstanding=0.0),
            dict(current_price=-1.0),
            dict(risk_free_rate=float("inf")),
            dict(unlevered_beta=-0.1),
            dict(effective_tax_rate=-0.01),
            dict(effective_tax_rate=1.01),
            dict(interest_expense=-1.0),
            dict(total_debt=-1.0),
            dict(cash=-1.0),
            dict(rnd_history=[10.0, -1.0]),
            dict(rnd_history="100"),
            dict(rnd_amortization_years=0),
            dict(rnd_amortization_years=3.5),
            dict(rnd_amortization_years=True),
            dict(starting_nol=-5.0),
            dict(cash=100.0, trapped_cash=100.01),
            dict(cash=100.0, trapped_cash=-1.0),
            dict(foreign_tax_rate=1.2),
            dict(actual_rating="INVALID"),
            dict(actual_rating=""),
            dict(pre_tax_cost_of_debt_override=-0.01),
            dict(country_default_spread=-0.01),
            dict(debt_maturity=0.0),
            dict(leases="bad"),
            dict(options=123),
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    self._valid_snapshot(**bad)

    def test_scenario_assumptions_validation_and_with_overrides(self):
        scen = self._valid_scenario(reinvestment_lag=0, year_of_convergence=1, distress_proceeds_tie="B")
        self.assertEqual(scen.reinvestment_lag, 0)
        updated = scen.with_overrides(year_of_convergence=10, reinvestment_lag=2)
        self.assertEqual(updated.year_of_convergence, 10)
        self.assertEqual(scen.year_of_convergence, 1)

        with self.assertRaises(ValueError):
            scen.with_overrides(sales_to_capital_ratio=0.0)

        for bad in (
            dict(revenue_cagr_2_5=-1.0),
            dict(revenue_cagr_2_5=float("nan")),
            dict(revenue_growth_next_year=-1.5),
            dict(target_operating_margin=float("inf")),
            dict(operating_margin_next_year=False),
            dict(sales_to_capital_ratio=0.0),
            dict(sales_to_capital_6_10=-1.0),
            dict(year_of_convergence=0),
            dict(year_of_convergence=11),
            dict(year_of_convergence=5.0),
            dict(year_of_convergence=True),
            dict(reinvestment_lag=3),
            dict(reinvestment_lag=True),
            dict(has_sustainable_advantage="yes"),
            dict(lifecycle=123),
            dict(terminal_growth_rate=float("nan")),
            dict(initial_cost_of_capital=0.0),
            dict(terminal_cost_of_capital=0.0),
            dict(terminal_roc=-0.05),
            dict(probability_of_failure=1.1),
            dict(distress_proceeds_pct=-0.1),
            dict(distress_proceeds_tie="X"),
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    self._valid_scenario(**bad)

    def test_input_dataclasses_are_frozen(self):
        snap = self._valid_snapshot()
        scen = self._valid_scenario()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            snap.base_revenue = 2000.0  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            scen.revenue_cagr_2_5 = 0.20  # type: ignore[misc]


class TestPolicyTerminalAndBridge(unittest.TestCase):
    """Unified ValuationPolicy rules, terminal growth handling, config wiring, and EquityBridge math."""

    @staticmethod
    def _snap(**overrides):
        defaults = dict(
            base_revenue=1000.0,
            base_ebit=150.0,
            shares_outstanding=100.0,
            current_price=20.0,
            risk_free_rate=0.04,
            unlevered_beta=1.4,
            effective_tax_rate=0.20,
        )
        defaults.update(overrides)
        return CompanySnapshot(**defaults)

    @staticmethod
    def _scen(**overrides):
        defaults = dict(
            revenue_cagr_2_5=0.06,
            target_operating_margin=0.15,
            sales_to_capital_ratio=2.0,
        )
        defaults.update(overrides)
        return ScenarioAssumptions(**defaults)

    def test_config_valuation_policy_wiring(self):
        import config

        self.assertEqual(config.MEGA_CAP_THRESHOLD, 500e9)
        self.assertIsInstance(config.VALUATION_POLICY, ValuationPolicy)
        expected = ValuationPolicy(
            equity_risk_premium=config.EQUITY_RISK_PREMIUM,
            marginal_tax_rate=config.MARGINAL_TAX_RATE,
            moat_excess_return=config.MOAT_EXCESS_RETURN,
            young_lossmaker_failure_prob=config.YOUNG_LOSSMAKER_FAILURE_PROB,
            distress_proceeds_pct=config.DISTRESS_PROCEEDS_PCT,
            mega_cap_beta_blend=config.MEGA_CAP_BETA_BLEND,
            mega_cap_threshold=config.MEGA_CAP_THRESHOLD,
            default_debt_maturity=config.DEFAULT_DEBT_MATURITY,
        )
        self.assertEqual(config.VALUATION_POLICY, expected)

    def test_mega_cap_beta_blend_policy_rule(self):
        mega = self._snap(shares_outstanding=1_000.0, current_price=600_000_000.0, unlevered_beta=1.4)
        at_threshold = self._snap(shares_outstanding=1_000.0, current_price=500_000_000.0, unlevered_beta=1.4)

        blended_policy = ValuationPolicy(mega_cap_beta_blend=True, mega_cap_threshold=500e9)
        unblended_policy = ValuationPolicy(mega_cap_beta_blend=False, mega_cap_threshold=500e9)

        self.assertAlmostEqual(ValuationModel(mega, blended_policy).base.cost_of_capital.unlevered_beta, 1.2, delta=1e-9)
        self.assertAlmostEqual(ValuationModel(mega, unblended_policy).base.cost_of_capital.unlevered_beta, 1.4, delta=1e-9)
        self.assertAlmostEqual(ValuationModel(at_threshold, blended_policy).base.cost_of_capital.unlevered_beta, 1.4, delta=1e-9)

    def test_young_lossmaker_failure_probability_rule(self):
        policy = ValuationPolicy(young_lossmaker_failure_prob=0.12)
        loss_model = ValuationModel(self._snap(base_ebit=-50.0), policy)
        profit_model = ValuationModel(self._snap(base_ebit=50.0), policy)

        for lc in ("start_up", "young_growth"):
            res = loss_model.evaluate(self._scen(lifecycle=lc))
            self.assertAlmostEqual(res.probability_of_failure, 0.12, delta=1e-9)
            self.assertAlmostEqual(res.scenario.probability_of_failure, 0.12, delta=1e-9)

        self.assertEqual(loss_model.evaluate(self._scen(lifecycle="mature_stable")).probability_of_failure, 0.0)
        self.assertEqual(loss_model.evaluate(self._scen(lifecycle=None)).probability_of_failure, 0.0)
        self.assertEqual(profit_model.evaluate(self._scen(lifecycle="start_up")).probability_of_failure, 0.0)
        self.assertAlmostEqual(
            loss_model.evaluate(self._scen(lifecycle="start_up", probability_of_failure=0.25)).probability_of_failure,
            0.25,
            delta=1e-9,
        )

    def test_default_debt_maturity_and_moat_excess_return(self):
        policy = ValuationPolicy(default_debt_maturity=5.0, moat_excess_return=0.04, marginal_tax_rate=0.25)
        snap_default = self._snap(total_debt=400.0, interest_expense=10.0, debt_maturity=None)
        snap_explicit = self._snap(total_debt=400.0, interest_expense=10.0, debt_maturity=2.0)

        m_def = ValuationModel(snap_default, policy)
        m_exp = ValuationModel(snap_explicit, policy)
        self.assertEqual(m_def.base.cost_of_capital.debt_maturity, 5.0)
        self.assertEqual(m_exp.base.cost_of_capital.debt_maturity, 2.0)
        self.assertNotAlmostEqual(
            m_def.base.cost_of_capital.market_value_of_straight_debt,
            m_exp.base.cost_of_capital.market_value_of_straight_debt,
            places=2,
        )

        moat_res = m_def.evaluate(self._scen(has_sustainable_advantage=True))
        no_moat_res = m_def.evaluate(self._scen(has_sustainable_advantage=False))
        override_res = m_def.evaluate(self._scen(has_sustainable_advantage=True, terminal_roc=0.20))

        self.assertAlmostEqual(moat_res.terminal_year.roc, moat_res.terminal_year.cost_of_capital + 0.04, delta=1e-9)
        self.assertAlmostEqual(no_moat_res.terminal_year.roc, no_moat_res.terminal_year.cost_of_capital, delta=1e-9)
        self.assertAlmostEqual(override_res.terminal_year.roc, 0.20, delta=1e-9)
        self.assertAlmostEqual(moat_res.marginal_tax_rate, 0.25, delta=1e-9)
        self.assertAlmostEqual(moat_res.moat_excess_return, 0.04, delta=1e-9)

    def test_terminal_growth_rules(self):
        model = ValuationModel(self._snap(risk_free_rate=0.04), ValuationPolicy(equity_risk_premium=0.042))
        default_res = model.evaluate(self._scen(terminal_growth_rate=None))
        self.assertAlmostEqual(default_res.scenario.terminal_growth_rate, 0.04, delta=1e-9)
        self.assertAlmostEqual(default_res.terminal_year.growth, 0.04, delta=1e-9)

        # Explicit terminal growth > risk_free_rate must be honored without clamping!
        above_rf = model.evaluate(self._scen(terminal_growth_rate=0.06, terminal_cost_of_capital=0.09))
        at_rf = model.evaluate(self._scen(terminal_growth_rate=0.04, terminal_cost_of_capital=0.09))
        self.assertAlmostEqual(above_rf.terminal_year.growth, 0.06, delta=1e-9)
        self.assertAlmostEqual(above_rf.scenario.terminal_growth_rate, 0.06, delta=1e-9)
        self.assertGreater(above_rf.intrinsic_value_per_share, at_rf.intrinsic_value_per_share)

        # Raise ValueError when terminal_growth_rate >= resolved terminal_cost_of_capital (0.04 + 0.042 = 0.082)
        with self.assertRaises(ValueError):
            model.evaluate(self._scen(terminal_growth_rate=0.082))
        with self.assertRaises(ValueError):
            model.evaluate(self._scen(terminal_growth_rate=0.09, terminal_cost_of_capital=0.085))

    def test_equity_bridge_reconciliation_trapped_cash_and_negative_equity(self):
        snap = self._snap(
            total_debt=500.0,
            cash=400.0,
            trapped_cash=100.0,
            foreign_tax_rate=0.10,
            non_operating_assets=80.0,
            minority_interests=-30.0,
            leases=OperatingLeases(commitments=[100.0, 100.0, 100.0, 100.0, 100.0]),
            options=EmployeeOptions(options_outstanding=5.0, strike_price=5.0, expiration_years=5.0, volatility=0.40),
        )
        policy = ValuationPolicy(marginal_tax_rate=0.25)
        model = ValuationModel(snap, policy)
        # Trapped-cash tax haircut = 100 * (0.25 - 0.10) = 15 => effective_cash = 385
        self.assertAlmostEqual(model.base.effective_cash, 385.0, delta=1e-9)

        res = model.evaluate(self._scen(probability_of_failure=0.2, distress_proceeds_pct=0.5))
        b = res.equity_bridge
        self.assertAlmostEqual(b.sum_of_pv, b.pv_cash_flows + b.pv_terminal_value, delta=1e-9)
        self.assertAlmostEqual(b.operating_assets, b.sum_of_pv + b.failure_risk_adjustment, delta=1e-9)
        self.assertLess(b.failure_risk_adjustment, 0.0)
        self.assertAlmostEqual(b.book_debt, 500.0, delta=1e-9)
        self.assertAlmostEqual(b.lease_debt, model.base.accounting.leases.debt_value, delta=1e-9)
        self.assertAlmostEqual(b.debt, b.book_debt + b.lease_debt, delta=1e-9)
        self.assertAlmostEqual(b.minority_interests, -30.0, delta=1e-9)
        self.assertAlmostEqual(b.effective_cash, 385.0, delta=1e-9)
        self.assertAlmostEqual(b.non_operating_assets, 80.0, delta=1e-9)
        self.assertAlmostEqual(
            b.value_of_equity,
            b.operating_assets - b.debt - b.minority_interests + b.effective_cash + b.non_operating_assets,
            delta=1e-9,
        )
        self.assertAlmostEqual(b.employee_options, model.base.options_value, delta=1e-9)
        self.assertAlmostEqual(b.common_equity, b.value_of_equity - b.employee_options, delta=1e-9)
        self.assertAlmostEqual(b.raw_value_per_share, b.common_equity / snap.shares_outstanding, delta=1e-9)
        self.assertAlmostEqual(b.value_per_share, max(b.raw_value_per_share, 0.0), delta=1e-9)
        self.assertFalse(res.negative_equity)

        # Foreign tax rate >= marginal_tax_rate applies zero trapped-cash haircut
        no_haircut = ValuationModel(
            self._snap(cash=400.0, trapped_cash=100.0, foreign_tax_rate=0.30),
            policy,
        )
        self.assertAlmostEqual(no_haircut.base.effective_cash, 400.0, delta=1e-9)

        # Distressed firm with negative raw equity floors value_per_share to 0.0
        distressed = ValuationModel(self._snap(base_ebit=10.0, total_debt=50_000.0), policy).evaluate(
            self._scen(revenue_cagr_2_5=0.02, target_operating_margin=0.05)
        )
        self.assertLess(distressed.equity_bridge.raw_value_per_share, 0.0)
        self.assertEqual(distressed.equity_bridge.value_per_share, 0.0)
        self.assertEqual(distressed.intrinsic_value_per_share, 0.0)
        self.assertTrue(distressed.negative_equity)
        self.assertEqual(distressed.upside_downside, -1.0)


class TestImpliedGrowth(unittest.TestCase):
    """Reverse-DCF implied-growth solver via ValuationModel.implied_growth."""

    def test_reverse_dcf_implied_growth_roundtrip(self):
        snap = CompanySnapshot(
            base_revenue=2000.0,
            base_ebit=360.0,
            shares_outstanding=100.0,
            current_price=40.0,
            risk_free_rate=0.04,
            unlevered_beta=0.9,
            effective_tax_rate=0.21,
            interest_expense=20.0,
            total_debt=300.0,
            cash=200.0,
            book_equity=900.0,
        )
        policy = ValuationPolicy(equity_risk_premium=0.045, marginal_tax_rate=0.25)
        scen = ScenarioAssumptions(
            revenue_growth_next_year=0.12,
            revenue_cagr_2_5=0.12,
            target_operating_margin=0.20,
            sales_to_capital_ratio=2.0,
            terminal_cost_of_capital=0.085,
        )
        model = ValuationModel(snap, policy)
        target_val = model.evaluate(scen).intrinsic_value_per_share
        implied_g = model.implied_growth(scen, target_price=target_val)
        self.assertIsNotNone(implied_g)
        self.assertAlmostEqual(implied_g, 0.12, delta=1e-3)

    def test_implied_growth_default_price_and_invalid_targets(self):
        snap = CompanySnapshot(
            base_revenue=2000.0,
            base_ebit=360.0,
            shares_outstanding=100.0,
            current_price=35.0,
            risk_free_rate=0.04,
            unlevered_beta=0.9,
            effective_tax_rate=0.21,
            interest_expense=20.0,
            total_debt=300.0,
            cash=200.0,
            book_equity=900.0,
        )
        policy = ValuationPolicy(equity_risk_premium=0.045, marginal_tax_rate=0.25)
        scen = ScenarioAssumptions(
            revenue_cagr_2_5=0.08,
            target_operating_margin=0.20,
            sales_to_capital_ratio=2.0,
        )
        model = ValuationModel(snap, policy)
        implied_g = model.implied_growth(scen)
        self.assertIsNotNone(implied_g)
        solved_val = model.evaluate(
            scen.with_overrides(revenue_growth_next_year=implied_g, revenue_cagr_2_5=implied_g)
        ).intrinsic_value_per_share
        self.assertAlmostEqual(solved_val, snap.current_price, delta=1e-2)

        self.assertIsNone(model.implied_growth(scen, target_price=0.0))
        self.assertIsNone(model.implied_growth(scen, target_price=-5.0))
        with self.assertRaises(ValueError):
            model.implied_growth(scen, target_price=float("nan"))

    def test_implied_growth_incremental_roic_safeguard(self):
        # after_tax_m = 0.08 * (1 - 0.25) = 0.06; s2c = 1.0 -> 0.06 <= wacc + 0.005
        snap = CompanySnapshot(
            base_revenue=1000.0,
            base_ebit=80.0,
            shares_outstanding=100.0,
            current_price=15.0,
            risk_free_rate=0.04,
            unlevered_beta=1.0,
            effective_tax_rate=0.25,
        )
        model = ValuationModel(snap, ValuationPolicy(equity_risk_premium=0.042, marginal_tax_rate=0.25))
        scen = ScenarioAssumptions(
            revenue_cagr_2_5=0.05,
            target_operating_margin=0.08,
            sales_to_capital_ratio=1.0,
        )
        g_low = model.implied_growth(scen, target_price=12.0)
        g_high = model.implied_growth(scen, target_price=20.0)
        self.assertIsNotNone(g_low)
        self.assertIsNotNone(g_high)
        self.assertGreater(g_high, g_low)





class TestValuationStudyAndNarrative(unittest.TestCase):
    """IndustryBenchmarks, NarrativeStory, StudyContext, and ValuationModel.study()."""

    def test_context_value_objects_and_study_propagation(self):
        benchmarks = IndustryBenchmarks(
            industry="Software (System & Application)",
            unlevered_beta=1.15,
            operating_margin=0.22,
            sales_to_capital=1.80,
            revenue_growth_5y=0.14,
            growth_quartiles=[0.05, 0.12, 0.24],
            margin_quartiles=[None, 0.10, 0.28],
            s2c_quartiles=[0.9, 1.5, 2.5],
        )
        self.assertIsInstance(benchmarks.growth_quartiles, tuple)
        self.assertEqual(benchmarks.growth_quartiles, (0.05, 0.12, 0.24))
        self.assertEqual(benchmarks.margin_quartiles, (None, 0.10, 0.28))

        with self.assertRaises(dataclasses.FrozenInstanceError):
            benchmarks.unlevered_beta = 2.0  # type: ignore[misc]
        with self.assertRaises(ValueError):
            IndustryBenchmarks(industry="Software", unlevered_beta=1.0, growth_quartiles=[0.1, 0.2])
        with self.assertRaises(ValueError):
            IndustryBenchmarks(industry="Software", unlevered_beta=1.0, margin_quartiles=[0.1, float("nan"), 0.3])

        narrative = NarrativeStory(
            lifecycle="young_growth",
            tam_growth="rapid_expansion",
            moat_class="strong_moat",
            capital_intensity="asset_light_software",
            reasoning="Strong platform moat.",
            has_sustainable_advantage=True,
            numbers_rationale="High margin expansion.",
        )
        context = StudyContext(
            ticker="TEST",
            name="Test Co",
            industry_benchmarks=benchmarks,
            narrative=narrative,
            as_of="2025-01-15",
            anonymized=False,
            hist_revenue_cagr=0.18,
            hist_avg_margin=-0.04,
            fcf_margin=-0.02,
        )

        # Negative base EBIT + young_growth narrative triggers young loss-maker failure rule
        # and has_sustainable_advantage=True triggers moat excess return on terminal ROC
        snap = CompanySnapshot(
            base_revenue=1000.0,
            base_ebit=-50.0,
            shares_outstanding=100.0,
            current_price=25.0,
            risk_free_rate=0.04,
            unlevered_beta=1.15,
            effective_tax_rate=0.20,
        )
        policy = ValuationPolicy(
            equity_risk_premium=0.045,
            marginal_tax_rate=0.25,
            moat_excess_return=0.04,
            young_lossmaker_failure_prob=0.12,
        )
        model = ValuationModel(snap, policy)
        bear = ScenarioAssumptions(revenue_cagr_2_5=0.08, target_operating_margin=0.12, sales_to_capital_ratio=1.5)
        base = ScenarioAssumptions(revenue_cagr_2_5=0.15, target_operating_margin=0.20, sales_to_capital_ratio=2.0)
        # Explicit override on bull must NOT be clobbered by narrative
        bull = ScenarioAssumptions(
            revenue_cagr_2_5=0.22,
            target_operating_margin=0.28,
            sales_to_capital_ratio=2.5,
            has_sustainable_advantage=False,
            lifecycle="mature_stable",
        )

        study = model.study(bear=bear, base=base, bull=bull, context=context, include_sensitivity=False)
        self.assertIsInstance(study, ValuationStudy)
        self.assertIsNone(study.sensitivity)
        self.assertEqual(set(study.valuations.keys()), {"Bear", "Base", "Bull"})
        with self.assertRaises(TypeError):
            study.valuations["Bear"] = study.base  # type: ignore[index]

        # Bear & Base inherited narrative flags -> 12% failure prob and +4% moat excess return
        for res in (study.bear, study.base):
            self.assertTrue(res.scenario.has_sustainable_advantage)
            self.assertEqual(res.scenario.lifecycle, "young_growth")
            self.assertAlmostEqual(res.probability_of_failure, 0.12, delta=1e-9)
            self.assertAlmostEqual(res.terminal_year.roc, res.terminal_year.cost_of_capital + 0.04, delta=1e-9)

        # Bull kept explicit overrides -> 0% failure prob and 0% moat excess return
        self.assertFalse(study.bull.scenario.has_sustainable_advantage)
        self.assertEqual(study.bull.scenario.lifecycle, "mature_stable")
        self.assertEqual(study.bull.probability_of_failure, 0.0)
        self.assertAlmostEqual(study.bull.terminal_year.roc, study.bull.terminal_year.cost_of_capital, delta=1e-9)
        self.assertIsNotNone(study.market_implied_growth)

        study_with_sens = model.study(bear=bear, base=base, bull=bull, context=context, include_sensitivity=True)
        self.assertIsInstance(study_with_sens.sensitivity, SensitivityGrids)

    def test_sensitivity_growth_margin_floor_and_cell_error_safety(self):
        snap = CompanySnapshot(
            base_revenue=1000.0,
            base_ebit=50.0,
            shares_outstanding=100.0,
            current_price=10.0,
            risk_free_rate=0.04,
            unlevered_beta=1.0,
            effective_tax_rate=0.20,
        )
        model = ValuationModel(snap, ValuationPolicy(equity_risk_premium=0.045, marginal_tax_rate=0.25))

        # Low target margin tests 1% floor; extreme negative growth tests <= -1.0 ValueError cell safety
        scen_floor = ScenarioAssumptions(
            revenue_cagr_2_5=0.06,
            target_operating_margin=0.02,
            sales_to_capital_ratio=2.0,
        )
        grids = model.sensitivity(scen_floor)
        self.assertIsInstance(grids, SensitivityGrids)
        self.assertIsInstance(grids.growth_margin, GrowthMarginGrid)
        gm = grids.growth_margin
        self.assertEqual(gm.g_axis, (0.02, 0.04, 0.06, 0.08, 0.10))
        self.assertEqual(gm.m_axis, (0.01, 0.01, 0.02, 0.04, 0.06))
        self.assertEqual(len(gm.values), 5)
        self.assertEqual(len(gm.upside), 5)
        center_eval = model.evaluate(scen_floor.with_overrides(revenue_growth_next_year=0.06))
        self.assertEqual(gm.values[2][2], round(center_eval.intrinsic_value_per_share, 2))
        self.assertEqual(gm.upside[2][2], round(center_eval.upside_downside, 4))

        # Growth <= -1.0 in leftmost column should cleanly yield None rather than raising
        scen_extreme = ScenarioAssumptions(
            revenue_cagr_2_5=-0.97,
            target_operating_margin=0.10,
            sales_to_capital_ratio=2.0,
        )
        gm_ext = model.sensitivity(scen_extreme).growth_margin
        self.assertIsNone(gm_ext.values[2][0])
        self.assertIsNone(gm_ext.upside[2][0])
        self.assertIsNotNone(gm_ext.values[2][4])

    def test_sensitivity_wacc_dual_shift_moat_spread_and_invalid_cells(self):
        snap = CompanySnapshot(
            base_revenue=1000.0,
            base_ebit=150.0,
            shares_outstanding=100.0,
            current_price=20.0,
            risk_free_rate=0.04,
            unlevered_beta=1.0,
            effective_tax_rate=0.20,
        )
        policy = ValuationPolicy(equity_risk_premium=0.045, marginal_tax_rate=0.25, moat_excess_return=0.04)
        model = ValuationModel(snap, policy)

        # Dual WACC shift + moat spread preservation + sales_to_capital_6_10 sync
        scen = ScenarioAssumptions(
            revenue_growth_next_year=0.08,
            revenue_cagr_2_5=0.08,
            target_operating_margin=0.20,
            sales_to_capital_ratio=2.0,
            sales_to_capital_6_10=2.0,
            has_sustainable_advantage=True,
            terminal_roc=None,
        )
        base_eval = model.evaluate(scen)
        ws = model.sensitivity(scen).wacc_s2c
        self.assertIsInstance(ws, WaccSalesToCapGrid)
        self.assertEqual(ws.s2c_axis, (1.2, 1.6, 2.0, 2.4, 2.8))

        # Row 0 (delta = -0.015) and Row 4 (delta = +0.015) shift BOTH initial & terminal WACC AND preserve +4% moat spread
        for row_idx, delta in ((0, -0.015), (4, 0.015)):
            expected_init_wacc = base_eval.initial_wacc + delta
            expected_term_wacc = base_eval.terminal_year.cost_of_capital + delta
            self.assertEqual(ws.wacc_axis[row_idx], round(expected_init_wacc, 4))
            expected_res = model.evaluate(
                scen.with_overrides(
                    initial_cost_of_capital=expected_init_wacc,
                    terminal_cost_of_capital=expected_term_wacc,
                    terminal_roc=expected_term_wacc + 0.04,
                    sales_to_capital_ratio=2.4,
                    sales_to_capital_6_10=2.4,
                )
            )
            self.assertEqual(ws.values[row_idx][3], round(expected_res.intrinsic_value_per_share, 2))
            self.assertEqual(ws.upside[row_idx][3], round(expected_res.upside_downside, 4))

        # Near-boundary terminal_cost_of_capital: delta=-0.015 pushes shifted terminal WACC <= terminal growth -> entire row None
        scen_tight = scen.with_overrides(terminal_growth_rate=0.04, terminal_cost_of_capital=0.055)
        ws_tight = model.sensitivity(scen_tight).wacc_s2c
        self.assertEqual(ws_tight.values[0], (None, None, None, None, None))
        self.assertEqual(ws_tight.upside[0], (None, None, None, None, None))
        self.assertTrue(all(v is not None for v in ws_tight.values[1]))

        # Non-positive shifted initial WACC -> entire row None
        scen_low_init = scen.with_overrides(initial_cost_of_capital=0.01)
        ws_low_init = model.sensitivity(scen_low_init).wacc_s2c
        self.assertEqual(ws_low_init.values[0], (None, None, None, None, None))
        self.assertEqual(ws_low_init.upside[0], (None, None, None, None, None))

    def test_simulate_applies_overrides_and_returns_simulation_result(self):
        snap = CompanySnapshot(
            base_revenue=1000.0,
            base_ebit=150.0,
            shares_outstanding=100.0,
            current_price=20.0,
            risk_free_rate=0.04,
            unlevered_beta=1.0,
            effective_tax_rate=0.20,
        )
        model = ValuationModel(snap)
        scen = ScenarioAssumptions(revenue_cagr_2_5=0.06, target_operating_margin=0.15, sales_to_capital_ratio=2.0)
        sim = model.simulate(scen, target_operating_margin=0.22, terminal_growth_rate=0.055)
        self.assertIsInstance(sim, SimulationResult)
        self.assertAlmostEqual(sim.result.scenario.target_operating_margin, 0.22, delta=1e-9)
        self.assertAlmostEqual(sim.result.terminal_year.growth, 0.055, delta=1e-9)
        self.assertEqual(sim.sensitivity.growth_margin.m_axis[2], 0.22)
        self.assertIsNotNone(sim.market_implied_growth)

    def test_shift_legacy_gaap_margin_requires_base_summary_and_clamps(self):
        snap = CompanySnapshot(
            base_revenue=1000.0,
            base_ebit=100.0,
            shares_outstanding=100.0,
            current_price=10.0,
            risk_free_rate=0.04,
            unlevered_beta=1.0,
            effective_tax_rate=0.20,
            rnd_history=[200.0, 180.0, 160.0, 140.0, 120.0, 100.0],
            rnd_amortization_years=5,
        )
        base = ValuationModel(snap).base
        boost = base.accounting.rnd_margin_boost
        self.assertGreater(boost, 0.0)
        self.assertAlmostEqual(shift_legacy_gaap_margin(0.10, base), 0.10 + boost, delta=1e-9)
        self.assertEqual(shift_legacy_gaap_margin(0.64, base), 0.65)
        self.assertEqual(shift_legacy_gaap_margin(0.50, base, cap=0.52), 0.52)

        for bad_base in (None, {}, base.accounting, 0.05):
            with self.subTest(bad_base=bad_base):
                with self.assertRaises(TypeError):
                    shift_legacy_gaap_margin(0.10, bad_base)  # type: ignore[arg-type]

    def test_ginzu_demo_study_spreadsheet_parity_and_grids(self):
        study = ginzu_demo_study()
        self.assertIsInstance(study, ValuationStudy)
        self.assertEqual(study.context.ticker, "GINZU_DEMO")
        self.assertEqual(study.context.industry_benchmarks.industry, "Food Processing")
        self.assertAlmostEqual(study.policy.equity_risk_premium, 0.055825, delta=1e-9)
        self.assertAlmostEqual(study.base.initial_wacc, 0.07055, delta=1e-4)
        self.assertAlmostEqual(study.base.intrinsic_value_per_share, 7.1878, delta=1e-3)
        self.assertAlmostEqual(study.base.terminal_year.cost_of_capital, 0.0881, delta=1e-9)
        self.assertAlmostEqual(study.base.terminal_year.roc, 0.0881, delta=1e-9)
        self.assertLess(study.bear.intrinsic_value_per_share, study.base.intrinsic_value_per_share)
        self.assertGreater(study.bull.intrinsic_value_per_share, study.base.intrinsic_value_per_share)
        self.assertIsNotNone(study.market_implied_growth)
        self.assertIsNotNone(study.sensitivity)

        # Verify wacc_s2c shifts terminal_wacc and keeps terminal_roc equal to shifted terminal_wacc (not frozen at 0.0881)
        ws = study.sensitivity.wacc_s2c
        manual_shifted = ValuationModel(study.snapshot, study.policy).evaluate(
            ScenarioAssumptions(
                revenue_growth_next_year=0.05,
                revenue_cagr_2_5=0.05,
                target_operating_margin=3060.9 / 21765.4,
                sales_to_capital_ratio=ws.s2c_axis[2],
                year_of_convergence=5,
                terminal_growth_rate=0.0458,
                initial_cost_of_capital=study.base.initial_wacc + 0.015,
                terminal_cost_of_capital=0.0881 + 0.015,
                terminal_roc=0.0881 + 0.015,
            )
        )
        self.assertEqual(ws.values[4][2], round(manual_shifted.intrinsic_value_per_share, 2))

    def test_simulate_what_if_terminal_growth_int_coercion_moat_spread_and_to_dict(self):
        base_payload = {
            "base_revenue": 2000.0,
            "base_ebit": 300.0,
            "interest_expense": 20.0,
            "total_debt": 300.0,
            "cash": 200.0,
            "non_operating_assets": 0.0,
            "minority_interests": 0.0,
            "book_equity": 900.0,
            "shares_outstanding": 100.0,
            "current_price": 30.0,
            "market_cap": 3000.0,
            "rnd_history": [],
            "effective_tax_rate": 0.21,
            "rnd_amortization_years": 5,
            "risk_free_rate": 0.04,
            "equity_risk_premium": 0.045,
            "unlevered_beta": 0.9,
            "marginal_tax_rate": 0.25,
            "terminal_growth_rate": 0.04,
            "terminal_cost_of_capital": 0.085,
            "terminal_roc": 0.125,  # == term_wacc + 0.04 default moat_excess_return
            "revenue_growth_next_year": 0.08,
            "expected_growth_rate": 0.08,
            "target_operating_margin": 0.18,
            "year_of_convergence": 5,
            "sales_to_capital_ratio": 2.0,
            "probability_of_failure": 0.0,
            "distress_proceeds_pct": 0.50,
        }

        # expected_growth_rate maps to revenue_cagr_2_5; None overrides ignored; terminal_growth_rate > rf honored!
        sim_rf = simulate_what_if(base_payload, {"terminal_growth_rate": 0.04})
        sim_above_rf = simulate_what_if(
            base_payload,
            {
                "expected_growth_rate": 0.11,
                "target_operating_margin": None,
                "terminal_growth_rate": 0.06,
                "year_of_convergence": "4",
                "reinvestment_lag": 2.0,
            },
        )
        self.assertAlmostEqual(sim_above_rf.result.scenario.revenue_cagr_2_5, 0.11, delta=1e-9)
        self.assertAlmostEqual(sim_above_rf.result.scenario.target_operating_margin, 0.18, delta=1e-9)
        self.assertEqual(sim_above_rf.result.scenario.year_of_convergence, 4)
        self.assertEqual(sim_above_rf.result.scenario.reinvestment_lag, 2)
        self.assertAlmostEqual(sim_above_rf.result.terminal_year.growth, 0.06, delta=1e-9)
        self.assertGreater(sim_above_rf.result.intrinsic_value_per_share, sim_rf.result.intrinsic_value_per_share)

        # Reject terminal_growth_rate >= terminal_cost_of_capital
        with self.assertRaises(ValueError):
            simulate_what_if(base_payload, {"terminal_growth_rate": 0.085})
        with self.assertRaises(ValueError):
            simulate_what_if(base_payload, {"terminal_growth_rate": 0.09})

        # Reject bools / invalid integers on year_of_convergence and reinvestment_lag
        for bad_ov in (
            {"year_of_convergence": True},
            {"year_of_convergence": False},
            {"year_of_convergence": 4.5},
            {"year_of_convergence": "abc"},
            {"year_of_convergence": 11},
            {"reinvestment_lag": True},
            {"reinvestment_lag": 3},
            {"reinvestment_lag": 1.2},
        ):
            with self.subTest(bad_ov=bad_ov):
                with self.assertRaises(ValueError):
                    simulate_what_if(base_payload, bad_ov)

        # Policy-matched terminal_roc preserves +4% moat spread across wacc_s2c shifts
        sim_moat = simulate_what_if(base_payload)
        self.assertTrue(sim_moat.result.scenario.has_sustainable_advantage)
        shifted_model = ValuationModel(
            CompanySnapshot(
                base_revenue=2000.0, base_ebit=300.0, shares_outstanding=100.0, current_price=30.0,
                risk_free_rate=0.04, unlevered_beta=0.9, effective_tax_rate=0.21,
                interest_expense=20.0, total_debt=300.0, cash=200.0, book_equity=900.0,
            ),
            ValuationPolicy(equity_risk_premium=0.045, marginal_tax_rate=0.25, moat_excess_return=0.04),
        )
        expected_row4 = shifted_model.evaluate(
            ScenarioAssumptions(
                revenue_growth_next_year=0.08,
                revenue_cagr_2_5=0.08,
                target_operating_margin=0.18,
                sales_to_capital_ratio=sim_moat.sensitivity.wacc_s2c.s2c_axis[2],
                has_sustainable_advantage=True,
                terminal_growth_rate=0.04,
                initial_cost_of_capital=sim_moat.result.initial_wacc + 0.015,
                terminal_cost_of_capital=0.085 + 0.015,
                terminal_roc=0.085 + 0.015 + 0.04,
            )
        )
        self.assertEqual(sim_moat.sensitivity.wacc_s2c.values[4][2], round(expected_row4.intrinsic_value_per_share, 2))

        # Verify SimulationResult.to_dict() keys
        sim_dict = sim_above_rf.to_dict()
        self.assertIn("result", sim_dict)
        self.assertIn("sensitivity", sim_dict)
        res_d = sim_dict["result"]
        for key in (
            "intrinsic_value", "upside_downside", "wacc", "synthetic_rating",
            "pv_cash_flows", "pv_terminal_value", "terminal_value_pct",
            "value_of_operating_assets", "value_of_equity", "year10_roic",
            "marginal_roic", "terminal_year", "projection", "market_implied_growth",
            "model_used", "base_nopat", "marginal_tax_rate", "moat_excess_return",
            "equity_bridge",
        ):
            self.assertIn(key, res_d)
        self.assertAlmostEqual(res_d["terminal_year"]["tax_rate"], 0.25, delta=1e-9)
        self.assertEqual(res_d["equity_bridge"]["value_per_share"], sim_above_rf.result.intrinsic_value_per_share)

    def test_valuation_study_to_dict_schema_and_include_sensitivity_toggle(self):
        study = ginzu_demo_study()
        full = study.to_dict(include_sensitivity=True)
        no_sens = study.to_dict(include_sensitivity=False)

        self.assertIn("sensitivity", full)
        self.assertNotIn("sensitivity", no_sens)
        self.assertNotIn("initial_cost_of_capital", full["base_payload"])
        self.assertIsInstance(full["base_payload"]["rnd_history"], list)

        for key in (
            "ticker", "name", "as_of", "anonymized", "market_price", "industry",
            "risk_free_rate", "equity_risk_premium", "marginal_tax_rate", "moat_excess_return",
            "market_implied_growth", "industry_anchors", "fundamentals", "base_payload",
            "narrative", "valuations", "sensitivity",
        ):
            self.assertIn(key, full)

        for fund_key in (
            "base_revenue", "base_ebit", "adjusted_ebit", "base_nopat", "value_of_research_asset",
            "current_adj_margin", "current_s2c", "adj_invested_capital", "hist_revenue_cagr",
            "hist_avg_margin", "fcf_margin", "total_debt", "lease_debt", "cash",
            "non_operating_assets", "minority_interests", "book_equity",
            "shares_outstanding", "market_cap", "effective_tax_rate", "rnd_life",
        ):
            self.assertIn(fund_key, full["fundamentals"])

        for sname in ("Bear", "Base", "Bull"):
            sv = full["valuations"][sname]
            for vkey in (
                "intrinsic_value", "upside_downside", "negative_equity", "model_used",
                "assigned_growth_y1", "assigned_growth", "assigned_margin",
                "year_of_convergence", "assigned_sales_to_cap", "wacc", "cost_of_equity",
                "pre_tax_cost_of_debt", "levered_beta", "synthetic_rating",
                "market_value_of_debt", "pv_cash_flows", "terminal_value",
                "pv_terminal_value", "terminal_value_pct", "value_of_operating_assets",
                "value_of_equity", "base_nopat", "marginal_tax_rate", "moat_excess_return",
                "base_roic", "year10_roic", "marginal_roic", "probability_of_failure",
                "equity_bridge", "terminal_year", "projection",
            ):
                self.assertIn(vkey, sv)
            self.assertIn("tax_rate", sv["terminal_year"])

        # Explicit initial_cost_of_capital override IS preserved in base_payload
        overridden_study = ValuationModel(study.snapshot, study.policy).study(
            bear=study.bear.scenario,
            base=study.base.scenario.with_overrides(initial_cost_of_capital=0.095),
            bull=study.bull.scenario,
            context=study.context,
            include_sensitivity=False,
        )
        self.assertAlmostEqual(overridden_study.to_dict(include_sensitivity=False)["base_payload"]["initial_cost_of_capital"], 0.095, delta=1e-9)

        # JSON round-trip of ginzu_demo_study
        reloaded_ginzu = ValuationStudy.from_dict(json.loads(json.dumps(full)))
        self.assertAlmostEqual(reloaded_ginzu.base.intrinsic_value_per_share, study.base.intrinsic_value_per_share, delta=1e-9)
        self.assertEqual(reloaded_ginzu.sensitivity.wacc_s2c.values, study.sensitivity.wacc_s2c.values)

    def test_valuation_study_roundtrip_mega_cap_beta_and_optional_disclosures(self):
        # 1. Mega-cap raw unlevered_beta in base_payload prevents double blending on reload
        mega_snap = CompanySnapshot(
            base_revenue=200e9,
            base_ebit=50e9,
            shares_outstanding=1_000_000_000.0,
            current_price=600.0,  # $600B > $500B threshold
            risk_free_rate=0.04,
            unlevered_beta=1.4,
            effective_tax_rate=0.18,
            interest_expense=2e9,
            total_debt=30e9,
            cash=40e9,
            book_equity=80e9,
        )
        mega_policy = ValuationPolicy(mega_cap_beta_blend=True, mega_cap_threshold=500e9, moat_excess_return=0.04)
        mega_ctx = StudyContext(
            ticker="MEGA",
            name="Mega Corp",
            industry_benchmarks=IndustryBenchmarks("Software", unlevered_beta=1.4),
            narrative=NarrativeStory(lifecycle="mature_stable", has_sustainable_advantage=True),
        )
        mega_scen = ScenarioAssumptions(revenue_cagr_2_5=0.08, target_operating_margin=0.25, sales_to_capital_ratio=2.0)
        mega_study = ValuationModel(mega_snap, mega_policy).study(
            bear=mega_scen.with_overrides(revenue_cagr_2_5=0.05),
            base=mega_scen,
            bull=mega_scen.with_overrides(revenue_cagr_2_5=0.11),
            context=mega_ctx,
            include_sensitivity=False,
        )
        self.assertAlmostEqual(mega_study.base_summary.cost_of_capital.unlevered_beta, 1.2, delta=1e-9)
        mega_dict = mega_study.to_dict(include_sensitivity=False)
        self.assertAlmostEqual(mega_dict["base_payload"]["unlevered_beta"], 1.4, delta=1e-9)

        reloaded_mega = ValuationStudy.from_dict(mega_dict, fallback_policy=mega_policy, include_sensitivity=False)
        self.assertAlmostEqual(reloaded_mega.snapshot.unlevered_beta, 1.4, delta=1e-9)
        self.assertAlmostEqual(reloaded_mega.base_summary.cost_of_capital.unlevered_beta, 1.2, delta=1e-9)
        self.assertAlmostEqual(reloaded_mega.base.intrinsic_value_per_share, mega_study.base.intrinsic_value_per_share, delta=1e-9)

        # 2. Lossless round-trip across ALL optional disclosures
        rich_snap = CompanySnapshot(
            base_revenue=5000.0,
            base_ebit=400.0,
            shares_outstanding=200.0,
            current_price=30.0,
            risk_free_rate=0.042,
            unlevered_beta=1.1,
            effective_tax_rate=0.20,
            interest_expense=30.0,
            total_debt=600.0,
            cash=500.0,
            book_equity=1200.0,
            non_operating_assets=150.0,
            minority_interests=40.0,
            rnd_history=[250.0, 220.0, 190.0, 160.0],
            rnd_amortization_years=4,
            leases=OperatingLeases(commitments=[50.0, 45.0, 40.0, 35.0, 30.0, 120.0], current_expense=55.0, discount_rate=0.055),
            options=EmployeeOptions(options_outstanding=12.0, strike_price=15.0, expiration_years=4.0, volatility=0.35, dividend_yield=0.01),
            starting_nol=180.0,
            trapped_cash=200.0,
            foreign_tax_rate=0.10,
            actual_rating="A2/A",
            pre_tax_cost_of_debt_override=0.052,
            country_default_spread=0.012,
            debt_maturity=4.5,
        )
        rich_ctx = StudyContext(
            ticker="RICH",
            name="Rich Disclosures Inc",
            industry_benchmarks=IndustryBenchmarks("Semiconductor", unlevered_beta=1.1, operating_margin=0.18, sales_to_capital=1.9, revenue_growth_5y=0.10),
            narrative=NarrativeStory(lifecycle="high_growth", has_sustainable_advantage=True),
            as_of="2025-05-01",
            anonymized=True,
            hist_revenue_cagr=0.12,
            hist_avg_margin=0.14,
            fcf_margin=0.09,
        )
        rich_base = ScenarioAssumptions(
            revenue_growth_next_year=0.10,
            revenue_cagr_2_5=0.12,
            operating_margin_next_year=0.11,
            target_operating_margin=0.20,
            year_of_convergence=6,
            sales_to_capital_ratio=1.8,
            sales_to_capital_6_10=2.4,
            reinvestment_lag=2,
            terminal_growth_rate=0.05,
            initial_cost_of_capital=0.088,
            terminal_cost_of_capital=0.092,
            distress_proceeds_tie="B",
        )
        rich_study = ValuationModel(rich_snap, DEFAULT_POLICY).study(
            bear=rich_base.with_overrides(revenue_cagr_2_5=0.06, target_operating_margin=0.15),
            base=rich_base,
            bull=rich_base.with_overrides(revenue_cagr_2_5=0.16, target_operating_margin=0.25),
            context=rich_ctx,
            include_sensitivity=True,
        )
        rich_json = json.loads(json.dumps(rich_study.to_dict(include_sensitivity=True)))
        rich_reloaded = ValuationStudy.from_dict(rich_json)

        self.assertEqual(rich_reloaded.snapshot, rich_snap)
        self.assertEqual(rich_reloaded.context, rich_ctx)
        for name in ("Bear", "Base", "Bull"):
            self.assertAlmostEqual(
                rich_reloaded.valuations[name].intrinsic_value_per_share,
                rich_study.valuations[name].intrinsic_value_per_share,
                delta=1e-9,
            )
            self.assertAlmostEqual(
                rich_reloaded.valuations[name].equity_bridge.employee_options,
                rich_study.valuations[name].equity_bridge.employee_options,
                delta=1e-9,
            )
        self.assertEqual(rich_reloaded.sensitivity.growth_margin.values, rich_study.sensitivity.growth_margin.values)
        self.assertEqual(rich_reloaded.sensitivity.wacc_s2c.values, rich_study.sensitivity.wacc_s2c.values)

        # 3. Legacy-shaped dict for young loss-maker applies policy failure probability on reload
        legacy_dict = {
            "ticker": "YLG",
            "name": "Young Lossmaker",
            "market_price": 15.0,
            "industry": "Software",
            "risk_free_rate": 0.04,
            "equity_risk_premium": 0.042,
            "industry_anchors": {"unlevered_beta": 1.1},
            "fundamentals": {"rnd_life": 3},
            "narrative": {"lifecycle": "young_growth", "has_sustainable_advantage": False},
            "base_payload": {
                "base_revenue": 500.0,
                "base_ebit": -80.0,
                "shares_outstanding": 100.0,
                "current_price": 15.0,
                "risk_free_rate": 0.04,
                "unlevered_beta": 1.1,
                "effective_tax_rate": 0.20,
                "expected_growth_rate": 0.25,
                "target_operating_margin": 0.15,
                "sales_to_capital_ratio": 2.0,
            },
            "valuations": {
                "Base": {
                    "assigned_growth": 0.25,
                    "assigned_margin": 0.15,
                    "assigned_sales_to_cap": 2.0,
                    "probability_of_failure": 0.0,
                }
            },
        }
        rehydrated_ylg = ValuationStudy.from_dict(
            legacy_dict,
            fallback_policy=ValuationPolicy(young_lossmaker_failure_prob=0.12),
            include_sensitivity=False,
        )
        self.assertAlmostEqual(rehydrated_ylg.base.probability_of_failure, 0.12, delta=1e-9)

    def test_valuation_study_serialization_edge_cases(self):
        # 1. Modern young loss-maker with explicit probability_of_failure=0.0 preserves 0.0 on round-trip
        ylm_snap = CompanySnapshot(
            base_revenue=500.0,
            base_ebit=-80.0,
            shares_outstanding=100.0,
            current_price=15.0,
            risk_free_rate=0.04,
            unlevered_beta=1.1,
            effective_tax_rate=0.20,
        )
        ylm_ctx = StudyContext(
            ticker="YLM",
            name="Young Lossmaker Modern",
            industry_benchmarks=IndustryBenchmarks("Software", unlevered_beta=1.1),
            narrative=NarrativeStory(lifecycle="young_growth", has_sustainable_advantage=False),
        )
        ylm_scen = ScenarioAssumptions(
            revenue_cagr_2_5=0.25,
            target_operating_margin=0.15,
            sales_to_capital_ratio=2.0,
            probability_of_failure=0.0,
            terminal_roc=0.15,  # explicit custom ROC (not policy-matched 0.082)
        )
        ylm_study = ValuationModel(ylm_snap, ValuationPolicy(young_lossmaker_failure_prob=0.12)).study(
            bear=ylm_scen,
            base=ylm_scen,
            bull=ylm_scen,
            context=ylm_ctx,
            include_sensitivity=False,
        )
        # to_dict(include_sensitivity=True) omits "sensitivity" when study.sensitivity is None
        ylm_dict = ylm_study.to_dict(include_sensitivity=True)
        self.assertNotIn("sensitivity", ylm_dict)

        # Dropping Bear/Bull falls back to Base; equity_bridge present -> preserves explicit 0.0 failure prob & custom terminal_roc
        ylm_dict["valuations"] = {"Base": ylm_dict["valuations"]["Base"]}
        ylm_reloaded = ValuationStudy.from_dict(
            ylm_dict,
            fallback_policy=ValuationPolicy(young_lossmaker_failure_prob=0.12),
            include_sensitivity=False,
        )
        self.assertAlmostEqual(ylm_reloaded.base.probability_of_failure, 0.0, delta=1e-9)
        self.assertAlmostEqual(ylm_reloaded.bear.intrinsic_value_per_share, ylm_reloaded.base.intrinsic_value_per_share, delta=1e-9)
        self.assertAlmostEqual(ylm_reloaded.bull.intrinsic_value_per_share, ylm_reloaded.base.intrinsic_value_per_share, delta=1e-9)
        self.assertAlmostEqual(ylm_reloaded.base.terminal_year.roc, 0.15, delta=1e-9)

        # 2. Policy-matched terminal_roc resolves to None on reload so wacc_s2c preserves moat spread across shifts
        moat_ctx = StudyContext(
            ticker="MOAT",
            name="Moat Corp",
            industry_benchmarks=IndustryBenchmarks("Software", unlevered_beta=1.0),
            narrative=NarrativeStory(lifecycle="mature_stable", has_sustainable_advantage=True),
        )
        moat_snap = CompanySnapshot(
            base_revenue=1000.0,
            base_ebit=200.0,
            shares_outstanding=100.0,
            current_price=25.0,
            risk_free_rate=0.04,
            unlevered_beta=1.0,
            effective_tax_rate=0.20,
        )
        moat_scen = ScenarioAssumptions(revenue_cagr_2_5=0.06, target_operating_margin=0.20, sales_to_capital_ratio=2.0)
        moat_study = ValuationModel(moat_snap, DEFAULT_POLICY).study(
            bear=moat_scen, base=moat_scen, bull=moat_scen, context=moat_ctx, include_sensitivity=True,
        )
        moat_reloaded = ValuationStudy.from_dict(json.loads(json.dumps(moat_study.to_dict(include_sensitivity=True))))
        self.assertEqual(moat_reloaded.sensitivity.wacc_s2c.values, moat_study.sensitivity.wacc_s2c.values)

        # 3. Validation errors for non-mapping data, bad fallback_policy, or non-mapping sections
        with self.assertRaises(ValueError):
            ValuationStudy.from_dict(["not", "a", "dict"])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ValuationStudy.from_dict(ylm_dict, fallback_policy="bad")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ValuationStudy.from_dict({**ylm_dict, "valuations": "invalid"})

    def test_valuation_study_per_scenario_has_sustainable_advantage_roundtrip(self):
        snap = CompanySnapshot(
            base_revenue=1000.0,
            base_ebit=200.0,
            shares_outstanding=100.0,
            current_price=25.0,
            risk_free_rate=0.04,
            unlevered_beta=1.0,
            effective_tax_rate=0.20,
        )
        model = ValuationModel(snap, DEFAULT_POLICY)

        # Case 1: Narrative has moat=True, Bear overrides has_sustainable_advantage=False
        ctx_moat = StudyContext(
            ticker="MOAT",
            name="Moat Override Corp",
            industry_benchmarks=IndustryBenchmarks("Software", unlevered_beta=1.0),
            narrative=NarrativeStory(lifecycle="mature_stable", has_sustainable_advantage=True),
        )
        study_bear_no_moat = model.study(
            bear=ScenarioAssumptions(0.05, 0.18, 2.0, has_sustainable_advantage=False),
            base=ScenarioAssumptions(0.07, 0.20, 2.0),
            bull=ScenarioAssumptions(0.10, 0.22, 2.0),
            context=ctx_moat,
        )
        self.assertLess(study_bear_no_moat.bear.terminal_year.roc, study_bear_no_moat.base.terminal_year.roc)
        reloaded_bear_no_moat = ValuationStudy.from_dict(
            json.loads(json.dumps(study_bear_no_moat.to_dict()))
        )
        for name in ("Bear", "Base", "Bull"):
            orig = study_bear_no_moat.valuations[name]
            reloaded = reloaded_bear_no_moat.valuations[name]
            self.assertEqual(reloaded.scenario.has_sustainable_advantage, orig.scenario.has_sustainable_advantage)
            self.assertAlmostEqual(reloaded.terminal_year.roc, orig.terminal_year.roc, delta=1e-12)
            self.assertAlmostEqual(reloaded.intrinsic_value_per_share, orig.intrinsic_value_per_share, delta=1e-12)

        # Case 2: Narrative has moat=False, Bull overrides has_sustainable_advantage=True
        ctx_no_moat = StudyContext(
            ticker="NOMOAT",
            name="Bull Moat Corp",
            industry_benchmarks=IndustryBenchmarks("Software", unlevered_beta=1.0),
            narrative=NarrativeStory(lifecycle="mature_stable", has_sustainable_advantage=False),
        )
        study_bull_moat = model.study(
            bear=ScenarioAssumptions(0.05, 0.18, 2.0),
            base=ScenarioAssumptions(0.07, 0.20, 2.0),
            bull=ScenarioAssumptions(0.10, 0.22, 2.0, has_sustainable_advantage=True),
            context=ctx_no_moat,
        )
        self.assertGreater(study_bull_moat.bull.terminal_year.roc, study_bull_moat.base.terminal_year.roc)
        reloaded_bull_moat = ValuationStudy.from_dict(
            json.loads(json.dumps(study_bull_moat.to_dict()))
        )
        for name in ("Bear", "Base", "Bull"):
            orig = study_bull_moat.valuations[name]
            reloaded = reloaded_bull_moat.valuations[name]
            self.assertEqual(reloaded.scenario.has_sustainable_advantage, orig.scenario.has_sustainable_advantage)
            self.assertAlmostEqual(reloaded.terminal_year.roc, orig.terminal_year.roc, delta=1e-12)
            self.assertAlmostEqual(reloaded.intrinsic_value_per_share, orig.intrinsic_value_per_share, delta=1e-12)

    def test_zero_moat_excess_policy_preserves_per_scenario_has_sustainable_advantage(self):
        snap = CompanySnapshot(
            base_revenue=1000.0,
            base_ebit=200.0,
            shares_outstanding=100.0,
            current_price=25.0,
            risk_free_rate=0.04,
            unlevered_beta=1.0,
            effective_tax_rate=0.20,
        )
        zero_moat_policy = ValuationPolicy(moat_excess_return=0.0)
        ctx = StudyContext(
            ticker="ZM",
            name="Zero Excess Policy Corp",
            industry_benchmarks=IndustryBenchmarks("Software", unlevered_beta=1.0),
            narrative=NarrativeStory(lifecycle="", tam_growth="", moat_class="", capital_intensity="", has_sustainable_advantage=False),
        )
        study = ValuationModel(snap, zero_moat_policy).study(
            bear=ScenarioAssumptions(0.05, 0.18, 2.0, has_sustainable_advantage=False),
            base=ScenarioAssumptions(0.07, 0.20, 2.0, has_sustainable_advantage=True),
            bull=ScenarioAssumptions(0.10, 0.22, 2.0, has_sustainable_advantage=True, terminal_roc=0.14),
            context=ctx,
            include_sensitivity=False,
        )
        study_dict = study.to_dict(include_sensitivity=False)
        self.assertFalse(study_dict["valuations"]["Bear"]["has_sustainable_advantage"])
        self.assertTrue(study_dict["valuations"]["Base"]["has_sustainable_advantage"])
        self.assertTrue(study_dict["valuations"]["Bull"]["has_sustainable_advantage"])

        reloaded = ValuationStudy.from_dict(
            json.loads(json.dumps(study_dict)),
            fallback_policy=zero_moat_policy,
            include_sensitivity=False,
        )
        self.assertFalse(reloaded.bear.scenario.has_sustainable_advantage)
        self.assertTrue(reloaded.base.scenario.has_sustainable_advantage)
        self.assertTrue(reloaded.bull.scenario.has_sustainable_advantage)
        self.assertAlmostEqual(reloaded.bull.terminal_year.roc, 0.14, delta=1e-12)

    def test_tier1_to_tier3_study_lossless_roundtrip_and_backward_compatibility(self):
        snap = CompanySnapshot(
            base_revenue=50_000.0,
            base_ebit=12_000.0,
            shares_outstanding=1_000.0,
            current_price=150.0,
            risk_free_rate=0.042,
            unlevered_beta=1.05,
            effective_tax_rate=0.20,
            rnd_history=[2_500.0, 2_200.0, 1_900.0],
            rnd_amortization_years=3,
        )
        narrative = NarrativeStory(
            lifecycle="",
            tam_growth="",
            moat_class="",
            capital_intensity="",
            reasoning="Switching costs and ecosystem scale sustain pricing power.",
            has_sustainable_advantage=True,
            numbers_rationale="Cloud growth + operating leverage support margin expansion.",
            driver_hypotheses={
                "growth_thesis": "Enterprise seat expansion drives 11% CAGR.",
                "margin_thesis": "Gross margin mix shifts operating margin toward 28%.",
                "reinvestment_thesis": "Asset-light software platform sustains 2.2x sales-to-capital.",
            },
            signposts=[
                "Net dollar retention remains >= 115% over next 4 quarters.",
                "Cloud segment operating margin expands >= 150 bps YoY.",
                "CapEx intensity stays below 6% of revenue.",
            ],
            scenario_narratives={
                "Bear": "Macro IT spend slows retention and compresses margins.",
                "Base": "Steady enterprise adoption sustains growth and high ROIC.",
                "Bull": "AI attach accelerates expansion and margin leverage.",
            },
        )
        self.assertIsInstance(narrative.signposts, tuple)

        ctx = StudyContext(
            ticker="NEWCO",
            name="New Schema Tech Inc",
            industry_benchmarks=IndustryBenchmarks(
                industry="Software (System & Application)",
                unlevered_beta=1.05,
                operating_margin=0.24,
                sales_to_capital=2.1,
                revenue_growth_5y=0.12,
                growth_quartiles=(0.05, 0.11, 0.19),
                margin_quartiles=(0.12, 0.22, 0.30),
                s2c_quartiles=(1.2, 2.0, 2.9),
            ),
            narrative=narrative,
            as_of=None,
            anonymized=False,
            hist_revenue_cagr=0.13,
            hist_avg_margin=0.21,
            fcf_margin=0.22,
            evidence_dossier={
                "revenue_segments": [{"segment_name": "Cloud", "revenue_share_or_amount": "65%", "growth_and_margin_mix": "+18% YoY"}],
                "guidance_and_capex_outlook": "Management guides 10-12% growth.",
                "one_time_charges_and_cyclicality": "No material restructuring.",
                "goodwill_and_intangibles_share": "18% of invested capital.",
                "competitive_threats_and_moats": [],
                "extraction_warnings": [],
                "sources_used": ["10-K (2025-02-01)", "8-K Item 2.02 (2025-04-30)"],
            },
            historical_dna={
                "periods": ["FY2022", "FY2023", "FY2024", "FY2025", "TTM"],
                "revenue_growth": [0.15, 0.14, 0.12, 0.11, 0.12],
                "rnd_adj_operating_margin": [0.22, 0.23, 0.24, 0.25, 0.26],
            },
            consensus_estimates={
                "revenue_estimate": {"0y": {"avg": 55_500.0, "growth": 0.11, "num_analysts": 28}},
                "earnings_estimate": {"0y": {"avg": 8.4, "growth": 0.14, "num_analysts": 26}},
            },
            critique_revision={
                "triggered": False,
                "revised": False,
                "critique_summary": "All 3P checks passed.",
                "initial_flags": [],
                "final_flags": [],
            },
            market_story_synthesis={
                "market_implied_narrative": "Market prices in ~10% growth.",
                "divergence_thesis": "Our Base case assumes slightly higher margin durability.",
                "what_would_change_our_mind": "NDR dropping below 110%.",
            },
        )

        study = ValuationModel(snap, DEFAULT_POLICY).study(
            bear=ScenarioAssumptions(0.06, 0.21, 1.8, revenue_growth_next_year=0.06, has_sustainable_advantage=False),
            base=ScenarioAssumptions(0.11, 0.28, 2.2, revenue_growth_next_year=0.11, has_sustainable_advantage=True),
            bull=ScenarioAssumptions(0.16, 0.33, 2.6, revenue_growth_next_year=0.15, has_sustainable_advantage=True),
            context=ctx,
            include_sensitivity=True,
            include_diagnostics=True,
        )
        self.assertIsInstance(study.diagnostics, DiagnosticCard)
        serialized = json.loads(json.dumps(study.to_dict(include_sensitivity=True)))

        for key in (
            "evidence_dossier",
            "historical_dna",
            "consensus_estimates",
            "diagnostics",
            "critique_revision",
            "market_story_synthesis",
        ):
            self.assertIn(key, serialized)

        reloaded = ValuationStudy.from_dict(serialized, include_sensitivity=True)
        self.assertEqual(reloaded.context, study.context)
        self.assertEqual(reloaded.diagnostics, study.diagnostics)
        self.assertEqual(reloaded.to_dict(include_sensitivity=True), serialized)
        self.assertFalse(reloaded.bear.scenario.has_sustainable_advantage)
        self.assertTrue(reloaded.base.scenario.has_sustainable_advantage)

        # Classic / legacy NarrativeStory & Study without Tier 1-3 fields omits them in to_dict()
        classic_study = ginzu_demo_study()
        classic_dict = classic_study.to_dict(include_sensitivity=False)
        for omitted in (
            "evidence_dossier",
            "historical_dna",
            "consensus_estimates",
            "diagnostics",
            "critique_revision",
            "market_story_synthesis",
        ):
            self.assertNotIn(omitted, classic_dict)
        for narr_omitted in ("driver_hypotheses", "signposts", "scenario_narratives"):
            self.assertNotIn(narr_omitted, classic_dict["narrative"])

        # Validation checks on new fields
        with self.assertRaises(ValueError):
            NarrativeStory(signposts="not-a-sequence")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            NarrativeStory(driver_hypotheses={"growth_thesis": 123})  # type: ignore[dict-item]
        with self.assertRaises(ValueError):
            StudyContext(
                ticker="BAD",
                name="Bad",
                industry_benchmarks=IndustryBenchmarks("Tech", unlevered_beta=1.0),
                narrative=NarrativeStory(),
                evidence_dossier=["invalid"],  # type: ignore[arg-type]
            )


class TestThreePDiagnostics(unittest.TestCase):
    """Deterministic Damodaran 3P Diagnostic Card checks and severity precedence."""

    @staticmethod
    def _build_study(
        *,
        base_revenue=1_000.0,
        base_ebit=150.0,
        shares_outstanding=100.0,
        current_price=20.0,
        total_debt=100.0,
        book_equity=500.0,
        cash=50.0,
        revenue_cagr=0.06,
        target_margin=0.15,
        s2c=2.0,
        has_moat=False,
        bear_cagr=0.03,
        bear_margin=0.10,
        bull_cagr=0.09,
        bull_margin=0.20,
        terminal_roc=None,
        capital_intensity="moderate_capex",
        reasoning="",
        driver_hypotheses=None,
        scenario_narratives=None,
        ind_s2c=2.0,
        margin_quartiles=(0.08, 0.15, 0.22),
        anonymized=False,
        include_diagnostics=True,
    ) -> ValuationStudy:
        snap = CompanySnapshot(
            base_revenue=base_revenue,
            base_ebit=base_ebit,
            shares_outstanding=shares_outstanding,
            current_price=current_price,
            risk_free_rate=0.04,
            unlevered_beta=1.0,
            effective_tax_rate=0.20,
            total_debt=total_debt,
            book_equity=book_equity,
            cash=cash,
        )
        ctx = StudyContext(
            ticker="DIAG",
            name="Diagnostic Corp",
            anonymized=anonymized,
            industry_benchmarks=IndustryBenchmarks(
                industry="Test Industry",
                unlevered_beta=1.0,
                sales_to_capital=ind_s2c,
                margin_quartiles=margin_quartiles,
            ),
            narrative=NarrativeStory(
                lifecycle="",
                tam_growth="",
                moat_class="",
                capital_intensity=capital_intensity,
                reasoning=reasoning,
                has_sustainable_advantage=has_moat,
                driver_hypotheses=driver_hypotheses,
                scenario_narratives=scenario_narratives,
            ),
        )
        return ValuationModel(snap, DEFAULT_POLICY).study(
            bear=ScenarioAssumptions(bear_cagr, bear_margin, s2c, has_sustainable_advantage=False),
            base=ScenarioAssumptions(
                revenue_cagr_2_5=revenue_cagr,
                target_operating_margin=target_margin,
                sales_to_capital_ratio=s2c,
                has_sustainable_advantage=has_moat,
                terminal_roc=terminal_roc,
            ),
            bull=ScenarioAssumptions(bull_cagr, bull_margin, s2c, has_sustainable_advantage=has_moat),
            context=ctx,
            include_sensitivity=False,
            include_diagnostics=include_diagnostics,
        )

    @staticmethod
    def _check_map(card: DiagnosticCard) -> dict[str, DiagnosticCheck]:
        return {c.code: c for c in card.checks}

    def test_clean_study_passes_all_five_checks_with_ok(self):
        study = self._build_study()
        card = study.diagnostics
        self.assertIsInstance(card, DiagnosticCard)
        self.assertFalse(card.flagged)
        self.assertEqual(card.highest_severity, "ok")
        self.assertEqual(
            [c.code for c in card.checks],
            [
                "year10_revenue_scale",
                "year10_roic_roc_cliff",
                "asset_light_s2c_mismatch",
                "margin_above_p75",
                "zero_equity_value",
            ],
        )
        for chk in card.checks:
            self.assertEqual(chk.severity, "ok")
            self.assertFalse(chk.flagged)

        # Default study(include_diagnostics=False) leaves study.diagnostics None
        no_diag = self._build_study(include_diagnostics=False)
        self.assertIsNone(no_diag.diagnostics)
        # Direct evaluate_3p_diagnostics matches study(include_diagnostics=True)
        self.assertEqual(evaluate_3p_diagnostics(no_diag), card)

    def test_year10_revenue_scale_severity_tiers_and_anonymization(self):
        # Probable: base_revenue >= 50B and multiple >= 6x
        s_prob = self._build_study(base_revenue=60e9, base_ebit=6e9, shares_outstanding=1e9, current_price=50.0, revenue_cagr=0.28, anonymized=True)
        c_prob = self._check_map(s_prob.diagnostics)["year10_revenue_scale"]
        self.assertEqual(c_prob.severity, "probable")
        self.assertTrue(c_prob.flagged)
        self.assertEqual(s_prob.diagnostics.highest_severity, "probable")
        # Anonymized message must not expose raw dollar figures
        self.assertNotIn("60,000,000,000", c_prob.message)

        # Probable: year10_revenue >= 1.5T and multiple >= 3x
        s_trillion = self._build_study(base_revenue=550e9, base_ebit=50e9, shares_outstanding=1e9, current_price=500.0, revenue_cagr=0.16)
        self.assertEqual(self._check_map(s_trillion.diagnostics)["year10_revenue_scale"].severity, "probable")

        # Plausible: base_revenue >= 50B and 4x <= multiple < 6x
        s_plaus = self._build_study(base_revenue=60e9, base_ebit=6e9, shares_outstanding=1e9, current_price=50.0, revenue_cagr=0.20)
        self.assertEqual(self._check_map(s_plaus.diagnostics)["year10_revenue_scale"].severity, "plausible")

        # Plausible: small base_revenue but multiple >= 10x
        s_mult10 = self._build_study(base_revenue=1e9, base_ebit=100e6, shares_outstanding=100e6, current_price=15.0, revenue_cagr=0.38)
        self.assertEqual(self._check_map(s_mult10.diagnostics)["year10_revenue_scale"].severity, "plausible")

        # Possible: base_revenue >= 10B (< 50B) and 6x <= multiple < 10x
        s_poss = self._build_study(base_revenue=15e9, base_ebit=1.5e9, shares_outstanding=1e9, current_price=15.0, revenue_cagr=0.28)
        self.assertEqual(self._check_map(s_poss.diagnostics)["year10_revenue_scale"].severity, "possible")

    def test_year10_roic_roc_cliff_tiers(self):
        # Probable: has_sustainable_advantage=True yet Year-10 ROIC < terminal WACC - 200 bps
        s_prob = self._build_study(
            base_revenue=1_000.0,
            base_ebit=20.0,
            book_equity=5_000.0,
            cash=0.0,
            total_debt=0.0,
            revenue_cagr=0.02,
            target_margin=0.03,
            s2c=1.0,
            has_moat=True,
        )
        c_prob = self._check_map(s_prob.diagnostics)["year10_roic_roc_cliff"]
        self.assertEqual(c_prob.severity, "probable")
        self.assertLess(s_prob.base.year10_roic, s_prob.base.terminal_year.cost_of_capital - 0.02)

        # Plausible: abs(y10_roic - term_roc) >= 0.25
        s_plaus = self._build_study(
            base_revenue=2_000.0,
            base_ebit=600.0,
            book_equity=400.0,
            cash=0.0,
            total_debt=0.0,
            revenue_cagr=0.06,
            target_margin=0.35,
            s2c=4.0,
            has_moat=False,
        )
        c_plaus = self._check_map(s_plaus.diagnostics)["year10_roic_roc_cliff"]
        self.assertEqual(c_plaus.severity, "plausible")

        # Possible: 0.15 <= abs(y10_roic - term_roc) < 0.25
        s_poss = self._build_study(
            base_revenue=1_000.0,
            base_ebit=200.0,
            book_equity=700.0,
            cash=0.0,
            total_debt=0.0,
            revenue_cagr=0.04,
            target_margin=0.22,
            s2c=2.5,
            has_moat=False,
            terminal_roc=0.08,
        )
        c_poss = self._check_map(s_poss.diagnostics)["year10_roic_roc_cliff"]
        self.assertGreaterEqual(abs(s_poss.diagnostics.roic_roc_cliff), 0.15)
        self.assertLess(abs(s_poss.diagnostics.roic_roc_cliff), 0.25)
        self.assertEqual(c_poss.severity, "possible")

        # Non-positive invested capital -> year10_roic is None -> ok without crash
        s_none = self._build_study(
            base_revenue=1_000.0,
            base_ebit=100.0,
            book_equity=-5_000.0,
            cash=2_000.0,
            total_debt=100.0,
            revenue_cagr=0.02,
            target_margin=0.10,
            s2c=2.0,
        )
        self.assertIsNone(s_none.diagnostics.year10_roic)
        self.assertIsNone(s_none.diagnostics.roic_roc_cliff)
        self.assertEqual(self._check_map(s_none.diagnostics)["year10_roic_roc_cliff"].severity, "ok")

    def test_asset_light_s2c_mismatch_tiers(self):
        # Probable via text cue in driver_hypotheses + low s2c (< 1.2)
        s_prob = self._build_study(
            s2c=0.9,
            ind_s2c=2.0,
            driver_hypotheses={"reinvestment_thesis": "Asset-light software platform with minimal CapEx."},
        )
        self.assertEqual(self._check_map(s_prob.diagnostics)["asset_light_s2c_mismatch"].severity, "probable")

        # Probable via ind_s2c >= 1.5 and s2c < 0.5 * ind_s2c
        s_prob2 = self._build_study(
            s2c=1.4,
            ind_s2c=3.0,
            scenario_narratives={"Base": "Zero marginal cost distribution model."},
        )
        self.assertEqual(self._check_map(s_prob2.diagnostics)["asset_light_s2c_mismatch"].severity, "probable")

        # Plausible: asset-heavy cue + s2c > 3.0
        s_plaus = self._build_study(
            s2c=3.5,
            ind_s2c=1.2,
            reasoning="Capital-intensive manufacturing footprint with heavy CapEx.",
        )
        self.assertEqual(self._check_map(s_plaus.diagnostics)["asset_light_s2c_mismatch"].severity, "plausible")

        # Possible: no asset-light cue, ind_s2c >= 2.2 and s2c < 0.45 * ind_s2c
        s_poss = self._build_study(s2c=1.0, ind_s2c=2.5)
        self.assertEqual(self._check_map(s_poss.diagnostics)["asset_light_s2c_mismatch"].severity, "possible")

    def test_margin_above_p75_tiers(self):
        # p75 = 0.22
        # Probable: m > p75 + 0.05 and not has_moat (0.28 > 0.27)
        s_prob = self._build_study(target_margin=0.28, bull_margin=0.32, has_moat=False)
        self.assertEqual(self._check_map(s_prob.diagnostics)["margin_above_p75"].severity, "probable")

        # Plausible: m > p75 + 0.08 even WITH moat (0.31 > 0.30)
        s_plaus = self._build_study(target_margin=0.31, bull_margin=0.35, has_moat=True)
        self.assertEqual(self._check_map(s_plaus.diagnostics)["margin_above_p75"].severity, "plausible")

        # Possible: p75 < m <= p75 + 0.05 and not has_moat (0.24)
        s_poss = self._build_study(target_margin=0.24, has_moat=False)
        self.assertEqual(self._check_map(s_poss.diagnostics)["margin_above_p75"].severity, "possible")

        # OK: p75 < m <= p75 + 0.08 WITH moat (0.26)
        s_ok = self._build_study(target_margin=0.26, bull_margin=0.30, has_moat=True)
        self.assertEqual(self._check_map(s_ok.diagnostics)["margin_above_p75"].severity, "ok")

    def test_zero_equity_value_tiers_and_monotonic_precedence(self):
        # Probable: Base equity value == 0.0
        s_prob = self._build_study(total_debt=20_000.0, bear_margin=0.05, target_margin=0.08, bull_margin=0.10)
        self.assertEqual(s_prob.base.intrinsic_value_per_share, 0.0)
        self.assertEqual(self._check_map(s_prob.diagnostics)["zero_equity_value"].severity, "probable")
        self.assertEqual(s_prob.diagnostics.highest_severity, "probable")

        # Plausible: Bear equity value == 0.0 while Base > 0.0
        s_plaus = self._build_study(
            base_revenue=1_000.0,
            base_ebit=120.0,
            total_debt=1_100.0,
            cash=0.0,
            bear_cagr=-0.05,
            bear_margin=0.02,
            revenue_cagr=0.08,
            target_margin=0.16,
            bull_cagr=0.12,
            bull_margin=0.20,
        )
        self.assertEqual(s_plaus.bear.intrinsic_value_per_share, 0.0)
        self.assertGreater(s_plaus.base.intrinsic_value_per_share, 0.0)
        self.assertEqual(self._check_map(s_plaus.diagnostics)["zero_equity_value"].severity, "plausible")
        self.assertEqual(s_plaus.diagnostics.highest_severity, "plausible")

        # Precedence check: when one check is "possible" and another is "plausible", highest_severity is "plausible"
        s_mixed = self._build_study(
            base_revenue=1_000.0,
            base_ebit=120.0,
            total_debt=1_100.0,
            cash=0.0,
            bear_cagr=-0.05,
            bear_margin=0.02,
            revenue_cagr=0.08,
            target_margin=0.24,  # possible on margin_above_p75 (not moat)
            bull_cagr=0.12,
            bull_margin=0.28,
            has_moat=False,
        )
        checks = self._check_map(s_mixed.diagnostics)
        self.assertEqual(checks["margin_above_p75"].severity, "possible")
        self.assertEqual(checks["zero_equity_value"].severity, "plausible")
        self.assertEqual(s_mixed.diagnostics.highest_severity, "plausible")

    def test_diagnostic_validation_and_immutability(self):
        chk = DiagnosticCheck("c1", "Title", "possible", "Flagged message", metric_value=1.5, threshold=1.2)
        self.assertTrue(chk.flagged)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            chk.severity = "ok"  # type: ignore[misc]
        with self.assertRaises(ValueError):
            DiagnosticCheck("c1", "Title", "invalid_sev", "msg")
        with self.assertRaises(ValueError):
            DiagnosticCheck("c1", "Title", "ok", "msg", metric_value=float("nan"))
        with self.assertRaises(ValueError):
            evaluate_3p_diagnostics("not_a_study")  # type: ignore[arg-type]


class TestMonteCarloSimulation(unittest.TestCase):
    """Pure-stdlib 5,000-draw Monte Carlo simulation, parity, performance, and serialization."""

    @staticmethod
    def _sample_model(*, current_price=40.0, total_debt=300.0, options=None, leases=None, starting_nol=0.0):
        snap = CompanySnapshot(
            base_revenue=2000.0,
            base_ebit=320.0,
            shares_outstanding=100.0,
            current_price=current_price,
            risk_free_rate=0.042,
            unlevered_beta=1.05,
            effective_tax_rate=0.20,
            interest_expense=15.0,
            total_debt=total_debt,
            cash=250.0,
            book_equity=900.0,
            non_operating_assets=50.0,
            minority_interests=10.0,
            rnd_history=[150.0, 130.0, 110.0],
            rnd_amortization_years=3,
            leases=leases,
            options=options,
            starting_nol=starting_nol,
        )
        return ValuationModel(snap, DEFAULT_POLICY)

    @staticmethod
    def _scenarios(*, s2c_diff=True, wacc_override=False):
        if s2c_diff:
            bear = ScenarioAssumptions(0.03, 0.14, 1.5, revenue_growth_next_year=0.04, has_sustainable_advantage=False)
            base = ScenarioAssumptions(0.08, 0.20, 2.0, revenue_growth_next_year=0.09, has_sustainable_advantage=True)
            bull = ScenarioAssumptions(0.14, 0.26, 2.5, revenue_growth_next_year=0.15, has_sustainable_advantage=True)
        else:
            bear = ScenarioAssumptions(0.03, 0.14, 2.0, revenue_growth_next_year=0.04, has_sustainable_advantage=False)
            base = ScenarioAssumptions(0.08, 0.20, 2.0, revenue_growth_next_year=0.09, has_sustainable_advantage=True)
            bull = ScenarioAssumptions(0.14, 0.26, 2.0, revenue_growth_next_year=0.15, has_sustainable_advantage=True)
        if wacc_override:
            bear = bear.with_overrides(initial_cost_of_capital=0.105)
            base = base.with_overrides(initial_cost_of_capital=0.088)
            bull = bull.with_overrides(initial_cost_of_capital=0.075)
        return bear, base, bull

    def test_fast_kernel_numerical_parity_with_evaluate_across_edge_cases(self):
        cases = [
            # Standard firm, lag=1, synced s2c_6_10, moat=True
            dict(
                model=self._sample_model(),
                scen=ScenarioAssumptions(
                    revenue_growth_next_year=0.10,
                    revenue_cagr_2_5=0.09,
                    target_operating_margin=0.22,
                    operating_margin_next_year=0.18,
                    year_of_convergence=4,
                    sales_to_capital_ratio=2.1,
                    sales_to_capital_6_10=2.1,
                    reinvestment_lag=1,
                    has_sustainable_advantage=True,
                ),
            ),
            # Custom sales_to_capital_6_10, lag=2, leases + options + NOL + distress tie 'B'
            dict(
                model=self._sample_model(
                    leases=OperatingLeases([40.0, 35.0, 30.0, 25.0, 20.0, 80.0], current_expense=42.0, discount_rate=0.055),
                    options=EmployeeOptions(4.0, 20.0, 5.0, 0.35, dividend_yield=0.01),
                    starting_nol=120.0,
                ),
                scen=ScenarioAssumptions(
                    revenue_growth_next_year=0.12,
                    revenue_cagr_2_5=0.11,
                    target_operating_margin=0.24,
                    year_of_convergence=6,
                    sales_to_capital_ratio=1.7,
                    sales_to_capital_6_10=2.6,
                    reinvestment_lag=2,
                    has_sustainable_advantage=False,
                    initial_cost_of_capital=0.092,
                    terminal_cost_of_capital=0.086,
                    probability_of_failure=0.15,
                    distress_proceeds_pct=0.45,
                    distress_proceeds_tie="B",
                ),
            ),
            # lag=0, custom terminal_roc, distress tie 'V'
            dict(
                model=self._sample_model(),
                scen=ScenarioAssumptions(
                    revenue_growth_next_year=-0.05,
                    revenue_cagr_2_5=0.04,
                    target_operating_margin=0.15,
                    year_of_convergence=3,
                    sales_to_capital_ratio=1.5,
                    reinvestment_lag=0,
                    terminal_growth_rate=0.035,
                    terminal_cost_of_capital=0.085,
                    terminal_roc=0.14,
                    probability_of_failure=0.20,
                    distress_proceeds_tie="V",
                ),
            ),
            # Distressed firm flooring at $0.00
            dict(
                model=self._sample_model(total_debt=25_000.0),
                scen=ScenarioAssumptions(
                    revenue_cagr_2_5=0.02,
                    target_operating_margin=0.06,
                    sales_to_capital_ratio=1.5,
                ),
            ),
        ]

        for idx, case in enumerate(cases):
            with self.subTest(case=idx):
                model = case["model"]
                scen = case["scen"]
                ev = model.evaluate(scen)
                r = ev.scenario
                acct = model.base.accounting
                fast_vps = valuation_logic._evaluate_dcf_vps_fast(
                    base_revenue=model.snapshot.base_revenue,
                    g_next=r.revenue_growth_next_year,
                    g_cagr=r.revenue_cagr_2_5,
                    g_term=r.terminal_growth_rate,
                    m_next=r.operating_margin_next_year,
                    m_target=r.target_operating_margin,
                    conv_year=r.year_of_convergence,
                    s2c_early=r.sales_to_capital_ratio,
                    s2c_late=r.sales_to_capital_6_10,
                    t_eff=model.snapshot.effective_tax_rate,
                    t_marg=model.policy.marginal_tax_rate,
                    wacc_0=r.initial_cost_of_capital,
                    wacc_t=r.terminal_cost_of_capital,
                    roc_t=r.terminal_roc,
                    lag=r.reinvestment_lag,
                    nol=model.snapshot.starting_nol,
                    p_fail=r.probability_of_failure,
                    proceeds_pct=r.distress_proceeds_pct,
                    proceeds_tie=r.distress_proceeds_tie,
                    book_capital=acct.book_capital,
                    debt=model.snapshot.total_debt + acct.leases.debt_value,
                    minority_interests=model.snapshot.minority_interests,
                    effective_cash=model.base.effective_cash,
                    non_operating_assets=model.snapshot.non_operating_assets,
                    options_value=model.base.options_value,
                    shares_outstanding=model.snapshot.shares_outstanding,
                )
                self.assertAlmostEqual(fast_vps, ev.intrinsic_value_per_share, delta=1e-9)

    def test_monte_carlo_5000_draws_latency_determinism_and_distribution_invariants(self):
        model = self._sample_model(current_price=38.0)
        bear, base, bull = self._scenarios(s2c_diff=True)

        t0 = time.perf_counter()
        mc = model.monte_carlo(bear=bear, base=base, bull=bull, draws=5000, seed=42, growth_margin_corr=0.35)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        self.assertLess(elapsed_ms, 250.0, f"5,000 Monte Carlo draws took {elapsed_ms:.1f}ms (target < 250ms)")
        self.assertIsInstance(mc, MonteCarloResult)
        self.assertEqual(mc.draws, 5000)
        self.assertEqual(mc.seed, 42)
        self.assertAlmostEqual(mc.growth_margin_corr, 0.35, delta=1e-12)
        self.assertEqual(mc.current_price, 38.0)
        self.assertGreater(mc.std_dev, 0.0)
        self.assertLessEqual(mc.p10, mc.p50)
        self.assertLessEqual(mc.p50, mc.p90)
        self.assertGreaterEqual(mc.prob_undervalued, 0.0)
        self.assertLessEqual(mc.prob_undervalued, 1.0)
        self.assertEqual(len(mc.histogram_bins), 26)
        self.assertEqual(len(mc.histogram_counts), 25)
        self.assertEqual(sum(mc.histogram_counts), 5000)
        for i in range(25):
            self.assertLess(mc.histogram_bins[i], mc.histogram_bins[i + 1])

        # Determinism with identical seed, divergence with different seed
        mc_repeat = model.monte_carlo(bear=bear, base=base, bull=bull, draws=5000, seed=42, growth_margin_corr=0.35)
        self.assertEqual(mc, mc_repeat)
        mc_other = model.monte_carlo(bear=bear, base=base, bull=bull, draws=5000, seed=99, growth_margin_corr=0.35)
        self.assertNotEqual(mc.mean, mc_other.mean)

        # Frozen immutability
        with self.assertRaises(dataclasses.FrozenInstanceError):
            mc.mean = 0.0  # type: ignore[misc]

    def test_monte_carlo_prob_undervalued_and_correlation_behavior(self):
        bear, base, bull = self._scenarios(s2c_diff=False, wacc_override=True)

        # Very low price -> prob_undervalued == 1.0; very high price -> prob_undervalued == 0.0
        mc_cheap = self._sample_model(current_price=1.0).monte_carlo(bear=bear, base=base, bull=bull, draws=500, seed=7)
        mc_rich = self._sample_model(current_price=5000.0).monte_carlo(bear=bear, base=base, bull=bull, draws=500, seed=7)
        self.assertEqual(mc_cheap.prob_undervalued, 1.0)
        self.assertEqual(mc_rich.prob_undervalued, 0.0)

        # Positive growth-margin correlation increases dispersion relative to negative correlation
        model = self._sample_model(current_price=38.0)
        mc_pos = model.monte_carlo(bear=bear, base=base, bull=bull, draws=3000, seed=123, growth_margin_corr=0.85)
        mc_neg = model.monte_carlo(bear=bear, base=base, bull=bull, draws=3000, seed=123, growth_margin_corr=-0.85)
        self.assertGreater(mc_pos.std_dev, mc_neg.std_dev)

        # Empirical Pearson correlation of triangular-mapped (g, m) draws reflects rho
        rho = 0.70
        rng = random.Random(42)
        rho_comp = math.sqrt(1.0 - rho * rho)
        gs, ms = [], []
        for _ in range(5000):
            z_g = rng.gauss(0.0, 1.0)
            z_m = rho * z_g + rho_comp * rng.gauss(0.0, 1.0)
            gs.append(valuation_logic._sample_bear_base_bull(valuation_logic._norm_cdf(z_g), 0.03, 0.08, 0.14))
            ms.append(valuation_logic._sample_bear_base_bull(valuation_logic._norm_cdf(z_m), 0.14, 0.20, 0.26))
        mean_g = sum(gs) / len(gs)
        mean_m = sum(ms) / len(ms)
        cov = sum((g - mean_g) * (m - mean_m) for g, m in zip(gs, ms))
        std_g = math.sqrt(sum((g - mean_g) ** 2 for g in gs))
        std_m = math.sqrt(sum((m - mean_m) ** 2 for m in ms))
        emp_corr = cov / (std_g * std_m)
        self.assertGreater(emp_corr, 0.55)
        self.assertLess(emp_corr, 0.80)

    def test_monte_carlo_degenerate_constant_and_zero_floor_binning(self):
        # 1. All-$0.00 distressed firm across all draws
        distressed = self._sample_model(total_debt=100_000.0, current_price=10.0)
        bear, base, bull = self._scenarios(s2c_diff=True)
        mc_zero = distressed.monte_carlo(bear=bear, base=base, bull=bull, draws=200, seed=42)
        self.assertEqual(mc_zero.mean, 0.0)
        self.assertEqual(mc_zero.std_dev, 0.0)
        self.assertEqual(mc_zero.p10, 0.0)
        self.assertEqual(mc_zero.p50, 0.0)
        self.assertEqual(mc_zero.p90, 0.0)
        self.assertEqual(mc_zero.prob_undervalued, 0.0)
        self.assertEqual(len(mc_zero.histogram_bins), 26)
        self.assertEqual(len(mc_zero.histogram_counts), 25)
        self.assertEqual(sum(mc_zero.histogram_counts), 200)
        self.assertGreaterEqual(mc_zero.histogram_bins[-1] - mc_zero.histogram_bins[0], 0.5)
        self.assertGreaterEqual(mc_zero.histogram_bins[0], 0.0)

        # 2. Constant positive value when min_val == max_val (manually validated MonteCarloResult + edge span)
        # Also test s2c identical fallback produces dispersion whereas custom s2c_6_10 is preserved
        same_scen = ScenarioAssumptions(0.08, 0.20, 2.0, sales_to_capital_6_10=2.5)
        mc_same = self._sample_model().monte_carlo(bear=same_scen, base=same_scen, bull=same_scen, draws=200, seed=42)
        self.assertGreater(mc_same.std_dev, 0.0)
        self.assertEqual(sum(mc_same.histogram_counts), 200)

    def test_monte_carlo_validation_and_study_roundtrip_skipping_recompute(self):
        model = self._sample_model()
        bear, base, bull = self._scenarios()

        for bad_kw in (
            dict(draws=0),
            dict(draws=-10),
            dict(draws=True),
            dict(seed=1.5),
            dict(growth_margin_corr=0.96),
            dict(growth_margin_corr=-0.96),
            dict(growth_margin_corr=float("nan")),
        ):
            with self.subTest(bad_kw=bad_kw):
                with self.assertRaises(ValueError):
                    model.monte_carlo(bear=bear, base=base, bull=bull, **bad_kw)

        with self.assertRaises(ValueError):
            MonteCarloResult(
                draws=10,
                seed=42,
                growth_margin_corr=0.35,
                current_price=10.0,
                mean=12.0,
                std_dev=1.0,
                p10=10.0,
                p50=12.0,
                p90=14.0,
                prob_undervalued=0.5,
                histogram_bins=(0.0, 1.0, 2.0),
                histogram_counts=(5, 4),  # sum != draws
            )

        ctx = StudyContext(
            ticker="MCTEST",
            name="MC Test Corp",
            industry_benchmarks=IndustryBenchmarks("Software", unlevered_beta=1.05),
            narrative=NarrativeStory(has_sustainable_advantage=True),
        )
        # include_monte_carlo=False omits monte_carlo from study and to_dict()
        study_no_mc = model.study(
            bear=bear, base=base, bull=bull, context=ctx, include_sensitivity=False, include_monte_carlo=False
        )
        self.assertIsNone(study_no_mc.monte_carlo)
        dict_no_mc = study_no_mc.to_dict(include_sensitivity=False)
        self.assertNotIn("monte_carlo", dict_no_mc)

        # from_dict(..., include_monte_carlo=False) keeps monte_carlo=None without calling monte_carlo()
        with mock.patch.object(ValuationModel, "monte_carlo", side_effect=AssertionError("should not run MC")):
            reloaded_no_mc = ValuationStudy.from_dict(dict_no_mc, include_sensitivity=False, include_monte_carlo=False)
        self.assertIsNone(reloaded_no_mc.monte_carlo)

        # from_dict(..., include_monte_carlo=True) on dict lacking monte_carlo computes it
        reloaded_with_mc = ValuationStudy.from_dict(dict_no_mc, include_sensitivity=False, include_monte_carlo=True)
        self.assertIsInstance(reloaded_with_mc.monte_carlo, MonteCarloResult)

        # Full study includes monte_carlo and round-trips through JSON WITHOUT re-running 5,000 draws
        study_mc = model.study(bear=bear, base=base, bull=bull, context=ctx, include_sensitivity=False, include_monte_carlo=True)
        serialized = json.loads(json.dumps(study_mc.to_dict(include_sensitivity=False)))
        self.assertIn("monte_carlo", serialized)
        with mock.patch.object(ValuationModel, "monte_carlo", side_effect=AssertionError("must deserialize existing monte_carlo")):
            reloaded = ValuationStudy.from_dict(serialized, include_sensitivity=False, include_monte_carlo=True)
        self.assertEqual(reloaded.monte_carlo, study_mc.monte_carlo)
        self.assertEqual(reloaded.to_dict(include_sensitivity=False), serialized)


if __name__ == "__main__":
    unittest.main()
