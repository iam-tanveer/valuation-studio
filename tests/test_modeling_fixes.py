"""
Offline unit tests for the four post-top-500 modeling & data refinements:
  1. ASC 842 operating lease non-double-counting (`capital_lease_obligations > 0` skips re-capitalization)
  2. Regulated utility stable-growth WACC & terminal growth override (`Power`, `Utility (General)`, `Utility (Water)`)
  3. Recent hyper-growth IPO handling (post-FY quarterly annualization, 424B4/S-1 prospectus fallback,
     consensus-grounded dynamic growth bounds & Agent 2 prompt awareness)
  4. Split / ADR share-count mismatch guard (>1.8x divergence from `marketCap / price` in live mode)

Run:
  $env:NO_PROXY="127.0.0.1,localhost"; $env:no_proxy="127.0.0.1,localhost"; .venv\\Scripts\\python.exe -m unittest tests.test_modeling_fixes -v
"""
import os
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
import main
from tests.test_orchestrator import _sample_company, _sample_dossier, _sample_industry, _sample_params, _scenario
from valuation_logic import ValuationModel


def _make_fake_stock(
    *,
    info,
    annual_inc,
    annual_bs,
    annual_cf,
    q_inc=None,
    q_bs=None,
    q_cf=None,
    history_df=None,
):
    """Build a minimal mock yfinance.Ticker object for offline `fetch_company_data` tests."""
    if history_df is None:
        dates = pd.date_range("2025-01-02", periods=60, freq="B")
        history_df = pd.DataFrame({"Close": [100.0 + (i % 5) for i in range(len(dates))]}, index=dates)

    class _FakeStock:
        def __init__(self):
            self.info = info
            self.income_stmt = annual_inc
            self.balance_sheet = annual_bs
            self.cashflow = annual_cf
            self.quarterly_income_stmt = q_inc if q_inc is not None else pd.DataFrame()
            self.quarterly_balance_sheet = q_bs if q_bs is not None else pd.DataFrame()
            self.quarterly_cashflow = q_cf if q_cf is not None else pd.DataFrame()
            self.revenue_estimate = pd.DataFrame()
            self.earnings_estimate = pd.DataFrame()

        def history(self, *args, **kwargs):
            return history_df

    return _FakeStock()


class TestASC842LeaseNonDoubleCounting(unittest.TestCase):
    """Fix 1: Skip 10-K operating-lease debt conversion when GAAP Total Debt already includes lease liabilities."""

    def _lease_dossier(self):
        return main.EvidenceDossier(
            revenue_segments=[],
            guidance_and_capex_outlook="Stable store expansion.",
            one_time_charges_and_cyclicality="Minimal.",
            goodwill_and_intangibles_share="10%.",
            competitive_threats_and_moats=[],
            operating_leases=main.ExtractedLeases(
                commitments_usd=[1.6e9, 1.5e9, 1.4e9, 1.3e9, 1.2e9, 5.5e9],
                current_lease_expense_usd=1.7e9,
                discount_rate=0.052,
            ),
        )

    def test_skips_operating_leases_when_capital_lease_obligations_present(self):
        # Dollar General-like balance sheet: Total Debt ($15.77B) already includes $11.20B Capital Lease Obligations
        company = _sample_company(
            ticker="DG",
            name="Dollar General Corp.",
            base_revenue=40.6e9,
            base_ebit=1.7e9,
            interest_expense=0.28e9,
            total_debt=15.77e9,
            cash=0.9e9,
            book_equity=7.4e9,
            shares_outstanding=220e6,
            current_price=110.0,
            rnd_history=[],
        )
        company["capital_lease_obligations"] = 11.20e9
        industry = _sample_industry()
        industry["industry"] = "Retail (General)"
        industry["unlevered_beta"] = 0.78
        industry["rnd_life"] = 2

        dossier = self._lease_dossier()
        snap = main.company_snapshot_from_data(company, industry, 0.048, evidence_dossier=dossier, use_r1_upgrades=True)
        self.assertIsNone(snap.leases)

        # Control: if a company has NO balance-sheet capital lease obligations (0.0), 10-K leases ARE still wired
        company_no_bs_leases = dict(company)
        company_no_bs_leases["capital_lease_obligations"] = 0.0
        snap_with_leases = main.company_snapshot_from_data(
            company_no_bs_leases, industry, 0.048, evidence_dossier=dossier, use_r1_upgrades=True
        )
        self.assertIsNotNone(snap_with_leases.leases)

        model_clean = ValuationModel(snap, config.VALUATION_POLICY)
        model_doubled = ValuationModel(snap_with_leases, config.VALUATION_POLICY)
        self.assertEqual(model_clean.base.accounting.leases.debt_value, 0.0)
        self.assertGreater(model_doubled.base.accounting.leases.debt_value, 8e9)

        assump = main._scenario_assumptions(_scenario(0.04, 0.04, 0.055, 4, 2.0))
        val_clean = model_clean.evaluate(assump).intrinsic_value_per_share
        val_doubled = model_doubled.evaluate(assump).intrinsic_value_per_share
        self.assertGreater(val_clean, val_doubled + 25.0)


class TestRegulatedUtilityTerminalWACC(unittest.TestCase):
    """Fix 2: Regulated utilities use Damodaran Row-46 stable-growth WACC & terminal growth cap."""

    def test_regulated_utility_industries_apply_terminal_wacc_and_growth_override(self):
        policy = config.VALUATION_POLICY
        rf = 0.0486
        erp = policy.equity_risk_premium
        expected_floor = rf + 0.35 * erp  # ~6.33%

        for util_ind in ("Power", "Utility (General)", "Utility (Water)"):
            ind = _sample_industry()
            ind["industry"] = util_ind
            # Low initial WACC (5.34%) -> floored to rf + 0.35 * erp
            a_low = main._scenario_assumptions(
                _scenario(0.04, 0.04, 0.24, 3, 0.40),
                policy=policy,
                industry=ind,
                initial_wacc=0.0534,
                risk_free_rate=rf,
            )
            self.assertAlmostEqual(a_low.terminal_cost_of_capital, expected_floor, delta=1e-9)
            self.assertAlmostEqual(a_low.terminal_growth_rate, 0.030, delta=1e-9)

            # High initial WACC (7.20%) -> preserved (never drops below initial_wacc)
            a_high = main._scenario_assumptions(
                _scenario(0.04, 0.04, 0.24, 3, 0.40),
                policy=policy,
                industry=ind,
                initial_wacc=0.0720,
                risk_free_rate=rf,
            )
            self.assertAlmostEqual(a_high.terminal_cost_of_capital, 0.0720, delta=1e-9)
            self.assertAlmostEqual(a_high.terminal_growth_rate, 0.030, delta=1e-9)

            # Low rf (2.0%) -> terminal_growth_rate capped by rf (2.0%)
            a_low_rf = main._scenario_assumptions(
                _scenario(0.03, 0.03, 0.24, 3, 0.40),
                policy=policy,
                industry=ind,
                initial_wacc=0.045,
                risk_free_rate=0.020,
            )
            self.assertAlmostEqual(a_low_rf.terminal_growth_rate, 0.020, delta=1e-9)

        # Non-utility industry must keep terminal_cost_of_capital=None and terminal_growth_rate=None
        non_util = _sample_industry()
        non_util["industry"] = "Software (System & Application)"
        a_std = main._scenario_assumptions(
            _scenario(0.10, 0.10, 0.25, 4, 2.0),
            policy=policy,
            industry=non_util,
            initial_wacc=0.085,
            risk_free_rate=rf,
        )
        self.assertIsNone(a_std.terminal_cost_of_capital)
        self.assertIsNone(a_std.terminal_growth_rate)

    def test_utility_override_prevents_zero_valuation_without_gordon_blowup(self):
        # Duke Energy-like regulated utility profile: low unlevered beta, high leverage, capital-intensive
        rf = 0.0486
        policy = config.VALUATION_POLICY
        company = _sample_company(
            ticker="DUK",
            name="Duke Energy Corp.",
            base_revenue=30.0e9,
            base_ebit=7.8e9,
            interest_expense=3.2e9,
            total_debt=83.0e9,
            cash=0.5e9,
            book_equity=50.0e9,
            shares_outstanding=775e6,
            current_price=115.0,
            rnd_history=[],
            hist_revenue_cagr=0.04,
            hist_avg_margin=0.25,
        )
        ind = _sample_industry()
        ind["industry"] = "Power"
        ind["unlevered_beta"] = 0.35
        ind["rnd_life"] = 10

        snap = main.company_snapshot_from_data(company, ind, rf)
        model = ValuationModel(snap, policy)
        w0 = model.base.cost_of_capital.wacc

        sc = _scenario(0.045, 0.04, 0.26, 3, 0.35)
        res_unfixed = model.evaluate(main._scenario_assumptions(sc))
        res_fixed = model.evaluate(
            main._scenario_assumptions(sc, policy=policy, industry=ind, initial_wacc=w0, risk_free_rate=rf)
        )

        # Unfixed spikes terminal WACC to ~9.06% and wipes out equity; fixed yields a realistic positive value
        self.assertGreater(res_unfixed.terminal_year.cost_of_capital, 0.085)
        self.assertLess(res_unfixed.intrinsic_value_per_share, 5.0)
        self.assertLess(res_fixed.terminal_year.cost_of_capital, 0.070)
        self.assertGreater(res_fixed.intrinsic_value_per_share, 20.0)
        self.assertLess(res_fixed.intrinsic_value_per_share, 200.0)


class TestRecentHyperGrowthIPO(unittest.TestCase):
    """Fix 3: Post-FY quarterly annualization, 424B4/S-1 fallback, and consensus growth bounds."""

    def _build_ant_like_tables(self):
        ann_cols = [pd.Timestamp("2025-12-31"), pd.Timestamp("2024-12-31")]
        annual_inc = pd.DataFrame(
            {
                ann_cols[0]: {
                    "Total Revenue": 4.585e9,
                    "Operating Income": -6.560e9,
                    "Interest Expense": 0.120e9,
                    "Pretax Income": -6.680e9,
                    "Tax Provision": 0.0,
                    "Research And Development": 2.400e9,
                    "Diluted Average Shares": 13.0e9,
                    "Basic Average Shares": 13.0e9,
                },
                ann_cols[1]: {
                    "Total Revenue": 0.900e9,
                    "Operating Income": -2.500e9,
                    "Interest Expense": 0.020e9,
                    "Pretax Income": -2.520e9,
                    "Tax Provision": 0.0,
                    "Research And Development": 0.800e9,
                    "Diluted Average Shares": 12.0e9,
                    "Basic Average Shares": 12.0e9,
                },
            }
        )
        # Only 3 reported quarters (< 4), with latest Q3 2026 ($16.956B) post-FY2025 -> annualized $67.824B (>= 1.5x FY25)
        q_cols = [pd.Timestamp("2026-09-30"), pd.Timestamp("2025-12-31"), pd.Timestamp("2025-09-30")]
        q_inc = pd.DataFrame(
            {
                q_cols[0]: {
                    "Total Revenue": 16.956e9,
                    "Operating Income": -0.567e9,
                    "Interest Expense": 0.050e9,
                    "Pretax Income": -0.617e9,
                    "Tax Provision": 0.0,
                    "Research And Development": 2.100e9,
                },
                q_cols[1]: {
                    "Total Revenue": 2.040e9,
                    "Operating Income": -2.100e9,
                    "Interest Expense": 0.040e9,
                    "Pretax Income": -2.140e9,
                    "Tax Provision": 0.0,
                    "Research And Development": 0.800e9,
                },
                q_cols[2]: {
                    "Total Revenue": 1.380e9,
                    "Operating Income": -1.800e9,
                    "Interest Expense": 0.030e9,
                    "Pretax Income": -1.830e9,
                    "Tax Provision": 0.0,
                    "Research And Development": 0.700e9,
                },
            }
        )
        bs = pd.DataFrame(
            {
                pd.Timestamp("2026-09-30"): {
                    "Ordinary Shares Number": 13.0e9,
                    "Cash Cash Equivalents And Short Term Investments": 25.0e9,
                    "Total Debt": 3.0e9,
                    "Capital Lease Obligations": 2.5e9,
                    "Stockholders Equity": 30.0e9,
                }
            }
        )
        ann_bs = pd.DataFrame(
            {
                ann_cols[0]: {
                    "Ordinary Shares Number": 13.0e9,
                    "Cash Cash Equivalents And Short Term Investments": 10.0e9,
                    "Total Debt": 1.0e9,
                    "Capital Lease Obligations": 0.8e9,
                    "Stockholders Equity": 12.0e9,
                },
                ann_cols[1]: {
                    "Ordinary Shares Number": 12.0e9,
                    "Cash Cash Equivalents And Short Term Investments": 5.0e9,
                    "Total Debt": 0.5e9,
                    "Capital Lease Obligations": 0.4e9,
                    "Stockholders Equity": 6.0e9,
                },
            }
        )
        ann_cf = pd.DataFrame(
            {
                ann_cols[0]: {"Operating Cash Flow": -5.0e9, "Capital Expenditure": -1.0e9},
                ann_cols[1]: {"Operating Cash Flow": -2.0e9, "Capital Expenditure": -0.3e9},
            }
        )
        q_cf = pd.DataFrame(
            {
                q_cols[0]: {"Operating Cash Flow": -0.4e9, "Capital Expenditure": -1.2e9},
                q_cols[1]: {"Operating Cash Flow": -1.5e9, "Capital Expenditure": -0.3e9},
                q_cols[2]: {"Operating Cash Flow": -1.2e9, "Capital Expenditure": -0.25e9},
            }
        )
        return annual_inc, q_inc, bs, ann_bs, ann_cf, q_cf

    def test_recent_ipo_annualization_triggers_only_in_live_hypergrowth_sub4q(self):
        annual_inc, q_inc, bs, ann_bs, ann_cf, q_cf = self._build_ant_like_tables()

        # 1. Helper detects 1 post-FY quarter with scale=4.0
        cols, scale = main._recent_ipo_annualization(q_inc, annual_inc)
        self.assertEqual(len(cols), 1)
        self.assertEqual(scale, 4.0)

        # 2. If 4 quarters exist, standard TTM applies (returns None, None)
        q_inc_4q = q_inc.copy()
        q_inc_4q[pd.Timestamp("2025-06-30")] = q_inc[pd.Timestamp("2025-09-30")]
        self.assertEqual(main._recent_ipo_annualization(q_inc_4q, annual_inc), (None, None))

        # 3. If annualized post-FY revenue < 1.5x latest annual revenue, does NOT annualize
        q_inc_slow = q_inc.copy()
        q_inc_slow.loc["Total Revenue", pd.Timestamp("2026-09-30")] = 1.4e9  # 4 * 1.4B = 5.6B < 1.5 * 4.585B
        self.assertEqual(main._recent_ipo_annualization(q_inc_slow, annual_inc), (None, None))

        # 4. End-to-end fetch_company_data live mode annualizes consistently & labels DNA period "Ann. 1Q"
        info = {
            "longName": "Frontier AI Corp",
            "sector": "Technology",
            "industry": "Software - Infrastructure",
            "currentPrice": 130.0,
            "marketCap": 130.0 * 13.0e9,
        }
        fake_stock = _make_fake_stock(
            info=info,
            annual_inc=annual_inc,
            annual_bs=ann_bs,
            annual_cf=ann_cf,
            q_inc=q_inc,
            q_bs=bs,
            q_cf=q_cf,
        )
        with mock.patch.object(main.yf, "Ticker", return_value=fake_stock):
            co = main.fetch_company_data("ANT")

        self.assertEqual(co["annualized_from_recent_quarters"], 1)
        self.assertAlmostEqual(co["base_revenue"], 16.956e9 * 4.0, delta=1e3)
        self.assertAlmostEqual(co["base_ebit"], -0.567e9 * 4.0, delta=1e3)
        self.assertAlmostEqual(co["interest_expense"], 0.050e9 * 4.0, delta=1e3)
        self.assertAlmostEqual(co["ttm_capex"], 1.2e9 * 4.0, delta=1e3)
        self.assertAlmostEqual(co["rnd_history"][0], 2.1e9 * 4.0, delta=1e3)
        self.assertAlmostEqual(co["capital_lease_obligations"], 2.5e9, delta=1e3)

        dna = main.compute_historical_dna(co, rnd_life=3)
        self.assertEqual(dna["periods"][-1], "Ann. 1Q")

        # 5. Point-in-time `as_of` strictly disables quarterly annualization
        with (
            mock.patch.object(main.yf, "Ticker", return_value=fake_stock),
            mock.patch.object(main, "_price_on", return_value=110.0),
        ):
            co_pit = main.fetch_company_data("ANT", as_of="2026-06-01")
        self.assertEqual(co_pit["annualized_from_recent_quarters"], 0)
        self.assertAlmostEqual(co_pit["base_revenue"], 4.585e9, delta=1e3)

    def test_prospectus_424b4_fallback_skips_toc_and_anonymizes(self):
        # Build a realistic markdown prospectus with a TOC at top and full body sections after offset
        toc = (
            "PROSPECTUS\nAnthropic, PBC (ANT)\n\n"
            "| Section | Page |\n|---|---|\n"
            "| PROSPECTUS SUMMARY | 5 |\n"
            "| RISK FACTORS | 30 |\n"
            "| MANAGEMENT'S DISCUSSION AND ANALYSIS | 137 |\n\n"
            + ("Cover disclaimer text. " * 600)
        )
        summary_sec = "\n## PROSPECTUS SUMMARY\n\nAnthropic builds frontier AI models with rapid enterprise adoption. " * 60
        risk_sec = "\n## RISK FACTORS\n\nCompute supply concentration and model safety regulation pose material risks. " * 60
        mda_sec = (
            "\n## MANAGEMENT'S DISCUSSION AND ANALYSIS OF FINANCIAL CONDITION AND RESULTS OF OPERATIONS\n\n"
            "Revenue grew from $4.58 billion in 2025 to $16.96 billion in Q3 2026 driven by API and enterprise seats. "
            * 60
        )
        notes_sec = (
            "\n## Note 12. Income Taxes\nAs of December 31, 2025, we had federal net operating loss carryforwards "
            "of $8.2 billion.\n"
        )
        full_md = toc + summary_sec + risk_sec + mda_sec + notes_sec

        class _FakeProspectus:
            form = "424B4"
            filing_date = "2026-11-19"

            def markdown(self):
                return full_md

            def text(self):
                return "short table-only text"

        class _FakeEdgarCompany:
            def __init__(self, ticker):
                self.ticker = ticker

            def get_filings(self, form=None, amendments=False, filing_date=None):
                if form == "424B4":
                    return [_FakeProspectus()]
                return []

        co = _sample_company(ticker="ANT", name="Anthropic, PBC")
        fake_edgar = SimpleNamespace(Company=_FakeEdgarCompany, set_identity=lambda *a, **k: None)
        with mock.patch.dict(sys.modules, {"edgar": fake_edgar}):
            sec_live = main._extract_sec_filings("ANT", co, as_of=None, anonymize=False)
            sec_blind = main._extract_sec_filings("ANT", co, as_of="2026-12-01", anonymize=True)

        self.assertIn("424B4 (filed 2026-11-19)", sec_live["sources_used"])
        self.assertIn("frontier AI models", sec_live["item1"])
        self.assertIn("Compute supply concentration", sec_live["item1a"])
        self.assertIn("$16.96 billion in Q3 2026", sec_live["item7"])
        self.assertNotIn("| MANAGEMENT'S DISCUSSION AND ANALYSIS | 137 |", sec_live["item7"])
        self.assertIn("net operating loss carryforwards", sec_live["footnotes_text"])

        # Blind mode scrubs identity and dates
        self.assertIn("424B4 (filed prior period)", sec_blind["sources_used"])
        for tok in ("Anthropic", "ANT", "2026", "2025"):
            self.assertNotIn(tok, sec_blind["item1"])
            self.assertNotIn(tok, sec_blind["item7"])

    def test_consensus_growth_bounds_sanitize_and_prompt_awareness(self):
        ant_consensus = {
            "revenue_estimate": {
                "0y": {"avg": 53.85e9, "growth": 10.75, "num_analysts": 44},
                "+1y": {"avg": 133.01e9, "growth": 1.4698, "num_analysts": 45},
            }
        }
        # Base revenue is ALREADY annualized Q3 ($67.824B) -> 0y ($53.85B) must NOT double-count stale 10.75x growth!
        max_y1, max_cagr = main._consensus_growth_bounds(67.824e9, ant_consensus, as_of=None)
        implied_plus1y = 133.01e9 / 67.824e9 - 1.0  # ~0.961
        self.assertAlmostEqual(max_y1, implied_plus1y * 1.50, delta=0.02)
        self.assertLess(max_y1, 2.0)  # No 500% double-count
        self.assertAlmostEqual(max_cagr, 0.90, delta=1e-9)

        # Under as_of or <3 analysts, strictly returns default (1.0, 0.6)
        self.assertEqual(main._consensus_growth_bounds(67.824e9, ant_consensus, as_of="2026-12-01"), (1.0, 0.6))
        thin_consensus = {"revenue_estimate": {"+1y": {"avg": 200e9, "growth": 2.0, "num_analysts": 2}}}
        self.assertEqual(main._consensus_growth_bounds(67.824e9, thin_consensus, as_of=None), (1.0, 0.6))

        # sanitize_parameters honors expanded bounds while still enforcing ordering
        raw_params = _sample_params(
            bear=_scenario(0.60, 0.30, 0.18, 6, 1.5),
            base=_scenario(0.96, 0.55, 0.28, 6, 2.0),
            bull=_scenario(1.35, 0.78, 0.35, 5, 2.5),
        )
        sanitized = main.sanitize_parameters(raw_params, max_y1_growth=max_y1, max_cagr_2_5=max_cagr)
        self.assertAlmostEqual(sanitized.bull_case.revenue_growth_next_year, 1.35, delta=1e-9)
        self.assertAlmostEqual(sanitized.bull_case.revenue_cagr_2_5, 0.78, delta=1e-9)

        # Agent 2 prompt communicates annualized run-rate base & hyper-growth allowance in live mode only
        co = _sample_company(ticker="ANT", name="Anthropic, PBC", base_revenue=67.824e9, consensus_estimates=ant_consensus)
        co["annualized_from_recent_quarters"] = 1
        dna = main.compute_historical_dna(co, rnd_life=3)
        captured = {}

        def _capture_prompt(prompt, schema, temperature=0.0):
            captured["prompt"] = prompt
            return raw_params

        with mock.patch.object(main, "generate_structured", side_effect=_capture_prompt):
            main.get_valuation_parameters(
                co, _sample_industry(), _sample_dossier(), dna, -0.02, 20e9, 0.048,
                initial_wacc=0.095, consensus=ant_consensus, as_of=None, anonymize=False,
            )
        self.assertIn("annualized from latest 1 post-FY quarter(s)", captured["prompt"])
        self.assertIn("Year 1 growth may exceed 100%", captured["prompt"])

        with mock.patch.object(main, "generate_structured", side_effect=_capture_prompt):
            main.get_valuation_parameters(
                co, _sample_industry(), _sample_dossier(), dna, -0.02, 20e9, 0.048,
                initial_wacc=0.095, consensus=ant_consensus, as_of="2026-12-01", anonymize=True,
            )
        self.assertNotIn("annualized from latest 1 post-FY quarter(s)", captured["prompt"])
        self.assertNotIn("Year 1 growth may exceed 100%", captured["prompt"])


class TestShareCountMismatchGuard(unittest.TestCase):
    """Fix 4: Guard against >1.8x split / ADR share-count mismatch while preserving dual-class share counts."""

    def _run_fetch(self, *, bs_shares, diluted, basic, price, market_cap, as_of=None):
        dt = pd.Timestamp("2025-12-31")
        annual_inc = pd.DataFrame(
            {
                dt: {
                    "Total Revenue": 5.0e9,
                    "Operating Income": 1.0e9,
                    "Interest Expense": 0.05e9,
                    "Pretax Income": 0.95e9,
                    "Tax Provision": 0.20e9,
                    "Diluted Average Shares": diluted,
                    "Basic Average Shares": basic,
                }
            }
        )
        bs = pd.DataFrame(
            {
                dt: {
                    "Ordinary Shares Number": bs_shares,
                    "Cash Cash Equivalents And Short Term Investments": 1.0e9,
                    "Total Debt": 0.5e9,
                    "Stockholders Equity": 3.0e9,
                }
            }
        )
        cf = pd.DataFrame({dt: {"Operating Cash Flow": 1.2e9, "Capital Expenditure": -0.2e9}})
        info = {
            "longName": "Test Share Corp",
            "sector": "Technology",
            "industry": "Semiconductors",
            "currentPrice": price,
            "marketCap": market_cap,
            "sharesOutstanding": market_cap / price,
        }
        fake_stock = _make_fake_stock(info=info, annual_inc=annual_inc, annual_bs=bs, annual_cf=cf, q_bs=bs)
        with (
            mock.patch.object(main.yf, "Ticker", return_value=fake_stock),
            mock.patch.object(main, "_price_on", return_value=price),
        ):
            return main.fetch_company_data("TEST", as_of=as_of)

    def test_adr_and_post_split_mismatch_uses_market_implied_shares(self):
        # GMAB-like 10x ADR ratio: bs_shares=61.5M ordinary, marketCap/price=617.8M ADSs
        co_adr = self._run_fetch(
            bs_shares=61.5e6, diluted=62.5e6, basic=61.5e6, price=30.0, market_cap=30.0 * 617.8e6
        )
        self.assertAlmostEqual(co_adr["shares_outstanding"], 617.8e6, delta=1e3)
        self.assertEqual(co_adr["dilution_factor"], 1.0)

        # SNDK-like 7.9x post-split mismatch: bs_shares=144M pre-split, marketCap/price=1,138.3M post-split
        co_split = self._run_fetch(
            bs_shares=144.0e6, diluted=146.0e6, basic=144.0e6, price=50.0, market_cap=50.0 * 1138.3e6
        )
        self.assertAlmostEqual(co_split["shares_outstanding"], 1138.3e6, delta=1e3)
        self.assertEqual(co_split["dilution_factor"], 1.0)

    def test_dual_class_shares_within_threshold_and_pit_as_of_preserved(self):
        # GOOGL-like dual-class (~1.01x ratio): keeps balance-sheet all-class share count * dilution
        co_dual = self._run_fetch(
            bs_shares=12.2e9, diluted=12.4e9, basic=12.2e9, price=180.0, market_cap=180.0 * 12.1e9
        )
        expected_dil = 12.4e9 / 12.2e9
        self.assertAlmostEqual(co_dual["shares_outstanding"], 12.2e9 * expected_dil, delta=1e4)
        self.assertAlmostEqual(co_dual["dilution_factor"], expected_dil, delta=1e-9)

        # Point-in-time `as_of` mode must NOT read live marketCap to override historical bs_shares
        co_pit = self._run_fetch(
            bs_shares=144.0e6, diluted=146.0e6, basic=144.0e6, price=50.0, market_cap=50.0 * 1138.3e6, as_of="2026-06-01"
        )
        self.assertAlmostEqual(co_pit["shares_outstanding"], 144.0e6 * (146.0 / 144.0), delta=1e3)


class TestReliabilityAndTrustGuards(unittest.TestCase):
    """Fail-fast edgar guard, 20-F fallback, dossier cache, overwrite protection, and LLM seed."""

    def test_missing_edgar_raises_missing_dependency_error_instead_of_silent_fallback(self):
        co = _sample_company(ticker="GOOGL", name="Alphabet Inc.")
        with mock.patch.dict(sys.modules, {"edgar": None}):
            with self.assertRaises(main.MissingDependencyError) as ctx:
                main._extract_sec_filings("GOOGL", co)
        self.assertIn(".venv\\Scripts\\python.exe", str(ctx.exception))

    def test_foreign_20f_fallback_extracts_sections_and_scrubs_when_anonymized(self):
        toc = (
            "FORM 20-F\nArm Holdings plc (ARM)\n"
            "| Item 4. Information on the Company | 22 |\n"
            "| Item 5. Operating and Financial Review | 85 |\n\n"
            + ("Cover preamble text. " * 600)
        )
        item4 = "\n## Item 4. Information on the Company\n\nArm designs energy-efficient CPU architectures licensed worldwide. " * 60
        item3d = "\n## Item 3.D. Risk Factors\n\nCustomer concentration and geopolitical export controls could affect royalties. " * 60
        item5 = "\n## Item 5. Operating and Financial Review and Prospects\n\nRoyalty revenue grew 28% in fiscal 2026 driven by v9 adoption. " * 60
        notes = "\n## Note 14. Income Taxes\nAs of March 31, 2026, gross federal net operating loss carryforwards totaled $1.4 billion.\n"
        full_md = toc + item4 + item3d + item5 + notes

        class _Fake20F:
            form = "20-F"
            filing_date = "2026-05-29"

            def markdown(self):
                return full_md

            def text(self):
                return "short"

        class _FakeEdgarCompany:
            def __init__(self, ticker):
                self.ticker = ticker

            def get_filings(self, form=None, amendments=False, filing_date=None):
                return [_Fake20F()] if form == "20-F" else []

        co = _sample_company(ticker="ARM", name="Arm Holdings plc")
        fake_edgar = SimpleNamespace(Company=_FakeEdgarCompany, set_identity=lambda *a, **k: None)
        with mock.patch.dict(sys.modules, {"edgar": fake_edgar}):
            sec_live = main._extract_sec_filings("ARM", co, as_of=None, anonymize=False)
            sec_blind = main._extract_sec_filings("ARM", co, as_of="2026-06-15", anonymize=True)

        self.assertIn("20-F (filed 2026-05-29)", sec_live["sources_used"])
        self.assertIn("CPU architectures", sec_live["item1"])
        self.assertIn("export controls", sec_live["item1a"])
        self.assertIn("v9 adoption", sec_live["item7"])
        self.assertIn("net operating loss carryforwards", sec_live["footnotes_text"])
        self.assertIn("20-F (filed prior period)", sec_blind["sources_used"])
        for tok in ("Arm", "ARM", "2026"):
            self.assertNotIn(tok, sec_blind["item1"])
            self.assertNotIn(tok, sec_blind["item7"])

    def test_dossier_cache_reuses_same_filings_and_invalidates_on_new_filing_or_pit(self):
        import tempfile

        co = _sample_company(ticker="GOOGL", name="Alphabet Inc.")
        sec_q3 = {
            "item1": "Google Services and Google Cloud.",
            "item1a": "",
            "item7": "Revenue grew 15%.",
            "footnotes_text": "",
            "tenq_mda": "Q3 MD&A",
            "eightk_text": "",
            "summary": "",
            "tenk_filed": "2026-02-05",
            "tenq_filed": "2026-10-29",
            "eightk_filed": "",
            "extraction_warnings": [],
            "sources_used": ["10-K (filed 2026-02-05)", "10-Q (filed 2026-10-29)"],
        }
        sec_q4 = dict(sec_q3, sources_used=["10-K (filed 2026-02-05)", "10-Q (filed 2027-01-29)"])
        sample_dossier = _sample_dossier()

        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = os.path.join(tmpdir, "dossier_cache.json")
            with (
                mock.patch.object(main, "DOSSIER_CACHE_FILE", cache_path),
                mock.patch.object(main, "_extract_sec_filings", return_value=sec_q3),
                mock.patch.object(main, "generate_structured", return_value=sample_dossier) as mock_gen,
            ):
                d1 = main.extract_evidence_dossier(co, as_of=None, anonymize=False)
                d2 = main.extract_evidence_dossier(co, as_of=None, anonymize=False)
                self.assertEqual(mock_gen.call_count, 1)
                self.assertEqual(d1.sources_used, d2.sources_used)

                # Under as_of / anonymize, must bypass cache
                main.extract_evidence_dossier(co, as_of="2026-11-01", anonymize=True)
                self.assertEqual(mock_gen.call_count, 2)

            # New filing date invalidates key and invokes LLM again
            with (
                mock.patch.object(main, "DOSSIER_CACHE_FILE", cache_path),
                mock.patch.object(main, "_extract_sec_filings", return_value=sec_q4),
                mock.patch.object(main, "generate_structured", return_value=sample_dossier) as mock_gen2,
            ):
                main.extract_evidence_dossier(co, as_of=None, anonymize=False)
                self.assertEqual(mock_gen2.call_count, 1)

    def test_save_live_study_safely_preserves_sec_study_against_degraded_fallback(self):
        import tempfile
        import app
        from storage import ValuationStore

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test.db")
            with ValuationStore(db_path) as store:
                good_study = {
                    "ticker": "GOOGL",
                    "name": "Alphabet Inc.",
                    "industry": "Advertising",
                    "market_price": 265.0,
                    "valuations": {
                        "Bear": {"intrinsic_value": 150.0, "upside_downside": -0.43, "wacc": 0.09, "assigned_growth": 0.08, "assigned_margin": 0.30},
                        "Base": {"intrinsic_value": 290.0, "upside_downside": 0.094, "wacc": 0.09, "assigned_growth": 0.13, "assigned_margin": 0.34},
                        "Bull": {"intrinsic_value": 420.0, "upside_downside": 0.58, "wacc": 0.09, "assigned_growth": 0.16, "assigned_margin": 0.38},
                    },
                    "evidence_dossier": {"sources_used": ["10-K (filed 2026-02-05)"], "extraction_warnings": []},
                }
                self.assertTrue(app._save_live_study_safely(store, "GOOGL", good_study))

                degraded = dict(good_study)
                degraded["valuations"] = dict(good_study["valuations"], Base=dict(good_study["valuations"]["Base"], intrinsic_value=225.0))
                degraded["evidence_dossier"] = {"sources_used": ["Business summary"], "extraction_warnings": []}

                # Must NOT overwrite the SEC-grounded live study, but MUST record history & attach warning
                self.assertFalse(app._save_live_study_safely(store, "GOOGL", degraded))
                saved_live = store.get_study("GOOGL")
                self.assertEqual(saved_live["valuations"]["Base"]["intrinsic_value"], 290.0)
                self.assertEqual(len(store.get_history("GOOGL")), 2)
                self.assertTrue(any("preserved prior SEC-grounded" in w for w in degraded["evidence_dossier"]["extraction_warnings"]))

    def test_generate_structured_passes_deterministic_seed(self):
        captured = {}

        class _FakeModels:
            def generate_content(self, *, model, contents, config):
                captured["seed"] = config.seed
                captured["temperature"] = config.temperature
                return SimpleNamespace(parsed={"ok": True}, text='{"ok": true}')

        fake_client = SimpleNamespace(models=_FakeModels())
        with mock.patch.object(config, "_gemini_client", return_value=fake_client):
            res = config.generate_structured("prompt", dict, temperature=0.0)
        self.assertEqual(res, {"ok": True})
        self.assertEqual(captured["seed"], config.LLM_SEED)
        self.assertEqual(captured["temperature"], 0.0)


if __name__ == "__main__":
    unittest.main()
