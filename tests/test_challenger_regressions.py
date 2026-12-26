"""
Gate 2 Challenger regression tests for point-in-time/anonymization leakage,
3P diagnostic & critic-cap edge cases, and dashboard XSS/compatibility boundaries.

Run:  $env:NO_PROXY="127.0.0.1,localhost"; .venv\\Scripts\\python.exe -m unittest tests.test_challenger_regressions -v
"""
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json_to_csv
import main
from tests.test_frontend_template import _run_template_action
from valuation_logic import (
    CompanySnapshot,
    IndustryBenchmarks,
    NarrativeStory,
    ScenarioAssumptions,
    StudyContext,
    ValuationModel,
    ValuationPolicy,
    ValuationStudy,
    evaluate_3p_diagnostics,
    ginzu_demo_study,
)


class _StrictTenQWithoutMdaAttr:
    """Simulates edgartools 5.35.1 TenQ (which lacks .management_discussion)."""

    def __init__(self, mda_text):
        self._mda = mda_text

    def __getattr__(self, name):
        if name == "management_discussion":
            raise AttributeError("TenQ has no management_discussion attribute")
        raise AttributeError(name)

    def __getitem__(self, key):
        if key in ("Part I, Item 2", "Item 2"):
            return self._mda
        raise KeyError(key)


def _make_challenger_company(as_of="2024-05-01"):
    return {
        "ticker": "VRTX",
        "name": "Vertex Cloud Systems Inc.",
        "summary": "Vertex Cloud Systems Inc. (VRTX) at https://ir.vertexcloud.com grew from 2018 to 2024.",
        "yf_sector": "Technology",
        "yf_industry": "Software - Application",
        "as_of": as_of,
        "base_revenue": 25_000_000_000.0,
        "base_ebit": 6_000_000_000.0,
        "interest_expense": 100_000_000.0,
        "effective_tax_rate": 0.18,
        "rnd_history": [2e9, 1.8e9, 1.5e9],
        "total_debt": 5e9,
        "cash": 10e9,
        "non_operating_assets": 0.0,
        "minority_interests": 0.0,
        "book_equity": 20e9,
        "shares_outstanding": 5_000_000_000.0,
        "current_price": 999.99,
        "market_cap": 5e12,
        "hist_revenue_cagr": 0.18,
        "hist_avg_margin": 0.22,
        "fcf_margin": 0.25,
        "invested_capital": 15e9,
        "annual_history": [
            {
                "period_date": f"{y}-12-31",
                "revenue": 10e9 + i * 3e9,
                "ebit": 2e9 + i * 0.8e9,
                "rnd": 1e9,
                "capex": 0.5e9,
                "goodwill_intangibles": 3e9,
                "invested_capital_total": 12e9 + i * 1e9,
                "invested_capital_organic": 9e9 + i * 1e9,
            }
            for i, y in enumerate((2020, 2021, 2022, 2023))
        ],
        "annual_prior_revenue": 8e9,
        "ttm_capex": 0.6e9,
        "goodwill_and_intangibles": 3e9,
        "organic_invested_capital": 12e9,
        "goodwill_to_ic_pct": 0.20,
        "consensus_estimates": {"revenue_estimate": {"0y": {"avg": 30e9, "growth": 0.20}}},
    }


def _make_sample_industry():
    return {
        "industry": "Software (System & Application)",
        "unlevered_beta": 1.0,
        "sales_to_capital": 2.0,
        "operating_margin": 0.22,
        "revenue_growth_5y": 0.12,
        "cost_of_capital": 0.085,
        "pre_tax_cost_of_debt": 0.05,
        "rnd_life": 3,
        "growth_quartiles": (0.05, 0.12, 0.20),
        "margin_quartiles": (0.10, 0.20, 0.30),
        "s2c_quartiles": (1.0, 2.0, 3.0),
    }


class TestChallengerRegressions(unittest.TestCase):
    """Empirical edge-case and leakage regressions."""

    def test_anonymize_scrubs_years_attached_to_fy_and_quarter_tokens(self):
        company = _make_challenger_company()
        raw = (
            "Vertex Cloud Systems Inc. (VRTX) delivered 20% growth in FY2023, Q12024, and 1Q2024 "
            "(2018-2027 outlook, 2022A vs 2024E, factor=1.2024, ratio=0.2023, count=12024, https://ir.vertexcloud.com)."
        )
        scrubbed = main._anonymize_text(raw, company)
        for token in (
            "Vertex",
            "VRTX",
            "https://ir.vertexcloud.com",
            "2018",
            "2022",
            "2023",
            "2024",
            "2027",
        ):
            self.assertNotIn(token, scrubbed.replace("1.2024", "").replace("0.2023", "").replace("12024", ""), f"Leaked {token!r} in anonymized text: {scrubbed}")
        self.assertIn("1.2024", scrubbed)
        self.assertIn("0.2023", scrubbed)
        self.assertIn("12024", scrubbed)

    def test_revenue_keys_fallback_and_longest_match_item7_toc_trap(self):
        inc_cols = pd.to_datetime(["2024-12-31", "2023-12-31", "2022-12-31", "2021-12-31"])
        for rev_key in ("Operating Revenue", "Total Operating Revenue"):
            ann_inc = pd.DataFrame(
                {c: [1000.0 + i * 100, 200.0, 10.0, 190.0, 38.0, 100.0, 100.0] for i, c in enumerate(reversed(inc_cols))},
                index=[rev_key, "Operating Income", "Interest Expense", "Pretax Income", "Tax Provision", "Diluted Average Shares", "Basic Average Shares"],
            )
            ann_bs = pd.DataFrame(
                {c: [100.0, 200.0, 100.0, 500.0] for c in inc_cols},
                index=["Ordinary Shares Number", "Total Debt", "Cash Cash Equivalents And Short Term Investments", "Stockholders Equity"],
            )
            ann_cf = pd.DataFrame({c: [220.0, -40.0] for c in inc_cols}, index=["Operating Cash Flow", "Capital Expenditure"])
            q_cols = pd.to_datetime(["2025-03-31", "2024-12-31", "2024-09-30", "2024-06-30"])
            q_inc = pd.DataFrame(
                {c: [350.0, 70.0, 2.5, 67.5, 13.5] for c in q_cols},
                index=[rev_key, "Operating Income", "Interest Expense", "Pretax Income", "Tax Provision"],
            )
            q_cf = pd.DataFrame({c: [-12.0] for c in q_cols}, index=["Capital Expenditure"])
            st = mock.MagicMock()
            st.info = {"longName": "OpRev Co", "sector": "Tech", "industry": "Soft", "quoteType": "EQUITY", "currentPrice": 20.0}
            st.income_stmt, st.balance_sheet, st.cashflow = ann_inc, ann_bs, ann_cf
            st.quarterly_income_stmt, st.quarterly_cashflow, st.quarterly_balance_sheet = q_inc, q_cf, None
            st.revenue_estimate, st.earnings_estimate = None, None
            with mock.patch("main.yf.Ticker", return_value=st):
                co = main.fetch_company_data("OPRV", as_of=None)
            self.assertEqual(co["base_revenue"], 1400.0)
            self.assertEqual(len(co["annual_history"]), 4)
            dna = main.compute_historical_dna(co, rnd_life=5, anonymize=False)
            self.assertEqual(len(dna["revenue"]), 5)

        tenk = mock.MagicMock(form="10-K", filing_date="2025-02-15")
        tenk_obj = mock.MagicMock()
        tenk_obj.business = "Business"
        tenk_obj.risk_factors = "Risks"
        tenk_obj.management_discussion = "See Item 8"
        tenk_obj.__getitem__.side_effect = lambda k: ""
        tenk_obj.sections = {}
        tenk.text.return_value = (
            "TABLE OF CONTENTS\nItem 7. Management Discussion and Analysis ... 32\nItem 7A. Market Risk ... 45\n\n"
            + "Item 7. Management Discussion and Analysis\n"
            + ("Revenue grew 15% from enterprise demand. " * 60)
            + "\nItem 7A. Quantitative Disclosures\n"
        )
        tenk.obj.return_value = tenk_obj
        mock_co = mock.MagicMock()
        mock_co.get_filings.side_effect = lambda form=None, **kw: [tenk] if form == "10-K" else []
        with mock.patch("edgar.Company", return_value=mock_co), mock.patch("edgar.set_identity"):
            sec = main._extract_sec_filings("TOC", {"ticker": "TOC", "name": "Toc Co", "summary": ""})
        self.assertGreater(len(sec["item7"]), 1500)
        self.assertIn("enterprise demand", sec["item7"])

    def test_point_in_time_sec_traps_strict_tenq_and_zero_leakage_across_pipeline(self):
        company = _make_challenger_company(as_of="2024-05-01")
        industry = _make_sample_industry()

        tenk_post = mock.MagicMock(form="10-K", filing_date="2025-02-20")
        tenk_amend = mock.MagicMock(form="10-K/A", filing_date="2024-04-01")
        tenk_ok = mock.MagicMock(form="10-K", filing_date="2024-02-15")
        tenk_obj = mock.MagicMock()
        tenk_obj.business = "Vertex Cloud Systems Inc. (VRTX) builds workflow software at www.vertexcloud.com."
        tenk_obj.risk_factors = "Competition intensified between 2019 and 2024."
        tenk_obj.management_discussion = "Revenue expanded across core workflow segments. " * 60
        tenk_ok.obj.return_value = tenk_obj

        tenq_amend = mock.MagicMock(form="10-Q/A", filing_date="2024-04-28")
        tenq_ok = mock.MagicMock(form="10-Q", filing_date="2024-04-25")
        tenq_ok.obj.return_value = _StrictTenQWithoutMdaAttr("Q1 2024 MD&A for VRTX: bookings rose 19%.")

        eightk_list = [mock.MagicMock(form="8-K", filing_date="2024-06-01", items="2.02") for _ in range(55)]
        eightk_list.extend(mock.MagicMock(form="8-K", filing_date="2024-04-20", items="5.02") for _ in range(15))
        eightk_ok = mock.MagicMock(form="8-K", filing_date="2024-04-18", items="2.02, 9.01")
        pr = mock.MagicMock()
        pr.text.return_value = "VRTX Q1 2024 earnings release " + ("Strong SaaS retention. " * 200)
        eightk_ok.obj.return_value = mock.MagicMock(press_releases=[pr])
        eightk_list.append(eightk_ok)

        mock_edgar_co = mock.MagicMock()

        def fake_get_filings(form=None, amendments=None):
            if form == "10-K":
                return [tenk_post, tenk_amend, tenk_ok]
            if form == "10-Q":
                return [tenq_amend, tenq_ok]
            if form == "8-K":
                return eightk_list
            return []

        mock_edgar_co.get_filings.side_effect = fake_get_filings

        captured_prompts = []

        def fake_gen(prompt, schema, temperature=0.0, retries=2, model=None):
            captured_prompts.append((schema.__name__, prompt))
            if schema is main.EvidenceDossier:
                return main.EvidenceDossier(
                    revenue_segments=[
                        main.SegmentMix(segment_name="Core Cloud", revenue_share_or_amount="100%", growth_and_margin_mix="20% growth")
                    ],
                    guidance_and_capex_outlook="Guides 18% growth.",
                    one_time_charges_and_cyclicality="No one-time charges.",
                    goodwill_and_intangibles_share="20% of IC.",
                    competitive_threats_and_moats=[],
                )
            if schema is main.ValuationParameters:
                return main.ValuationParameters(
                    bear_case=main.Scenario(
                        revenue_growth_next_year=0.05, revenue_cagr_2_5=0.05, target_operating_margin=0.18,
                        year_of_convergence=5, sales_to_capital_ratio=2.0, has_sustainable_advantage=False, narrative="Slowdown",
                    ),
                    base_case=main.Scenario(
                        revenue_growth_next_year=0.25, revenue_cagr_2_5=0.25, target_operating_margin=0.45,
                        year_of_convergence=4, sales_to_capital_ratio=2.5, has_sustainable_advantage=False, narrative="High growth",
                    ),
                    bull_case=main.Scenario(
                        revenue_growth_next_year=0.30, revenue_cagr_2_5=0.30, target_operating_margin=0.50,
                        year_of_convergence=3, sales_to_capital_ratio=3.0, has_sustainable_advantage=True, narrative="Upside",
                    ),
                    driver_hypotheses=main.DriverHypotheses(growth_thesis="g", margin_thesis="m", reinvestment_thesis="r"),
                    signposts=["s1", "s2", "s3"],
                    rationale="Test rationale",
                )
            if schema is main.CriticRefinement:
                return main.CriticRefinement(revision_needed=False, critique_summary="OK", revised_parameters=None)
            raise AssertionError(f"Unexpected schema {schema}")

        with (
            mock.patch("edgar.Company", return_value=mock_edgar_co),
            mock.patch("edgar.set_identity"),
            mock.patch.object(main, "generate_structured", side_effect=fake_gen),
            mock.patch.object(main, "fetch_company_data", return_value=company),
            mock.patch.object(main, "get_risk_free_rate", return_value=0.045),
            mock.patch.object(main, "lookup_industry", return_value=industry),
            mock.patch.object(main, "synthesize_market_story", side_effect=AssertionError("must not synthesize under as_of")),
        ):
            res = main.value_company("VRTX", as_of="2024-05-01", verbose=False, anonymize=True)

        self.assertEqual(
            res["evidence_dossier"]["sources_used"],
            ["10-K (filed prior period)", "10-Q (filed prior period)", "8-K Item 2.02 (filed prior period)"],
        )
        self.assertEqual(res["historical_dna"]["periods"], ["FY-3", "FY-2", "FY-1", "FY0"])
        self.assertNotIn("consensus_estimates", res)
        self.assertNotIn("market_story_synthesis", res)
        self.assertEqual([name for name, _ in captured_prompts], ["EvidenceDossier", "ValuationParameters", "CriticRefinement"])

        forbidden = (
            "VRTX", "Vertex", "vertexcloud", "999.99", "5,000,000,000,000",
            "15,000,000,000", "12,000,000,000", "2018", "2019", "2020", "2021", "2022", "2023", "2024",
        )
        for schema_name, prompt in captured_prompts:
            for tok in forbidden:
                self.assertNotIn(tok, prompt, f"Leaked {tok!r} in {schema_name} prompt")

    def test_3p_diagnostics_and_critic_edge_cases(self):
        # 1. base_revenue <= 0 rejected by CompanySnapshot; compute_historical_dna degrades cleanly
        for bad_rev in (0.0, -10.0):
            with self.assertRaises(ValueError):
                CompanySnapshot(
                    base_revenue=bad_rev, base_ebit=1.0, shares_outstanding=10.0, current_price=10.0,
                    risk_free_rate=0.04, unlevered_beta=1.0, effective_tax_rate=0.2,
                )
        dna_zero = main.compute_historical_dna({
            "base_revenue": 0.0,
            "base_ebit": 0.0,
            "effective_tax_rate": 0.2,
            "annual_history": [{
                "period_date": "2023-12-31", "revenue": 0.0, "ebit": 0.0, "rnd": 0.0,
                "capex": 0.0, "goodwill_intangibles": 0.0, "invested_capital_total": 0.0, "invested_capital_organic": 0.0,
            }],
        })
        self.assertEqual(dna_zero["gaap_operating_margin"], [None, None])
        self.assertEqual(dna_zero["hist_roic"], [None, None])

        # 2. year10_roic=None and p75=None -> clean "ok"
        snap_neg_ic = CompanySnapshot(
            base_revenue=1000.0, base_ebit=100.0, shares_outstanding=100.0, current_price=20.0,
            risk_free_rate=0.045, unlevered_beta=1.0, effective_tax_rate=0.20,
            total_debt=0.0, cash=5000.0, book_equity=1000.0,
        )
        ctx_none = StudyContext(
            ticker="NONE", name="No P75 Corp",
            industry_benchmarks=IndustryBenchmarks("Software", unlevered_beta=1.0, margin_quartiles=(None, None, None)),
            narrative=NarrativeStory(lifecycle="", tam_growth="", moat_class="", capital_intensity="", has_sustainable_advantage=True),
        )
        scen = ScenarioAssumptions(0.05, 0.15, 2.0, has_sustainable_advantage=True)
        st_neg_ic = ValuationModel(snap_neg_ic).study(bear=scen, base=scen, bull=scen, context=ctx_none)
        self.assertIsNone(st_neg_ic.base.year10_roic)
        diag_none = evaluate_3p_diagnostics(st_neg_ic)
        self.assertFalse(diag_none.flagged)
        self.assertEqual(diag_none.highest_severity, "ok")

        # 3. $0.00 Bear vs $0.00 Base equity severity
        snap_debt = CompanySnapshot(
            base_revenue=1000.0, base_ebit=50.0, shares_outstanding=100.0, current_price=10.0,
            risk_free_rate=0.045, unlevered_beta=1.0, effective_tax_rate=0.20,
            total_debt=2000.0, cash=0.0, book_equity=100.0,
        )
        bear_low = ScenarioAssumptions(0.01, 0.02, 1.0)
        base_ok = ScenarioAssumptions(0.08, 0.25, 2.5)
        bull_hi = ScenarioAssumptions(0.12, 0.30, 3.0)
        st_bear0 = ValuationModel(snap_debt).study(bear=bear_low, base=base_ok, bull=bull_hi, context=ctx_none)
        self.assertEqual(st_bear0.bear.intrinsic_value_per_share, 0.0)
        self.assertGreater(st_bear0.base.intrinsic_value_per_share, 0.0)
        self.assertEqual(evaluate_3p_diagnostics(st_bear0).highest_severity, "plausible")

        st_base0 = ValuationModel(snap_debt).study(bear=bear_low, base=bear_low, bull=bull_hi, context=ctx_none)
        self.assertEqual(evaluate_3p_diagnostics(st_base0).highest_severity, "probable")

        # 4. moat_excess_return=0.0 round-trip
        pol0 = ValuationPolicy(moat_excess_return=0.0)
        snap_ok = CompanySnapshot(
            base_revenue=1000.0, base_ebit=150.0, shares_outstanding=100.0, current_price=20.0,
            risk_free_rate=0.045, unlevered_beta=1.0, effective_tax_rate=0.20,
        )
        st0 = ValuationModel(snap_ok, pol0).study(
            bear=ScenarioAssumptions(0.04, 0.12, 1.5, has_sustainable_advantage=False),
            base=ScenarioAssumptions(0.08, 0.18, 2.0, has_sustainable_advantage=True),
            bull=ScenarioAssumptions(0.12, 0.22, 2.5, has_sustainable_advantage=True),
            context=ctx_none,
            include_diagnostics=True,
        )
        rt0 = ValuationStudy.from_dict(st0.to_dict(include_sensitivity=True), fallback_policy=pol0)
        self.assertFalse(rt0.bear.scenario.has_sustainable_advantage)
        self.assertTrue(rt0.base.scenario.has_sustainable_advantage)
        self.assertTrue(rt0.bull.scenario.has_sustainable_advantage)

        # 5. Critic returning revision_needed=True with revised_parameters=None
        co = _make_challenger_company(as_of=None)
        ind = _make_sample_industry()
        dossier = main.EvidenceDossier(
            revenue_segments=[], guidance_and_capex_outlook="g",
            one_time_charges_and_cyclicality="c", goodwill_and_intangibles_share="0%", competitive_threats_and_moats=[],
        )
        flagged_params = main.ValuationParameters(
            bear_case=main.Scenario(revenue_growth_next_year=0.1, revenue_cagr_2_5=0.1, target_operating_margin=0.2, year_of_convergence=5, sales_to_capital_ratio=2.0, has_sustainable_advantage=False, narrative="b"),
            base_case=main.Scenario(revenue_growth_next_year=0.3, revenue_cagr_2_5=0.3, target_operating_margin=0.45, year_of_convergence=4, sales_to_capital_ratio=2.5, has_sustainable_advantage=False, narrative="base"),
            bull_case=main.Scenario(revenue_growth_next_year=0.35, revenue_cagr_2_5=0.35, target_operating_margin=0.50, year_of_convergence=3, sales_to_capital_ratio=3.0, has_sustainable_advantage=True, narrative="bull"),
            driver_hypotheses=main.DriverHypotheses(growth_thesis="g", margin_thesis="m", reinvestment_thesis="r"),
            signposts=["s1", "s2", "s3"], rationale="r",
        )
        synth = main.MarketStorySynthesis(market_implied_narrative="m", divergence_thesis="d", what_would_change_our_mind="w")
        crit_none = main.CriticRefinement(revision_needed=True, critique_summary="No payload", revised_parameters=None)
        with (
            mock.patch.object(main, "fetch_company_data", return_value=co),
            mock.patch.object(main, "get_risk_free_rate", return_value=0.045),
            mock.patch.object(main, "lookup_industry", return_value=ind),
            mock.patch.object(main, "extract_evidence_dossier", return_value=dossier),
            mock.patch.object(main, "get_valuation_parameters", return_value=flagged_params),
            mock.patch.object(main, "critique_and_refine_parameters", return_value=crit_none) as mc,
            mock.patch.object(main, "synthesize_market_story", return_value=synth),
        ):
            res_none = main.value_company("VRTX", verbose=False)
        mc.assert_called_once()
        self.assertTrue(res_none["critique_revision"]["triggered"])
        self.assertFalse(res_none["critique_revision"]["revised"])
        self.assertEqual(res_none["critique_revision"]["initial_flags"], res_none["critique_revision"]["final_flags"])

    def test_xss_unquoted_img_payload_partial_records_and_json_to_csv_compat(self):
        xss_payload = "<img src=x onerror=alert(1)>"
        snap = CompanySnapshot(
            base_revenue=5000.0, base_ebit=1000.0, shares_outstanding=100.0, current_price=50.0,
            risk_free_rate=0.045, unlevered_beta=1.0, effective_tax_rate=0.2,
        )
        ctx = StudyContext(
            ticker="XSS",
            name=f"XSS Corp {xss_payload}",
            industry_benchmarks=IndustryBenchmarks("Software", unlevered_beta=1.0),
            narrative=NarrativeStory(
                lifecycle="", tam_growth="", moat_class="", capital_intensity="",
                reasoning=f"Reason {xss_payload}", has_sustainable_advantage=True, numbers_rationale="Num",
                driver_hypotheses={"growth_thesis": f"G {xss_payload}", "margin_thesis": "M", "reinvestment_thesis": "R"},
                signposts=(f"SP1 {xss_payload}", "SP2", "SP3"),
                scenario_narratives={"Bear": f"Bear {xss_payload}", "Base": "Base", "Bull": "Bull"},
            ),
            evidence_dossier={"sources_used": [f"10-K {xss_payload}"]},
            critique_revision={"triggered": True, "revised": False, "critique_summary": f"Crit {xss_payload}"},
            market_story_synthesis={
                "market_implied_narrative": f"Mkt {xss_payload}",
                "divergence_thesis": f"Div {xss_payload}",
                "what_would_change_our_mind": f"Chg {xss_payload}",
            },
        )
        scen = ScenarioAssumptions(0.08, 0.22, 2.0, has_sustainable_advantage=True)
        study_xss = ValuationModel(snap).study(
            bear=scen, base=scen, bull=scen, context=ctx, include_diagnostics=True, include_sensitivity=True,
        ).to_dict(include_sensitivity=True)

        partial_legacy = {
            "ticker": "PARTIAL",
            "market_price": 25.0,
            "industry_anchors": {"unlevered_beta": 1.0, "growth_quartiles": [0.02, None, None], "margin_quartiles": [None, None, None]},
            "valuations": {
                "Base": {"intrinsic_value": 30.0, "upside_downside": 0.2, "assigned_growth": 0.05, "assigned_margin": 0.15, "assigned_sales_to_cap": 1.5}
            },
        }

        out = _run_template_action(
            """
            setCompanyData(__inputs.xss);
            const xssHtml = [
              document.getElementById('storyTags').innerHTML,
              document.getElementById('diagnosticsSummary').innerHTML,
              document.getElementById('driverHypothesesGrid').innerHTML,
              document.getElementById('scenarioThesesGrid').innerHTML,
              document.getElementById('signpostsList').innerHTML,
              document.getElementById('marketStoryBody').innerHTML,
            ].join('\\n');

            setCompanyData(__inputs.partialLegacy);
            const partialTitle = document.getElementById('compTitle').textContent;
            const partialQuartiles = document.getElementById('quartileContainer').innerHTML;
            return { xssHtml, partialTitle, partialQuartiles };
            """,
            inputs={"xss": study_xss, "partialLegacy": partial_legacy},
        )["result"]

        self.assertNotIn("<img", out["xssHtml"])
        self.assertIn("&lt;img src=x onerror=alert(1)&gt;", out["xssHtml"])
        self.assertEqual(out["partialTitle"], "PARTIAL (PARTIAL)")
        self.assertNotIn("NaN", out["partialQuartiles"])

        with tempfile.TemporaryDirectory() as tmpdir:
            in_path = os.path.join(tmpdir, "matrix.json")
            out_path = os.path.join(tmpdir, "screener.csv")
            modern = ginzu_demo_study().to_dict(include_sensitivity=False)
            with open(in_path, "w", encoding="utf-8") as f:
                json.dump({"GINZU": modern, "XSS": study_xss}, f)
            df = json_to_csv.export_screener(in_path, out_path)
            self.assertEqual(set(df["Ticker"]), {"GINZU", "XSS"})


if __name__ == "__main__":
    unittest.main()
