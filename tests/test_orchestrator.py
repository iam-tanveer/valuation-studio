"""
Offline tests for the Tier 1-3 valuation orchestrator (`main.py` & `config.py`).

Run:  .venv\\Scripts\\python.exe -m unittest tests.test_orchestrator -v
"""
import contextlib
import dataclasses
import inspect
import io
import json
import math
import os
import sys
import tempfile
import unittest
from unittest import mock

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
import main
from valuation_logic import (
    CompanySnapshot,
    IndustryBenchmarks,
    NarrativeStory,
    ScenarioAssumptions,
    StudyContext,
    ValuationModel,
    ValuationPolicy,
    evaluate_3p_diagnostics,
)


def _sample_company(
    *,
    ticker="MOATCO",
    name="Moat Software Corp",
    as_of=None,
    base_revenue=2000.0,
    base_ebit=320.0,
    interest_expense=18.0,
    effective_tax_rate=0.18,
    rnd_history=None,
    total_debt=300.0,
    cash=250.0,
    non_operating_assets=40.0,
    minority_interests=10.0,
    book_equity=750.0,
    shares_outstanding=100.0,
    current_price=48.0,
    hist_revenue_cagr=0.14,
    hist_avg_margin=0.15,
    fcf_margin=0.17,
    goodwill_and_intangibles=100.0,
    consensus_estimates=None,
):
    if rnd_history is None:
        rnd_history = [180.0, 150.0, 125.0]
    invested_capital = book_equity + total_debt - cash
    return {
        "ticker": ticker,
        "name": name,
        "summary": "Enterprise workflow platform with recurring subscriptions.",
        "yf_sector": "Technology",
        "yf_industry": "Software - Application",
        "as_of": as_of,
        "base_revenue": base_revenue,
        "base_ebit": base_ebit,
        "interest_expense": interest_expense,
        "effective_tax_rate": effective_tax_rate,
        "rnd_history": list(rnd_history),
        "total_debt": total_debt,
        "cash": cash,
        "non_operating_assets": non_operating_assets,
        "minority_interests": minority_interests,
        "book_equity": book_equity,
        "shares_outstanding": shares_outstanding,
        "dilution_factor": 1.02,
        "current_price": current_price,
        "market_cap": current_price * shares_outstanding,
        "hist_revenue_cagr": hist_revenue_cagr,
        "hist_avg_margin": hist_avg_margin,
        "fcf_margin": fcf_margin,
        "invested_capital": invested_capital,
        "annual_history": [
            {
                "period_date": "2022-12-31",
                "revenue": base_revenue * 0.72,
                "ebit": base_ebit * 0.65,
                "rnd": rnd_history[-1] if rnd_history else 0.0,
                "capex": base_revenue * 0.03,
                "goodwill_intangibles": goodwill_and_intangibles,
                "invested_capital_total": invested_capital * 0.85,
                "invested_capital_organic": invested_capital * 0.85 - goodwill_and_intangibles,
            },
            {
                "period_date": "2023-12-31",
                "revenue": base_revenue * 0.85,
                "ebit": base_ebit * 0.82,
                "rnd": rnd_history[1] if len(rnd_history) > 1 else 0.0,
                "capex": base_revenue * 0.035,
                "goodwill_intangibles": goodwill_and_intangibles,
                "invested_capital_total": invested_capital * 0.92,
                "invested_capital_organic": invested_capital * 0.92 - goodwill_and_intangibles,
            },
            {
                "period_date": "2024-12-31",
                "revenue": base_revenue * 0.96,
                "ebit": base_ebit * 0.95,
                "rnd": rnd_history[0] if rnd_history else 0.0,
                "capex": base_revenue * 0.04,
                "goodwill_intangibles": goodwill_and_intangibles,
                "invested_capital_total": invested_capital,
                "invested_capital_organic": invested_capital - goodwill_and_intangibles,
            },
        ],
        "annual_prior_revenue": base_revenue * 0.60,
        "ttm_capex": base_revenue * 0.04,
        "goodwill_and_intangibles": goodwill_and_intangibles,
        "organic_invested_capital": invested_capital - goodwill_and_intangibles,
        "goodwill_to_ic_pct": (goodwill_and_intangibles / invested_capital) if invested_capital > 0 else None,
        "consensus_estimates": consensus_estimates,
    }


def _scenario(
    g1,
    g25,
    margin,
    conv,
    s2c,
    *,
    has_sustainable_advantage=False,
    probability_of_failure=None,
    narrative="Evidence-grounded operating trajectory.",
):
    return main.Scenario(
        revenue_growth_next_year=g1,
        revenue_cagr_2_5=g25,
        target_operating_margin=margin,
        year_of_convergence=conv,
        sales_to_capital_ratio=s2c,
        has_sustainable_advantage=has_sustainable_advantage,
        probability_of_failure=probability_of_failure,
        narrative=narrative,
    )


def _sample_dossier():
    return main.EvidenceDossier(
        revenue_segments=[
            main.SegmentMix(
                segment_name="Core Subscriptions",
                revenue_share_or_amount="82% of revenue",
                growth_and_margin_mix="15% YoY growth, 28% segment operating margin.",
            )
        ],
        guidance_and_capex_outlook="Management guides FY revenue growth of 10-12% and CapEx at ~4% of revenue.",
        one_time_charges_and_cyclicality="No material restructuring charges; low cyclicality due to annual contracts.",
        goodwill_and_intangibles_share="Goodwill is 12.5% of invested capital; growth is primarily organic.",
        competitive_threats_and_moats=[
            main.CompetitiveThreatAndMoat(
                category="moat_mechanism",
                entity_or_mechanism="High switching costs via embedded workflow integrations",
                evidence_summary="Net dollar retention of 115% and multi-year enterprise contracts.",
                filing_quote="Customers embed our platform across core ERP approvals with 95% gross retention.",
            )
        ],
        extraction_warnings=[],
        sources_used=["10-K (filed 2025-02-20)", "8-K Item 2.02 (filed 2025-04-28)"],
    )


def _sample_params(
    *,
    bear=None,
    base=None,
    bull=None,
    rationale="Durable switching costs and high organic ROIC sustain excess terminal returns.",
):
    return main.ValuationParameters(
        bear_case=bear or _scenario(0.06, 0.05, 0.20, 5, 1.8, has_sustainable_advantage=False, narrative="Macro slowdown compresses seat expansion."),
        base_case=base or _scenario(0.11, 0.10, 0.26, 4, 2.2, has_sustainable_advantage=True, narrative="Workflow lock-in sustains steady 10% growth and 26% margins."),
        bull_case=bull or _scenario(0.15, 0.14, 0.30, 3, 2.6, has_sustainable_advantage=True, narrative="AI module attach accelerates expansion toward 30% margins."),
        driver_hypotheses=main.DriverHypotheses(
            growth_thesis="Recurring subscription core grows ~10% as enterprise attach deepens.",
            margin_thesis="Operating leverage lifts R&D-adjusted margin toward 26%.",
            reinvestment_thesis="Low CapEx and organic R&D keep sales-to-capital near 2.2x.",
        ),
        signposts=[
            "Net dollar retention stays >= 110% over the next 4 quarters.",
            "Core subscription growth remains >= 8% YoY.",
            "R&D-adjusted operating margin expands at least +100 bps YoY.",
        ],
        rationale=rationale,
    )


def _sample_synthesis():
    return main.MarketStorySynthesis(
        market_implied_narrative="Market implies ~12% CAGR assuming continued margin expansion.",
        divergence_thesis="Our Base case assumes slightly more conservative 10% growth and 26% target margins.",
        what_would_change_our_mind="Sustained >14% subscription growth for 4 quarters would justify market pricing.",
    )


def _sample_industry():
    return {
        "industry": "Software (System & Application)",
        "unlevered_beta": 1.05,
        "sales_to_capital": 2.1,
        "operating_margin": 0.24,
        "revenue_growth_5y": 0.13,
        "cost_of_capital": 0.088,
        "pre_tax_cost_of_debt": 0.055,
        "rnd_life": 3,
        "growth_quartiles": (0.06, 0.12, 0.20),
        "margin_quartiles": (0.12, 0.22, 0.31),
        "s2c_quartiles": (1.2, 2.0, 3.0),
    }


class TestLiveOrchestrator(unittest.TestCase):
    """Offline tests verifying Tier 1-3 `main.value_company` orchestration and invariants."""

    def setUp(self):
        self._stack = contextlib.ExitStack()
        self.tmpdir = self._stack.enter_context(tempfile.TemporaryDirectory())
        self.ind_cache_path = os.path.join(self.tmpdir, "industry_map_cache.json")
        self._stack.enter_context(mock.patch.object(main, "INDUSTRY_CACHE_FILE", self.ind_cache_path))
        self._stack.enter_context(
            mock.patch.object(
                main,
                "generate_structured",
                side_effect=AssertionError("unmocked LLM call in offline test"),
            )
        )

    def tearDown(self):
        self._stack.close()

    def _run_stubbed_value_company(
        self,
        *,
        ticker,
        company,
        industry,
        rf,
        dossier,
        params,
        critique=None,
        synthesis=None,
        as_of=None,
        verbose=False,
        anonymize=False,
        on_stage=None,
    ):
        effective_critique = critique or main.CriticRefinement(
            revision_needed=False,
            critique_summary="Flagged metrics are supported by historical DNA and SEC evidence.",
            revised_parameters=None,
        )
        with (
            mock.patch.object(main, "fetch_company_data", return_value=company) as mock_fetch,
            mock.patch.object(config, "get_risk_free_rate", return_value=rf),
            mock.patch.object(main, "get_risk_free_rate", return_value=rf) as mock_rf,
            mock.patch.object(main, "lookup_industry", return_value=industry) as mock_ind,
            mock.patch.object(main, "extract_evidence_dossier", return_value=dossier) as mock_dossier,
            mock.patch.object(main, "get_valuation_parameters", return_value=params) as mock_params,
            mock.patch.object(main, "critique_and_refine_parameters", return_value=effective_critique) as mock_critique,
            mock.patch.object(main, "synthesize_market_story", return_value=synthesis) as mock_synthesis,
        ):
            if on_stage is None:
                result = main.value_company(ticker, as_of=as_of, verbose=verbose, anonymize=anonymize)
            else:
                result = main.value_company(
                    ticker, as_of=as_of, verbose=verbose, anonymize=anonymize, on_stage=on_stage
                )
        return result, {
            "fetch": mock_fetch,
            "rf": mock_rf,
            "industry": mock_ind,
            "dossier": mock_dossier,
            "params": mock_params,
            "critique": mock_critique,
            "synthesis": mock_synthesis,
        }

    def test_standard_moat_firm_matches_valuation_model_study_exactly(self):
        rf = 0.044
        consensus = {"revenue_estimate": {"0y": {"avg": 2200.0, "growth": 0.10}}}
        company = _sample_company(
            ticker="MOATCO",
            name="Moat Software Corp",
            book_equity=2500.0,
            consensus_estimates=consensus,
        )
        industry = _sample_industry()
        dossier = _sample_dossier()
        params = _sample_params(
            bear=_scenario(0.06, 0.05, 0.16, 5, 1.5, has_sustainable_advantage=False, narrative="Macro slowdown compresses seat expansion."),
            base=_scenario(0.11, 0.10, 0.20, 4, 1.8, has_sustainable_advantage=True, narrative="Workflow lock-in sustains steady 10% growth and 20% margins."),
            bull=_scenario(0.15, 0.14, 0.25, 3, 2.2, has_sustainable_advantage=True, narrative="AI module attach accelerates expansion toward 25% margins."),
        )
        synthesis = _sample_synthesis()

        snapshot = CompanySnapshot(
            base_revenue=company["base_revenue"],
            base_ebit=company["base_ebit"],
            shares_outstanding=company["shares_outstanding"],
            current_price=company["current_price"],
            risk_free_rate=rf,
            unlevered_beta=industry["unlevered_beta"],
            effective_tax_rate=company["effective_tax_rate"],
            interest_expense=company["interest_expense"],
            total_debt=company["total_debt"],
            cash=company["cash"],
            book_equity=company["book_equity"],
            non_operating_assets=company["non_operating_assets"],
            minority_interests=company["minority_interests"],
            rnd_history=company["rnd_history"],
            rnd_amortization_years=industry["rnd_life"],
        )
        expected_model = ValuationModel(snapshot, config.VALUATION_POLICY)
        hist_dna = main.compute_historical_dna(company, rnd_life=industry["rnd_life"], anonymize=False)
        expected_context = StudyContext(
            ticker="MOATCO",
            name=company["name"],
            as_of=None,
            anonymized=False,
            industry_benchmarks=IndustryBenchmarks(
                industry=industry["industry"],
                unlevered_beta=industry["unlevered_beta"],
                operating_margin=industry["operating_margin"],
                sales_to_capital=industry["sales_to_capital"],
                revenue_growth_5y=industry["revenue_growth_5y"],
                growth_quartiles=industry["growth_quartiles"],
                margin_quartiles=industry["margin_quartiles"],
                s2c_quartiles=industry["s2c_quartiles"],
            ),
            narrative=NarrativeStory(
                lifecycle="",
                tam_growth="",
                moat_class="",
                capital_intensity="",
                reasoning=params.rationale,
                has_sustainable_advantage=params.base_case.has_sustainable_advantage,
                numbers_rationale=params.rationale,
                driver_hypotheses=params.driver_hypotheses.model_dump(),
                signposts=tuple(params.signposts),
                scenario_narratives={
                    "Bear": params.bear_case.narrative,
                    "Base": params.base_case.narrative,
                    "Bull": params.bull_case.narrative,
                },
            ),
            hist_revenue_cagr=company["hist_revenue_cagr"],
            hist_avg_margin=company["hist_avg_margin"],
            fcf_margin=company["fcf_margin"],
            evidence_dossier=dossier.model_dump(),
            historical_dna=hist_dna,
            consensus_estimates=consensus,
            critique_revision={
                "triggered": False,
                "revised": False,
                "critique_summary": "",
                "initial_flags": [],
                "final_flags": [],
            },
            market_story_synthesis=synthesis.model_dump(),
        )
        expected_study = expected_model.study(
            bear=ScenarioAssumptions(
                revenue_growth_next_year=0.06,
                revenue_cagr_2_5=0.05,
                target_operating_margin=0.16,
                year_of_convergence=5,
                sales_to_capital_ratio=1.5,
                has_sustainable_advantage=False,
            ),
            base=ScenarioAssumptions(
                revenue_growth_next_year=0.11,
                revenue_cagr_2_5=0.10,
                target_operating_margin=0.20,
                year_of_convergence=4,
                sales_to_capital_ratio=1.8,
                has_sustainable_advantage=True,
            ),
            bull=ScenarioAssumptions(
                revenue_growth_next_year=0.15,
                revenue_cagr_2_5=0.14,
                target_operating_margin=0.25,
                year_of_convergence=3,
                sales_to_capital_ratio=2.2,
                has_sustainable_advantage=True,
            ),
            context=expected_context,
            include_sensitivity=False,
            include_diagnostics=True,
        )
        expected_dict = expected_study.to_dict(include_sensitivity=False)

        actual, mocks = self._run_stubbed_value_company(
            ticker="MOATCO",
            company=company,
            industry=industry,
            rf=rf,
            dossier=dossier,
            params=params,
            synthesis=synthesis,
        )

        self.assertNotIn("sensitivity", actual)
        self.assertEqual(actual, expected_dict)
        mocks["critique"].assert_not_called()
        mocks["synthesis"].assert_called_once()

        # Verify per-scenario moat durability & retired enum fields
        self.assertEqual(actual["narrative"]["lifecycle"], "")
        self.assertEqual(actual["narrative"]["moat_class"], "")
        self.assertFalse(actual["valuations"]["Bear"]["has_sustainable_advantage"])
        self.assertTrue(actual["valuations"]["Base"]["has_sustainable_advantage"])
        self.assertTrue(actual["valuations"]["Bull"]["has_sustainable_advantage"])
        self.assertAlmostEqual(
            actual["valuations"]["Bear"]["terminal_year"]["roc"],
            actual["valuations"]["Bear"]["terminal_year"]["cost_of_capital"],
            delta=1e-9,
        )
        self.assertAlmostEqual(
            actual["valuations"]["Base"]["terminal_year"]["roc"],
            actual["valuations"]["Base"]["terminal_year"]["cost_of_capital"] + config.VALUATION_POLICY.moat_excess_return,
            delta=1e-9,
        )

        # Verify get_valuation_parameters received model.base.accounting values & initial_wacc
        param_call = mocks["params"].call_args
        self.assertAlmostEqual(param_call.args[4], expected_model.base.accounting.current_adj_margin, delta=1e-12)
        self.assertAlmostEqual(param_call.args[5], expected_model.base.accounting.base_invested_capital, delta=1e-12)
        self.assertAlmostEqual(param_call.kwargs["initial_wacc"], expected_model.base.cost_of_capital.wacc, delta=1e-12)
        self.assertEqual(param_call.kwargs["consensus"], consensus)
        self.assertFalse(os.path.exists(self.ind_cache_path))

    def test_young_lossmaker_applies_policy_failure_prob_and_honors_explicit_override(self):
        rf = 0.043
        company = _sample_company(
            ticker="YLG",
            name="Young Growth Lossmaker Inc",
            base_revenue=500.0,
            base_ebit=-80.0,
            interest_expense=6.0,
            effective_tax_rate=0.20,
            rnd_history=[30.0, 24.0, 18.0],
            total_debt=60.0,
            cash=120.0,
            non_operating_assets=0.0,
            minority_interests=0.0,
            book_equity=400.0,
            shares_outstanding=80.0,
            current_price=16.0,
            hist_revenue_cagr=0.32,
            hist_avg_margin=-0.18,
            fcf_margin=-0.14,
            goodwill_and_intangibles=10.0,
        )
        industry = _sample_industry()
        dossier = _sample_dossier()
        params = _sample_params(
            bear=_scenario(0.18, 0.15, 0.08, 7, 1.5, has_sustainable_advantage=False, probability_of_failure=None),
            base=_scenario(0.28, 0.24, 0.16, 6, 2.0, has_sustainable_advantage=False, probability_of_failure=None),
            bull=_scenario(0.36, 0.30, 0.22, 5, 2.5, has_sustainable_advantage=False, probability_of_failure=0.0),
            rationale="Operating leverage expected to turn EBIT positive by year 4.",
        )

        custom_policy = ValuationPolicy(
            equity_risk_premium=0.047,
            marginal_tax_rate=0.26,
            moat_excess_return=0.045,
            young_lossmaker_failure_prob=0.14,
            distress_proceeds_pct=0.45,
            mega_cap_beta_blend=False,
            default_debt_maturity=4.0,
        )

        with mock.patch.object(config, "VALUATION_POLICY", custom_policy):
            actual, mocks = self._run_stubbed_value_company(
                ticker="YLG",
                company=company,
                industry=industry,
                rf=rf,
                dossier=dossier,
                params=params,
                synthesis=_sample_synthesis(),
            )

        mocks["critique"].assert_not_called()
        self.assertLess(actual["fundamentals"]["adjusted_ebit"], 0.0)
        self.assertAlmostEqual(
            actual["fundamentals"]["base_nopat"],
            actual["fundamentals"]["adjusted_ebit"],
            delta=1e-9,
        )
        # Bear & Base had probability_of_failure=None -> fallback to custom_policy.young_lossmaker_failure_prob
        for case_name in ("Bear", "Base"):
            sv = actual["valuations"][case_name]
            self.assertAlmostEqual(sv["probability_of_failure"], custom_policy.young_lossmaker_failure_prob, delta=1e-9)
            self.assertLess(sv["equity_bridge"]["failure_risk_adjustment"], 0.0)
        # Bull explicitly passed probability_of_failure=0.0 -> honored
        self.assertAlmostEqual(actual["valuations"]["Bull"]["probability_of_failure"], 0.0, delta=1e-9)

    def test_policy_mega_cap_blend_and_blind_as_of_logging(self):
        rf = 0.041
        as_of = "2024-05-01"
        company = _sample_company(
            ticker="MEGA",
            name="Mega Platform Corp",
            as_of=as_of,
            base_revenue=250e9,
            base_ebit=60e9,
            interest_expense=2.5e9,
            effective_tax_rate=0.17,
            rnd_history=[25e9, 21e9, 18e9],
            total_debt=40e9,
            cash=50e9,
            book_equity=90e9,
            shares_outstanding=1_000_000_000.0,
            current_price=700.0,
            consensus_estimates={"revenue_estimate": {"0y": {"avg": 280e9}}},
        )
        industry = _sample_industry()
        dossier = _sample_dossier()
        params = _sample_params(
            bear=_scenario(0.05, 0.05, 0.22, 5, 1.8, has_sustainable_advantage=False),
            base=_scenario(0.09, 0.09, 0.28, 4, 2.2, has_sustainable_advantage=True),
            bull=_scenario(0.13, 0.13, 0.30, 3, 2.6, has_sustainable_advantage=True),
            rationale="Network effects sustain excess terminal returns.",
        )
        mega_policy = ValuationPolicy(
            equity_risk_premium=0.045,
            marginal_tax_rate=0.25,
            moat_excess_return=0.05,
            mega_cap_beta_blend=True,
            mega_cap_threshold=500e9,
            default_debt_maturity=4.5,
        )

        stdout = io.StringIO()
        with (
            mock.patch.object(config, "VALUATION_POLICY", mega_policy),
            contextlib.redirect_stdout(stdout),
        ):
            actual, mocks = self._run_stubbed_value_company(
                ticker="MEGA",
                company=company,
                industry=industry,
                rf=rf,
                dossier=dossier,
                params=params,
                as_of=as_of,
                verbose=True,
                anonymize=True,
            )

        self.assertTrue(actual["anonymized"])
        self.assertEqual(actual["as_of"], as_of)
        mocks["fetch"].assert_called_once_with("MEGA", as_of)
        mocks["rf"].assert_called_once_with(as_of)
        mocks["dossier"].assert_called_once_with(company, as_of=as_of, anonymize=True)
        # Live-only consensus & Market Story Synthesis MUST NOT run when as_of is set
        self.assertIsNone(mocks["params"].call_args.kwargs["consensus"])
        self.assertEqual(mocks["params"].call_args.kwargs["as_of"], as_of)
        self.assertTrue(mocks["params"].call_args.kwargs["anonymize"])
        mocks["synthesis"].assert_not_called()
        self.assertNotIn("consensus_estimates", actual)
        self.assertNotIn("market_story_synthesis", actual)

        mega_snap = main.company_snapshot_from_data(company, industry, rf)
        mega_model = ValuationModel(mega_snap, mega_policy)
        self.assertAlmostEqual(
            actual["valuations"]["Base"]["levered_beta"],
            mega_model.base.cost_of_capital.levered_beta,
            delta=1e-9,
        )
        self.assertEqual(json.loads(json.dumps(actual)), actual)
        output_log = stdout.getvalue()
        self.assertIn("[BLIND/ANONYMIZED]", output_log)
        for label in ("Bear", "Base", "Bull", "Market-Implied 5Y Growth"):
            self.assertIn(label, output_log)

    def test_main_module_has_no_legacy_engine_references_and_preserves_exports(self):
        legacy_symbols = (
            "build_payload",
            "ValuationPipeline",
            "solve_implied_growth",
            "StoryClassification",
            "classify_company_story",
        )
        source = inspect.getsource(main)
        for sym in legacy_symbols:
            self.assertFalse(hasattr(main, sym), f"main should no longer expose {sym}")
            self.assertNotIn(sym, source, f"main.py should contain zero references to {sym}")
        self.assertFalse(hasattr(main, "capitalize_rnd"), "main should not re-export capitalize_rnd")

        for exported in (
            "INDUSTRY_CACHE_FILE",
            "SkipTicker",
            "_industry_stats",
            "_price_on",
            "company_snapshot_from_data",
            "fetch_company_data",
            "industry_benchmarks_from_stats",
            "load_industry_table",
            "value_company",
        ):
            self.assertTrue(hasattr(main, exported), f"main must continue exporting {exported}")

    def test_config_defaults_temperature_zero_and_flash_model(self):
        sig = inspect.signature(config.generate_structured)
        self.assertEqual(sig.parameters["temperature"].default, 0.0)
        self.assertIsNone(sig.parameters["model"].default)
        self.assertTrue(hasattr(config, "GEMINI_FLASH_MODEL"))

        mock_client = mock.MagicMock()
        mock_response = mock.MagicMock()
        mock_response.parsed = _sample_dossier()
        mock_client.models.generate_content.return_value = mock_response

        with mock.patch.object(config, "_gemini_client", return_value=mock_client):
            config.generate_structured("test prompt", main.EvidenceDossier, model=config.GEMINI_FLASH_MODEL)

        call_kwargs = mock_client.models.generate_content.call_args.kwargs
        self.assertEqual(call_kwargs["model"], config.GEMINI_FLASH_MODEL)
        self.assertEqual(call_kwargs["config"].temperature, 0.0)

    def test_r1_sec_extractor_sections_amendments_as_of_and_full_8k(self):
        company = _sample_company(ticker="ACME", name="Acme Robotics Inc", as_of="2024-05-01")

        # Build mock 10-K/A (amendment to skip) + primary 10-K
        tenk_amend = mock.MagicMock()
        tenk_amend.form = "10-K/A"
        tenk_amend.filing_date = "2024-03-15"

        tenk_primary = mock.MagicMock()
        tenk_primary.form = "10-K"
        tenk_primary.filing_date = "2024-02-20"
        tenk_obj = mock.MagicMock()
        tenk_obj.business = "Acme Robotics builds industrial automation arms in two segments."
        tenk_obj.risk_factors = "Component shortages and pricing pressure from rival RoboCorp."
        tenk_obj.management_discussion = "MD&A " + ("Revenue grew 14% due to backlog conversion. " * 60)
        tenk_primary.obj.return_value = tenk_obj

        # Build mock 10-Q/A (skip) + newer primary 10-Q (filed after 10-K, before as_of)
        tenq_amend = mock.MagicMock()
        tenq_amend.form = "10-Q/A"
        tenq_amend.filing_date = "2024-04-28"

        tenq_primary = mock.MagicMock()
        tenq_primary.form = "10-Q"
        tenq_primary.filing_date = "2024-04-25"
        tenq_obj = {"Part I, Item 2": "Q1 2024 MD&A: Backlog rose 18% sequentially."}
        tenq_primary.obj.return_value = tenq_obj

        # Build >50 8-K filings: first 50 lack Item 2.02, item 55 has Item 2.02 with >6,500 chars
        eightk_noise = []
        for idx in range(55):
            f = mock.MagicMock()
            f.filing_date = "2024-04-20"
            f.items = "5.02"
            eightk_noise.append(f)

        long_release = ("Full Q1 earnings release: revenue beat guidance. " * 160)
        self.assertGreater(len(long_release), 6500)
        eightk_target = mock.MagicMock()
        eightk_target.filing_date = "2024-04-26"
        eightk_target.items = "2.02, 9.01"
        pr = mock.MagicMock()
        pr.text.return_value = long_release
        eightk_obj = mock.MagicMock()
        eightk_obj.press_releases = [pr]
        eightk_target.obj.return_value = eightk_obj
        eightk_list = eightk_noise + [eightk_target]

        mock_edgar_co = mock.MagicMock()
        recorded_calls = []

        def fake_get_filings(form=None, **kwargs):
            recorded_calls.append((form, kwargs))
            if form == "10-K":
                return [tenk_amend, tenk_primary]
            if form == "10-Q":
                return [tenq_amend, tenq_primary]
            if form == "8-K":
                return eightk_list
            return []

        mock_edgar_co.get_filings.side_effect = fake_get_filings

        with mock.patch("edgar.Company", return_value=mock_edgar_co), mock.patch("edgar.set_identity"):
            sec = main._extract_sec_filings("ACME", company, as_of="2024-05-01", anonymize=False)

        self.assertIn("industrial automation arms", sec["item1"])
        self.assertIn("RoboCorp", sec["item1a"])
        self.assertIn("backlog conversion", sec["item7"])
        self.assertIn("Q1 2024 MD&A", sec["tenq_mda"])
        self.assertGreater(len(sec["eightk_text"]), 6500)
        self.assertEqual(sec["tenk_filed"], "2024-02-20")
        self.assertEqual(sec["tenq_filed"], "2024-04-25")
        self.assertEqual(sec["eightk_filed"], "2024-04-26")
        self.assertEqual(sec["extraction_warnings"], [])
        # Verify filing_date=":2024-05-01" and amendments=False passed to edgartools
        self.assertTrue(any(f == "10-K" and kw.get("amendments") is False and kw.get("filing_date") == ":2024-05-01" for f, kw in recorded_calls))
        self.assertTrue(any(f == "8-K" and kw.get("filing_date") == ":2024-05-01" for f, kw in recorded_calls))

        # Test independent try/except isolation: if 10-Q raises, 10-K and 8-K still succeed
        tenq_primary.obj.side_effect = RuntimeError("malformed 10-Q")
        with mock.patch("edgar.Company", return_value=mock_edgar_co), mock.patch("edgar.set_identity"):
            sec_iso = main._extract_sec_filings("ACME", company, as_of="2024-05-01", anonymize=False)
        self.assertIn("industrial automation arms", sec_iso["item1"])
        self.assertGreater(len(sec_iso["eightk_text"]), 6500)
        self.assertEqual(sec_iso["tenq_mda"], "")
        self.assertTrue(any("10-Q extraction failed" in w for w in sec_iso["extraction_warnings"]))

    def test_r1_item7_short_length_guard_warning_and_fallback(self):
        company = _sample_company(ticker="SHORT", name="Short MDA Corp")
        tenk = mock.MagicMock()
        tenk.form = "10-K"
        tenk.filing_date = "2025-02-15"

        fallback_mda = "Fallback Item 7 MD&A detailed discussion. " * 60
        self.assertGreater(len(fallback_mda), 1500)

        tenk_obj = mock.MagicMock()
        tenk_obj.business = "Core business description."
        tenk_obj.risk_factors = "Key market risks."
        tenk_obj.management_discussion = "See Item 8"
        tenk_obj.__getitem__.side_effect = lambda k: fallback_mda if k == "Item 7" else ""
        tenk.obj.return_value = tenk_obj

        mock_edgar_co = mock.MagicMock()
        mock_edgar_co.get_filings.side_effect = lambda form=None, **kw: [tenk] if form == "10-K" else []

        with (
            mock.patch("edgar.Company", return_value=mock_edgar_co),
            mock.patch("edgar.set_identity"),
            self.assertLogs(main.logger, level="WARNING") as cm,
        ):
            sec = main._extract_sec_filings("SHORT", company, as_of=None, anonymize=False)

        self.assertTrue(any("< 1,500" in msg for msg in cm.output))
        self.assertTrue(any("< 1,500" in w for w in sec["extraction_warnings"]))
        self.assertGreater(len(sec["item7"]), 1500)

        # Now test when fallback ALSO remains < 1,500 chars
        tenk_obj.__getitem__.side_effect = lambda k: "Still short"
        tenk_obj.sections = {}
        tenk.text.return_value = "No item 7 block"
        with mock.patch("edgar.Company", return_value=mock_edgar_co), mock.patch("edgar.set_identity"):
            sec2 = main._extract_sec_filings("SHORT", company, as_of=None, anonymize=False)
        self.assertTrue(any("remained < 1,500 chars after fallback" in w for w in sec2["extraction_warnings"]))

    def test_r1_anonymize_scrubs_before_flash_and_on_dossier(self):
        company = _sample_company(
            ticker="ACME",
            name="Acme Robotics Inc",
            goodwill_and_intangibles=456_789_000.0,
        )
        tenk = mock.MagicMock()
        tenk.form = "10-K"
        tenk.filing_date = "2024-02-20"
        tenk_obj = mock.MagicMock()
        tenk_obj.business = "Acme Robotics Inc (ACME) operates https://acme.example.com since 2023."
        tenk_obj.risk_factors = "In 2024, ACME faced competition."
        tenk_obj.management_discussion = "Acme Robotics grew strongly in 2023 and 2024. " * 60
        tenk.obj.return_value = tenk_obj

        mock_edgar_co = mock.MagicMock()
        mock_edgar_co.get_filings.side_effect = lambda form=None, **kw: [tenk] if form == "10-K" else []

        captured = {}

        def fake_gen(prompt, schema, temperature=0.0, retries=2, model=None):
            captured["prompt"] = prompt
            captured["model"] = model
            captured["temperature"] = temperature
            # Intentionally echo company name/ticker/year to verify defense-in-depth scrubbing
            return main.EvidenceDossier(
                revenue_segments=[main.SegmentMix(segment_name="Acme Core", revenue_share_or_amount="80% in 2024", growth_and_margin_mix="12% growth")],
                guidance_and_capex_outlook="ACME expects 10% growth in 2025.",
                one_time_charges_and_cyclicality="None in 2024.",
                goodwill_and_intangibles_share="10% of IC.",
                competitive_threats_and_moats=[],
            )

        with (
            mock.patch("edgar.Company", return_value=mock_edgar_co),
            mock.patch("edgar.set_identity"),
            mock.patch.object(main, "generate_structured", side_effect=fake_gen),
        ):
            dossier = main.extract_evidence_dossier(company, as_of="2024-05-01", anonymize=True)

        self.assertEqual(captured["model"], config.GEMINI_FLASH_MODEL)
        self.assertEqual(captured["temperature"], 0.0)
        for forbidden in ("Acme", "ACME", "https://acme.example.com", "2023", "2024", "2024-02-20", "456,789,000"):
            self.assertNotIn(forbidden, captured["prompt"])
        self.assertIn("prior period", captured["prompt"])

        dossier_json = dossier.model_dump_json()
        for forbidden in ("Acme", "ACME", "2024", "2025"):
            self.assertNotIn(forbidden, dossier_json)

    def test_r2_fetch_company_data_and_4year_historical_dna_live_vs_as_of_anonymized(self):
        # 5 annual income statement dates (2024 down to 2020)
        inc_cols = pd.to_datetime(["2024-12-31", "2023-12-31", "2022-12-31", "2021-12-31", "2020-12-31"])
        # Slightly misaligned balance sheet dates (within <= 7 days)
        bs_cols = pd.to_datetime(["2024-12-29", "2023-12-30", "2022-12-31", "2021-12-31", "2020-12-31"])

        annual_inc = pd.DataFrame(
            {
                inc_cols[0]: [1500.0, 225.0, 150.0, 15.0, 210.0, 42.0, 100.0, 100.0],
                inc_cols[1]: [1300.0, 182.0, 130.0, 14.0, 170.0, 34.0, 100.0, 100.0],
                inc_cols[2]: [1100.0, -55.0, 110.0, 12.0, -60.0, 0.0, 100.0, 100.0],
                inc_cols[3]: [950.0, 95.0, 95.0, 10.0, 85.0, 17.0, 100.0, 100.0],
                inc_cols[4]: [800.0, 80.0, 80.0, 9.0, 71.0, 14.0, 100.0, 100.0],
            },
            index=[
                "Total Revenue", "Operating Income", "Research And Development",
                "Interest Expense", "Pretax Income", "Tax Provision",
                "Diluted Average Shares", "Basic Average Shares",
            ],
        )
        annual_bs = pd.DataFrame(
            {
                bs_cols[0]: [100.0, 200.0, 150.0, 700.0, 120.0, 10.0, 5.0],
                bs_cols[1]: [100.0, 180.0, 140.0, 620.0, 110.0, 10.0, 5.0],
                bs_cols[2]: [100.0, 160.0, 120.0, 520.0, 100.0, 10.0, 5.0],
                bs_cols[3]: [100.0, 140.0, 100.0, 450.0, 80.0, 10.0, 5.0],
                bs_cols[4]: [100.0, 120.0, 90.0, 400.0, 70.0, 10.0, 5.0],
            },
            index=[
                "Ordinary Shares Number", "Total Debt",
                "Cash Cash Equivalents And Short Term Investments",
                "Stockholders Equity", "Goodwill And Other Intangible Assets",
                "Long Term Equity Investment", "Minority Interest",
            ],
        )
        annual_cf = pd.DataFrame(
            {
                inc_cols[0]: [280.0, -60.0],
                inc_cols[1]: [240.0, -52.0],
                inc_cols[2]: [40.0, -44.0],
                inc_cols[3]: [150.0, -38.0],
                inc_cols[4]: [120.0, -32.0],
            },
            index=["Operating Cash Flow", "Capital Expenditure"],
        )

        q_cols = pd.to_datetime(["2025-03-31", "2024-12-31", "2024-09-30", "2024-06-30"])
        q_inc = pd.DataFrame(
            {
                q_cols[0]: [420.0, 66.0, 42.0, 4.0, 62.0, 12.0],
                q_cols[1]: [400.0, 62.0, 40.0, 4.0, 58.0, 11.0],
                q_cols[2]: [390.0, 60.0, 39.0, 4.0, 56.0, 11.0],
                q_cols[3]: [380.0, 58.0, 38.0, 4.0, 54.0, 10.0],
            },
            index=["Total Revenue", "Operating Income", "Research And Development", "Interest Expense", "Pretax Income", "Tax Provision"],
        )
        q_cf = pd.DataFrame(
            {q_cols[0]: [-20.0], q_cols[1]: [-18.0], q_cols[2]: [-16.0], q_cols[3]: [-14.0]},
            index=["Capital Expenditure"],
        )
        q_bs = pd.DataFrame(
            {q_cols[0]: [100.0, 210.0, 160.0, 740.0, 100.0, 30.0, 10.0, 5.0]},
            index=[
                "Ordinary Shares Number", "Total Debt",
                "Cash Cash Equivalents And Short Term Investments",
                "Stockholders Equity", "Goodwill", "Other Intangible Assets",
                "Long Term Equity Investment", "Minority Interest",
            ],
        )

        mock_stock = mock.MagicMock()
        mock_stock.info = {
            "longName": "Trajectory Test Corp",
            "sector": "Industrials",
            "industry": "Machinery",
            "quoteType": "EQUITY",
            "currentPrice": 50.0,
            "longBusinessSummary": "Builds industrial sensors.",
        }
        mock_stock.income_stmt = annual_inc
        mock_stock.balance_sheet = annual_bs
        mock_stock.cashflow = annual_cf
        mock_stock.quarterly_income_stmt = q_inc
        mock_stock.quarterly_cashflow = q_cf
        mock_stock.quarterly_balance_sheet = q_bs
        mock_stock.revenue_estimate = pd.DataFrame(
            {"avg": [1700.0], "growth": [0.133], "numberOfAnalysts": [12], "yearAgoRevenue": [1500.0]},
            index=["0y"],
        )
        mock_stock.earnings_estimate = pd.DataFrame(
            {"avg": [2.1], "growth": [0.15], "numberOfAnalysts": [12], "yearAgoEps": [1.82]},
            index=["0y"],
        )

        with mock.patch("main.yf.Ticker", return_value=mock_stock):
            live_co = main.fetch_company_data("TRAJ", as_of=None)

        self.assertEqual(len(live_co["annual_history"]), 4)
        self.assertAlmostEqual(live_co["annual_prior_revenue"], 800.0)
        self.assertAlmostEqual(live_co["ttm_capex"], 68.0)  # 20+18+16+14 from q_cf
        self.assertAlmostEqual(live_co["goodwill_and_intangibles"], 130.0)
        self.assertAlmostEqual(live_co["invested_capital"], 740.0 + 210.0 - 160.0)
        self.assertAlmostEqual(live_co["organic_invested_capital"], live_co["invested_capital"] - 130.0)
        self.assertIsNotNone(live_co["consensus_estimates"])

        dna_live = main.compute_historical_dna(live_co, rnd_life=5, anonymize=False)
        self.assertEqual(dna_live["periods"], ["FY2021", "FY2022", "FY2023", "FY2024", "TTM"])
        self.assertEqual(len(dna_live["revenue"]), 5)
        self.assertAlmostEqual(dna_live["revenue_growth"][0], 950.0 / 800.0 - 1.0, delta=1e-9)
        self.assertAlmostEqual(dna_live["capex_to_revenue"][-1], 68.0 / live_co["base_revenue"], delta=1e-9)
        # FY2022 had negative EBIT (-55): verify zero-tax-shield on negative adjusted EBIT in hist_roic
        fy22_rnd_res = main.valuation_logic.capitalize_rnd(-55.0, [110.0, 95.0], 5)
        if fy22_rnd_res.adjusted_ebit < 0:
            expected_fy22_roic = fy22_rnd_res.adjusted_ebit / (560.0 + fy22_rnd_res.research_asset)
            self.assertAlmostEqual(dna_live["hist_roic"][1], expected_fy22_roic, delta=1e-9)

        # Now test point-in-time as_of + anonymize=True
        hist_stock = mock.MagicMock()
        hist_stock.info = mock_stock.info
        hist_stock.income_stmt = annual_inc
        hist_stock.balance_sheet = annual_bs
        hist_stock.cashflow = annual_cf
        hist_stock.history.return_value = pd.DataFrame({"Close": [38.0]})

        # Forbidden attributes under as_of
        type(hist_stock).revenue_estimate = mock.PropertyMock(side_effect=AssertionError("forbidden"))
        type(hist_stock).earnings_estimate = mock.PropertyMock(side_effect=AssertionError("forbidden"))

        with mock.patch("main.yf.Ticker", return_value=hist_stock):
            hist_co = main.fetch_company_data("TRAJ", as_of="2024-05-01")

        self.assertIsNone(hist_co["consensus_estimates"])
        # Cutoff 2024-05-01 - 90d = 2024-02-01 -> excludes 2024-12-31, includes 2020..2023 (4 years)
        self.assertEqual([yr["period_date"] for yr in hist_co["annual_history"]], [
            "2020-12-31", "2021-12-31", "2022-12-31", "2023-12-31",
        ])
        dna_anon = main.compute_historical_dna(hist_co, rnd_life=5, anonymize=True)
        self.assertEqual(dna_anon["periods"], ["FY-3", "FY-2", "FY-1", "FY0"])
        self.assertNotIn("TTM", dna_anon["periods"])
        prompt_dna = main._format_historical_dna_for_prompt(hist_co, dna_anon, anonymize=True)
        self.assertNotIn("1,300", prompt_dna)
        self.assertNotIn("620", prompt_dna)
        self.assertIn("Revenue scale:", prompt_dna)

    def test_r5_consensus_strictly_live_only(self):
        guarded_stock = mock.MagicMock()
        type(guarded_stock).revenue_estimate = mock.PropertyMock(side_effect=AssertionError("must not read revenue_estimate under as_of"))
        type(guarded_stock).earnings_estimate = mock.PropertyMock(side_effect=AssertionError("must not read earnings_estimate under as_of"))

        self.assertIsNone(main.fetch_consensus_estimates(guarded_stock, as_of="2024-05-01"))

        live_stock = mock.MagicMock()
        live_stock.revenue_estimate = pd.DataFrame(
            {
                "avg": [2200.0, float("nan")],
                "low": [2100.0, 2300.0],
                "high": [2300.0, 2600.0],
                "growth": [0.10, 0.12],
                "yearAgoRevenue": [2000.0, 2200.0],
                "numberOfAnalysts": [14, float("nan")],
            },
            index=["0y", "+1y"],
        )
        live_stock.earnings_estimate = pd.DataFrame(
            {"avg": [3.5], "yearAgoEps": [3.0], "numberOfAnalysts": [15]},
            index=["0y"],
        )
        parsed = main.fetch_consensus_estimates(live_stock, as_of=None)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["revenue_estimate"]["0y"]["num_analysts"], 14)
        self.assertAlmostEqual(parsed["revenue_estimate"]["0y"]["year_ago"], 2000.0)
        self.assertIsNone(parsed["revenue_estimate"]["+1y"]["avg"])
        self.assertIsNone(parsed["revenue_estimate"]["+1y"]["num_analysts"])
        self.assertAlmostEqual(parsed["earnings_estimate"]["0y"]["year_ago"], 3.0)
        self.assertEqual(json.loads(json.dumps(parsed)), parsed)

    def test_r3_agent2_price_blindness_moat_rubric_and_sanitize_parameters(self):
        company = _sample_company(current_price=987.65)
        company["market_cap"] = 98_765.0
        industry = _sample_industry()
        dossier = _sample_dossier()
        dna = main.compute_historical_dna(company, rnd_life=3, anonymize=False)
        consensus = {"revenue_estimate": {"0y": {"avg": 2200.0, "growth": 0.10}}}

        captured = {}

        def fake_gen(prompt, schema, temperature=0.0, retries=2, model=None):
            captured["prompt"] = prompt
            captured["temp"] = temperature
            return _sample_params()

        with mock.patch.object(main, "generate_structured", side_effect=fake_gen):
            main.get_valuation_parameters(
                company, industry, dossier, dna, 0.18, 800.0, 0.044,
                initial_wacc=0.089, consensus=consensus, as_of=None, anonymize=False,
            )

        self.assertEqual(captured["temp"], 0.0)
        self.assertNotIn("987.65", captured["prompt"])
        self.assertNotIn("98,765", captured["prompt"])
        self.assertNotIn("market_implied_growth", captured["prompt"])
        self.assertNotIn("upside_downside", captured["prompt"])
        self.assertIn("HAS_SUSTAINABLE_ADVANTAGE", captured["prompt"])
        self.assertIn("8.90%", captured["prompt"])
        self.assertIn("LIVE ANALYST CONSENSUS", captured["prompt"])

        # Under as_of, consensus is excluded even if passed
        with mock.patch.object(main, "generate_structured", side_effect=fake_gen):
            main.get_valuation_parameters(
                company, industry, dossier, dna, 0.18, 800.0, 0.044,
                initial_wacc=0.089, consensus=consensus, as_of="2024-05-01", anonymize=True,
            )
        self.assertNotIn("LIVE ANALYST CONSENSUS", captured["prompt"])
        self.assertNotIn("Moat Software Corp", captured["prompt"])
        self.assertNotIn("MOATCO", captured["prompt"])

        # Sanitize parameters: clamping, bear<=base<=bull, failure prob [0, 0.95], signposts <= 5
        dirty = main.ValuationParameters(
            bear_case=_scenario(0.40, 0.30, 0.90, 0, 15.0, probability_of_failure=1.2),
            base_case=_scenario(-0.80, -0.50, -0.10, 12, 0.05, probability_of_failure=-0.2),
            bull_case=_scenario(0.10, 0.10, 0.20, 5, 2.0, probability_of_failure=None),
            driver_hypotheses=_sample_params().driver_hypotheses,
            signposts=["s1 ", "", "s2", "s3", "s4", "s5", "s6"],
            rationale="test",
        )
        cleaned = main.sanitize_parameters(dirty)
        self.assertLessEqual(cleaned.bear_case.revenue_growth_next_year, cleaned.base_case.revenue_growth_next_year)
        self.assertLessEqual(cleaned.base_case.revenue_growth_next_year, cleaned.bull_case.revenue_growth_next_year)
        self.assertEqual(cleaned.bear_case.target_operating_margin, 0.01)
        self.assertEqual(cleaned.bull_case.target_operating_margin, 0.70)
        self.assertEqual(cleaned.bear_case.year_of_convergence, 1)
        self.assertEqual(cleaned.base_case.year_of_convergence, 10)
        self.assertEqual(cleaned.bear_case.sales_to_capital_ratio, 0.2)
        self.assertEqual(cleaned.bull_case.sales_to_capital_ratio, 10.0)
        self.assertEqual(cleaned.bear_case.probability_of_failure, 0.95)
        self.assertEqual(cleaned.base_case.probability_of_failure, 0.0)
        self.assertIsNone(cleaned.bull_case.probability_of_failure)
        self.assertEqual(cleaned.signposts, ["s1", "s2", "s3", "s4", "s5"])

    def test_r4_3p_critique_zero_calls_when_clean_and_one_revision_cap_when_flagged(self):
        rf = 0.044
        # Case 0: Clean study (all 5 checks ok) -> 0 calls to critique_and_refine_parameters
        clean_co = _sample_company(ticker="CLEAN", name="Clean Corp", book_equity=2500.0)
        industry = _sample_industry()
        dossier = _sample_dossier()
        synthesis = _sample_synthesis()
        clean_params = _sample_params(
            bear=_scenario(0.06, 0.05, 0.16, 5, 1.5, has_sustainable_advantage=False),
            base=_scenario(0.11, 0.10, 0.20, 4, 1.8, has_sustainable_advantage=True),
            bull=_scenario(0.15, 0.14, 0.25, 3, 2.2, has_sustainable_advantage=True),
        )
        res_clean, mocks0 = self._run_stubbed_value_company(
            ticker="CLEAN", company=clean_co, industry=industry, rf=rf,
            dossier=dossier, params=clean_params, synthesis=synthesis,
        )
        mocks0["critique"].assert_not_called()
        self.assertFalse(res_clean["diagnostics"]["flagged"])
        self.assertFalse(res_clean["critique_revision"]["triggered"])
        self.assertFalse(res_clean["critique_revision"]["revised"])

        company = _sample_company(ticker="FLAG", name="Flagged Giant Corp", base_revenue=60e9, base_ebit=12e9, shares_outstanding=1e9, current_price=200.0)

        # Flagged params: target margin 0.45 > p75 (0.31) + 0.08 AND base_revenue >= 50B & high growth (>6x)
        flagged_params = _sample_params(
            bear=_scenario(0.10, 0.10, 0.20, 5, 2.0),
            base=_scenario(0.28, 0.28, 0.45, 4, 2.5, has_sustainable_advantage=False),
            bull=_scenario(0.32, 0.32, 0.50, 3, 3.0, has_sustainable_advantage=True),
        )

        # Case 1: Flagged, Critic returns revision_needed=False -> called once, no re-run
        no_rev = main.CriticRefinement(
            revision_needed=False,
            critique_summary="Evidence supports elevated margin and growth.",
            revised_parameters=None,
        )
        res_no_rev, mocks1 = self._run_stubbed_value_company(
            ticker="FLAG", company=company, industry=industry, rf=rf,
            dossier=dossier, params=flagged_params, critique=no_rev, synthesis=synthesis,
        )
        mocks1["critique"].assert_called_once()
        self.assertTrue(res_no_rev["critique_revision"]["triggered"])
        self.assertFalse(res_no_rev["critique_revision"]["revised"])
        self.assertIn("margin_above_p75", res_no_rev["critique_revision"]["initial_flags"])
        self.assertEqual(
            res_no_rev["critique_revision"]["final_flags"],
            res_no_rev["critique_revision"]["initial_flags"],
        )

        # Case 2: Flagged, Critic revises to still-flagged params -> capped at EXACTLY 1 critique call
        still_flagged = _sample_params(
            bear=_scenario(0.08, 0.08, 0.18, 5, 2.0),
            base=_scenario(0.22, 0.22, 0.395, 4, 2.5, has_sustainable_advantage=False),
            bull=_scenario(0.28, 0.28, 0.44, 3, 3.0, has_sustainable_advantage=True),
        )
        with_rev = main.CriticRefinement(
            revision_needed=True,
            critique_summary="Trimmed Year 2-5 growth and target margin closer to industry p75.",
            revised_parameters=still_flagged,
        )
        res_rev, mocks2 = self._run_stubbed_value_company(
            ticker="FLAG", company=company, industry=industry, rf=rf,
            dossier=dossier, params=flagged_params, critique=with_rev, synthesis=synthesis,
        )
        mocks2["critique"].assert_called_once()
        self.assertTrue(res_rev["critique_revision"]["triggered"])
        self.assertTrue(res_rev["critique_revision"]["revised"])
        self.assertAlmostEqual(res_rev["valuations"]["Base"]["assigned_margin"], 0.395, delta=1e-6)
        self.assertTrue(res_rev["diagnostics"]["flagged"])

        # Case 3: Verify critique_and_refine_parameters prompt is price-blind and anonymizes raw dollars
        captured = {}

        def fake_critic_gen(prompt, schema, temperature=0.0, retries=2, model=None):
            captured["prompt"] = prompt
            return no_rev

        snap = main.company_snapshot_from_data(company, industry, rf)
        model = ValuationModel(snap, config.VALUATION_POLICY)
        dna_anon = main.compute_historical_dna(company, rnd_life=industry["rnd_life"], anonymize=True)
        ctx = main._build_study_context("FLAG", company, industry, flagged_params, "2024-05-01", True)
        study_anon = model.study(
            bear=main._scenario_assumptions(flagged_params.bear_case),
            base=main._scenario_assumptions(flagged_params.base_case),
            bull=main._scenario_assumptions(flagged_params.bull_case),
            context=ctx,
            include_sensitivity=False,
            include_diagnostics=True,
        )
        with mock.patch.object(main, "generate_structured", side_effect=fake_critic_gen):
            main.critique_and_refine_parameters(
                company, industry, dossier, dna_anon, flagged_params, study_anon.diagnostics,
                as_of="2024-05-01", anonymize=True,
            )
        self.assertNotIn("200.0", captured["prompt"])
        self.assertNotIn("Flagged Giant Corp", captured["prompt"])
        self.assertNotIn("FLAG", captured["prompt"])
        self.assertNotIn('"year10_revenue":', captured["prompt"])
        self.assertIn("BLIND FUNDAMENTAL TEST", captured["prompt"])

    def test_r4_market_story_synthesis_live_only_and_backtester_compatibility(self):
        rf = 0.044
        company = _sample_company(ticker="LIVECO", name="Live Co")
        industry = _sample_industry()
        dossier = _sample_dossier()
        params = _sample_params()
        synthesis = _sample_synthesis()

        captured = {}

        def fake_synth(company_arg, industry_arg, study_arg, dossier_arg, consensus=None):
            captured["mkt_g"] = study_arg.market_implied_growth
            captured["upside"] = study_arg.base.upside_downside
            return synthesis

        with (
            mock.patch.object(main, "fetch_company_data", return_value=company),
            mock.patch.object(main, "get_risk_free_rate", return_value=rf),
            mock.patch.object(main, "lookup_industry", return_value=industry),
            mock.patch.object(main, "extract_evidence_dossier", return_value=dossier),
            mock.patch.object(main, "get_valuation_parameters", return_value=params),
            mock.patch.object(
                main,
                "critique_and_refine_parameters",
                return_value=main.CriticRefinement(revision_needed=False, critique_summary="ok"),
            ),
            mock.patch.object(main, "synthesize_market_story", side_effect=fake_synth),
        ):
            live_res = main.value_company("LIVECO", as_of=None, verbose=False)

        self.assertIsNotNone(captured["mkt_g"])
        self.assertIsNotNone(captured["upside"])
        self.assertEqual(live_res["market_story_synthesis"], synthesis.model_dump())

        # Verify backtester.py output keys remain 100% compatible
        for scen in ("Bear", "Base", "Bull"):
            self.assertIn("intrinsic_value", live_res["valuations"][scen])
        self.assertIn("assigned_growth", live_res["valuations"]["Base"])
        self.assertIn("assigned_margin", live_res["valuations"]["Base"])
        self.assertIn("market_implied_growth", live_res)
        self.assertIn("industry", live_res)
        self.assertIn("base_revenue", live_res["fundamentals"])
        self.assertIn("current_adj_margin", live_res["fundamentals"])
        self.assertIn("rnd_life", live_res["fundamentals"])

    def test_fetch_company_data_operating_revenue_fallback_for_yfinance_schema(self):
        inc_cols = pd.to_datetime(["2024-12-31", "2023-12-31", "2022-12-31"])
        annual_inc = pd.DataFrame(
            {
                inc_cols[0]: [1200.0, 240.0, 60.0, 10.0, 230.0, 46.0, 100.0, 100.0],
                inc_cols[1]: [1050.0, 200.0, 52.0, 9.0, 191.0, 38.0, 100.0, 100.0],
                inc_cols[2]: [900.0, 170.0, 45.0, 8.0, 162.0, 32.0, 100.0, 100.0],
            },
            index=[
                "Operating Revenue", "Operating Income", "Research And Development",
                "Interest Expense", "Pretax Income", "Tax Provision",
                "Diluted Average Shares", "Basic Average Shares",
            ],
        )
        annual_bs = pd.DataFrame(
            {
                inc_cols[0]: [100.0, 150.0, 120.0, 500.0, 50.0],
                inc_cols[1]: [100.0, 140.0, 110.0, 450.0, 50.0],
                inc_cols[2]: [100.0, 130.0, 100.0, 400.0, 50.0],
            },
            index=[
                "Ordinary Shares Number", "Total Debt",
                "Cash Cash Equivalents And Short Term Investments",
                "Stockholders Equity", "Goodwill",
            ],
        )
        annual_cf = pd.DataFrame(
            {
                inc_cols[0]: [260.0, -50.0],
                inc_cols[1]: [220.0, -45.0],
                inc_cols[2]: [180.0, -40.0],
            },
            index=["Operating Cash Flow", "Capital Expenditure"],
        )
        q_cols = pd.to_datetime(["2025-03-31", "2024-12-31", "2024-09-30", "2024-06-30"])
        q_inc = pd.DataFrame(
            {
                q_cols[0]: [330.0, 66.0, 16.0, 2.5, 63.5, 12.7],
                q_cols[1]: [320.0, 64.0, 15.0, 2.5, 61.5, 12.3],
                q_cols[2]: [310.0, 62.0, 15.0, 2.5, 59.5, 11.9],
                q_cols[3]: [300.0, 60.0, 14.0, 2.5, 57.5, 11.5],
            },
            index=[
                "Operating Revenue", "Operating Income", "Research And Development",
                "Interest Expense", "Pretax Income", "Tax Provision",
            ],
        )
        q_cf = pd.DataFrame(
            {q_cols[0]: [-15.0], q_cols[1]: [-14.0], q_cols[2]: [-13.0], q_cols[3]: [-12.0]},
            index=["Capital Expenditure"],
        )

        mock_stock = mock.MagicMock()
        mock_stock.info = {
            "longName": "Operating Revenue Energy Corp",
            "sector": "Energy",
            "industry": "Oil & Gas Integrated",
            "quoteType": "EQUITY",
            "currentPrice": 80.0,
        }
        mock_stock.income_stmt = annual_inc
        mock_stock.balance_sheet = annual_bs
        mock_stock.cashflow = annual_cf
        mock_stock.quarterly_income_stmt = q_inc
        mock_stock.quarterly_cashflow = q_cf
        mock_stock.quarterly_balance_sheet = pd.DataFrame()
        mock_stock.revenue_estimate = pd.DataFrame()
        mock_stock.earnings_estimate = pd.DataFrame()

        with mock.patch("main.yf.Ticker", return_value=mock_stock):
            co = main.fetch_company_data("OPREV", as_of=None)

        self.assertAlmostEqual(co["base_revenue"], 330.0 + 320.0 + 310.0 + 300.0, delta=1e-9)
        self.assertEqual(len(co["annual_history"]), 3)
        self.assertAlmostEqual(co["annual_history"][-1]["revenue"], 1200.0, delta=1e-9)
        self.assertGreater(co["hist_revenue_cagr"], 0.10)
        self.assertGreater(co["fcf_margin"], 0.10)

    def test_r1_item7_full_text_regex_prefers_longest_match_over_toc(self):
        company = _sample_company(ticker="TOC", name="TOC Corp")
        tenk = mock.MagicMock()
        tenk.form = "10-K"
        tenk.filing_date = "2025-02-20"
        tenk_obj = mock.MagicMock()
        tenk_obj.business = "Business overview."
        tenk_obj.risk_factors = "Risk factors."
        tenk_obj.management_discussion = "Short"
        tenk_obj.__getitem__.side_effect = lambda k: ""
        tenk_obj.sections = {}
        body_mda = "Item 7. Management's Discussion and Analysis. " + ("Revenue and margin drivers explained in detail. " * 50) + " Item 8. Financial Statements."
        tenk.text.return_value = "Table of Contents\nItem 7 .... 42\nItem 8 .... 55\n\n" + body_mda
        tenk.obj.return_value = tenk_obj

        mock_edgar_co = mock.MagicMock()
        mock_edgar_co.get_filings.side_effect = lambda form=None, **kw: [tenk] if form == "10-K" else []

        with (
            mock.patch("edgar.Company", return_value=mock_edgar_co),
            mock.patch("edgar.set_identity"),
            self.assertLogs(main.logger, level="WARNING"),
        ):
            sec = main._extract_sec_filings("TOC", company, as_of=None, anonymize=False)

        self.assertGreater(len(sec["item7"]), 1500)
        self.assertIn("Revenue and margin drivers explained in detail.", sec["item7"])

    def test_value_company_on_stage_emits_7_ordered_stages_live_clean_and_flagged_as_of(self):
        rf = 0.044
        industry = _sample_industry()
        dossier = _sample_dossier()
        synthesis = _sample_synthesis()

        # 1. Clean live run: stages 1..5 running->done, stage 6 skipped, stage 7 running->done
        clean_co = _sample_company(ticker="STAGEOK", name="Stage Clean Corp", book_equity=2500.0)
        clean_params = _sample_params(
            bear=_scenario(0.06, 0.05, 0.16, 5, 1.5, has_sustainable_advantage=False),
            base=_scenario(0.11, 0.10, 0.20, 4, 1.8, has_sustainable_advantage=True),
            bull=_scenario(0.15, 0.14, 0.25, 3, 2.2, has_sustainable_advantage=True),
        )
        events_clean = []
        self._run_stubbed_value_company(
            ticker="STAGEOK",
            company=clean_co,
            industry=industry,
            rf=rf,
            dossier=dossier,
            params=clean_params,
            synthesis=synthesis,
            on_stage=events_clean.append,
        )
        expected_stages = [
            "fetch_financials",
            "sec_extraction",
            "evidence_dossier",
            "agent2_valuation",
            "dcf_and_3p",
            "critique_refine",
            "market_story",
        ]
        seen_order = []
        for ev in events_clean:
            self.assertEqual(ev["total"], 7)
            self.assertTrue(1 <= ev["step"] <= 7)
            self.assertTrue(ev["label"])
            self.assertIn(ev["status"], ("running", "done", "skipped"))
            if not seen_order or seen_order[-1] != ev["stage"]:
                seen_order.append(ev["stage"])
        self.assertEqual(seen_order, expected_stages)
        self.assertEqual(
            [ev["status"] for ev in events_clean if ev["stage"] == "critique_refine"],
            ["skipped"],
        )
        self.assertEqual(
            [ev["status"] for ev in events_clean if ev["stage"] == "market_story"],
            ["running", "done"],
        )

        # 2. Flagged as_of run: stage 6 running->done, stage 7 skipped
        flagged_co = _sample_company(
            ticker="STAGEFLG",
            name="Stage Flagged Corp",
            as_of="2024-05-01",
            base_revenue=60e9,
            base_ebit=12e9,
            shares_outstanding=1e9,
            current_price=200.0,
        )
        flagged_params = _sample_params(
            bear=_scenario(0.10, 0.10, 0.20, 5, 2.0),
            base=_scenario(0.28, 0.28, 0.45, 4, 2.5, has_sustainable_advantage=False),
            bull=_scenario(0.32, 0.32, 0.50, 3, 3.0, has_sustainable_advantage=True),
        )
        events_flagged = []
        self._run_stubbed_value_company(
            ticker="STAGEFLG",
            company=flagged_co,
            industry=industry,
            rf=rf,
            dossier=dossier,
            params=flagged_params,
            as_of="2024-05-01",
            anonymize=True,
            on_stage=events_flagged.append,
        )
        self.assertEqual(
            [ev["status"] for ev in events_flagged if ev["stage"] == "critique_refine"],
            ["running", "done"],
        )
        self.assertEqual(
            [ev["status"] for ev in events_flagged if ev["stage"] == "market_story"],
            ["skipped"],
        )

    def test_value_company_on_stage_callback_exception_does_not_crash_pipeline(self):
        rf = 0.044
        co = _sample_company(ticker="CBERR", name="Callback Error Corp", book_equity=2500.0)
        params = _sample_params(
            bear=_scenario(0.06, 0.05, 0.16, 5, 1.5, has_sustainable_advantage=False),
            base=_scenario(0.11, 0.10, 0.20, 4, 1.8, has_sustainable_advantage=True),
            bull=_scenario(0.15, 0.14, 0.25, 3, 2.2, has_sustainable_advantage=True),
        )

        def broken_callback(_payload):
            raise BrokenPipeError("client disconnected")

        res, _ = self._run_stubbed_value_company(
            ticker="CBERR",
            company=co,
            industry=_sample_industry(),
            rf=rf,
            dossier=_sample_dossier(),
            params=params,
            synthesis=_sample_synthesis(),
            on_stage=broken_callback,
        )
        self.assertEqual(res["ticker"], "CBERR")
        self.assertIn("monte_carlo", res)


if __name__ == "__main__":
    unittest.main()
