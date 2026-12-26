"""
Unit & integration tests for Milestone A1 (R1):
  - R1.1: Industry cache poisoning prevention, atomic writes, SHW fix, dual-class alignment
  - R1.2: Multi-segment bottom-up beta, unit/sign hygiene, dominant benchmarks, anonymization
  - R1.3: Damodaran 10-K footnote extraction, volatility/dividend yield, defensive snapshot wiring
  - Prefetch seams & use_r1_upgrades toggle in value_company / extract_evidence_dossier

Run:  $env:NO_PROXY="127.0.0.1,localhost"; .venv\\Scripts\\python.exe -m unittest tests.test_r1_extractions_and_beta -v
"""
import contextlib
import json
import logging
import math
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
import main
from tests.test_orchestrator import _sample_company, _sample_industry, _sample_params, _sample_synthesis, _scenario
from valuation_logic import CompanySnapshot, EmployeeOptions, OperatingLeases, ValuationModel


class TestR1CacheAndDualClass(unittest.TestCase):
    """R1.1: Cache poisoning prevention, atomic writes, SHW fix, and dual-class alignment."""

    def setUp(self):
        self._stack = contextlib.ExitStack()
        self.tmpdir = self._stack.enter_context(tempfile.TemporaryDirectory())
        self.cache_path = os.path.join(self.tmpdir, "industry_map_cache.json")

    def tearDown(self):
        self._stack.close()

    def test_lookup_industry_never_caches_total_market_on_llm_failure_or_excluded(self):
        company = _sample_company(ticker="FAILCO", name="Fail Lookup Corp")

        with (
            mock.patch.object(main, "INDUSTRY_CACHE_FILE", self.cache_path),
            mock.patch.object(main, "generate_structured", side_effect=RuntimeError("Vertex AI timeout")),
        ):
            res = main.lookup_industry(company)

        self.assertEqual(res["industry"], "Total Market (without financials)")
        self.assertFalse(os.path.exists(self.cache_path))

        # Pre-existing cache must also remain unmodified on failure or excluded industry return
        with open(self.cache_path, "w", encoding="utf-8") as f:
            json.dump({"CRM": "Software (System & Application)"}, f)

        excluded_resp = SimpleNamespace(industry="Total Market (without financials)")
        with (
            mock.patch.object(main, "INDUSTRY_CACHE_FILE", self.cache_path),
            mock.patch.object(main, "generate_structured", return_value=excluded_resp),
        ):
            res2 = main.lookup_industry(company)

        self.assertEqual(res2["industry"], "Total Market (without financials)")
        with open(self.cache_path, "r", encoding="utf-8") as f:
            saved = json.load(f)
        self.assertEqual(saved, {"CRM": "Software (System & Application)"})

    def test_lookup_industry_atomic_write_and_dual_class_sync(self):
        goog = _sample_company(ticker="GOOG", name="Alphabet Inc.")
        googl = _sample_company(ticker="GOOGL", name="Alphabet Inc.")

        llm_calls = []

        def fake_gen(prompt, schema, temperature=0.0):
            llm_calls.append(prompt)
            return SimpleNamespace(industry="Software (Internet)")

        with (
            mock.patch.object(main, "INDUSTRY_CACHE_FILE", self.cache_path),
            mock.patch.object(main, "generate_structured", side_effect=fake_gen),
        ):
            ind_goog = main.lookup_industry(goog)
            ind_googl = main.lookup_industry(googl)

        self.assertEqual(len(llm_calls), 1)
        self.assertEqual(ind_goog["industry"], "Software (Internet)")
        self.assertEqual(ind_googl["industry"], "Software (Internet)")
        self.assertEqual(ind_goog["unlevered_beta"], ind_googl["unlevered_beta"])

        # Temp files cleaned up and both peers persisted
        leftovers = [n for n in os.listdir(self.tmpdir) if ".tmp" in n]
        self.assertEqual(leftovers, [])
        with open(self.cache_path, "r", encoding="utf-8") as f:
            cache = json.load(f)
        self.assertEqual(cache["GOOG"], "Software (Internet)")
        self.assertEqual(cache["GOOGL"], "Software (Internet)")

        # Peer-only cache entry (e.g. BRK-B cached, lookup BRK-A) resolves without LLM call
        with open(self.cache_path, "w", encoding="utf-8") as f:
            json.dump({"BRK-B": "Diversified"}, f)
        brk_a = _sample_company(ticker="BRK-A", name="Berkshire Hathaway")
        with (
            mock.patch.object(main, "INDUSTRY_CACHE_FILE", self.cache_path),
            mock.patch.object(main, "generate_structured", side_effect=AssertionError("should hit peer cache")),
        ):
            ind_brk = main.lookup_industry(brk_a)
        self.assertEqual(ind_brk["industry"], "Diversified")
        with open(self.cache_path, "r", encoding="utf-8") as f:
            self.assertEqual(json.load(f)["BRK-A"], "Diversified")

    def test_real_industry_map_cache_has_clean_shw_and_aligned_goog_googl(self):
        real_cache_path = os.path.join(main.BASE_DIR, "industry_map_cache.json")
        with open(real_cache_path, "r", encoding="utf-8") as f:
            cache = json.load(f)

        df = main.load_industry_table()
        valid_choices = set(df.index.dropna()) - main.EXCLUDED_INDUSTRIES

        self.assertIn("SHW", cache)
        self.assertNotIn(cache["SHW"], main.EXCLUDED_INDUSTRIES)
        self.assertEqual(cache["SHW"], "Chemical (Specialty)")
        self.assertIn(cache["SHW"], valid_choices)

        for ticker, ind in cache.items():
            self.assertNotIn(ind, main.EXCLUDED_INDUSTRIES, f"Poisoned cache entry for {ticker}: {ind}")

        self.assertEqual(cache["GOOG"], "Software (Internet)")
        self.assertEqual(cache["GOOGL"], "Software (Internet)")

        with mock.patch.object(main, "generate_structured", side_effect=AssertionError("should hit real cache")):
            ind_g = main.lookup_industry(_sample_company(ticker="GOOG", name="Alphabet Inc."))
            ind_gl = main.lookup_industry(_sample_company(ticker="GOOGL", name="Alphabet Inc."))
        self.assertEqual(ind_g, ind_gl)

        snap_g = main.company_snapshot_from_data(_sample_company(ticker="GOOG"), ind_g, 0.044)
        snap_gl = main.company_snapshot_from_data(_sample_company(ticker="GOOGL"), ind_gl, 0.044)
        self.assertAlmostEqual(
            ValuationModel(snap_g, config.VALUATION_POLICY).base.cost_of_capital.wacc,
            ValuationModel(snap_gl, config.VALUATION_POLICY).base.cost_of_capital.wacc,
            delta=1e-12,
        )


class TestR1MultiSegmentBottomUpBeta(unittest.TestCase):
    """R1.2: Segment weight parsing, bottom-up beta, dominant benchmarks, and anonymization."""

    def test_extract_segment_weights_hygiene_and_unit_isolation(self):
        # 1. Decimal & percentage normalization + filtering negative / elimination / corporate offsets
        segs = [
            main.SegmentMix(segment_name="Cloud Software", revenue_share_or_amount="60%", growth_and_margin_mix="15%", revenue_share=0.60),
            main.SegmentMix(segment_name="Hardware Devices", revenue_share_or_amount="40%", growth_and_margin_mix="4%", revenue_share=40.0),
            main.SegmentMix(segment_name="Intersegment Eliminations", revenue_share_or_amount="-5%", growth_and_margin_mix="offset", revenue_share=-0.05),
            main.SegmentMix(segment_name="Corporate and Unallocated", revenue_share_or_amount="-$120M", growth_and_margin_mix="expense"),
        ]
        weights = main._extract_segment_weights(segs)
        self.assertEqual(len(weights), 2)
        self.assertEqual(weights[0][0], 0)
        self.assertEqual(weights[1][0], 1)
        self.assertAlmostEqual(weights[0][1], 0.60, delta=1e-9)
        self.assertAlmostEqual(weights[1][1], 0.40, delta=1e-9)

        # 2. Only 1 valid segment left after filtering elimination -> empty (fallback)
        one_valid = [
            main.SegmentMix(segment_name="Core Ops", revenue_share_or_amount="$1.2B", growth_and_margin_mix="10%"),
            main.SegmentMix(segment_name="Eliminations", revenue_share_or_amount="($100M)", growth_and_margin_mix="offset"),
            main.SegmentMix(segment_name="Reconciling items", revenue_share_or_amount="-$20M", growth_and_margin_mix="offset"),
        ]
        self.assertEqual(main._extract_segment_weights(one_valid), [])

        # 3. Never mix % and $ in the same sum
        mixed = [
            main.SegmentMix(segment_name="Seg A", revenue_share_or_amount="60% of sales", growth_and_margin_mix="10%"),
            main.SegmentMix(segment_name="Seg B", revenue_share_or_amount="$800 million", growth_and_margin_mix="5%"),
        ]
        self.assertEqual(main._extract_segment_weights(mixed), [])

        # 4. Reject % sums < 0.50
        under_half = [
            main.SegmentMix(segment_name="Seg A", revenue_share_or_amount="25%", growth_and_margin_mix="10%"),
            main.SegmentMix(segment_name="Seg B", revenue_share_or_amount="20%", growth_and_margin_mix="5%"),
        ]
        self.assertEqual(main._extract_segment_weights(under_half), [])

        # 5. Dollar magnitude parsing ($B, $M, billion, million)
        dollars = [
            main.SegmentMix(segment_name="Seg A", revenue_share_or_amount="$1.5B", growth_and_margin_mix="12%"),
            main.SegmentMix(segment_name="Seg B", revenue_share_or_amount="$500 million", growth_and_margin_mix="6%"),
        ]
        w_usd = main._extract_segment_weights(dollars)
        self.assertEqual(len(w_usd), 2)
        self.assertAlmostEqual(w_usd[0][1], 0.75, delta=1e-9)
        self.assertAlmostEqual(w_usd[1][1], 0.25, delta=1e-9)

    def test_map_segments_to_industry_beta_weighted_beta_dominant_benchmarks_and_anonymize(self):
        df = main.load_industry_table()
        mach_stats = main._industry_stats(df, "Machinery")
        soft_stats = main._industry_stats(df, "Software (System & Application)")

        company = _sample_company(ticker="ACME", name="Acme Industrial Corp")
        primary = main._industry_stats(df, "Electrical Equipment")
        dossier = main.EvidenceDossier(
            revenue_segments=[
                main.SegmentMix(
                    segment_name="Acme Pumps & Valves (2024)",
                    revenue_share_or_amount="60% ($1.2B)",
                    growth_and_margin_mix="Acme Machinery grew 8% in 2024.",
                    revenue_share=0.60,
                ),
                main.SegmentMix(
                    segment_name="Acme Cloud Telemetry",
                    revenue_share_or_amount="40% ($0.8B)",
                    growth_and_margin_mix="SaaS subscriptions grew 22%.",
                    revenue_share=0.40,
                ),
                main.SegmentMix(
                    segment_name="Intersegment Eliminations",
                    revenue_share_or_amount="-$50M",
                    growth_and_margin_mix="Elimination.",
                    revenue_amount=-50e6,
                ),
            ],
            guidance_and_capex_outlook="Guides 10% growth.",
            one_time_charges_and_cyclicality="Minimal.",
            goodwill_and_intangibles_share="10%.",
            competitive_threats_and_moats=[],
        )

        captured = {}

        def fake_batch(prompt, schema, temperature=0.0, model=None):
            captured["prompt"] = prompt
            captured["temp"] = temperature
            captured["model"] = model
            return schema(
                assignments=[
                    {"segment_index": 0, "damodaran_industry": "Machinery"},
                    {"segment_index": 1, "damodaran_industry": "Software (System & Application)"},
                ]
            )

        with mock.patch.object(main, "generate_structured", side_effect=fake_batch) as mock_gen:
            resolved = main.map_segments_to_industry_beta(
                company,
                primary,
                dossier,
                anonymize=True,
                use_r1_upgrades=True,
            )

        mock_gen.assert_called_once()
        self.assertEqual(captured["temp"], 0.0)
        self.assertEqual(captured["model"], config.GEMINI_FLASH_MODEL)
        for forbidden in ("Acme", "ACME", "2024"):
            self.assertNotIn(forbidden, captured["prompt"])

        expected_beta = 0.60 * mach_stats["unlevered_beta"] + 0.40 * soft_stats["unlevered_beta"]
        self.assertAlmostEqual(resolved["unlevered_beta"], expected_beta, delta=1e-9)
        # Dominant segment (60%) is Machinery -> benchmarks come from Machinery
        self.assertEqual(resolved["industry"], "Machinery")
        self.assertEqual(resolved["operating_margin"], mach_stats["operating_margin"])
        self.assertEqual(resolved["sales_to_capital"], mach_stats["sales_to_capital"])
        self.assertEqual(resolved["growth_quartiles"], mach_stats["growth_quartiles"])
        self.assertEqual(resolved["rnd_life"], mach_stats["rnd_life"])
        self.assertEqual(dossier.revenue_segments[0].damodaran_industry, "Machinery")
        self.assertEqual(dossier.revenue_segments[1].damodaran_industry, "Software (System & Application)")
        self.assertEqual(len(resolved["segment_betas"]), 2)

        # Single-segment dossier makes ZERO LLM calls and preserves primary beta
        single_dossier = main.EvidenceDossier(
            revenue_segments=[dossier.revenue_segments[0]],
            guidance_and_capex_outlook="g",
            one_time_charges_and_cyclicality="c",
            goodwill_and_intangibles_share="0%",
            competitive_threats_and_moats=[],
        )
        with mock.patch.object(main, "generate_structured", side_effect=AssertionError("no LLM call for 1 segment")):
            unchanged = main.map_segments_to_industry_beta(company, primary, single_dossier, anonymize=True)
        self.assertEqual(unchanged, primary)

        # LLM failure falls back cleanly to primary_industry
        with mock.patch.object(main, "generate_structured", side_effect=RuntimeError("offline")):
            fallback = main.map_segments_to_industry_beta(company, primary, dossier, anonymize=False)
        self.assertEqual(fallback, primary)

        # use_r1_upgrades=False bypasses mapping with zero LLM calls
        with mock.patch.object(main, "generate_structured", side_effect=AssertionError("disabled")):
            disabled = main.map_segments_to_industry_beta(
                company, primary, dossier, anonymize=False, use_r1_upgrades=False
            )
        self.assertEqual(disabled, primary)

    def test_value_company_runs_dossier_before_bottom_up_beta_and_wacc(self):
        df = main.load_industry_table()
        primary = main._industry_stats(df, "Advertising")          # beta 1.01
        soft = main._industry_stats(df, "Software (System & Application)")  # beta 1.25
        retail = main._industry_stats(df, "Retail (General)")     # beta 0.78
        company = _sample_company(ticker="MULTI", name="Multi Segment Co")
        dossier = main.EvidenceDossier(
            revenue_segments=[
                main.SegmentMix(segment_name="Retail Ops", revenue_share_or_amount="70%", growth_and_margin_mix="5%", revenue_share=0.70),
                main.SegmentMix(segment_name="Cloud Ads", revenue_share_or_amount="30%", growth_and_margin_mix="18%", revenue_share=0.30),
            ],
            guidance_and_capex_outlook="Stable.",
            one_time_charges_and_cyclicality="None.",
            goodwill_and_intangibles_share="10%.",
            competitive_threats_and_moats=[],
        )
        params = _sample_params(
            bear=_scenario(0.02, 0.02, 0.05, 5, 2.0, has_sustainable_advantage=False),
            base=_scenario(0.05, 0.05, 0.08, 4, 2.5, has_sustainable_advantage=False),
            bull=_scenario(0.08, 0.08, 0.11, 3, 3.0, has_sustainable_advantage=False),
        )
        synth = _sample_synthesis()

        def fake_gen(prompt, schema, temperature=0.0, model=None):
            return schema(
                assignments=[
                    {"segment_index": 0, "damodaran_industry": "Retail (General)"},
                    {"segment_index": 1, "damodaran_industry": "Software (System & Application)"},
                ]
            )

        with (
            mock.patch.object(main, "fetch_company_data", return_value=company),
            mock.patch.object(main, "get_risk_free_rate", return_value=0.044),
            mock.patch.object(main, "lookup_industry", return_value=primary),
            mock.patch.object(main, "extract_evidence_dossier", return_value=dossier),
            mock.patch.object(main, "generate_structured", side_effect=fake_gen),
            mock.patch.object(main, "get_valuation_parameters", return_value=params) as mock_params,
            mock.patch.object(main, "synthesize_market_story", return_value=synth),
        ):
            res_r1 = main.value_company("MULTI", verbose=False, use_r1_upgrades=True)

        expected_beta = 0.70 * retail["unlevered_beta"] + 0.30 * soft["unlevered_beta"]
        self.assertEqual(res_r1["industry"], "Retail (General)")
        self.assertAlmostEqual(res_r1["industry_anchors"]["unlevered_beta"], expected_beta, delta=1e-9)
        self.assertAlmostEqual(
            mock_params.call_args.kwargs["initial_wacc"],
            res_r1["valuations"]["Base"]["wacc"],
            delta=1e-9,
        )

        with (
            mock.patch.object(main, "fetch_company_data", return_value=company),
            mock.patch.object(main, "get_risk_free_rate", return_value=0.044),
            mock.patch.object(main, "lookup_industry", return_value=primary),
            mock.patch.object(main, "extract_evidence_dossier", return_value=dossier),
            mock.patch.object(main, "get_valuation_parameters", return_value=params),
            mock.patch.object(main, "synthesize_market_story", return_value=synth),
        ):
            res_base = main.value_company("MULTI", verbose=False, use_r1_upgrades=False)

        self.assertEqual(res_base["industry"], "Advertising")
        self.assertAlmostEqual(res_base["industry_anchors"]["unlevered_beta"], primary["unlevered_beta"], delta=1e-9)
        self.assertNotAlmostEqual(res_r1["valuations"]["Base"]["wacc"], res_base["valuations"]["Base"]["wacc"], delta=1e-4)


class TestR1FootnotesAndSnapshotWiring(unittest.TestCase):
    """R1.3: SEC footnote extraction, volatility/dividend yield, and defensive CompanySnapshot wiring."""

    def test_extract_sec_filings_footnotes_via_notes_and_item8_fallback_without_warnings(self):
        company = _sample_company(ticker="ACME", name="Acme Robotics Inc", as_of="2024-05-01")

        class FakeNote:
            def __init__(self, title, body):
                self.title = title
                self.short_name = title
                self._body = body

            def to_markdown(self, detail="standard", optimize_for_llm=True):
                return f"## {self.title}\n{self._body}"

        tenk = mock.MagicMock()
        tenk.form = "10-K"
        tenk.filing_date = "2024-02-20"
        tenk_obj = mock.MagicMock()
        tenk_obj.business = "Acme Robotics builds industrial arms."
        tenk_obj.risk_factors = "Supply risk."
        tenk_obj.management_discussion = "MD&A " + ("Strong backlog growth. " * 80)
        tenk_obj.notes = [
            FakeNote("Note 8 - Leases", "Future minimum operating lease payments ($ in millions): 2024: $120, 2025: $110; weighted-average discount rate 4.8%."),
            FakeNote("Note 10 - Debt", "Weighted-average maturity of long-term debt is 6.5 years."),
            FakeNote("Note 12 - Income Taxes", "Federal net operating loss carryforward of $450 million; $200 million held outside the United States."),
            FakeNote("Note 14 - Stock Options", "Options outstanding: 10,000,000; weighted-average exercise price $25.00; remaining contractual term 5.2 years."),
            FakeNote("Note 18 - Geographic", "Revenues by geography: United States 70%, Europe 30%."),
        ]
        tenk.obj.return_value = tenk_obj

        mock_edgar_co = mock.MagicMock()
        mock_edgar_co.get_filings.side_effect = lambda form=None, **kw: [tenk] if form == "10-K" else []

        with (
            mock.patch("edgar.Company", return_value=mock_edgar_co),
            mock.patch("edgar.set_identity"),
            self.assertLogs(main.logger, level="DEBUG") as cm,
        ):
            main.logger.debug("sentinel")
            sec = main._extract_sec_filings("ACME", company, as_of="2024-05-01", anonymize=True)

        self.assertFalse(any(r.levelno >= logging.WARNING for r in cm.records))
        self.assertLessEqual(len(sec["footnotes_text"]), 40_000)
        self.assertIn("operating lease", sec["footnotes_text"].lower())
        self.assertIn("long-term debt", sec["footnotes_text"].lower())
        self.assertIn("net operating loss", sec["footnotes_text"].lower())
        self.assertIn("options outstanding", sec["footnotes_text"].lower())
        self.assertIn("united states", sec["footnotes_text"].lower())
        self.assertNotIn("2024", sec["footnotes_text"])
        self.assertNotIn("Acme", sec["footnotes_text"])

        # Fallback to Item 8 when tenk_obj.notes is empty
        tenk_obj.notes = []
        tenk_obj.__getitem__.side_effect = lambda k: (
            "Item 8.\nNote 7 Leases: future minimum lease commitments of $50M per year.\n"
            "Note 9 Debt: maturities of debt weighted-average maturity 5 years."
            if k == "Item 8" else ""
        )
        with (
            mock.patch("edgar.Company", return_value=mock_edgar_co),
            mock.patch("edgar.set_identity"),
        ):
            sec_fb = main._extract_sec_filings("ACME", company, as_of=None, anonymize=False)
        self.assertIn("future minimum lease", sec_fb["footnotes_text"].lower())
        self.assertIn("maturities of debt", sec_fb["footnotes_text"].lower())
        self.assertEqual(sec_fb["extraction_warnings"], [])

    def test_extract_evidence_dossier_prompt_includes_footnotes_and_unit_guardrail(self):
        company = _sample_company(ticker="ACME", name="Acme Robotics Inc")
        prefetched_sec = {
            "item1": "Builds industrial robots.",
            "item1a": "",
            "item7": "Revenue rose 12%.",
            "footnotes_text": "Note 8: operating lease commitments $100M/yr.",
            "tenq_mda": "",
            "eightk_text": "",
            "summary": "",
            "tenk_filed": "2025-02-20",
            "tenq_filed": "",
            "eightk_filed": "",
            "extraction_warnings": [],
            "sources_used": ["10-K (filed 2025-02-20)"],
        }
        captured = {}

        def fake_gen(prompt, schema, temperature=0.0, model=None):
            captured["prompt"] = prompt
            return main.EvidenceDossier(
                revenue_segments=[],
                guidance_and_capex_outlook="g",
                one_time_charges_and_cyclicality="c",
                goodwill_and_intangibles_share="0%",
                competitive_threats_and_moats=[],
            )

        with mock.patch.object(main, "generate_structured", side_effect=fake_gen):
            dossier = main.extract_evidence_dossier(company, anonymize=False, prefetched_sec=prefetched_sec)

        self.assertIn("10-K ITEM 8 FINANCIAL FOOTNOTES", captured["prompt"])
        self.assertIn("UNIT NORMALIZATION & ANTI-FABRICATION RULE", captured["prompt"])
        self.assertIsNone(dossier.starting_nol_usd)
        self.assertEqual(dossier.geographic_revenue_mix, [])

    def test_fetch_company_data_volatility_dividend_yield_and_raw_shares(self):
        inc_cols = pd.to_datetime(["2024-12-31", "2023-12-31"])
        annual_inc = pd.DataFrame(
            {
                inc_cols[0]: [1000.0, 200.0, 10.0, 190.0, 38.0, 110.0, 100.0],
                inc_cols[1]: [900.0, 180.0, 9.0, 171.0, 34.0, 110.0, 100.0],
            },
            index=[
                "Total Revenue", "Operating Income", "Interest Expense",
                "Pretax Income", "Tax Provision", "Diluted Average Shares", "Basic Average Shares",
            ],
        )
        annual_bs = pd.DataFrame(
            {
                inc_cols[0]: [100.0, 200.0, 150.0, 500.0],
                inc_cols[1]: [100.0, 180.0, 120.0, 450.0],
            },
            index=[
                "Ordinary Shares Number", "Total Debt",
                "Cash Cash Equivalents And Short Term Investments", "Stockholders Equity",
            ],
        )
        annual_cf = pd.DataFrame(
            {inc_cols[0]: [220.0, -40.0], inc_cols[1]: [200.0, -35.0]},
            index=["Operating Cash Flow", "Capital Expenditure"],
        )

        # Synthetic 252 trading days with deterministic alternating +-1.5% returns
        dates = pd.date_range("2024-01-02", periods=252, freq="B")
        closes = [100.0]
        for i in range(1, 252):
            closes.append(closes[-1] * (1.015 if i % 2 == 0 else 0.985))
        price_df = pd.DataFrame({"Close": closes}, index=dates)

        mock_stock = mock.MagicMock()
        mock_stock.info = {
            "longName": "Vol Div Corp",
            "sector": "Technology",
            "industry": "Software - Application",
            "quoteType": "EQUITY",
            "currentPrice": 50.0,
            "dividendYield": 2.35,  # yfinance percent format -> 0.0235
        }
        mock_stock.income_stmt = annual_inc
        mock_stock.balance_sheet = annual_bs
        mock_stock.cashflow = annual_cf
        mock_stock.quarterly_income_stmt = pd.DataFrame()
        mock_stock.quarterly_cashflow = pd.DataFrame()
        mock_stock.quarterly_balance_sheet = pd.DataFrame()
        mock_stock.revenue_estimate = pd.DataFrame()
        mock_stock.earnings_estimate = pd.DataFrame()
        mock_stock.history.return_value = price_df

        with mock.patch("main.yf.Ticker", return_value=mock_stock):
            co = main.fetch_company_data("VDIV", as_of=None)

        self.assertEqual(co["raw_shares_outstanding"], 100.0)
        self.assertAlmostEqual(co["dilution_factor"], 1.10, delta=1e-9)
        self.assertAlmostEqual(co["shares_outstanding"], 110.0, delta=1e-9)
        self.assertAlmostEqual(co["dividend_yield"], 0.0235, delta=1e-9)
        expected_vol = float(pd.Series(closes).pct_change().dropna().std() * math.sqrt(252.0))
        self.assertAlmostEqual(co["historical_volatility"], expected_vol, delta=1e-6)
        self.assertGreater(co["historical_volatility"], 0.05)
        self.assertLess(co["historical_volatility"], 2.0)

        # trailingAnnualDividendYield takes precedence over dividendYield
        mock_stock.info["trailingAnnualDividendYield"] = 0.018
        with mock.patch("main.yf.Ticker", return_value=mock_stock):
            co2 = main.fetch_company_data("VDIV", as_of=None)
        self.assertAlmostEqual(co2["dividend_yield"], 0.018, delta=1e-9)

        # Fallback to trailingAnnualDividendRate / price
        del mock_stock.info["trailingAnnualDividendYield"]
        mock_stock.info["trailingAnnualDividendRate"] = 2.0
        with mock.patch("main.yf.Ticker", return_value=mock_stock):
            co3 = main.fetch_company_data("VDIV", as_of=None)
        self.assertAlmostEqual(co3["dividend_yield"], 2.0 / 50.0, delta=1e-9)

    def test_company_snapshot_from_data_wires_footnotes_and_guards_invalid_values(self):
        company = _sample_company(
            ticker="FOOT",
            base_revenue=2_000_000_000.0,
            base_ebit=300_000_000.0,
            total_debt=400_000_000.0,
            cash=300_000_000.0,
            book_equity=900_000_000.0,
            shares_outstanding=105_000_000.0,
            current_price=40.0,
        )
        company["raw_shares_outstanding"] = 100_000_000.0
        company["dilution_factor"] = 1.05
        company["historical_volatility"] = 0.32
        company["dividend_yield"] = 0.015

        industry = _sample_industry()
        dossier = main.EvidenceDossier(
            revenue_segments=[],
            guidance_and_capex_outlook="g",
            one_time_charges_and_cyclicality="c",
            goodwill_and_intangibles_share="0%",
            competitive_threats_and_moats=[],
            starting_nol_usd=150_000_000.0,
            debt_maturity_years=7.5,
            operating_leases=main.ExtractedLeases(
                commitments_usd=[40e6, 38e6, 35e6, 32e6, 30e6, 90e6],
                current_lease_expense_usd=42e6,
                discount_rate=0.052,
            ),
            employee_options=main.ExtractedEmployeeOptions(
                options_outstanding=6_000_000.0,
                weighted_avg_exercise_price=22.0,
                weighted_avg_remaining_term_years=4.5,
                volatility=None,  # falls back to company['historical_volatility']
            ),
            trapped_cash_usd=500_000_000.0,  # > cash (300M) -> clamped to cash
            foreign_tax_rate=0.12,
            geographic_revenue_mix=[
                main.GeographicMixItem(region_or_country="United States", revenue_share=0.60),
                main.GeographicMixItem(region_or_country="Brazil", revenue_share=0.20),
                main.GeographicMixItem(region_or_country="China", revenue_share=0.20),
            ],
        )

        snap = main.company_snapshot_from_data(company, industry, 0.045, evidence_dossier=dossier, use_r1_upgrades=True)
        self.assertEqual(snap.starting_nol, 150_000_000.0)
        self.assertEqual(snap.debt_maturity, 7.5)
        self.assertIsInstance(snap.leases, OperatingLeases)
        self.assertEqual(snap.leases.commitments, (40e6, 38e6, 35e6, 32e6, 30e6, 90e6))
        self.assertEqual(snap.leases.current_expense, 42e6)
        self.assertAlmostEqual(snap.leases.discount_rate, 0.052, delta=1e-9)
        self.assertIsInstance(snap.options, EmployeeOptions)
        self.assertEqual(snap.options.options_outstanding, 6_000_000.0)
        self.assertEqual(snap.options.strike_price, 22.0)
        self.assertEqual(snap.options.expiration_years, 4.5)
        self.assertAlmostEqual(snap.options.volatility, 0.32, delta=1e-9)
        self.assertAlmostEqual(snap.options.dividend_yield, 0.015, delta=1e-9)
        # Critical non-double-counting check: uses raw_shares_outstanding when EmployeeOptions active
        self.assertEqual(snap.shares_outstanding, 100_000_000.0)
        # Clamped trapped_cash <= cash
        self.assertEqual(snap.trapped_cash, 300_000_000.0)
        self.assertAlmostEqual(snap.foreign_tax_rate, 0.12, delta=1e-9)
        expected_spread = 0.60 * 0.0 + 0.20 * main._COUNTRY_DEFAULT_SPREADS["brazil"] + 0.20 * main._COUNTRY_DEFAULT_SPREADS["china"]
        self.assertAlmostEqual(snap.country_default_spread, expected_spread, delta=1e-9)

        model = ValuationModel(snap, config.VALUATION_POLICY)
        self.assertGreater(model.base.accounting.leases.debt_value, 0.0)
        self.assertGreater(model.base.options_value, 0.0)
        self.assertEqual(model.base.cost_of_capital.debt_maturity, 7.5)

        # use_r1_upgrades=False reverts to baseline CompanySnapshot defaults and diluted shares
        snap_off = main.company_snapshot_from_data(company, industry, 0.045, evidence_dossier=dossier, use_r1_upgrades=False)
        self.assertEqual(snap_off.shares_outstanding, 105_000_000.0)
        self.assertIsNone(snap_off.leases)
        self.assertIsNone(snap_off.options)
        self.assertEqual(snap_off.starting_nol, 0.0)
        self.assertEqual(snap_off.trapped_cash, 0.0)
        self.assertEqual(snap_off.foreign_tax_rate, 0.15)
        self.assertEqual(snap_off.country_default_spread, 0.0)
        self.assertIsNone(snap_off.debt_maturity)

        # Bad/implausible values safely rejected without raising
        bad_dossier = main.EvidenceDossier(
            revenue_segments=[],
            guidance_and_capex_outlook="g",
            one_time_charges_and_cyclicality="c",
            goodwill_and_intangibles_share="0%",
            competitive_threats_and_moats=[],
            starting_nol_usd=1e15,  # > 20 * base_revenue -> rejected
            debt_maturity_years=120.0,  # > 40 -> rejected
            operating_leases=main.ExtractedLeases(commitments_usd=[1e6] * 7),  # > 6 entries -> rejected
            employee_options=main.ExtractedEmployeeOptions(
                options_outstanding=80_000_000.0,  # > 0.5 * raw_shares -> rejected
                weighted_avg_exercise_price=10.0,
                weighted_avg_remaining_term_years=5.0,
            ),
            trapped_cash_usd=-50.0,
            foreign_tax_rate=1.5,  # > 100% -> rejected
            geographic_revenue_mix=[main.GeographicMixItem(region_or_country="Brazil", revenue_share=0.20)],  # sum < 0.50 -> 0.0
        )
        snap_bad = main.company_snapshot_from_data(company, industry, 0.045, evidence_dossier=bad_dossier, use_r1_upgrades=True)
        self.assertEqual(snap_bad.starting_nol, 0.0)
        self.assertIsNone(snap_bad.debt_maturity)
        self.assertIsNone(snap_bad.leases)
        self.assertIsNone(snap_bad.options)
        self.assertEqual(snap_bad.shares_outstanding, 105_000_000.0)
        self.assertEqual(snap_bad.trapped_cash, 0.0)
        self.assertEqual(snap_bad.foreign_tax_rate, 0.15)
        self.assertEqual(snap_bad.country_default_spread, 0.0)

    def test_lookup_country_spread_precedence_and_exclusions(self):
        self.assertAlmostEqual(
            main._lookup_country_spread("APAC ex-Japan"),
            main._COUNTRY_DEFAULT_SPREADS["apac"],
            delta=1e-12,
        )
        self.assertAlmostEqual(
            main._lookup_country_spread("APAC excluding Japan"),
            main._COUNTRY_DEFAULT_SPREADS["apac"],
            delta=1e-12,
        )
        self.assertAlmostEqual(
            main._lookup_country_spread("Western Europe"),
            main._COUNTRY_DEFAULT_SPREADS["western europe"],
            delta=1e-12,
        )
        self.assertAlmostEqual(
            main._lookup_country_spread("Emerging Asia"),
            main._COUNTRY_DEFAULT_SPREADS["emerging asia"],
            delta=1e-12,
        )

    def test_value_company_prefetch_seams_avoid_duplicate_fetches(self):
        company = _sample_company(ticker="PREF", name="Prefetch Corp", as_of="2024-05-01")
        industry = _sample_industry()
        params = _sample_params(
            bear=_scenario(0.04, 0.04, 0.12, 5, 1.8, has_sustainable_advantage=False),
            base=_scenario(0.08, 0.08, 0.18, 4, 2.0, has_sustainable_advantage=False),
            bull=_scenario(0.12, 0.12, 0.22, 3, 2.2, has_sustainable_advantage=False),
        )
        prefetched_sec = {
            "item1": "Prefetch Corp (PREF) builds workflow software in 2023.",
            "item1a": "",
            "item7": "Revenue grew 14% in 2023.",
            "footnotes_text": "United States 100%.",
            "tenq_mda": "",
            "eightk_text": "",
            "summary": "",
            "tenk_filed": "2024-02-20",
            "tenq_filed": "",
            "eightk_filed": "",
            "extraction_warnings": [],
            "sources_used": ["10-K (filed 2024-02-20)"],
        }
        captured_prompts = []

        def fake_gen(prompt, schema, temperature=0.0, model=None):
            captured_prompts.append((schema.__name__, prompt))
            if schema is main.EvidenceDossier:
                return main.EvidenceDossier(
                    revenue_segments=[main.SegmentMix(segment_name="Core", revenue_share_or_amount="100%", growth_and_margin_mix="14%")],
                    guidance_and_capex_outlook="Guides 10%.",
                    one_time_charges_and_cyclicality="None.",
                    goodwill_and_intangibles_share="10%.",
                    competitive_threats_and_moats=[],
                )
            if schema is main.ValuationParameters:
                return params
            if schema is main.CriticRefinement:
                return main.CriticRefinement(revision_needed=False, critique_summary="OK")
            raise AssertionError(f"Unexpected schema {schema}")

        with (
            mock.patch.object(main, "fetch_company_data", side_effect=AssertionError("must reuse prefetched_company")),
            mock.patch.object(main, "_extract_sec_filings", side_effect=AssertionError("must reuse prefetched_sec")),
            mock.patch.object(main, "get_risk_free_rate", return_value=0.044),
            mock.patch.object(main, "lookup_industry", return_value=industry),
            mock.patch.object(main, "generate_structured", side_effect=fake_gen),
        ):
            res = main.value_company(
                "PREF",
                as_of="2024-05-01",
                verbose=False,
                anonymize=True,
                use_r1_upgrades=True,
                prefetched_company=company,
                prefetched_sec=prefetched_sec,
            )

        self.assertEqual(res["ticker"], "PREF")
        self.assertEqual(captured_prompts[0][0], "EvidenceDossier")
        for tok in ("Prefetch", "PREF", "2023", "2024-02-20"):
            self.assertNotIn(tok, captured_prompts[0][1])


if __name__ == "__main__":
    unittest.main()
