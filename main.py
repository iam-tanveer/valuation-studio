"""
Story -> Numbers -> Value pipeline (Damodaran).

    1. fetch_company_data      : financials from yfinance (TTM / point-in-time) + 4Y annual history
    2. lookup_industry         : map to a Damodaran industry, pull its averages & quartiles
    3. extract_evidence_dossier: structured SEC 10-K (1/1A/7), newer 10-Q (Item 2), full 8-K (2.02)
    4. compute_historical_dna  : 4-year annual + TTM trajectory (growth, margins, CapEx, R&D, ROIC)
    5. get_valuation_parameters: evidence-grounded Bear / Base / Bull drivers (price-blind)
    6. ValuationModel.study    : Ginzu-style DCF + 3P diagnostics + optional 1-pass Critique/Refiner
    7. synthesize_market_story : live-only post-valuation "Our Story vs. Market's Story"

Run a single company:  .venv\\Scripts\\python.exe main.py CRM
"""
import dataclasses
import json
import logging
import math
import os
import re
import sys
import threading
from typing import Literal

import pandas as pd
import requests
import yfinance as yf
from pydantic import BaseModel, Field, create_model

import config
from config import generate_structured, get_risk_free_rate
import valuation_logic
from valuation_logic import (
    CompanySnapshot,
    EmployeeOptions,
    IndustryBenchmarks,
    NarrativeStory,
    OperatingLeases,
    ScenarioAssumptions,
    StudyContext,
    ValuationModel,
    evaluate_3p_diagnostics,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INDUSTRY_CACHE_FILE = os.path.join(BASE_DIR, "industry_map_cache.json")
DOSSIER_CACHE_FILE = os.path.join(BASE_DIR, "dossier_cache.json")
FILING_LAG_DAYS = 90   # annual reports become public ~60-90 days after fiscal year end

logger = logging.getLogger(__name__)
_CACHE_LOCK = threading.Lock()


class SkipTicker(Exception):
    """Raised when a company should not be valued with an FCFF model."""


class MissingDependencyError(RuntimeError):
    """Raised when a required runtime package (e.g. edgartools) is missing from the active Python env."""


def has_real_sec_sources(sources) -> bool:
    """Return True if `sources` contains at least one genuine SEC filing (not just a business summary)."""
    if not sources:
        return False
    for src in sources:
        s = str(src or "").strip().lower()
        if s and s != "business summary":
            return True
    return False


# ---------------------------------------------------------
# 1. DATA INGESTION & HISTORICAL DNA
# ---------------------------------------------------------
FINANCIAL_KEYWORDS = ["Bank", "Insurance", "Capital Markets", "Credit Services", "Asset Management",
                      "Mortgage", "Financial Data", "Financial Conglomerates", "Shell Companies"]


def _guardrails(ticker, info):
    sector, industry = info.get("sector") or "", info.get("industry") or ""
    if info.get("quoteType") not in (None, "EQUITY"):
        raise SkipTicker(f"Not a common stock ({info.get('quoteType')})")
    if sector == "Financial Services" or any(k in industry for k in FINANCIAL_KEYWORDS):
        raise SkipTicker(f"Financial firm ({sector} / {industry}) - needs an FCFE / excess-return model")
    if sector == "Real Estate" or "REIT" in industry:
        raise SkipTicker(f"Real estate / REIT ({industry}) - needs an FCFE / NAV model")
    fin_ccy, px_ccy = info.get("financialCurrency"), info.get("currency")
    if fin_ccy and px_ccy and fin_ccy != px_ccy:
        raise SkipTicker(f"Currency mismatch: reports in {fin_ccy}, trades in {px_ccy} (ADR ratio unknown)")


def _row(df, *keys):
    """First matching row (by any of the candidate names) as a Series, or None."""
    if df is None or df.empty:
        return None
    for k in keys:
        if k in df.index:
            return df.loc[k]
    return None


def _finite_float(val, default=None):
    if val is None or isinstance(val, bool):
        return default
    try:
        if pd.isna(val):
            return default
        num = float(val)
        return num if math.isfinite(num) else default
    except (TypeError, ValueError):
        return default


def _latest(df, *keys, default=0.0):
    s = _row(df, *keys)
    if s is None:
        return default
    s = s.dropna()
    return _finite_float(s.iloc[0], default=default) if not s.empty else default


REVENUE_KEYS = ("Total Revenue", "Operating Revenue", "Total Operating Revenue")


def _ttm(quarterly, annual, *keys):
    """Trailing-12-month sum from the 4 most recent reported quarters; falls back to the last fiscal year."""
    q = _row(quarterly, *keys)
    if q is not None:
        rev = _row(quarterly, *REVENUE_KEYS)
        if rev is not None:
            reported_cols = [c for c in quarterly.columns if pd.notna(rev.get(c))][:4]
        else:
            reported_cols = [c for c in quarterly.columns if pd.notna(q.get(c))][:4]
        vals = q[reported_cols] if len(reported_cols) == 4 else None
        if vals is not None and vals.notna().all():
            return float(vals.sum())
    return _latest(annual, *keys)


def _filter_as_of(df, cutoff):
    if df is None or df.empty:
        return df
    return df[[c for c in df.columns if pd.to_datetime(c) <= cutoff]]


def _match_col(df, col):
    """Find exact column or nearest column within <= 7 days by pd.to_datetime."""
    if df is None or df.empty:
        return None
    if col in df.columns:
        return col
    try:
        col_dt = pd.to_datetime(col)
    except Exception:
        return None
    best_col = None
    best_diff = None
    for c in df.columns:
        try:
            diff = abs((pd.to_datetime(c) - col_dt).days)
        except Exception:
            continue
        if diff <= 7 and (best_diff is None or diff < best_diff):
            best_diff = diff
            best_col = c
    return best_col


def _col_val(df, col, *keys, default=None):
    """Safely read a float value at `(key, col)` across slightly misaligned statement dates."""
    target_col = _match_col(df, col)
    if target_col is None:
        return default
    for k in keys:
        if k in df.index:
            raw = df.loc[k, target_col]
            if isinstance(raw, pd.Series):
                raw = raw.dropna().iloc[0] if not raw.dropna().empty else None
            val = _finite_float(raw, default=None)
            if val is not None:
                return val
    return default


def _price_on(stock, date):
    start = pd.to_datetime(date)
    hist = stock.history(start=start.strftime("%Y-%m-%d"),
                         end=(start + pd.Timedelta(days=7)).strftime("%Y-%m-%d"))
    if not hist.empty:
        return float(hist["Close"].iloc[0])
    hist_back = stock.history(start=(start - pd.Timedelta(days=5)).strftime("%Y-%m-%d"),
                              end=(start + pd.Timedelta(days=1)).strftime("%Y-%m-%d"))
    return float(hist_back["Close"].iloc[-1]) if not hist_back.empty else 0.0


def _parse_estimate_df(df, year_ago_col):
    """Normalize a yfinance revenue_estimate / earnings_estimate DataFrame into finite JSON-safe dicts."""
    if not isinstance(df, pd.DataFrame) or df.empty:
        return {}
    work = df.copy()
    if "period" in work.columns:
        work = work.set_index("period")
    elif (
        any(str(c).strip() in ("0q", "+1q", "0y", "+1y") for c in work.columns)
        and not any(str(idx).strip() in ("0q", "+1q", "0y", "+1y") for idx in work.index)
    ):
        work = work.T

    out = {}
    for period, row in work.iterrows():
        p_key = str(period).strip()
        if not p_key:
            continue
        num_analysts_raw = _finite_float(row.get("numberOfAnalysts"))
        if num_analysts_raw is None:
            num_analysts_raw = _finite_float(row.get("num_analysts"))
        year_ago_val = _finite_float(row.get(year_ago_col))
        if year_ago_val is None:
            year_ago_val = _finite_float(row.get("year_ago"))
        entry = {
            "avg": _finite_float(row.get("avg")),
            "low": _finite_float(row.get("low")),
            "high": _finite_float(row.get("high")),
            "growth": _finite_float(row.get("growth")),
            "year_ago": year_ago_val,
            "num_analysts": int(num_analysts_raw) if num_analysts_raw is not None else None,
        }
        if any(v is not None for v in entry.values()):
            out[p_key] = entry
    return out


def fetch_consensus_estimates(stock, as_of=None):
    """
    Fetch live-mode analyst revenue and earnings consensus estimates from yfinance.
    Strictly returns None without accessing stock.revenue_estimate / stock.earnings_estimate when as_of is set.
    """
    if as_of is not None:
        return None
    rev_df = None
    eps_df = None
    try:
        rev_df = getattr(stock, "revenue_estimate", None)
    except Exception:
        rev_df = None
    try:
        eps_df = getattr(stock, "earnings_estimate", None)
    except Exception:
        eps_df = None
    rev_est = _parse_estimate_df(rev_df, "yearAgoRevenue")
    eps_est = _parse_estimate_df(eps_df, "yearAgoEps")
    if not rev_est and not eps_est:
        return None
    return {
        "revenue_estimate": rev_est,
        "earnings_estimate": eps_est,
    }


def _extract_goodwill_from_bs(bs):
    combined = _latest(bs, "Goodwill And Other Intangible Assets", default=None)
    if combined is not None:
        return float(combined)
    gw = _latest(bs, "Goodwill", default=None)
    intang = _latest(bs, "Other Intangible Assets", default=None)
    return float((gw or 0.0) + (intang or 0.0))


def _build_annual_history(annual_inc, annual_bs, annual_cf):
    """Build up to 4 most recent chronological (oldest->newest) annual history records plus optional 5th prior revenue."""
    if annual_inc is None or annual_inc.empty:
        return [], None

    valid_cols = []
    for c in annual_inc.columns:
        rev = _col_val(annual_inc, c, *REVENUE_KEYS, default=None)
        if rev is not None and rev > 0:
            try:
                dt = pd.to_datetime(c)
            except Exception:
                dt = pd.Timestamp.min
            valid_cols.append((dt, c, rev))

    # Most recent first
    valid_cols.sort(key=lambda item: item[0], reverse=True)
    prior_revenue = float(valid_cols[4][2]) if len(valid_cols) >= 5 else None
    selected = valid_cols[:4]

    rows = []
    for dt, c, rev in reversed(selected):
        period_date = dt.strftime("%Y-%m-%d") if dt is not pd.Timestamp.min else str(c)
        ebit = _col_val(annual_inc, c, "Operating Income", "EBIT", default=None)
        rnd = _col_val(annual_inc, c, "Research And Development", default=0.0)
        rnd = float(rnd) if rnd is not None else 0.0
        capex_raw = _col_val(annual_cf, c, "Capital Expenditure", default=None)
        capex = abs(capex_raw) if capex_raw is not None else None

        bs_col = _match_col(annual_bs, c)
        if bs_col is None:
            gw_intang = None
            ic_total = None
            ic_organic = None
        else:
            gw_combined = _col_val(annual_bs, c, "Goodwill And Other Intangible Assets", default=None)
            gw_part = _col_val(annual_bs, c, "Goodwill", default=None)
            intang_part = _col_val(annual_bs, c, "Other Intangible Assets", default=None)
            if gw_combined is not None:
                gw_intang = float(gw_combined)
            elif gw_part is not None or intang_part is not None:
                gw_intang = float((gw_part or 0.0) + (intang_part or 0.0))
            else:
                gw_intang = None

            eq = _col_val(annual_bs, c, "Stockholders Equity", "Total Equity Gross Minority Interest", default=None)
            if eq is not None:
                debt = _col_val(annual_bs, c, "Total Debt", default=0.0) or 0.0
                cash_yr = _col_val(annual_bs, c, "Cash Cash Equivalents And Short Term Investments", default=None)
                if cash_yr is None:
                    c1 = _col_val(annual_bs, c, "Cash And Cash Equivalents", default=0.0) or 0.0
                    c2 = _col_val(annual_bs, c, "Other Short Term Investments", default=0.0) or 0.0
                    cash_yr = c1 + c2
                ic_total = float(eq + debt - cash_yr)
                ic_organic = float(ic_total - (gw_intang or 0.0))
            else:
                ic_total = None
                ic_organic = None

        rows.append({
            "period_date": period_date,
            "revenue": float(rev),
            "ebit": ebit,
            "rnd": rnd,
            "capex": capex,
            "goodwill_intangibles": gw_intang,
            "invested_capital_total": ic_total,
            "invested_capital_organic": ic_organic,
        })
    return rows, prior_revenue


def _compute_historical_volatility(stock, as_of=None):
    """Compute trailing 1Y annualized stock return volatility clamped to (0.05, 2.0), or None."""
    try:
        if as_of:
            end_dt = pd.to_datetime(as_of)
            start_dt = end_dt - pd.Timedelta(days=370)
            hist = stock.history(
                start=start_dt.strftime("%Y-%m-%d"),
                end=(end_dt + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
            )
        else:
            hist = stock.history(period="1y")
        if not isinstance(hist, pd.DataFrame) or hist.empty or "Close" not in hist.columns:
            return None
        if as_of and isinstance(hist.index, pd.DatetimeIndex):
            cutoff_ts = pd.to_datetime(as_of)
            idx = hist.index.tz_localize(None) if hist.index.tz is not None else hist.index
            hist = hist[idx <= cutoff_ts]
        closes = pd.to_numeric(hist["Close"], errors="coerce").dropna()
        if len(closes) < 20:
            return None
        rets = closes.pct_change().dropna()
        if len(rets) < 15:
            return None
        vol = _finite_float(rets.std() * math.sqrt(252.0))
        if vol is None or vol <= 0.0:
            return None
        return min(max(vol, 0.05), 2.0)
    except Exception:
        return None


def _compute_dividend_yield(info, price):
    """Extract decimal dividend yield in [0.0, 0.25] from yfinance info without percent-scale inflation."""
    ty = _finite_float((info or {}).get("trailingAnnualDividendYield"))
    if ty is not None and ty >= 0.0:
        raw = ty / 100.0 if ty > 1.0 else ty
        return min(max(raw, 0.0), 0.25)
    tr = _finite_float((info or {}).get("trailingAnnualDividendRate"))
    if tr is not None and tr >= 0.0 and price and price > 0.0:
        return min(max(tr / float(price), 0.0), 0.25)
    dy = _finite_float((info or {}).get("dividendYield"))
    if dy is not None and dy >= 0.0:
        raw = dy / 100.0 if dy > 0.25 else dy
        return min(max(raw, 0.0), 0.25)
    return 0.0


def _recent_ipo_annualization(q_inc, annual_inc):
    """
    For recent hyper-growth IPOs in live mode (`q_inc` has < 4 quarters so standard 4Q TTM
    cannot form), detect reported quarters strictly newer than the latest annual FY whose
    annualized revenue exceeds 1.5x the stale annual revenue.
    Returns `(post_fy_cols, scale_factor)` or `(None, None)`.
    """
    if q_inc is None or q_inc.empty or annual_inc is None or annual_inc.empty:
        return None, None
    q_rev = _row(q_inc, *REVENUE_KEYS)
    a_rev = _row(annual_inc, *REVENUE_KEYS)
    if q_rev is None or a_rev is None:
        return None, None

    reported_q_cols = [c for c in q_inc.columns if pd.notna(q_rev.get(c))]
    if len(reported_q_cols) >= 4 or not reported_q_cols:
        return None, None

    annual_valid = []
    for c in annual_inc.columns:
        v = _finite_float(a_rev.get(c))
        if v is not None and v > 0:
            try:
                annual_valid.append((pd.to_datetime(c), v))
            except Exception:
                continue
    if not annual_valid:
        return None, None
    latest_ann_dt, latest_ann_rev = max(annual_valid, key=lambda x: x[0])

    post_fy = []
    for c in reported_q_cols:
        v = _finite_float(q_rev.get(c))
        if v is None or v <= 0:
            continue
        try:
            q_dt = pd.to_datetime(c)
        except Exception:
            continue
        if q_dt > latest_ann_dt:
            post_fy.append((q_dt, c, v))
    if not post_fy:
        return None, None

    post_fy.sort(key=lambda x: x[0], reverse=True)
    post_cols = [c for _, c, _ in post_fy[:3]]
    scale = 4.0 / len(post_cols)
    ann_rev = sum(v for _, _, v in post_fy[:3]) * scale
    if ann_rev >= 1.5 * latest_ann_rev:
        return post_cols, scale
    return None, None


def _annualized_from_cols(q_df, annual_df, cols, scale, *keys):
    """Annualize a flow metric from `cols` (by `scale`) when all cols are present, else fall back to `_ttm`."""
    if cols and q_df is not None and not q_df.empty:
        q = _row(q_df, *keys)
        if q is not None:
            matched = [_match_col(q_df, c) for c in cols]
            if all(m is not None for m in matched):
                vals = [_finite_float(q.get(m)) for m in matched]
                if all(v is not None for v in vals):
                    return float(sum(vals) * scale)
    return _ttm(q_df, annual_df, *keys)


def fetch_company_data(ticker, as_of=None):
    """
    Pulls everything the valuation needs. If `as_of` (YYYY-MM-DD) is given, only uses annual
    statements that would have been public on that date (fiscal year end + FILING_LAG_DAYS).
    """
    stock = yf.Ticker(ticker)
    info = stock.info or {}
    _guardrails(ticker, info)

    annual_inc, annual_bs, annual_cf = stock.income_stmt, stock.balance_sheet, stock.cashflow
    if as_of:
        cutoff = pd.to_datetime(as_of) - pd.Timedelta(days=FILING_LAG_DAYS)
        annual_inc, annual_bs, annual_cf = (_filter_as_of(d, cutoff) for d in (annual_inc, annual_bs, annual_cf))
        q_inc, q_cf, bs = None, None, annual_bs
    else:
        q_inc = stock.quarterly_income_stmt
        q_cf = stock.quarterly_cashflow
        q_bs = stock.quarterly_balance_sheet
        bs = q_bs if (q_bs is not None and not q_bs.empty) else annual_bs

    if annual_inc is None or annual_inc.empty or _row(annual_inc, *REVENUE_KEYS) is None:
        raise SkipTicker("No income statement data")

    ipo_q_cols, ipo_q_scale = (None, None) if as_of else _recent_ipo_annualization(q_inc, annual_inc)

    revenue = _annualized_from_cols(q_inc, annual_inc, ipo_q_cols, ipo_q_scale, *REVENUE_KEYS)
    if revenue <= 0:
        raise SkipTicker("No revenue")
    ebit = _annualized_from_cols(q_inc, annual_inc, ipo_q_cols, ipo_q_scale, "Operating Income", "EBIT")
    interest = abs(_annualized_from_cols(q_inc, annual_inc, ipo_q_cols, ipo_q_scale, "Interest Expense"))
    pretax = _annualized_from_cols(q_inc, annual_inc, ipo_q_cols, ipo_q_scale, "Pretax Income")
    tax = _annualized_from_cols(q_inc, annual_inc, ipo_q_cols, ipo_q_scale, "Tax Provision")

    # R&D: current = TTM (or post-FY annualized for recent IPOs), earlier years from annual statements
    rnd_annual = _row(annual_inc, "Research And Development")
    rnd_history = []
    if rnd_annual is not None and rnd_annual.dropna().sum() > 0:
        past = [float(x) for x in rnd_annual.dropna().tolist()]
        curr_rnd = _annualized_from_cols(q_inc, annual_inc, ipo_q_cols, ipo_q_scale, "Research And Development")
        rnd_history = [curr_rnd] + (past if ipo_q_cols else past[1:])

    effective_tax = min(max(tax / pretax, 0.0), config.MARGINAL_TAX_RATE) if pretax > 0 else config.MARGINAL_TAX_RATE

    if as_of:
        price = _price_on(stock, as_of)
    else:
        price = info.get("currentPrice") or info.get("regularMarketPrice") or info.get("previousClose") or 0.0
    if not price:
        raise SkipTicker("No price")

    # Shares: balance-sheet share count covers ALL share classes (yfinance's sharesOutstanding
    # often only counts one class, e.g. GOOGL). Guard against stock splits or non-1:1 ADR ratios
    # where balance-sheet ordinary shares diverge >1.8x from live marketCap/price (e.g. GMAB, SNDK).
    bs_shares = _latest(bs, "Ordinary Shares Number", "Share Issued")
    diluted, basic = _latest(annual_inc, "Diluted Average Shares"), _latest(annual_inc, "Basic Average Shares")
    dilution = min(max(diluted / basic, 1.0), 1.15) if basic > 0 and diluted > 0 else 1.0

    raw_shares = bs_shares or info.get("impliedSharesOutstanding") or info.get("sharesOutstanding") or 0
    if not as_of:
        info_mcap = _finite_float(info.get("marketCap"))
        mkt_implied_shares = (
            (info_mcap / float(price))
            if (info_mcap is not None and info_mcap > 0 and float(price) > 0)
            else (_finite_float(info.get("impliedSharesOutstanding")) or _finite_float(info.get("sharesOutstanding")) or 0.0)
        )
        if bs_shares > 0 and mkt_implied_shares > 0:
            ratio = max(bs_shares / mkt_implied_shares, mkt_implied_shares / bs_shares)
            if ratio > 1.8:
                raw_shares = mkt_implied_shares
                dilution = 1.0

    shares = raw_shares * dilution
    if shares <= 0:
        raise SkipTicker("No share count")

    hist_vol = _compute_historical_volatility(stock, as_of=as_of)
    div_yield = _compute_dividend_yield(info, float(price))

    cash = _latest(bs, "Cash Cash Equivalents And Short Term Investments") or \
        (_latest(bs, "Cash And Cash Equivalents") + _latest(bs, "Other Short Term Investments"))
    cross_holdings = _latest(bs, "Long Term Equity Investment", "Investments And Advances")

    # Historical "DNA" for the agents (annual data)
    def _series(*keys):
        s = _row(annual_inc, *keys)
        return [float(x) for x in s.dropna().tolist()] if s is not None else []
    revs, ops = _series(*REVENUE_KEYS), _series("Operating Income", "EBIT")
    margins = [o / r for o, r in zip(ops, revs) if r > 0]
    hist_cagr = (revs[0] / revs[-1]) ** (1 / (len(revs) - 1)) - 1 if len(revs) > 1 and revs[-1] > 0 and revs[0] > 0 else 0.0
    ocf, capex = _latest(annual_cf, "Operating Cash Flow"), abs(_latest(annual_cf, "Capital Expenditure"))

    total_debt = _latest(bs, "Total Debt")
    capital_lease_obligations = _latest(bs, "Capital Lease Obligations") or (
        _latest(bs, "Long Term Capital Lease Obligation") + _latest(bs, "Current Capital Lease Obligation")
    )
    book_equity = _latest(bs, "Stockholders Equity", "Total Equity Gross Minority Interest")
    invested_capital = book_equity + total_debt - cash

    annual_history, annual_prior_revenue = _build_annual_history(annual_inc, annual_bs, annual_cf)
    ttm_capex = abs(_annualized_from_cols(q_cf, annual_cf, ipo_q_cols, ipo_q_scale, "Capital Expenditure"))
    goodwill_and_intangibles = _extract_goodwill_from_bs(bs)
    organic_invested_capital = invested_capital - goodwill_and_intangibles
    goodwill_to_ic_pct = (goodwill_and_intangibles / invested_capital) if invested_capital > 0 else None
    consensus_estimates = fetch_consensus_estimates(stock, as_of=as_of)

    return {
        "ticker": ticker,
        "name": info.get("longName") or info.get("shortName") or ticker,
        "summary": (info.get("longBusinessSummary") or "")[:1500],
        "yf_sector": info.get("sector", "Unknown"),
        "yf_industry": info.get("industry", "Unknown"),
        "as_of": as_of,
        "base_revenue": revenue,
        "base_ebit": ebit,
        "interest_expense": interest,
        "effective_tax_rate": effective_tax,
        "rnd_history": rnd_history,
        "total_debt": total_debt,
        "capital_lease_obligations": float(capital_lease_obligations),
        "cash": cash,
        "non_operating_assets": cross_holdings,
        "minority_interests": _latest(bs, "Minority Interest"),
        "book_equity": book_equity,
        "raw_shares_outstanding": float(raw_shares),
        "shares_outstanding": float(shares),
        "dilution_factor": float(dilution),
        "current_price": float(price),
        "market_cap": float(price) * shares,
        "historical_volatility": hist_vol,
        "dividend_yield": div_yield,
        "hist_revenue_cagr": hist_cagr,
        "hist_avg_margin": sum(margins) / len(margins) if margins else 0.0,
        "fcf_margin": (ocf - capex) / revs[0] if revs and revs[0] > 0 else 0.0,
        "invested_capital": invested_capital,
        "annual_history": annual_history,
        "annual_prior_revenue": annual_prior_revenue,
        "ttm_capex": ttm_capex,
        "goodwill_and_intangibles": goodwill_and_intangibles,
        "organic_invested_capital": organic_invested_capital,
        "goodwill_to_ic_pct": goodwill_to_ic_pct,
        "consensus_estimates": consensus_estimates,
        "annualized_from_recent_quarters": len(ipo_q_cols) if ipo_q_cols else 0,
    }


def compute_historical_dna(company, rnd_life=5, *, anonymize=False):
    """
    Compute the 4-year annual + live-only TTM Historical DNA trajectory dictionary.
    Uses annual-only R&D history slices for each FY and live `rnd_history` only for TTM.
    """
    annual_history = list(company.get("annual_history") or [])
    prior_rev = company.get("annual_prior_revenue")
    eff_tax = company.get("effective_tax_rate", config.MARGINAL_TAX_RATE)
    as_of = company.get("as_of")

    periods = []
    revenues = []
    revenue_growths = []
    gaap_margins = []
    rnd_adj_margins = []
    capex_to_revs = []
    rnd_to_revs = []
    organic_ics = []
    total_ics = []
    gw_shares = []
    hist_roics = []

    n_annual = len(annual_history)
    for i, yr in enumerate(annual_history):
        if anonymize:
            periods.append(f"FY{i - (n_annual - 1)}")
        else:
            pdate = str(yr.get("period_date") or "")
            periods.append(f"FY{pdate[:4]}" if len(pdate) >= 4 else f"FY{i + 1}")

        rev = float(yr["revenue"])
        revenues.append(rev)

        if i == 0:
            prev_r = yr.get("prior_revenue") if yr.get("prior_revenue") is not None else prior_rev
        else:
            prev_r = annual_history[i - 1].get("revenue")
        revenue_growths.append((rev / prev_r - 1.0) if (prev_r is not None and prev_r > 0) else None)

        ebit = yr.get("ebit")
        gaap_margins.append((ebit / rev) if (ebit is not None and rev > 0) else None)

        rnd_val = float(yr.get("rnd") or 0.0)
        rnd_to_revs.append((rnd_val / rev) if rev > 0 else None)

        capex_val = yr.get("capex")
        capex_to_revs.append((capex_val / rev) if (capex_val is not None and rev > 0) else None)

        annual_rnd_slice = [float(item.get("rnd") or 0.0) for item in annual_history[i::-1]]
        if ebit is not None:
            rnd_res = valuation_logic.capitalize_rnd(ebit, annual_rnd_slice, rnd_life)
            adj_ebit = rnd_res.adjusted_ebit
            rnd_adj_margins.append((adj_ebit / rev) if rev > 0 else None)
            nopat = adj_ebit * (1.0 - eff_tax) if adj_ebit > 0 else adj_ebit
            res_asset = rnd_res.research_asset
        else:
            rnd_adj_margins.append(None)
            nopat = None
            res_asset = 0.0

        ic_tot = yr.get("invested_capital_total")
        ic_org = yr.get("invested_capital_organic")
        gw_val = yr.get("goodwill_intangibles")
        total_ics.append(ic_tot)
        organic_ics.append(ic_org)
        gw_shares.append((gw_val / ic_tot) if (gw_val is not None and ic_tot is not None and ic_tot > 0) else None)

        if nopat is not None and ic_tot is not None and (ic_tot + res_asset) > 0:
            hist_roics.append(nopat / (ic_tot + res_asset))
        else:
            hist_roics.append(None)

    if as_of is None:
        ann_q = int(company.get("annualized_from_recent_quarters") or 0)
        periods.append(f"Ann. {ann_q}Q" if ann_q > 0 else "TTM")
        base_rev = float(company["base_revenue"])
        base_ebit = float(company["base_ebit"])
        revenues.append(base_rev)

        latest_fy_rev = annual_history[-1]["revenue"] if annual_history else None
        revenue_growths.append(
            (base_rev / latest_fy_rev - 1.0)
            if (latest_fy_rev is not None and latest_fy_rev > 0)
            else None
        )
        gaap_margins.append((base_ebit / base_rev) if base_rev > 0 else None)

        rnd_hist = list(company.get("rnd_history") or [])
        ttm_rnd = float(rnd_hist[0]) if rnd_hist else 0.0
        rnd_to_revs.append((ttm_rnd / base_rev) if base_rev > 0 else None)

        ttm_capex = company.get("ttm_capex")
        capex_to_revs.append((ttm_capex / base_rev) if (ttm_capex is not None and base_rev > 0) else None)

        rnd_res = valuation_logic.capitalize_rnd(base_ebit, rnd_hist, rnd_life)
        adj_ebit = rnd_res.adjusted_ebit
        rnd_adj_margins.append((adj_ebit / base_rev) if base_rev > 0 else None)

        ic_tot = company.get("invested_capital")
        gw_val = company.get("goodwill_and_intangibles")
        ic_org = company.get("organic_invested_capital")
        if ic_org is None and ic_tot is not None:
            ic_org = ic_tot - (gw_val or 0.0)
        gw_pct = company.get("goodwill_to_ic_pct")
        if gw_pct is None and gw_val is not None and ic_tot is not None and ic_tot > 0:
            gw_pct = gw_val / ic_tot

        total_ics.append(ic_tot)
        organic_ics.append(ic_org)
        gw_shares.append(gw_pct)

        nopat = adj_ebit * (1.0 - eff_tax) if adj_ebit > 0 else adj_ebit
        if ic_tot is not None and (ic_tot + rnd_res.research_asset) > 0:
            hist_roics.append(nopat / (ic_tot + rnd_res.research_asset))
        else:
            hist_roics.append(None)

    return {
        "periods": periods,
        "revenue": revenues,
        "revenue_growth": revenue_growths,
        "gaap_operating_margin": gaap_margins,
        "rnd_adj_operating_margin": rnd_adj_margins,
        "capex_to_revenue": capex_to_revs,
        "rnd_to_revenue": rnd_to_revs,
        "organic_invested_capital": organic_ics,
        "total_invested_capital": total_ics,
        "goodwill_share_of_ic": gw_shares,
        "hist_roic": hist_roics,
    }


def _fmt_series(vals, fmt_spec=".1%"):
    return ", ".join("n/a" if v is None else format(v, fmt_spec) for v in vals)


def _format_historical_dna_for_prompt(company, dna, *, anonymize=False):
    periods = dna.get("periods") or []
    period_str = ", ".join(periods) if periods else "n/a"
    lines = [
        f"Periods: {period_str}",
        f"- Revenue YoY growth: [{_fmt_series(dna.get('revenue_growth', []), '.1%')}]",
        f"- GAAP operating margin: [{_fmt_series(dna.get('gaap_operating_margin', []), '.1%')}]",
        f"- R&D-adjusted operating margin: [{_fmt_series(dna.get('rnd_adj_operating_margin', []), '.1%')}]",
        f"- CapEx / revenue: [{_fmt_series(dna.get('capex_to_revenue', []), '.1%')}]",
        f"- R&D / revenue: [{_fmt_series(dna.get('rnd_to_revenue', []), '.1%')}]",
        f"- Goodwill & intangibles / IC: [{_fmt_series(dna.get('goodwill_share_of_ic', []), '.1%')}]",
        f"- R&D-adjusted ROIC (zero-tax-shield on negative EBIT): [{_fmt_series(dna.get('hist_roic', []), '.1%')}]",
    ]
    org_to_tot = []
    for org, tot in zip(dna.get("organic_invested_capital", []), dna.get("total_invested_capital", [])):
        if org is not None and tot is not None and tot > 0:
            org_to_tot.append(org / tot)
        else:
            org_to_tot.append(None)
    lines.append(f"- Organic / total invested capital: [{_fmt_series(org_to_tot, '.1%')}]")
    if anonymize:
        lines.append(f"- Revenue scale: {_revenue_scale_bucket(company['base_revenue'])}")
    else:
        lines.append(f"- Revenue ($): [{_fmt_series(dna.get('revenue', []), ',.0f')}]")
        lines.append(f"- Organic invested capital ($): [{_fmt_series(dna.get('organic_invested_capital', []), ',.0f')}]")
        lines.append(f"- Total invested capital ($): [{_fmt_series(dna.get('total_invested_capital', []), ',.0f')}]")
    return "\n".join(lines)


# ---------------------------------------------------------
# 2. INDUSTRY MAPPING & AVERAGES (Damodaran's dataset)
# ---------------------------------------------------------
RND_LIFE = {
    "Advertising": 2, "Aerospace/Defense": 10, "Air Transport": 10, "Apparel": 3,
    "Auto & Truck": 10, "Auto Parts": 5, "Beverage (Alcoholic)": 3, "Beverage (Soft)": 3,
    "Broadcasting": 10, "Building Materials": 5, "Business & Consumer Services": 3,
    "Cable TV": 10, "Chemical (Basic)": 10, "Chemical (Diversified)": 10, "Chemical (Specialty)": 10,
    "Coal & Related Energy": 5, "Computer Services": 3, "Computers/Peripherals": 5,
    "Construction Supplies": 5, "Diversified": 5, "Drugs (Biotechnology)": 10,
    "Drugs (Pharmaceutical)": 10, "Education": 3, "Electrical Equipment": 10,
    "Electronics (Consumer & Office)": 5, "Electronics (General)": 5, "Engineering/Construction": 5,
    "Entertainment": 3, "Environmental & Waste Services": 5, "Farming/Agriculture": 5,
    "Food Processing": 3, "Food Wholesalers": 3, "Furn/Home Furnishings": 3,
    "Green & Renewable Energy": 5, "Healthcare Products": 5, "Healthcare Support Services": 3,
    "Heathcare Information and Technology": 3, "Homebuilding": 5, "Hospitals/Healthcare Facilities": 3,
    "Hotel/Gaming": 3, "Household Products": 3, "Information Services": 3, "Machinery": 10,
    "Metals & Mining": 5, "Office Equipment & Services": 5, "Oil/Gas (Integrated)": 5,
    "Oil/Gas (Production and Exploration)": 5, "Oil/Gas Distribution": 10, "Oilfield Svcs/Equip.": 5,
    "Packaging & Container": 5, "Paper/Forest Products": 10, "Power": 10, "Precious Metals": 5,
    "Publishing & Newspapers": 3, "Recreation": 5, "Restaurant/Dining": 2,
    "Retail (Automotive)": 2, "Retail (Building Supply)": 2, "Retail (Distributors)": 2,
    "Retail (General)": 2, "Retail (Grocery and Food)": 2, "Retail (Special Lines)": 2,
    "Rubber& Tires": 5, "Semiconductor": 5, "Semiconductor Equip": 5, "Shipbuilding & Marine": 10,
    "Shoe": 3, "Software (Entertainment)": 3, "Software (Internet)": 3,
    "Software (System & Application)": 3, "Steel": 5, "Telecom (Wireless)": 10,
    "Telecom. Equipment": 10, "Telecom. Services": 5, "Tobacco": 5, "Transportation": 5,
    "Transportation (Railroads)": 5, "Trucking": 5, "Utility (General)": 10, "Utility (Water)": 10,
}
DEFAULT_RND_LIFE = 5
EXCLUDED_INDUSTRIES = {"Total Market", "Total Market (without financials)"}


def _pct(x):
    if pd.isna(x):
        return None
    s = str(x).strip().replace(",", "")
    if s in ("NA", "#DIV/0!", ""):
        return None
    return float(s[:-1]) / 100 if s.endswith("%") else float(s)


def load_industry_table():
    df = pd.read_csv(config.INDUSTRY_CSV).set_index("Industry Name")
    if os.path.exists(config.INDUSTRY_DIST_CSV):
        dist = pd.read_csv(config.INDUSTRY_DIST_CSV).set_index("Industry Name")
        df = df.join(dist, how="left")
    return df


def _industry_stats(df, name):
    row = df.loc[name]
    g = lambda col: _pct(row[col]) if col in row else None
    return {
        "industry": name,
        "unlevered_beta": g("Unlevered Beta") or 1.0,
        "sales_to_capital": g("Sales/Capital"),
        "operating_margin": g("Pre-tax Operating Margin (Lease & R&D adjusted)"),
        "revenue_growth_5y": g("Annual Average Revenue growth - Last 5 years"),
        "cost_of_capital": g("Cost of capital"),
        "pre_tax_cost_of_debt": g("Pre-tax cost of debt"),
        "rnd_life": RND_LIFE.get(name, DEFAULT_RND_LIFE),
        "growth_quartiles": (g("Growth_Q1"), g("Growth_Median"), g("Growth_Q3")),
        "margin_quartiles": (g("Margin_Q1"), g("Margin_Median"), g("Margin_Q3")),
        "s2c_quartiles": (g("SalesToCap_Q1"), g("SalesToCap_Median"), g("SalesToCap_Q3")),
    }


DUAL_CLASS_EQUIVALENTS = (
    ("GOOG", "GOOGL"),
    ("FOX", "FOXA"),
    ("NWS", "NWSA"),
    ("UA", "UAA"),
    ("BRK-A", "BRK-B"),
    ("LEN", "LEN-B"),
    ("HEI", "HEI-A"),
    ("MKC", "MKC-V"),
    ("BF-A", "BF-B"),
)

_TICKER_TO_DUAL_CLASS_GROUP = {
    sym: grp for grp in DUAL_CLASS_EQUIVALENTS for sym in grp
}


def _canonical_ticker_group(ticker):
    norm = str(ticker or "").strip().upper()
    return _TICKER_TO_DUAL_CLASS_GROUP.get(norm, (norm,) if norm else ())


def _read_industry_cache():
    if os.path.exists(INDUSTRY_CACHE_FILE):
        try:
            with open(INDUSTRY_CACHE_FILE, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                return loaded
        except Exception:
            pass
    return {}


def _write_industry_cache_atomic(cache):
    cache_dir = os.path.dirname(os.path.abspath(INDUSTRY_CACHE_FILE)) or "."
    os.makedirs(cache_dir, exist_ok=True)
    tmp_path = f"{INDUSTRY_CACHE_FILE}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(cache, f, indent=2, sort_keys=True)
        os.replace(tmp_path, INDUSTRY_CACHE_FILE)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def lookup_industry(company):
    """Maps the company to one Damodaran industry (LLM constrained to the exact list; cached)."""
    df = load_industry_table()
    choices = [n for n in df.index.dropna() if n not in EXCLUDED_INDUSTRIES]
    key = str(company["ticker"]).strip().upper()
    group = _canonical_ticker_group(key)

    with _CACHE_LOCK:
        cache = _read_industry_cache()
        cached_name = cache.get(key)
        if cached_name not in choices:
            cached_name = next((cache.get(peer) for peer in group if cache.get(peer) in choices), None)
            if cached_name is not None:
                cache[key] = cached_name
                try:
                    _write_industry_cache_atomic(cache)
                except Exception as e:
                    logger.debug("Could not sync dual-class industry cache for %s: %s", key, e)
        if cached_name in choices:
            return _industry_stats(df, cached_name)

    IndustryChoice = create_model("IndustryChoice", industry=(Literal[tuple(choices)], ...))
    prompt = (
        f"Pick the single Damodaran industry classification that best matches this company.\n"
        f"Company: {company['name']} ({company['ticker']})\n"
        f"Yahoo sector/industry: {company['yf_sector']} / {company['yf_industry']}\n"
        f"Business description: {company['summary']}"
    )
    try:
        name = generate_structured(prompt, IndustryChoice, temperature=0.0).industry
    except Exception as e:
        print(f"  -> Industry mapping failed ({e}); using market-wide averages.")
        return _industry_stats(df, "Total Market (without financials)")

    if name not in choices:
        return _industry_stats(df, "Total Market (without financials)")

    with _CACHE_LOCK:
        latest_cache = _read_industry_cache()
        for peer in group:
            latest_cache[peer] = name
        _write_industry_cache_atomic(latest_cache)
    return _industry_stats(df, name)


# ---------------------------------------------------------
# 3. STRUCTURED SEC EVIDENCE EXTRACTOR (R1)
# ---------------------------------------------------------
def _first_filing_before(filings, as_of, predicate=lambda f: True, max_scan=40):
    for i, f in enumerate(filings):
        if i >= max_scan:
            break
        if as_of and pd.to_datetime(f.filing_date) > pd.to_datetime(as_of):
            continue
        if predicate(f):
            return f
    return None


_GENERIC_CORP_WORDS = {
    "inc", "corp", "corporation", "company", "co", "ltd", "limited", "plc", "llc", "lp",
    "group", "holdings", "holding", "international", "global", "technologies", "technology",
    "systems", "solutions", "services", "products", "industries", "industrial", "enterprises",
    "manufacturing", "medical", "healthcare", "electric", "electronics", "financial",
    "transportation", "logistics", "packaging", "chemicals", "chemical", "energy", "partners",
    "brands", "materials", "equipment", "supply", "supplies", "the", "and", "of", "america", "us",
}


def _anonymize_text(text, company):
    """
    Scrubs company name, ticker, brand tokens, URLs, and explicit calendar years (2018-2027)
    from SEC filing excerpts so the LLM cannot identify the company from memory during backtests.
    """
    if not text:
        return text
    out = re.sub(r"https?://\S+|www\.\S+", "[WEBSITE]", text, flags=re.IGNORECASE)
    raw_name = company.get("name") or ""
    if raw_name:
        out = re.sub(re.escape(raw_name), "[THE COMPANY]", out, flags=re.IGNORECASE)
    tokens = [
        t for t in re.split(r"[^A-Za-z0-9]+", raw_name)
        if len(t) >= 3 and t.lower() not in _GENERIC_CORP_WORDS
    ]
    for tok in sorted(set(tokens), key=len, reverse=True):
        out = re.sub(rf"\b{re.escape(tok)}(?:'s)?\b", "[THE COMPANY]", out, flags=re.IGNORECASE)
    ticker = company.get("ticker") or ""
    if ticker and len(ticker) >= 2:
        out = re.sub(rf"\b{re.escape(ticker)}\b", "[TICKER]", out)
    out = re.sub(r"(?<![A-Za-z0-9.])([Qq][1-4]|[Ff][Yy])20(1[89]|2[0-7])(?!\d)", r"\g<1>[YEAR]", out)
    out = re.sub(r"(?<![\d.])20(1[89]|2[0-7])(?!\d)", "[YEAR]", out)
    return out


def _revenue_scale_bucket(rev):
    if rev >= 25e9:
        return "Large-Cap (>$25B revenue, >$10B non-startup threshold)"
    if rev >= 10e9:
        return "Large-Cap ($10B-$25B revenue, >$10B non-startup threshold)"
    if rev >= 2e9:
        return "Mid-Cap ($2B-$10B revenue)"
    if rev >= 500e6:
        return "Small/Mid-Cap ($500M-$2B revenue)"
    return "Small-Cap (<$500M revenue)"


def _safe_getitem(obj, key):
    if obj is None:
        return None
    try:
        return obj[key]
    except Exception:
        return None


def _as_text(val):
    if val is None:
        return ""
    if isinstance(val, str):
        return val
    if hasattr(val, "text") and callable(val.text):
        try:
            res = val.text()
            if isinstance(res, str):
                return res
        except Exception:
            pass
    if type(val).__module__.startswith("unittest.mock"):
        return ""
    return str(val)


def _get_filings(edgar_co, form, *, amendments=None, filing_date=None):
    kwargs = {"form": form}
    if amendments is not None:
        kwargs["amendments"] = amendments
    if filing_date is not None:
        kwargs["filing_date"] = filing_date
    try:
        return edgar_co.get_filings(**kwargs)
    except TypeError:
        kwargs.pop("filing_date", None)
        try:
            return edgar_co.get_filings(**kwargs)
        except TypeError:
            return edgar_co.get_filings(form=form)


_FOOTNOTE_TOPIC_KEYWORDS = (
    (
        "leases",
        (
            "operating lease",
            "lease liabilities",
            "future minimum lease",
            "weighted-average discount rate",
            "lease cost",
            "right-of-use",
        ),
    ),
    (
        "debt",
        (
            "maturities of debt",
            "long-term debt",
            "principal payments",
            "weighted-average maturity",
            "debt maturities",
            "scheduled maturities",
        ),
    ),
    (
        "taxes_cash",
        (
            "net operating loss",
            "carryforward",
            "repatriation",
            "foreign jurisdictions",
            "undistributed foreign earnings",
            "held outside the united states",
        ),
    ),
    (
        "options",
        (
            "stock options",
            "weighted-average exercise price",
            "remaining contractual term",
            "options outstanding",
        ),
    ),
    (
        "geography",
        (
            "geographic",
            "united states",
            "americas",
            "emea",
            "asia-pacific",
            "revenues by geography",
            "net sales by region",
            "revenue by region",
        ),
    ),
)


def _is_mock_obj(val):
    return val is not None and type(val).__module__.startswith("unittest.mock")


def _extract_footnote_windows(raw_text, max_chars=40_000):
    """Extract merged keyword-centered windows across the 5 Damodaran 10-K footnote topics."""
    if not raw_text or not raw_text.strip():
        return ""
    text = raw_text
    text_lower = text.lower()
    per_topic_budget = max(max_chars // len(_FOOTNOTE_TOPIC_KEYWORDS), 4_000)

    topic_chunks = []
    seen_spans = []

    def _overlaps(start, end):
        for s0, e0 in seen_spans:
            if start < e0 and end > s0:
                return True
        return False

    for _, keywords in _FOOTNOTE_TOPIC_KEYWORDS:
        spans = []
        for kw in keywords:
            pos = 0
            hits = 0
            while hits < 3:
                idx = text_lower.find(kw, pos)
                if idx < 0:
                    break
                win_start = max(0, idx - 400)
                win_end = min(len(text), idx + 3200)
                if win_start > 0:
                    nl = text.rfind("\n", max(0, win_start - 150), win_start)
                    if nl >= 0:
                        win_start = nl + 1
                if win_end < len(text):
                    nl = text.find("\n", win_end, min(len(text), win_end + 150))
                    if nl >= 0:
                        win_end = nl
                spans.append((win_start, win_end))
                pos = idx + len(kw) + 1200
                hits += 1
        if not spans:
            continue
        spans.sort()
        merged = [spans[0]]
        for s, e in spans[1:]:
            if s <= merged[-1][1] + 200:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e))
            else:
                merged.append((s, e))

        topic_text = []
        topic_len = 0
        for s, e in merged:
            if _overlaps(s, e):
                continue
            snippet = text[s:e].strip()
            if not snippet:
                continue
            if topic_len + len(snippet) > per_topic_budget:
                rem = per_topic_budget - topic_len
                if rem > 400:
                    topic_text.append(snippet[:rem].strip())
                    seen_spans.append((s, s + rem))
                break
            topic_text.append(snippet)
            seen_spans.append((s, e))
            topic_len += len(snippet)
        if topic_text:
            topic_chunks.append("\n...\n".join(topic_text))

    combined = "\n\n".join(topic_chunks)
    return combined[:max_chars]


def _extract_tenk_footnotes(tenk, tenk_obj):
    """Extract targeted Item 8 / XBRL financial statement footnote excerpts inside independent try/except."""
    if tenk_obj is None:
        return ""

    # 1. Prefer structured XBRL Notes when available (edgar >= 5.x)
    try:
        notes_obj = getattr(tenk_obj, "notes", None)
        if notes_obj is not None and not _is_mock_obj(notes_obj):
            note_items = list(notes_obj) if hasattr(notes_obj, "__iter__") else []
            if note_items:
                per_topic_budget = 8_000
                topic_blocks = []
                used_note_ids = set()
                note_renders = []
                for idx, note in enumerate(note_items):
                    if _is_mock_obj(note):
                        continue
                    title = str(getattr(note, "title", "") or getattr(note, "short_name", "") or "")
                    rendered = ""
                    if hasattr(note, "to_markdown") and callable(note.to_markdown):
                        try:
                            rendered = note.to_markdown(detail="standard", optimize_for_llm=True) or ""
                        except TypeError:
                            rendered = note.to_markdown() or ""
                        except Exception:
                            rendered = ""
                    if not rendered:
                        rendered = _as_text(getattr(note, "text", None) or note)
                    if rendered and rendered.strip():
                        note_renders.append((idx, f"{title}\n{rendered}".lower(), rendered.strip()))

                for _, keywords in _FOOTNOTE_TOPIC_KEYWORDS:
                    matched_parts = []
                    cur_len = 0
                    for idx, hay, rendered in note_renders:
                        if idx in used_note_ids:
                            continue
                        if any(kw in hay for kw in keywords):
                            used_note_ids.add(idx)
                            if cur_len + len(rendered) > per_topic_budget:
                                rem = per_topic_budget - cur_len
                                if rem > 400:
                                    matched_parts.append(rendered[:rem])
                                break
                            matched_parts.append(rendered)
                            cur_len += len(rendered)
                    if matched_parts:
                        topic_blocks.append("\n\n".join(matched_parts))

                if topic_blocks:
                    return "\n\n".join(topic_blocks)[:40_000]
    except Exception as e:
        logger.debug("10-K XBRL notes extraction fallback: %s", e)

    # 2. Fallback to Item 8 / Part II Item 8 / full text regex
    raw_item8 = ""
    try:
        cand = _safe_getitem(tenk_obj, "Item 8")
        if cand is not None and not _is_mock_obj(cand):
            raw_item8 = _as_text(cand)
    except Exception as e:
        logger.debug("10-K Item 8 indexing failed: %s", e)

    if not raw_item8.strip():
        try:
            getter = getattr(tenk_obj, "get_item_with_part", None)
            if callable(getter) and not _is_mock_obj(getter):
                res = getter("Part II", "Item 8")
                if isinstance(res, str) and res.strip():
                    raw_item8 = res
        except Exception as e:
            logger.debug("10-K Part II Item 8 fallback failed: %s", e)

    if not raw_item8.strip():
        try:
            full_text = ""
            for src in (tenk, getattr(tenk_obj, "document", None), tenk_obj):
                if src is not None and not _is_mock_obj(src) and hasattr(src, "text") and callable(src.text):
                    res_txt = src.text()
                    if isinstance(res_txt, str) and res_txt.strip():
                        full_text = res_txt
                        break
            if full_text:
                matches = list(re.finditer(r"(?is)\bItem\s+8\b(.*?)(?:\bItem\s+9\b|\Z)", full_text))
                if matches:
                    raw_item8 = max(matches, key=lambda m: len(m.group(0))).group(0).strip()
                else:
                    raw_item8 = full_text
        except Exception as e:
            logger.debug("10-K full-text Item 8 fallback failed: %s", e)

    if not raw_item8.strip():
        logger.debug("No 10-K Item 8 footnote text available.")
        return ""
    return _extract_footnote_windows(raw_item8, max_chars=40_000)


def _extract_prospectus_sections(prospectus):
    """
    Extract (item1_summary, item1a_risks, item7_mda, footnotes_text) from an IPO prospectus
    (424B4 / S-1), preferring full `markdown()` over wide-table `text()` and skipping TOC lines.
    """
    p_text = ""
    if hasattr(prospectus, "markdown") and callable(prospectus.markdown):
        try:
            md = prospectus.markdown()
            if isinstance(md, str) and len(md.strip()) >= 1500:
                p_text = md
        except Exception:
            p_text = ""
    if len(p_text.strip()) < 1500:
        p_text = _as_text(prospectus)
    if len(p_text.strip()) < 1500:
        return "", "", "", ""

    min_body = min(12_000, len(p_text) // 10)

    def _find_section(pattern, max_chars, *, allow_early=False):
        hits = []
        for m in re.finditer(pattern, p_text, flags=re.IGNORECASE | re.MULTILINE):
            line_start = p_text.rfind("\n", 0, m.start()) + 1
            line_end = p_text.find("\n", m.end())
            if line_end == -1:
                line_end = len(p_text)
            line = p_text[line_start:line_end].strip()
            # Skip Table of Contents rows (markdown table cells or lines ending in page numbers)
            # and skip inline prose cross-references (e.g. 'See the section titled "Management's Discussion..."').
            if "|" in line or re.search(r"\s\d{1,4}\s*$", line):
                continue
            if len(line) > 160 or re.search(r"\b(?:see|titled|included|elsewhere|below|above)\b", line, re.IGNORECASE):
                continue
            prefix = p_text[max(0, m.start() - 3) : m.start()]
            if any(q in prefix for q in ('"', "“", "'")):
                continue
            hits.append(m.start())
        body_hits = [pos for pos in hits if pos >= min_body]
        chosen = body_hits[0] if body_hits else (hits[0] if (hits and allow_early) else None)
        if chosen is None:
            return ""
        return p_text[chosen : chosen + max_chars].strip()

    item1 = _find_section(
        r"(?:^|Table of Contents\s+)(?:#{1,6}\s*|\*{1,2})?\s*PROSPECTUS\s+SUMMARY\b",
        45_000,
        allow_early=True,
    ) or p_text[:45_000].strip()

    item1a = _find_section(
        r"(?:^|Table of Contents\s+)(?:#{1,6}\s*|\*{1,2})?\s*RISK\s+FACTORS(?:\*{1,2})?\s*$",
        35_000,
    )

    item7 = _find_section(
        r"(?:^|Table of Contents\s+)(?:#{1,6}\s*|\*{1,2})?\s*MANAGEMENT['’`]?S\s+DISCUSSION\s+AND\s+ANALYSIS\b",
        65_000,
    )
    if len(item7) < 1500:
        # Secondary fallback: prefer the last post-TOC standalone mention (or middle of prospectus) over early cross-refs
        mda_any = [
            m.start()
            for m in re.finditer(r"Management['’`]?s\s+Discussion\s+and\s+Analysis", p_text, flags=re.IGNORECASE)
            if m.start() >= min_body
            and not any(q in p_text[max(0, m.start() - 3) : m.start()] for q in ('"', "“", "'"))
        ]
        if mda_any:
            item7 = p_text[mda_any[0] : mda_any[0] + 65_000].strip()
        elif len(p_text) > 45_000:
            item7 = p_text[45_000:110_000].strip()

    footnotes_text = _extract_footnote_windows(p_text, max_chars=40_000)
    return item1, item1a, item7, footnotes_text


def _extract_foreign_annual_sections(filing):
    """
    Extract (item1_business, item1a_risks, item7_mda, footnotes_text) from a foreign issuer's
    Form 20-F or 40-F annual report, preferring full `markdown()` over wide-table `text()`.
    """
    raw = ""
    if hasattr(filing, "markdown") and callable(filing.markdown):
        try:
            md = filing.markdown()
            if isinstance(md, str) and len(md.strip()) >= 1500:
                raw = md
        except Exception:
            raw = ""
    if len(raw.strip()) < 1500:
        raw = _as_text(filing)
    if len(raw.strip()) < 1500:
        return "", "", "", ""

    min_body = min(12_000, len(raw) // 10)

    def _find_20f_section(pattern, max_chars, *, allow_early=False):
        hits = []
        for m in re.finditer(pattern, raw, flags=re.IGNORECASE | re.MULTILINE):
            line_start = raw.rfind("\n", 0, m.start()) + 1
            line_end = raw.find("\n", m.end())
            if line_end == -1:
                line_end = len(raw)
            line = raw[line_start:line_end].strip()
            if "|" in line or re.search(r"\s\d{1,4}\s*$", line):
                continue
            if len(line) > 180 or re.search(r"\b(?:see|refer to|described in|set forth)\b", line, re.IGNORECASE):
                continue
            hits.append(m.start())
        body_hits = [pos for pos in hits if pos >= min_body]
        chosen = body_hits[0] if body_hits else (hits[0] if (hits and allow_early) else None)
        if chosen is None:
            return ""
        return raw[chosen : chosen + max_chars].strip()

    item1 = (
        _find_20f_section(
            r"(?:^|Table of Contents\s+)(?:#{1,6}\s*|\*{1,2})?\s*(?:Item\s+4\.?\s*[-—:]?\s*)?Information\s+on\s+the\s+Company\b",
            45_000,
            allow_early=True,
        )
        or _find_20f_section(
            r"(?:^|Table of Contents\s+)(?:#{1,6}\s*|\*{1,2})?\s*Business\s+Overview\b",
            45_000,
            allow_early=True,
        )
        or raw[:45_000].strip()
    )
    item1a = _find_20f_section(
        r"(?:^|Table of Contents\s+)(?:#{1,6}\s*|\*{1,2})?\s*(?:Item\s+3\.?D\.?\s*[-—:]?\s*)?Risk\s+Factors\b",
        35_000,
    )
    item7 = (
        _find_20f_section(
            r"(?:^|Table of Contents\s+)(?:#{1,6}\s*|\*{1,2})?\s*(?:Item\s+5\.?\s*[-—:]?\s*)?Operating\s+and\s+Financial\s+Review\b",
            65_000,
        )
        or _find_20f_section(
            r"(?:^|Table of Contents\s+)(?:#{1,6}\s*|\*{1,2})?\s*Management['’`]?s\s+Discussion\s+and\s+Analysis\b",
            65_000,
        )
        or (raw[45_000:110_000].strip() if len(raw) > 45_000 else "")
    )
    footnotes_text = _extract_footnote_windows(raw, max_chars=40_000)
    return item1, item1a, item7, footnotes_text


def _extract_sec_filings(ticker, company, as_of=None, anonymize=False):
    """
    Extract structured 10-K (Items 1, 1A, 7, Item 8 footnotes), 20-F/40-F foreign annual reports,
    424B4/S-1 IPO prospectuses, newer 10-Q (Part I, Item 2), and full 8-K (Item 2.02) sections
    from SEC EDGAR with independent error isolation, Item 7 length check, as_of cutoffs, and
    pre-LLM anonymization. Fails fast with MissingDependencyError if `edgartools` is missing.
    """
    item1 = ""
    item1a = ""
    item7 = ""
    footnotes_text = ""
    tenq_mda = ""
    eightk_text = ""
    extraction_warnings = []
    sources_used = []
    tenk = None
    tenq = None
    eightk = None

    try:
        from edgar import Company, set_identity
    except ImportError as e:
        raise MissingDependencyError(
            f"Required SEC EDGAR package 'edgartools' ('edgar') is not installed in {sys.executable}. "
            "Run using the project virtual environment: .venv\\Scripts\\python.exe"
        ) from e

    edgar_co = None
    try:
        set_identity(config.SEC_IDENTITY)
        edgar_co = Company(ticker)
    except Exception as e:
        msg = f"SEC EDGAR initialization failed for {ticker}: {e}"
        logger.warning(msg)
        extraction_warnings.append(msg)

    if edgar_co is not None:
        # 1. 10-K extraction (excluding 10-K/A amendments)
        try:
            tenk_filings = _get_filings(
                edgar_co,
                "10-K",
                amendments=False,
                filing_date=(f":{as_of}" if as_of else None),
            )
            tenk = _first_filing_before(
                tenk_filings,
                as_of,
                predicate=lambda f: not str(getattr(f, "form", "10-K")).endswith("/A"),
            )
            if tenk is not None:
                tenk_obj = tenk.obj()
                item1 = _as_text(getattr(tenk_obj, "business", None) or _safe_getitem(tenk_obj, "Item 1") or "")
                item1a = _as_text(getattr(tenk_obj, "risk_factors", None) or _safe_getitem(tenk_obj, "Item 1A") or "")
                item7 = _as_text(
                    getattr(tenk_obj, "management_discussion", None)
                    or _safe_getitem(tenk_obj, "Item 7")
                    or ""
                )
                if len(item7.strip()) < 1500:
                    short_len = len(item7.strip())
                    warn_msg = (
                        f"WARNING: 10-K Item 7 MD&A for {ticker} is short "
                        f"({short_len} chars < 1,500); attempting fallback."
                    )
                    logger.warning(warn_msg)
                    print(f"  -> {warn_msg}")
                    extraction_warnings.append(warn_msg)

                    candidates = [item7] if item7.strip() else []
                    for key in ("Item 7", "7"):
                        cand = _as_text(_safe_getitem(tenk_obj, key))
                        if cand.strip():
                            candidates.append(cand)
                    sections = getattr(tenk_obj, "sections", None)
                    if isinstance(sections, dict):
                        for sk, sv in sections.items():
                            sk_l = str(sk).lower()
                            if (
                                "item_7" in sk_l
                                or "item 7" in sk_l
                                or "management_discussion" in sk_l
                                or "discussion" in sk_l
                            ) and "7a" not in sk_l:
                                cand = _as_text(sv)
                                if cand.strip():
                                    candidates.append(cand)
                    chunked = getattr(tenk_obj, "chunked_document", None)
                    if chunked is not None:
                        cand = _as_text(_safe_getitem(chunked, "Item 7"))
                        if cand.strip():
                            candidates.append(cand)
                    full_text = ""
                    for src in (tenk, getattr(tenk_obj, "document", None), tenk_obj):
                        if src is not None and hasattr(src, "text") and callable(src.text):
                            try:
                                res_txt = src.text()
                                if isinstance(res_txt, str) and res_txt:
                                    full_text = res_txt
                                    break
                            except Exception:
                                pass
                    if full_text:
                        matches = list(re.finditer(r"(?is)\bItem\s+7\b(.*?)\bItem\s+(?:7A|8)\b", full_text))
                        if matches:
                            best_match = max(matches, key=lambda m: len(m.group(0)))
                            cand = best_match.group(0).strip()
                            if cand:
                                candidates.append(cand)
                    if candidates:
                        item7 = max(candidates, key=lambda c: len(c.strip()))
                    if len(item7.strip()) < 1500:
                        extraction_warnings.append(
                            "10-K Item 7 remained < 1,500 chars after fallback; relying on 10-Q MD&A, 8-K release, and business summary."
                        )

                filed_lbl = "prior period" if anonymize else str(getattr(tenk, "filing_date", ""))
                sources_used.append(f"10-K (filed {filed_lbl})")

                try:
                    footnotes_text = _extract_tenk_footnotes(tenk, tenk_obj)
                except Exception as fn_err:
                    logger.debug("10-K footnote extraction failed for %s: %s", ticker, fn_err)
                    footnotes_text = ""
            else:
                # Fallback 1: Foreign issuer annual reports (20-F / 40-F)
                for foreign_form in ("20-F", "40-F"):
                    try:
                        f_filings = _get_filings(
                            edgar_co,
                            foreign_form,
                            amendments=False,
                            filing_date=(f":{as_of}" if as_of else None),
                        )
                        f_annual = _first_filing_before(
                            f_filings,
                            as_of,
                            predicate=lambda f: not str(getattr(f, "form", foreign_form)).endswith("/A"),
                        )
                        if f_annual is not None:
                            f_item1, f_item1a, f_item7, f_footnotes = _extract_foreign_annual_sections(f_annual)
                            if len(f_item1.strip()) + len(f_item7.strip()) >= 1500:
                                tenk = f_annual
                                item1, item1a, item7, footnotes_text = f_item1, f_item1a, f_item7, f_footnotes
                                filed_lbl = "prior period" if anonymize else str(getattr(f_annual, "filing_date", ""))
                                sources_used.append(f"{foreign_form} (filed {filed_lbl})")
                                break
                    except Exception as f_err:
                        logger.debug("%s foreign annual fallback failed for %s: %s", foreign_form, ticker, f_err)

            if tenk is None:
                # Fallback 2: Recent IPOs without an annual report yet (424B4 / S-1 prospectus)
                for ipo_form in ("424B4", "S-1"):
                    try:
                        ipo_filings = _get_filings(
                            edgar_co,
                            ipo_form,
                            amendments=False,
                            filing_date=(f":{as_of}" if as_of else None),
                        )
                        prospectus = _first_filing_before(ipo_filings, as_of)
                        if prospectus is not None:
                            p_item1, p_item1a, p_item7, p_footnotes = _extract_prospectus_sections(prospectus)
                            if len(p_item1.strip()) + len(p_item7.strip()) >= 1500:
                                tenk = prospectus
                                item1, item1a, item7, footnotes_text = p_item1, p_item1a, p_item7, p_footnotes
                                filed_lbl = "prior period" if anonymize else str(getattr(prospectus, "filing_date", ""))
                                sources_used.append(f"{ipo_form} (filed {filed_lbl})")
                                break
                    except Exception as ipo_err:
                        logger.debug("%s prospectus fallback failed for %s: %s", ipo_form, ticker, ipo_err)
        except Exception as e:
            msg = f"10-K extraction failed for {ticker}: {e}"
            logger.warning(msg)
            extraction_warnings.append(msg)

        # 2. Newer 10-Q MD&A extraction (excluding 10-Q/A amendments)
        try:
            tenq_filings = _get_filings(
                edgar_co,
                "10-Q",
                amendments=False,
                filing_date=(f":{as_of}" if as_of else None),
            )
            tenq = _first_filing_before(
                tenq_filings,
                as_of,
                predicate=lambda f: not str(getattr(f, "form", "10-Q")).endswith("/A"),
            )
            if tenq is not None and (
                tenk is None or pd.to_datetime(tenq.filing_date) > pd.to_datetime(tenk.filing_date)
            ):
                tenq_obj = tenq.obj()
                cand_q = _safe_getitem(tenq_obj, "Part I, Item 2") or _safe_getitem(tenq_obj, "Item 2") or ""
                tenq_mda = _as_text(cand_q)
                if tenq_mda.strip():
                    filed_lbl = "prior period" if anonymize else str(getattr(tenq, "filing_date", ""))
                    sources_used.append(f"10-Q (filed {filed_lbl})")
        except Exception as e:
            msg = f"10-Q extraction failed for {ticker}: {e}"
            logger.warning(msg)
            extraction_warnings.append(msg)

        # 3. Full 8-K Item 2.02 earnings release extraction (deep scan under as_of)
        try:
            eightk_filings = _get_filings(
                edgar_co,
                "8-K",
                filing_date=(f":{as_of}" if as_of else None),
            )
            eightk = _first_filing_before(
                eightk_filings,
                as_of,
                predicate=lambda f: "2.02" in str(getattr(f, "items", "")),
                max_scan=250 if as_of else 40,
            )
            if eightk is not None:
                eightk_obj = eightk.obj()
                releases = getattr(eightk_obj, "press_releases", None)
                if releases:
                    eightk_text = "\n\n".join(_as_text(r) for r in releases if _as_text(r).strip())
                elif hasattr(eightk_obj, "text") and callable(eightk_obj.text):
                    eightk_text = _as_text(eightk_obj.text())
                if eightk_text.strip():
                    filed_lbl = "prior period" if anonymize else str(getattr(eightk, "filing_date", ""))
                    sources_used.append(f"8-K Item 2.02 (filed {filed_lbl})")
        except Exception as e:
            msg = f"8-K extraction failed for {ticker}: {e}"
            logger.warning(msg)
            extraction_warnings.append(msg)

    item1 = item1[:45_000]
    item1a = item1a[:35_000]
    item7 = item7[:65_000]
    footnotes_text = footnotes_text[:40_000]
    tenq_mda = tenq_mda[:40_000]
    eightk_text = eightk_text[:65_000]
    summary = str(company.get("summary") or "")

    if anonymize:
        item1 = _anonymize_text(item1, company)
        item1a = _anonymize_text(item1a, company)
        item7 = _anonymize_text(item7, company)
        footnotes_text = _anonymize_text(footnotes_text, company)
        tenq_mda = _anonymize_text(tenq_mda, company)
        eightk_text = _anonymize_text(eightk_text, company)
        summary = _anonymize_text(summary, company)
        extraction_warnings = [_anonymize_text(w, company) for w in extraction_warnings]
        sources_used = [_anonymize_text(s, company) for s in sources_used]

    return {
        "item1": item1,
        "item1a": item1a,
        "item7": item7,
        "footnotes_text": footnotes_text,
        "tenq_mda": tenq_mda,
        "eightk_text": eightk_text,
        "summary": summary,
        "tenk_filed": "prior period" if anonymize else (str(getattr(tenk, "filing_date", "")) if tenk else ""),
        "tenq_filed": "prior period" if anonymize else (str(getattr(tenq, "filing_date", "")) if tenq and tenq_mda else ""),
        "eightk_filed": "prior period" if anonymize else (str(getattr(eightk, "filing_date", "")) if eightk and eightk_text else ""),
        "extraction_warnings": extraction_warnings,
        "sources_used": sources_used,
    }


class SegmentMix(BaseModel):
    segment_name: str = Field(description="Reported operating segment or revenue line.")
    revenue_share_or_amount: str = Field(description="Revenue dollar amount and/or % share of total revenue.")
    growth_and_margin_mix: str = Field(description="Recent growth rate, margin profile, and trend for this segment.")
    revenue_share: float | None = Field(
        default=None,
        description="Explicit numeric share of total revenue in [0.0, 1.0] if reported/derivable, else null.",
    )
    revenue_amount: float | None = Field(
        default=None,
        description="Explicit segment revenue in raw USD if reported in filing, else null.",
    )
    damodaran_industry: str | None = Field(
        default=None,
        description="Optional mapped Damodaran industry name.",
    )


class ExtractedLeases(BaseModel):
    commitments_usd: list[float] | None = Field(
        default=None,
        description="1 to 6 operating lease commitment entries [yr1, yr2, yr3, yr4, yr5, beyond_yr5] in raw USD (not millions/thousands), else null.",
    )
    current_lease_expense_usd: float | None = Field(
        default=None,
        description="Annual operating lease expense/cost in raw USD if explicitly reported, else null.",
    )
    discount_rate: float | None = Field(
        default=None,
        description="Weighted-average operating lease discount rate as a decimal (e.g. 0.045 for 4.5%), else null.",
    )


class ExtractedEmployeeOptions(BaseModel):
    options_outstanding: float | None = Field(
        default=None,
        description="Employee stock options outstanding as a raw share count (not thousands/millions), else null.",
    )
    weighted_avg_exercise_price: float | None = Field(
        default=None,
        description="Weighted-average exercise price in USD per share, else null.",
    )
    weighted_avg_remaining_term_years: float | None = Field(
        default=None,
        description="Weighted-average remaining contractual term in years (> 0), else null.",
    )
    volatility: float | None = Field(
        default=None,
        description="Explicitly disclosed stock option volatility as a decimal if reported in SBC table, else null.",
    )


class GeographicMixItem(BaseModel):
    region_or_country: str = Field(description="Country or geographic region name.")
    revenue_share: float = Field(description="Share of total revenue as a decimal in [0.0, 1.0].")


class CompetitiveThreatAndMoat(BaseModel):
    category: Literal["moat_mechanism", "competitive_threat"]
    entity_or_mechanism: str = Field(description="Named competitor/threat or specific structural moat mechanism.")
    evidence_summary: str = Field(description="How this affects pricing power, switching costs, or capital returns.")
    filing_quote: str = Field(description="Short verbatim quote copied from the SEC filing excerpts.")


class EvidenceDossier(BaseModel):
    revenue_segments: list[SegmentMix] = Field(description="Revenue segments and their growth/margin mix.")
    guidance_and_capex_outlook: str = Field(description="Explicit management revenue/margin guidance, backlog/RPO, and CapEx outlook.")
    one_time_charges_and_cyclicality: str = Field(description="One-time charges, restructuring, impairments, M&A noise, and cyclicality context.")
    goodwill_and_intangibles_share: str = Field(description="Goodwill and intangibles share of invested capital and M&A vs organic growth context.")
    competitive_threats_and_moats: list[CompetitiveThreatAndMoat] = Field(description="Named competitive threats and moat mechanisms with direct filing quotes.")
    starting_nol_usd: float | None = Field(
        default=None,
        description="Gross pre-tax federal/total NOL carryforward in raw USD if explicitly stated; null if only tax-effected DTA or absent.",
    )
    debt_maturity_years: float | None = Field(
        default=None,
        description="Explicit weighted-average debt maturity in years (or computed from explicit numeric maturity schedule), else null.",
    )
    operating_leases: ExtractedLeases | None = Field(
        default=None,
        description="ASC 842 operating lease commitment schedule and discount rate in raw USD if explicitly disclosed, else null.",
    )
    employee_options: ExtractedEmployeeOptions | None = Field(
        default=None,
        description="Employee stock options outstanding, weighted-average exercise price, and remaining term in raw shares/USD if explicitly disclosed, else null.",
    )
    trapped_cash_usd: float | None = Field(
        default=None,
        description="Cash/equivalents explicitly stated as held in foreign subsidiaries subject to repatriation taxes/restrictions, in raw USD, else null.",
    )
    foreign_tax_rate: float | None = Field(
        default=None,
        description="Explicitly reported foreign effective tax rate as a decimal in [0.0, 1.0], else null.",
    )
    geographic_revenue_mix: list[GeographicMixItem] = Field(
        default_factory=list,
        description="Geographic revenue disaggregation shares as decimals in [0.0, 1.0] when explicitly reported, else [].",
    )
    extraction_warnings: list[str] = Field(default_factory=list)
    sources_used: list[str] = Field(default_factory=list)


def _scrub_evidence_dossier(dossier, company):
    for seg in dossier.revenue_segments:
        seg.segment_name = _anonymize_text(seg.segment_name, company)
        seg.revenue_share_or_amount = _anonymize_text(seg.revenue_share_or_amount, company)
        seg.growth_and_margin_mix = _anonymize_text(seg.growth_and_margin_mix, company)
    dossier.guidance_and_capex_outlook = _anonymize_text(dossier.guidance_and_capex_outlook, company)
    dossier.one_time_charges_and_cyclicality = _anonymize_text(dossier.one_time_charges_and_cyclicality, company)
    dossier.goodwill_and_intangibles_share = _anonymize_text(dossier.goodwill_and_intangibles_share, company)
    for item in dossier.competitive_threats_and_moats:
        item.entity_or_mechanism = _anonymize_text(item.entity_or_mechanism, company)
        item.evidence_summary = _anonymize_text(item.evidence_summary, company)
        item.filing_quote = _anonymize_text(item.filing_quote, company)
    for geo in getattr(dossier, "geographic_revenue_mix", None) or []:
        geo.region_or_country = _anonymize_text(geo.region_or_country, company)
    dossier.extraction_warnings = [_anonymize_text(w, company) for w in dossier.extraction_warnings]
    dossier.sources_used = [_anonymize_text(s, company) for s in dossier.sources_used]
    return dossier


def _fallback_evidence_dossier(company, sec, *, anonymize=False):
    gw_pct = company.get("goodwill_to_ic_pct")
    gw_pct_str = f"{gw_pct:.1%}" if gw_pct is not None else "n/a"
    summary = sec["summary"] or "SEC filing excerpts unavailable."
    if anonymize:
        summary = _anonymize_text(summary, company)
    sources = list(sec["sources_used"])
    if summary and not sources:
        sources.append("Business summary")
    dossier = EvidenceDossier(
        revenue_segments=[],
        guidance_and_capex_outlook=f"Fallback business summary: {summary}",
        one_time_charges_and_cyclicality="Unavailable from SEC filings; assess from historical margin trajectory.",
        goodwill_and_intangibles_share=f"Goodwill & intangibles share of invested capital: {gw_pct_str}.",
        competitive_threats_and_moats=[],
        extraction_warnings=list(sec["extraction_warnings"]),
        sources_used=sources,
    )
    return _scrub_evidence_dossier(dossier, company) if anonymize else dossier


def _prepare_sec_dict(sec, company, *, anonymize=False):
    out = {
        "item1": str(sec.get("item1") or ""),
        "item1a": str(sec.get("item1a") or ""),
        "item7": str(sec.get("item7") or ""),
        "footnotes_text": str(sec.get("footnotes_text") or ""),
        "tenq_mda": str(sec.get("tenq_mda") or ""),
        "eightk_text": str(sec.get("eightk_text") or ""),
        "summary": str(sec.get("summary") or company.get("summary") or ""),
        "tenk_filed": str(sec.get("tenk_filed") or ""),
        "tenq_filed": str(sec.get("tenq_filed") or ""),
        "eightk_filed": str(sec.get("eightk_filed") or ""),
        "extraction_warnings": list(sec.get("extraction_warnings") or []),
        "sources_used": list(sec.get("sources_used") or []),
    }
    if anonymize:
        for k in ("item1", "item1a", "item7", "footnotes_text", "tenq_mda", "eightk_text", "summary"):
            out[k] = _anonymize_text(out[k], company)
        out["extraction_warnings"] = [_anonymize_text(w, company) for w in out["extraction_warnings"]]
        out["sources_used"] = [_anonymize_text(s, company) for s in out["sources_used"]]
        if out["tenk_filed"]:
            out["tenk_filed"] = "prior period"
        if out["tenq_filed"]:
            out["tenq_filed"] = "prior period"
        if out["eightk_filed"]:
            out["eightk_filed"] = "prior period"
    return out


def _dossier_cache_key(ticker, sources_used):
    clean = sorted(str(s).strip() for s in (sources_used or []) if str(s).strip())
    return f"{str(ticker or '').upper()}|{'|'.join(clean)}"


def _load_cached_dossier(cache_key):
    with _CACHE_LOCK:
        if not os.path.exists(DOSSIER_CACHE_FILE):
            return None
        try:
            with open(DOSSIER_CACHE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and cache_key in data:
                return EvidenceDossier.model_validate(data[cache_key])
        except Exception as exc:
            logger.debug("Dossier cache read failed: %s", exc)
    return None


def _save_cached_dossier(cache_key, dossier):
    with _CACHE_LOCK:
        data = {}
        if os.path.exists(DOSSIER_CACHE_FILE):
            try:
                with open(DOSSIER_CACHE_FILE, "r", encoding="utf-8") as f:
                    existing = json.load(f)
                if isinstance(existing, dict):
                    data = existing
            except Exception:
                data = {}
        data[cache_key] = dossier.model_dump()
        tmp_path = f"{DOSSIER_CACHE_FILE}.{os.getpid()}.{threading.get_ident()}.tmp"
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            os.replace(tmp_path, DOSSIER_CACHE_FILE)
        except Exception as exc:
            logger.debug("Dossier cache write failed: %s", exc)
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except OSError:
                pass


def extract_evidence_dossier(company, as_of=None, anonymize=False, *, prefetched_sec=None):
    """
    Extract structured filing evidence from 10-K/20-F/40-F/424B4, newer 10-Q (Item 2),
    and full 8-K (2.02) and synthesize an EvidenceDossier using Gemini Flash at temperature=0.0.
    In live mode, caches valid SEC-grounded dossiers keyed by (ticker, filing dates) for repeatability.
    """
    if prefetched_sec is not None:
        sec = _prepare_sec_dict(prefetched_sec, company, anonymize=anonymize)
    else:
        sec = _extract_sec_filings(company["ticker"], company, as_of=as_of, anonymize=anonymize)
    has_sec_text = any(
        (sec.get(k) or "").strip() for k in ("item1", "item1a", "item7", "footnotes_text", "tenq_mda", "eightk_text")
    )
    if not has_sec_text:
        return _fallback_evidence_dossier(company, sec, anonymize=anonymize)

    use_cache = (
        as_of is None
        and not anonymize
        and prefetched_sec is None
        and has_real_sec_sources(sec.get("sources_used"))
    )
    cache_key = _dossier_cache_key(company["ticker"], sec.get("sources_used")) if use_cache else None
    if cache_key:
        cached = _load_cached_dossier(cache_key)
        if cached is not None:
            cached.extraction_warnings = list(sec["extraction_warnings"])
            cached.sources_used = list(sec["sources_used"])
            return cached

    gw_pct = company.get("goodwill_to_ic_pct")
    gw_pct_str = f"{gw_pct:.1%}" if gw_pct is not None else "n/a"

    if anonymize:
        header = (
            "BLIND FUNDAMENTAL TEST: All company identifiers, tickers, URLs, and calendar years have been "
            "anonymized. Do NOT attempt to guess the company identity; extract only facts grounded in the text.\n\n"
            f"Subject: an anonymized operating company ({_revenue_scale_bucket(company['base_revenue'])})\n"
            f"Goodwill & intangibles share of invested capital: {gw_pct_str}\n"
        )
    else:
        time_guard = f"Operating strictly as of {as_of}.\n" if as_of else ""
        gw_dollar = company.get("goodwill_and_intangibles")
        gw_dollar_str = f"${gw_dollar:,.0f}" if gw_dollar is not None else "n/a"
        header = (
            f"{time_guard}Subject: {company['name']} ({company['ticker']})\n"
            f"Goodwill & intangibles: {gw_dollar_str} ({gw_pct_str} of invested capital)\n"
        )

    sections = []
    if sec["item1"]:
        sections.append(f"--- 10-K ITEM 1 (BUSINESS & SEGMENTS, filed {sec['tenk_filed']}) ---\n{sec['item1']}")
    if sec["item1a"]:
        sections.append(f"--- 10-K ITEM 1A (RISK FACTORS, filed {sec['tenk_filed']}) ---\n{sec['item1a']}")
    if sec["item7"]:
        sections.append(f"--- 10-K ITEM 7 (MD&A, filed {sec['tenk_filed']}) ---\n{sec['item7']}")
    if sec.get("footnotes_text"):
        sections.append(f"--- 10-K ITEM 8 FINANCIAL FOOTNOTES (filed {sec['tenk_filed']}) ---\n{sec['footnotes_text']}")
    if sec["tenq_mda"]:
        sections.append(f"--- 10-Q PART I ITEM 2 (NEWER MD&A, filed {sec['tenq_filed']}) ---\n{sec['tenq_mda']}")
    if sec["eightk_text"]:
        sections.append(f"--- 8-K ITEM 2.02 (FULL EARNINGS RELEASE, filed {sec['eightk_filed']}) ---\n{sec['eightk_text']}")
    if sec["summary"]:
        sections.append(f"--- BUSINESS SUMMARY ---\n{sec['summary']}")

    prompt = (
        f"{header}\n"
        "Extract a strictly factual, citation-grounded EvidenceDossier from the SEC excerpts below.\n"
        "Cover:\n"
        "1. Reported revenue segments (populate numeric revenue_share in [0.0, 1.0] and/or revenue_amount in raw USD when explicitly disclosed) and their growth/margin mix.\n"
        "2. Explicit management guidance, backlog/RPO, and CapEx outlook.\n"
        "3. One-time charges, restructuring, impairments, M&A noise, and cyclicality.\n"
        "4. Goodwill/intangibles share of invested capital and organic vs M&A growth.\n"
        "5. Named competitive threats and concrete structural moat mechanisms with short verbatim filing quotes.\n"
        "6. Damodaran 10-K Item 8 footnote disclosures when explicitly present with numeric figures: "
        "gross pre-tax NOL carryforwards (starting_nol_usd), weighted-average debt maturity (debt_maturity_years), "
        "ASC 842 operating lease maturity schedule & discount rate (operating_leases), employee stock options "
        "outstanding / weighted-average exercise price / remaining contractual term (employee_options), "
        "restricted foreign cash subject to repatriation taxes (trapped_cash_usd), foreign effective tax rate "
        "(foreign_tax_rate), and geographic revenue disaggregation shares (geographic_revenue_mix).\n\n"
        "UNIT NORMALIZATION & ANTI-FABRICATION RULE:\n"
        "Convert all table amounts from millions or thousands into exact raw USD and raw share counts using the "
        "table's unit header (e.g. $ in millions -> multiply by 1,000,000). Return null (or [] for lists) for any "
        "field not explicitly supported by numeric figures in the SEC text. Never estimate or fabricate.\n\n"
        + "\n\n".join(sections)
    )
    try:
        dossier = generate_structured(
            prompt,
            EvidenceDossier,
            temperature=0.0,
            model=config.GEMINI_FLASH_MODEL,
        )
        dossier.extraction_warnings = list(sec["extraction_warnings"])
        dossier.sources_used = list(sec["sources_used"])
        if cache_key:
            _save_cached_dossier(cache_key, dossier)
        return _scrub_evidence_dossier(dossier, company) if anonymize else dossier
    except Exception as e:
        sec["extraction_warnings"].append(f"EvidenceDossier LLM extraction failed ({e}); using fallback.")
        return _fallback_evidence_dossier(company, sec, anonymize=anonymize)


_NON_OPERATING_SEGMENT_KEYWORDS = ("eliminat", "intersegment", "reconcil")
_CORPORATE_SEGMENT_KEYWORDS = ("corporate", "unallocated")
_SUFFIX_MULT = {
    "t": 1e12,
    "trillion": 1e12,
    "b": 1e9,
    "bn": 1e9,
    "billion": 1e9,
    "m": 1e6,
    "mn": 1e6,
    "million": 1e6,
    "k": 1e3,
    "thousand": 1e3,
}


def _parse_segment_text_metrics(text):
    """Parse (pct_decimal, usd_amount, has_negative_signal) from segment share/amount text."""
    if not text:
        return None, None, False
    s = str(text)
    pct_val = None
    amt_val = None
    neg_flag = False

    # Percentage match: e.g. '60%', '45.5%', '-5%'
    pct_match = re.search(r"([+-]?\d+(?:,\d{3})*(?:\.\d+)?)\s*%", s)
    if pct_match:
        raw_p = _finite_float(pct_match.group(1).replace(",", ""))
        if raw_p is not None:
            if raw_p <= 0.0:
                neg_flag = True
            elif raw_p <= 100.0:
                pct_val = raw_p / 100.0

    # Dollar amount match: supports -$120M, ($120M), $12.4B, $450 million, 1.2 billion
    amt_match = re.search(
        r"(?:(\(\s*-\s*\$|\(\s*\$|-\s*\$|\$)\s*(\d+(?:,\d{3})*(?:\.\d+)?)\s*"
        r"(trillion|billion|million|thousand|bn|mn|t|b|m|k)?\b"
        r"|(-?\d+(?:,\d{3})*(?:\.\d+)?)\s*(trillion|billion|million|thousand|bn|mn)\b)",
        s,
        flags=re.IGNORECASE,
    )
    if amt_match:
        if amt_match.group(2) is not None:
            prefix = amt_match.group(1) or ""
            num_str = amt_match.group(2)
            unit = (amt_match.group(3) or "").lower()
            is_neg = ("-" in prefix) or ("(" in prefix)
        else:
            num_str = amt_match.group(4)
            unit = (amt_match.group(5) or "").lower()
            is_neg = num_str.startswith("-")
        raw_a = _finite_float(num_str.lstrip("-").replace(",", ""))
        if raw_a is not None:
            val = raw_a * _SUFFIX_MULT.get(unit, 1.0)
            if is_neg or val <= 0.0:
                neg_flag = True
            else:
                amt_val = val

    return pct_val, amt_val, neg_flag


def _extract_segment_weights(segments):
    """
    Resolve normalized positive segment weights [(seg_idx, weight), ...] from SegmentMix items.
    Filters negative/elimination/intersegment lines first, never mixes % and $ in the same sum,
    and requires >= 2 valid positive segments (with raw % sum >= 0.50 when % weights are used).
    """
    if not segments:
        return []

    pct_candidates = []
    amt_candidates = []

    for idx, seg in enumerate(segments):
        if isinstance(seg, dict):
            name = str(seg.get("segment_name") or "")
            raw_text = str(seg.get("revenue_share_or_amount") or "")
            explicit_share = _finite_float(seg.get("revenue_share"))
            explicit_amt = _finite_float(seg.get("revenue_amount"))
        else:
            name = str(getattr(seg, "segment_name", "") or "")
            raw_text = str(getattr(seg, "revenue_share_or_amount", "") or "")
            explicit_share = _finite_float(getattr(seg, "revenue_share", None))
            explicit_amt = _finite_float(getattr(seg, "revenue_amount", None))

        name_l = name.lower()
        if any(kw in name_l for kw in _NON_OPERATING_SEGMENT_KEYWORDS):
            continue

        parsed_pct, parsed_amt, neg_flag = _parse_segment_text_metrics(raw_text)

        pct_w = None
        if explicit_share is not None:
            if explicit_share <= 0.0 or explicit_share > 100.0:
                neg_flag = True if explicit_share <= 0.0 else neg_flag
            elif explicit_share <= 1.0:
                pct_w = explicit_share
            else:
                pct_w = explicit_share / 100.0
        elif parsed_pct is not None:
            pct_w = parsed_pct

        amt_w = None
        if explicit_amt is not None:
            if explicit_amt <= 0.0:
                neg_flag = True
            else:
                amt_w = explicit_amt
        elif parsed_amt is not None:
            amt_w = parsed_amt

        if neg_flag and pct_w is None and amt_w is None:
            continue
        if (explicit_share is not None and explicit_share <= 0.0) or (explicit_amt is not None and explicit_amt <= 0.0):
            continue
        if any(kw in name_l for kw in _CORPORATE_SEGMENT_KEYWORDS) and pct_w is None and amt_w is None:
            continue

        if pct_w is not None and pct_w > 0.0:
            pct_candidates.append((idx, pct_w))
        if amt_w is not None and amt_w > 0.0:
            amt_candidates.append((idx, amt_w))

    if len(pct_candidates) >= 2:
        total_pct = sum(w for _, w in pct_candidates)
        if 0.50 <= total_pct <= 1.25:
            return [(idx, w / total_pct) for idx, w in pct_candidates]

    if len(amt_candidates) >= 2:
        total_amt = sum(a for _, a in amt_candidates)
        if total_amt > 0.0:
            return [(idx, a / total_amt) for idx, a in amt_candidates]

    return []


def map_segments_to_industry_beta(
    company,
    primary_industry,
    evidence_dossier,
    *,
    anonymize=False,
    use_r1_upgrades=True,
):
    """
    Map multi-segment EvidenceDossier.revenue_segments (>= 2 valid positive segments) to Damodaran
    industries in a single batched LLM call, compute revenue-weighted bottom-up unlevered beta,
    and select the dominant (largest-weight) segment's industry for benchmarks.
    """
    if not use_r1_upgrades or evidence_dossier is None:
        return primary_industry

    segments = list(
        evidence_dossier.get("revenue_segments")
        if isinstance(evidence_dossier, dict)
        else (getattr(evidence_dossier, "revenue_segments", None) or [])
    )
    weighted = _extract_segment_weights(segments)
    if len(weighted) < 2:
        return primary_industry

    df = load_industry_table()
    choices = [n for n in df.index.dropna() if n not in EXCLUDED_INDUSTRIES]
    if not choices:
        return primary_industry

    IndustryLiteral = Literal[tuple(choices)]

    class SegmentIndustryAssignment(BaseModel):
        segment_index: int
        damodaran_industry: IndustryLiteral

    class SegmentIndustryMappingBatch(BaseModel):
        assignments: list[SegmentIndustryAssignment]

    seg_lines = []
    for seg_idx, weight in weighted:
        seg = segments[seg_idx]
        if isinstance(seg, dict):
            s_name = str(seg.get("segment_name") or "")
            s_share = str(seg.get("revenue_share_or_amount") or "")
            s_mix = str(seg.get("growth_and_margin_mix") or "")
        else:
            s_name = str(getattr(seg, "segment_name", "") or "")
            s_share = str(getattr(seg, "revenue_share_or_amount", "") or "")
            s_mix = str(getattr(seg, "growth_and_margin_mix", "") or "")
        if anonymize:
            s_name = _anonymize_text(s_name, company)
            s_share = _anonymize_text(s_share, company)
            s_mix = _anonymize_text(s_mix, company)
        seg_lines.append(
            f"- segment_index={seg_idx} | weight={weight:.1%} | name={s_name} | share={s_share} | profile={s_mix}"
        )

    if anonymize:
        header = (
            "BLIND FUNDAMENTAL TEST: Classify each anonymized business segment below into the single "
            "best-matching Damodaran industry classification.\n"
            f"Company scale: {_revenue_scale_bucket(company['base_revenue'])}\n"
            f"Yahoo sector/industry context: {company.get('yf_sector', 'Unknown')} / {company.get('yf_industry', 'Unknown')}\n"
        )
    else:
        header = (
            f"Classify each operating segment of {company['name']} ({company['ticker']}) into the single "
            "best-matching Damodaran industry classification.\n"
            f"Yahoo sector/industry: {company.get('yf_sector', 'Unknown')} / {company.get('yf_industry', 'Unknown')}\n"
        )

    prompt = (
        f"{header}\n"
        "Return one assignment for each segment_index listed below:\n"
        + "\n".join(seg_lines)
    )
    try:
        batch = generate_structured(
            prompt,
            SegmentIndustryMappingBatch,
            temperature=0.0,
            model=config.GEMINI_FLASH_MODEL,
        )
    except Exception as e:
        logger.debug("Multi-segment industry beta mapping failed; using primary industry: %s", e)
        return primary_industry

    assigned_by_idx = {}
    for item in getattr(batch, "assignments", None) or []:
        if item.damodaran_industry in choices:
            assigned_by_idx[int(item.segment_index)] = item.damodaran_industry

    primary_name = primary_industry.get("industry")
    fallback_ind = primary_name if primary_name in df.index else None

    mapped_rows = []
    for seg_idx, weight in weighted:
        ind_name = assigned_by_idx.get(seg_idx) or fallback_ind
        if not ind_name or ind_name not in df.index:
            continue
        seg_stats = _industry_stats(df, ind_name)
        seg_obj = segments[seg_idx]
        if isinstance(seg_obj, dict):
            seg_obj["damodaran_industry"] = ind_name
            seg_label = str(seg_obj.get("segment_name") or f"Segment {seg_idx}")
        else:
            seg_obj.damodaran_industry = ind_name
            seg_label = str(getattr(seg_obj, "segment_name", "") or f"Segment {seg_idx}")
        mapped_rows.append(
            {
                "segment_name": _anonymize_text(seg_label, company) if anonymize else seg_label,
                "weight": float(weight),
                "industry": ind_name,
                "unlevered_beta": float(seg_stats["unlevered_beta"]),
            }
        )

    if not mapped_rows:
        return primary_industry

    tot_w = sum(r["weight"] for r in mapped_rows)
    if tot_w <= 0.0:
        return primary_industry
    for r in mapped_rows:
        r["weight"] = r["weight"] / tot_w

    bottom_up_beta = sum(r["weight"] * r["unlevered_beta"] for r in mapped_rows)
    dominant = max(mapped_rows, key=lambda r: r["weight"])
    dom_name = dominant["industry"]

    if dom_name == primary_name:
        resolved = dict(primary_industry)
    else:
        resolved = dict(_industry_stats(df, dom_name))
    resolved["unlevered_beta"] = float(bottom_up_beta)
    resolved["segment_betas"] = mapped_rows
    return resolved


_COUNTRY_DEFAULT_SPREADS = {
    "united states": 0.0,
    "u.s.": 0.0,
    "us": 0.0,
    "usa": 0.0,
    "domestic": 0.0,
    "north america": 0.0,
    "americas": 0.004,
    "canada": 0.0,
    "united kingdom": 0.004,
    "uk": 0.004,
    "germany": 0.0,
    "france": 0.004,
    "switzerland": 0.0,
    "netherlands": 0.0,
    "europe": 0.005,
    "western europe": 0.004,
    "developed europe": 0.004,
    "emea": 0.006,
    "japan": 0.005,
    "australia": 0.0,
    "singapore": 0.0,
    "south korea": 0.005,
    "taiwan": 0.005,
    "hong kong": 0.006,
    "china": 0.008,
    "india": 0.018,
    "emerging asia": 0.010,
    "asia-pacific": 0.008,
    "asia pacific": 0.008,
    "apac": 0.008,
    "asia": 0.008,
    "international": 0.007,
    "foreign": 0.007,
    "rest of world": 0.015,
    "other": 0.015,
    "latin america": 0.024,
    "south america": 0.024,
    "brazil": 0.025,
    "mexico": 0.020,
    "middle east": 0.015,
    "africa": 0.025,
}


def _lookup_country_spread(region_or_country):
    key = re.sub(r"\s+", " ", str(region_or_country or "").strip().lower())
    if not key:
        return 0.0
    if key in _COUNTRY_DEFAULT_SPREADS:
        return _COUNTRY_DEFAULT_SPREADS[key]
    for pattern, spread in sorted(
        _COUNTRY_DEFAULT_SPREADS.items(), key=lambda kv: len(kv[0]), reverse=True
    ):
        if len(pattern) >= 3 and pattern in key:
            if re.search(rf"\b(?:ex|excluding)[-\s]+{re.escape(pattern)}\b", key):
                continue
            return spread
    return 0.0


def _compute_country_default_spread(geographic_mix):
    if not geographic_mix:
        return 0.0
    valid = []
    for item in geographic_mix:
        if isinstance(item, dict):
            region = item.get("region_or_country")
            share = _finite_float(item.get("revenue_share"))
        else:
            region = getattr(item, "region_or_country", None)
            share = _finite_float(getattr(item, "revenue_share", None))
        if share is None or share <= 0.0:
            continue
        if share > 1.0 and share <= 100.0:
            share = share / 100.0
        if 0.0 < share <= 1.0:
            valid.append((share, _lookup_country_spread(region)))
    total_share = sum(s for s, _ in valid)
    if total_share < 0.50:
        return 0.0
    weighted = sum(s * sp for s, sp in valid) / total_share
    return max(float(weighted), 0.0) if math.isfinite(weighted) else 0.0


def get_narrative_context(company, as_of=None, anonymize=False, *, dossier=None, historical_dna=None):
    """Compatibility helper formatting Historical DNA + EvidenceDossier as a text block."""
    if historical_dna is None:
        historical_dna = compute_historical_dna(company, anonymize=anonymize)
    if dossier is None:
        dossier = extract_evidence_dossier(company, as_of=as_of, anonymize=anonymize)
    dossier_json = dossier.model_dump_json(indent=2)
    if anonymize:
        dossier_json = _anonymize_text(dossier_json, company)
    return (
        "--- HISTORICAL DNA ---\n"
        f"{_format_historical_dna_for_prompt(company, historical_dna, anonymize=anonymize)}\n\n"
        "--- EVIDENCE DOSSIER ---\n"
        f"{dossier_json}"
    )


# ---------------------------------------------------------
# 4. EVIDENCE-GROUNDED AGENT 2 - STORY TO NUMBERS (R3)
# ---------------------------------------------------------
class Scenario(BaseModel):
    revenue_growth_next_year: float = Field(description="Revenue growth for Year 1, as a decimal (0.08 = 8%).")
    revenue_cagr_2_5: float = Field(description="Compounded annual revenue growth for Years 2-5, as a decimal.")
    target_operating_margin: float = Field(description="Pre-tax operating margin (R&D-adjusted) reached by the year of convergence, as a decimal.")
    year_of_convergence: int = Field(description="Year (1-10) by which the target margin is reached.")
    sales_to_capital_ratio: float = Field(description="Incremental revenue per $1 of reinvested capital.")
    has_sustainable_advantage: bool = Field(
        description="True ONLY if structural barriers AND historical/projected ROIC well above WACC justify excess terminal returns (~15-25% of large-caps)."
    )
    probability_of_failure: float | None = Field(
        default=None,
        description="Optional probability of failure/distress (0.0 to 1.0) for distressed, highly levered, cyclical turnaround, or young loss-making firms; null otherwise.",
    )
    narrative: str = Field(
        description="1-2 sentence causal mechanism explaining why this scenario occurs, grounded in filing evidence."
    )


class DriverHypotheses(BaseModel):
    growth_thesis: str = Field(description="Causal growth thesis tying segment mix, TAM, and guidance/consensus to revenue trajectory.")
    margin_thesis: str = Field(description="Causal operating margin thesis tying mix, pricing power, operating leverage, and R&D-adjusted trajectory to target margin.")
    reinvestment_thesis: str = Field(description="Causal reinvestment thesis tying CapEx/revenue, R&D intensity, and organic vs acquisition capital to sales-to-capital.")


class ValuationParameters(BaseModel):
    bear_case: Scenario
    base_case: Scenario
    bull_case: Scenario
    driver_hypotheses: DriverHypotheses
    signposts: list[str] = Field(
        description="3 to 5 falsifiable signposts / kill switches observable over the next 4-8 quarters."
    )
    rationale: str = Field(description="2-3 sentences synthesizing the Base case drivers, evidence dossier, and historical DNA.")


def _fmt_q(quartiles, is_pct=True):
    if not quartiles or any(q is None for q in quartiles):
        return "n/a"
    q1, med, q3 = quartiles
    return f"25th {q1:.1%}, Median {med:.1%}, 75th {q3:.1%}" if is_pct else f"25th {q1:.2f}, Median {med:.2f}, 75th {q3:.2f}"


def get_valuation_parameters(
    company,
    industry,
    evidence_dossier,
    historical_dna,
    current_adj_margin,
    adj_invested_capital,
    risk_free_rate,
    initial_wacc=None,
    consensus=None,
    as_of=None,
    anonymize=False,
):
    """
    Single-pass, price-blind Agent 2 translating EvidenceDossier + 4Y Historical DNA + industry anchors
    into Bear/Base/Bull DCF assumptions, DriverHypotheses, and 3-5 falsifiable signposts.
    """
    current_s2c = company["base_revenue"] / adj_invested_capital if adj_invested_capital > 0 else None
    gw_pct = company.get("goodwill_to_ic_pct")
    gw_pct_str = f"{gw_pct:.1%}" if gw_pct is not None else "n/a"
    wacc_str = f"{initial_wacc:.2%}" if initial_wacc is not None else "n/a"

    if anonymize:
        time_guard = (
            "BLIND FUNDAMENTAL TEST: The company identity and dates have been anonymized. "
            "Do NOT attempt to guess the company identity; base your Bear/Base/Bull parameters strictly "
            "on the anonymized Evidence Dossier, 4-year Historical DNA, company anchors, and industry distributions below.\n"
        )
        subj = f"an anonymized company in the {industry['industry']} industry"
    else:
        time_guard = (
            f"You are operating strictly as of {as_of}. Use ONLY the information provided; "
            f"ignore anything you may know about events after that date.\n"
        ) if as_of else ""
        subj = f"{company['name']} ({company['ticker']})"

    dossier_json = (
        evidence_dossier.model_dump_json(indent=2)
        if hasattr(evidence_dossier, "model_dump_json")
        else json.dumps(evidence_dossier, indent=2)
    )
    if anonymize:
        dossier_json = _anonymize_text(dossier_json, company)

    dna_block = _format_historical_dna_for_prompt(company, historical_dna, anonymize=anonymize)

    consensus_block = ""
    if as_of is None and consensus:
        consensus_block = (
            "\nLIVE ANALYST CONSENSUS (use to ground Year 1-2 revenue growth and near-term operating trajectory):\n"
            f"{json.dumps(consensus, indent=2)}\n"
        )

    max_y1_g, max_cagr_g = _consensus_growth_bounds(company["base_revenue"], consensus, as_of=as_of)
    base_rev_anchor = ""
    if not anonymize:
        ann_q = int(company.get("annualized_from_recent_quarters") or 0)
        if ann_q > 0:
            base_rev_anchor = (
                f"- Base revenue (Year 0 DCF base): ${company['base_revenue']:,.0f} "
                f"(annualized from latest {ann_q} post-FY quarter(s) due to recent IPO hyper-growth; "
                f"Year 1 DCF growth applies ON TOP of this annualized run-rate base, NOT the stale prior fiscal year)\n"
            )
        else:
            base_rev_anchor = f"- Base revenue (Year 0 DCF base): ${company['base_revenue']:,.0f}\n"

    hypergrowth_rule = (
        f" Because multi-analyst consensus supports >80% near-term expansion, Year 1 growth may exceed 100% "
        f"(up to {max_y1_g:.0%}) and Years 2-5 CAGR up to {max_cagr_g:.0%} when directly grounded in consensus and filing run-rate evidence."
        if (as_of is None and not anonymize and max_y1_g > 1.0)
        else ""
    )

    prompt = f"""{time_guard}You are a pragmatic, independent fundamental analyst in the style of Aswath Damodaran.
Translate the filing evidence and historical financial trajectory for {subj} into Bear / Base / Bull DCF value drivers.
Ignore promotional language and boilerplate legal risks. Anchor to base rates: few companies sustain >15% growth for long, and high margins attract competition.

EVIDENCE DOSSIER (SEC Filings):
{dossier_json}

4-YEAR HISTORICAL DNA TRAJECTORY:
{dna_block}
{consensus_block}
COMPANY ANCHORS:
{base_rev_anchor}- Current R&D-adjusted operating margin: {current_adj_margin:.4f}
- Average GAAP operating margin (recent annuals): {company['hist_avg_margin']:.4f}
- Historical revenue CAGR: {company['hist_revenue_cagr']:.4f}
- Current sales-to-invested-capital (R&D-adjusted): {f'{current_s2c:.2f}' if current_s2c else 'n/a (negative invested capital)'}
- Goodwill & intangibles share of invested capital: {gw_pct_str}
- Initial WACC (cost of capital): {wacc_str}

INDUSTRY ANCHORS ({industry['industry']}):
- R&D-adjusted operating margin: US average {industry['operating_margin']} | Global distribution ({_fmt_q(industry.get('margin_quartiles'), True)})
- Sales-to-capital: US average {industry['sales_to_capital']} | Global distribution ({_fmt_q(industry.get('s2c_quartiles'), False)})
- Revenue growth: US 5y average {industry['revenue_growth_5y']} | Global distribution ({_fmt_q(industry.get('growth_quartiles'), True)})

MACRO: risk-free rate (= terminal growth ceiling) {risk_free_rate:.4f}

RULES & RUBRICS:
1. HAS_SUSTAINABLE_ADVANTAGE (Tightened Rubric — default False):
   - Default to has_sustainable_advantage = False (terminal ROC = terminal WACC).
   - Set True ONLY if BOTH conditions hold:
     (a) Concrete structural barriers are evidenced in the filings (high switching costs, network effects, regulatory/patent monopoly, or durable scale cost advantage — NOT brand alone or transient margin peak), AND
     (b) Historical ROIC (and/or organic ROIC) is well above WACC (e.g., >= WACC + 5%) and defended against named competitive threats.
   - Calibration target: roughly 15-25% of large-cap firms qualify in the Base case. Bear case is typically False unless a structural monopoly survives a severe downside.
2. TARGET MARGIN: Base case should sit between the company's R&D-adjusted margin trajectory and the industry average/quartiles, moving toward the 75th percentile only when structural barriers and historical ROIC support it. Never negative in any scenario.
3. SALES-TO-CAPITAL: Anchor to industry average/quartiles and CapEx/R&D intensity; account for organic vs acquisition-driven capital (high goodwill can depress GAAP S/C vs organic reinvestment needs).
4. GROWTH: Ground Year 1 in management guidance (and live consensus when present), and Years 2-5 in segment mix and industry base rates.{hypergrowth_rule} Years 6-10 fade automatically to the risk-free rate.
5. YEAR OF CONVERGENCE: 1-3 if current margin is already near target, 5-10 for start-ups or turnarounds.
6. PROBABILITY OF FAILURE: Set a probability_of_failure in [0.0, 0.95] for distressed, highly levered, cyclical turnaround, or young loss-making firms; leave null otherwise.
7. ORDERING: bear <= base <= bull for revenue_growth_next_year, revenue_cagr_2_5, target_operating_margin, and sales_to_capital_ratio.
8. SIGNPOSTS & THESES: Provide explicit DriverHypotheses (growth_thesis, margin_thesis, reinvestment_thesis), 3-5 falsifiable signposts / kill switches observable over the next 4-8 quarters, and a 1-2 sentence causal narrative for each scenario.
"""
    return generate_structured(prompt, ValuationParameters, temperature=0.0)


def _consensus_growth_bounds(base_revenue, consensus, *, as_of=None):
    """
    Compute dynamic upper bounds `(max_y1_growth, max_cagr_2_5)` for hyper-growth live companies
    when multi-analyst consensus (`num_analysts >= 3`) supports >80% Year-1 expansion.
    Strictly returns default `(1.0, 0.6)` under `as_of` backtests or absent consensus.
    """
    if as_of is not None or not consensus or not base_revenue or base_revenue <= 0:
        return 1.0, 0.6
    rev_est = consensus.get("revenue_estimate") if isinstance(consensus, dict) else None
    if not isinstance(rev_est, dict):
        return 1.0, 0.6

    candidates_y1 = []
    candidates_y2 = []
    for key in ("0y", "+1y"):
        row = rev_est.get(key)
        if not isinstance(row, dict):
            continue
        if (row.get("num_analysts") or 0) < 3:
            continue
        avg = _finite_float(row.get("avg"))
        g = _finite_float(row.get("growth"))
        if avg is not None and avg > 0:
            implied = avg / float(base_revenue) - 1.0
            if key == "0y" and implied > 0.25:
                candidates_y1.append(implied)
            elif key == "+1y":
                # When base_revenue is already annualized from recent post-FY quarters, +1y/base - 1 is true Year-1 expansion.
                candidates_y1.append(implied)
        elif g is not None:
            candidates_y1.append(g)
        if key == "+1y" and g is not None:
            candidates_y2.append(g)

    max_y1 = 1.0
    max_cagr = 0.6
    if candidates_y1:
        peak_y1 = max(candidates_y1)
        if peak_y1 > 0.80:
            max_y1 = min(5.0, max(1.0, peak_y1 * 1.50))
    if candidates_y2:
        peak_y2 = max(candidates_y2)
        if peak_y2 > 0.60:
            max_cagr = min(0.90, max(0.60, peak_y2 * 0.65))
    return max_y1, max_cagr


def sanitize_parameters(params, *, max_y1_growth=1.0, max_cagr_2_5=0.6):
    """Clamp LLM outputs into sane ranges, enforce bear <= base <= bull, and normalize signposts."""
    scenarios = [params.bear_case, params.base_case, params.bull_case]
    clamp = lambda x, lo, hi: min(max(float(x), lo), hi)
    y1_hi = max(1.0, float(max_y1_growth))
    cagr_hi = max(0.6, float(max_cagr_2_5))
    for s in scenarios:
        s.revenue_growth_next_year = clamp(s.revenue_growth_next_year, -0.5, y1_hi)
        s.revenue_cagr_2_5 = clamp(s.revenue_cagr_2_5, -0.3, cagr_hi)
        s.target_operating_margin = clamp(s.target_operating_margin, 0.01, 0.70)
        s.year_of_convergence = int(clamp(s.year_of_convergence, 1, 10))
        s.sales_to_capital_ratio = clamp(s.sales_to_capital_ratio, 0.2, 10.0)
        if s.probability_of_failure is not None:
            s.probability_of_failure = clamp(s.probability_of_failure, 0.0, 0.95)
    for field in ("revenue_growth_next_year", "revenue_cagr_2_5", "target_operating_margin", "sales_to_capital_ratio"):
        ordered = sorted(getattr(s, field) for s in scenarios)
        for s, v in zip(scenarios, ordered):
            setattr(s, field, v)
    cleaned_signposts = [sp.strip() for sp in (params.signposts or []) if isinstance(sp, str) and sp.strip()]
    params.signposts = cleaned_signposts[:5]
    return params


# ---------------------------------------------------------
# 5. 3P CRITIQUE LOOP & LIVE MARKET STORY SYNTHESIS (R4)
# ---------------------------------------------------------
class CriticRefinement(BaseModel):
    revision_needed: bool = Field(
        description="True only if flagged 3P checks indicate an ungrounded or contradictory assumption; False if SEC evidence justifies the flagged metrics."
    )
    critique_summary: str = Field(description="Concise summary of the 3P diagnostic review and whether revisions were warranted.")
    revised_parameters: ValuationParameters | None = Field(
        default=None,
        description="Complete revised ValuationParameters if revision_needed is True, else null.",
    )


def critique_and_refine_parameters(
    company,
    industry,
    evidence_dossier,
    historical_dna,
    ai_params,
    diagnostics,
    *,
    as_of=None,
    anonymize=False,
):
    """
    Price-blind 3P Critic/Refiner pass invoked ONLY when evaluate_3p_diagnostics flags an issue.
    """
    if anonymize:
        time_guard = (
            "BLIND FUNDAMENTAL TEST: The company identity and dates have been anonymized. "
            "Do NOT attempt to guess the company identity; evaluate internal consistency strictly from the "
            "anonymized evidence, ratios, and diagnostic checks below.\n"
        )
        subj = f"an anonymized company in the {industry['industry']} industry"
    else:
        time_guard = (
            f"You are operating strictly as of {as_of}. Use ONLY the information provided; "
            f"ignore anything you may know about events after that date.\n"
        ) if as_of else ""
        subj = f"{company['name']} ({company['ticker']})"

    dossier_json = (
        evidence_dossier.model_dump_json(indent=2)
        if hasattr(evidence_dossier, "model_dump_json")
        else json.dumps(evidence_dossier, indent=2)
    )
    if anonymize:
        dossier_json = _anonymize_text(dossier_json, company)

    dna_block = _format_historical_dna_for_prompt(company, historical_dna, anonymize=anonymize)

    checks_payload = []
    for chk in diagnostics.checks:
        msg = _anonymize_text(chk.message, company) if anonymize else chk.message
        checks_payload.append({
            "code": chk.code,
            "title": chk.title,
            "severity": chk.severity,
            "flagged": chk.flagged,
            "message": msg,
            "metric_value": chk.metric_value,
            "threshold": chk.threshold,
        })

    diag_summary = {
        "highest_severity": diagnostics.highest_severity,
        "year10_revenue_multiple": round(diagnostics.year10_revenue_multiple, 2),
        "year10_roic": diagnostics.year10_roic,
        "terminal_roc": diagnostics.terminal_roc,
        "roic_roc_cliff": diagnostics.roic_roc_cliff,
        "checks": checks_payload,
    }
    if anonymize:
        diag_summary["revenue_scale"] = _revenue_scale_bucket(company["base_revenue"])
    else:
        diag_summary["year10_revenue"] = diagnostics.year10_revenue

    prompt = f"""{time_guard}You are an independent Damodaran 3P (Possible / Plausible / Probable) valuation reviewer for {subj}.
The automated 3P Diagnostic Card flagged one or more checks on the initial Bear / Base / Bull parameters.

IMPORTANT: Returning revision_needed=false (with revised_parameters=null) is VALID and EXPECTED whenever a flagged check is genuinely justified by the SEC filing evidence and Historical DNA (for example, $0.00 Bear equity value in a genuinely distressed or highly levered firm, or >75th-percentile margins supported by sustained historical R&D-adjusted margins and direct moat quotes).
Only set revision_needed=true and return revised_parameters if a flagged check reflects an ungrounded exaggeration or story-vs-number contradiction.

DIAGNOSTIC CARD:
{json.dumps(diag_summary, indent=2)}

INITIAL PARAMETERS:
{ai_params.model_dump_json(indent=2)}

EVIDENCE DOSSIER:
{dossier_json}

4-YEAR HISTORICAL DNA:
{dna_block}
"""
    return generate_structured(prompt, CriticRefinement, temperature=0.0)


class MarketStorySynthesis(BaseModel):
    market_implied_narrative: str = Field(
        description="What the current price and market-implied growth rate assume about future growth, margins, and ROIC."
    )
    divergence_thesis: str = Field(
        description="Where and why our evidence-grounded Base case diverges from or agrees with the market's implied story."
    )
    what_would_change_our_mind: str = Field(
        description="Key signpost thresholds over the next 4-8 quarters that would prove the market right or close the valuation gap."
    )


def synthesize_market_story(company, industry, study, evidence_dossier, consensus=None):
    """
    Live-mode-only post-valuation synthesis comparing our evidence-grounded Base case
    against the market's implied story (current price, market_implied_growth, upside_downside).
    """
    dossier_json = (
        evidence_dossier.model_dump_json(indent=2)
        if hasattr(evidence_dossier, "model_dump_json")
        else json.dumps(evidence_dossier, indent=2)
    )
    mkt_g_str = f"{study.market_implied_growth:.2%}" if study.market_implied_growth is not None else "n/a"
    consensus_str = json.dumps(consensus, indent=2) if consensus else "n/a"
    narr = study.context.narrative
    base_sc = study.base.scenario

    prompt = f"""Compare our evidence-grounded valuation story against the market's implied story for {company['name']} ({company['ticker']}) in {industry['industry']}.

MARKET & VALUATION OUTPUTS:
- Current stock price: ${company['current_price']:,.2f}
- Bear / Base / Bull intrinsic value per share: ${study.bear.intrinsic_value_per_share:,.2f} / ${study.base.intrinsic_value_per_share:,.2f} / ${study.bull.intrinsic_value_per_share:,.2f}
- Base upside/downside vs. current price: {study.base.upside_downside:+.1%}
- Market-implied 5-year revenue CAGR (Reverse-DCF): {mkt_g_str}

OUR BASE CASE DRIVERS:
- Year 1 growth: {base_sc.revenue_growth_next_year:.2%} | Years 2-5 CAGR: {base_sc.revenue_cagr_2_5:.2%}
- Target R&D-adjusted margin: {base_sc.target_operating_margin:.2%} (convergence year {base_sc.year_of_convergence})
- Sales-to-capital: {base_sc.sales_to_capital_ratio:.2f}x | Sustainable moat: {base_sc.has_sustainable_advantage}
- Reasoning: {narr.reasoning}
- Driver hypotheses: {json.dumps(dict(narr.driver_hypotheses or {}), indent=2)}
- Signposts: {json.dumps(list(narr.signposts), indent=2)}

LIVE CONSENSUS ESTIMATES:
{consensus_str}

EVIDENCE DOSSIER:
{dossier_json}
"""
    return generate_structured(prompt, MarketStorySynthesis, temperature=0.0)


# ---------------------------------------------------------
# 6. ORCHESTRATION
# ---------------------------------------------------------
def _dossier_field(dossier, key, default=None):
    if dossier is None:
        return default
    if isinstance(dossier, dict):
        return dossier.get(key, default)
    return getattr(dossier, key, default)


def company_snapshot_from_data(company, industry, risk_free_rate, *, evidence_dossier=None, use_r1_upgrades=True):
    """Build a typed CompanySnapshot from fetched financials, industry anchors, and optional EvidenceDossier footnotes."""
    shares_outstanding = float(company["shares_outstanding"])
    leases = None
    options = None
    starting_nol = 0.0
    trapped_cash = 0.0
    foreign_tax_rate = 0.15
    country_default_spread = 0.0
    debt_maturity = None

    if use_r1_upgrades and evidence_dossier is not None:
        base_revenue = float(company["base_revenue"])
        total_debt = float(company.get("total_debt", 0.0) or 0.0)
        cash = max(float(company.get("cash", 0.0) or 0.0), 0.0)

        nol_val = _finite_float(_dossier_field(evidence_dossier, "starting_nol_usd"))
        if nol_val is not None and 0.0 <= nol_val <= 20.0 * base_revenue:
            starting_nol = nol_val

        mat_val = _finite_float(_dossier_field(evidence_dossier, "debt_maturity_years"))
        if mat_val is not None and 0.25 <= mat_val <= 40.0:
            debt_maturity = mat_val

        # Under ASC 842 / IFRS 16, GAAP `Total Debt` already includes balance-sheet lease liabilities.
        # Match Damodaran's Ginzu Input sheet Row 17: only capitalize operating leases when they have
        # NOT already been converted to debt on the balance sheet (`capital_lease_obligations == 0`).
        bs_lease_debt = _finite_float(company.get("capital_lease_obligations"), default=0.0) or 0.0
        raw_leases = _dossier_field(evidence_dossier, "operating_leases")
        if raw_leases is not None and bs_lease_debt <= 0.0:
            raw_commit = _dossier_field(raw_leases, "commitments_usd")
            if isinstance(raw_commit, (list, tuple)) and 1 <= len(raw_commit) <= 6:
                commits = [_finite_float(c) for c in raw_commit]
                if all(c is not None and c >= 0.0 for c in commits):
                    commit_sum = sum(commits)
                    if commit_sum > 0.0 and commit_sum <= 50.0 * max(total_debt, base_revenue, 1.0):
                        cur_exp = _finite_float(_dossier_field(raw_leases, "current_lease_expense_usd"))
                        if cur_exp is not None and (cur_exp < 0.0 or cur_exp > 2.0 * base_revenue):
                            cur_exp = None
                        disc_rate = _finite_float(_dossier_field(raw_leases, "discount_rate"))
                        if disc_rate is not None and 1.0 < disc_rate <= 50.0:
                            disc_rate = disc_rate / 100.0
                        if disc_rate is not None and not (0.0 < disc_rate <= 0.50):
                            disc_rate = None
                        try:
                            leases = OperatingLeases(
                                commitments=tuple(commits),
                                current_expense=cur_exp,
                                discount_rate=disc_rate,
                            )
                        except ValueError:
                            leases = None

        raw_opts = _dossier_field(evidence_dossier, "employee_options")
        if raw_opts is not None:
            opt_count = _finite_float(_dossier_field(raw_opts, "options_outstanding"))
            strike = _finite_float(_dossier_field(raw_opts, "weighted_avg_exercise_price"))
            term = _finite_float(_dossier_field(raw_opts, "weighted_avg_remaining_term_years"))
            opt_vol = _finite_float(_dossier_field(raw_opts, "volatility"))
            if opt_vol is not None and 1.0 < opt_vol <= 200.0:
                opt_vol = opt_vol / 100.0
            vol = opt_vol if (opt_vol is not None and 0.01 <= opt_vol <= 3.0) else _finite_float(company.get("historical_volatility"))
            div_yield = _finite_float(company.get("dividend_yield"), default=0.0)
            div_yield = min(max(div_yield, 0.0), 0.25)

            raw_shares = _finite_float(company.get("raw_shares_outstanding"))
            if raw_shares is None or raw_shares <= 0.0:
                dil = _finite_float(company.get("dilution_factor"), default=1.0)
                raw_shares = shares_outstanding / dil if (dil is not None and dil > 1.0) else shares_outstanding

            if (
                opt_count is not None and opt_count > 0.0
                and strike is not None and strike > 0.0
                and term is not None and term > 0.0
                and vol is not None and vol > 0.0
                and raw_shares > 0.0
                and opt_count <= 0.5 * raw_shares
            ):
                try:
                    options = EmployeeOptions(
                        options_outstanding=opt_count,
                        strike_price=strike,
                        expiration_years=term,
                        volatility=vol,
                        dividend_yield=div_yield,
                    )
                    shares_outstanding = raw_shares
                except ValueError:
                    options = None

        trapped_val = _finite_float(_dossier_field(evidence_dossier, "trapped_cash_usd"))
        if trapped_val is not None and trapped_val >= 0.0:
            trapped_cash = min(trapped_val, cash)

        ftax_val = _finite_float(_dossier_field(evidence_dossier, "foreign_tax_rate"))
        if ftax_val is not None and 0.0 <= ftax_val <= 1.0:
            foreign_tax_rate = ftax_val

        geo_mix = _dossier_field(evidence_dossier, "geographic_revenue_mix") or []
        country_default_spread = _compute_country_default_spread(geo_mix)

    return CompanySnapshot(
        base_revenue=company["base_revenue"],
        base_ebit=company["base_ebit"],
        shares_outstanding=shares_outstanding,
        current_price=company["current_price"],
        risk_free_rate=risk_free_rate,
        unlevered_beta=industry["unlevered_beta"],
        effective_tax_rate=company["effective_tax_rate"],
        interest_expense=company.get("interest_expense", 0.0),
        total_debt=company.get("total_debt", 0.0),
        cash=company.get("cash", 0.0),
        book_equity=company.get("book_equity", 0.0),
        non_operating_assets=company.get("non_operating_assets", 0.0),
        minority_interests=company.get("minority_interests", 0.0),
        rnd_history=company.get("rnd_history") or (),
        rnd_amortization_years=industry["rnd_life"],
        leases=leases,
        options=options,
        starting_nol=starting_nol,
        trapped_cash=trapped_cash,
        foreign_tax_rate=foreign_tax_rate,
        country_default_spread=country_default_spread,
        debt_maturity=debt_maturity,
    )


def industry_benchmarks_from_stats(industry):
    """Build typed IndustryBenchmarks from a Damodaran industry stats mapping."""
    return IndustryBenchmarks(
        industry=industry["industry"],
        unlevered_beta=industry["unlevered_beta"],
        operating_margin=industry.get("operating_margin"),
        sales_to_capital=industry.get("sales_to_capital"),
        revenue_growth_5y=industry.get("revenue_growth_5y"),
        growth_quartiles=industry.get("growth_quartiles") or (None, None, None),
        margin_quartiles=industry.get("margin_quartiles") or (None, None, None),
        s2c_quartiles=industry.get("s2c_quartiles") or (None, None, None),
    )


def _build_study_context(
    ticker,
    company,
    industry,
    ai_params,
    as_of,
    anonymize,
    *,
    evidence_dossier=None,
    historical_dna=None,
    consensus_estimates=None,
    critique_revision=None,
    market_story_synthesis=None,
):
    """Assemble StudyContext with IndustryBenchmarks, evidence-grounded NarrativeStory, and Tier 1-3 artifacts."""
    benchmarks = industry_benchmarks_from_stats(industry)
    dh = ai_params.driver_hypotheses
    dh_dict = dh.model_dump() if hasattr(dh, "model_dump") else dict(dh)
    dossier_dict = (
        evidence_dossier.model_dump()
        if hasattr(evidence_dossier, "model_dump")
        else evidence_dossier
    )
    synthesis_dict = (
        market_story_synthesis.model_dump()
        if hasattr(market_story_synthesis, "model_dump")
        else market_story_synthesis
    )
    narrative = NarrativeStory(
        lifecycle="",
        tam_growth="",
        moat_class="",
        capital_intensity="",
        reasoning=ai_params.rationale,
        has_sustainable_advantage=ai_params.base_case.has_sustainable_advantage,
        numbers_rationale=ai_params.rationale,
        driver_hypotheses=dh_dict,
        signposts=tuple(ai_params.signposts),
        scenario_narratives={
            "Bear": ai_params.bear_case.narrative,
            "Base": ai_params.base_case.narrative,
            "Bull": ai_params.bull_case.narrative,
        },
    )
    return StudyContext(
        ticker=ticker,
        name=company.get("name") or ticker,
        as_of=as_of,
        anonymized=bool(anonymize),
        industry_benchmarks=benchmarks,
        narrative=narrative,
        hist_revenue_cagr=company.get("hist_revenue_cagr", 0.0),
        hist_avg_margin=company.get("hist_avg_margin", 0.0),
        fcf_margin=company.get("fcf_margin", 0.0),
        evidence_dossier=dossier_dict,
        historical_dna=historical_dna,
        consensus_estimates=consensus_estimates,
        critique_revision=critique_revision,
        market_story_synthesis=synthesis_dict,
    )


REGULATED_UTILITY_INDUSTRIES = frozenset({"Power", "Utility (General)", "Utility (Water)"})


def _scenario_assumptions(scenario, *, company=None, policy=None, industry=None, initial_wacc=None, risk_free_rate=None):
    """Convert an Agent 2 Scenario into ScenarioAssumptions with per-scenario moat, young-lossmaker fallback,
    and Damodaran Row-46 stable-growth WACC override for regulated utilities."""
    p_fail = scenario.probability_of_failure
    if (
        p_fail is None
        and company is not None
        and policy is not None
        and company.get("base_ebit", 0.0) < 0
        and (company.get("hist_revenue_cagr", 0.0) >= 0.15 or company.get("base_revenue", 0.0) < 2e9)
    ):
        p_fail = policy.young_lossmaker_failure_prob

    term_wacc = None
    term_g = None
    ind_name = industry.get("industry") if isinstance(industry, dict) else None
    if (
        ind_name in REGULATED_UTILITY_INDUSTRIES
        and initial_wacc is not None
        and risk_free_rate is not None
        and policy is not None
    ):
        # Regulated utilities maintain permanently lower beta and higher debt ratios than the 100%-equity market average.
        term_wacc = max(float(initial_wacc), float(risk_free_rate) + 0.35 * float(policy.equity_risk_premium))
        term_g = min(float(risk_free_rate), 0.030, max(0.005, term_wacc - 0.01))

    return ScenarioAssumptions(
        revenue_growth_next_year=scenario.revenue_growth_next_year,
        revenue_cagr_2_5=scenario.revenue_cagr_2_5,
        target_operating_margin=scenario.target_operating_margin,
        year_of_convergence=scenario.year_of_convergence,
        sales_to_capital_ratio=scenario.sales_to_capital_ratio,
        has_sustainable_advantage=scenario.has_sustainable_advantage,
        probability_of_failure=p_fail,
        terminal_cost_of_capital=term_wacc,
        terminal_growth_rate=term_g,
    )


def _emit_stage(on_stage, stage, label, status, step, total, message=""):
    """Safely emit a pipeline stage update dict to an optional callback."""
    if on_stage is None:
        return
    try:
        on_stage({
            "stage": stage,
            "label": label,
            "status": status,
            "step": step,
            "total": total,
            "message": message,
        })
    except Exception as exc:
        logger.debug("Stage callback failed for %s (%s): %s", stage, status, exc)


def value_company(
    ticker,
    as_of=None,
    verbose=True,
    anonymize=False,
    *,
    use_r1_upgrades=True,
    on_stage=None,
    prefetched_company=None,
    prefetched_sec=None,
):
    """End-to-end valuation. Returns a JSON-serialisable dict; raises SkipTicker for out-of-scope firms."""
    log = print if verbose else (lambda *a, **k: None)
    mode_tag = " [BLIND/ANONYMIZED]" if anonymize else ""
    log(f"\n[{ticker}]{mode_tag} Fetching financials{' as of ' + as_of if as_of else ''}...")
    _emit_stage(
        on_stage,
        "fetch_financials",
        "Fetching Market & Financial Data",
        "running",
        1,
        7,
        f"Fetching market & financial data for {ticker}...",
    )
    company = prefetched_company if prefetched_company is not None else fetch_company_data(ticker, as_of)
    rf = get_risk_free_rate(as_of)
    primary_industry = lookup_industry(company)
    _emit_stage(
        on_stage,
        "fetch_financials",
        "Fetching Market & Financial Data",
        "done",
        1,
        7,
        f"Loaded financials and primary industry ({primary_industry['industry']}).",
    )

    _emit_stage(
        on_stage,
        "sec_extraction",
        "Extracting SEC 10-K / 10-Q / 8-K Filings",
        "running",
        2,
        7,
        f"Extracting 10-K, 10-Q, and 8-K filings for {ticker}...",
    )
    evidence_dossier = (
        extract_evidence_dossier(company, as_of=as_of, anonymize=anonymize, prefetched_sec=prefetched_sec)
        if prefetched_sec is not None
        else extract_evidence_dossier(company, as_of=as_of, anonymize=anonymize)
    )
    sec_srcs = list(getattr(evidence_dossier, "sources_used", None) or [])
    if has_real_sec_sources(sec_srcs):
        sec_done_msg = f"Extracted {', '.join(sec_srcs)}."
    else:
        sec_done_msg = "WARNING: No SEC filings found — fell back to business summary only."
    _emit_stage(
        on_stage,
        "sec_extraction",
        "Extracting SEC 10-K / 10-Q / 8-K Filings",
        "done",
        2,
        7,
        sec_done_msg,
    )

    _emit_stage(
        on_stage,
        "evidence_dossier",
        "Synthesizing Evidence Dossier & Segment Beta",
        "running",
        3,
        7,
        "Synthesizing segment mix and bottom-up unlevered beta...",
    )
    industry = map_segments_to_industry_beta(
        company,
        primary_industry,
        evidence_dossier,
        anonymize=anonymize,
        use_r1_upgrades=use_r1_upgrades,
    )
    policy = config.VALUATION_POLICY
    log(f"[{ticker}] Industry: {industry['industry']} | rf {rf:.2%} | ERP {policy.equity_risk_premium:.2%}")
    _emit_stage(
        on_stage,
        "evidence_dossier",
        "Synthesizing Evidence Dossier & Segment Beta",
        "done",
        3,
        7,
        f"Resolved industry {industry['industry']} (beta_U={industry['unlevered_beta']:.2f}).",
    )

    snapshot = company_snapshot_from_data(
        company,
        industry,
        rf,
        evidence_dossier=evidence_dossier,
        use_r1_upgrades=use_r1_upgrades,
    )
    model = ValuationModel(snapshot, policy)
    current_adj_margin = model.base.accounting.current_adj_margin
    adj_invested_capital = model.base.accounting.base_invested_capital
    initial_wacc = model.base.cost_of_capital.wacc

    historical_dna = compute_historical_dna(company, rnd_life=industry["rnd_life"], anonymize=anonymize)
    consensus = company.get("consensus_estimates") if as_of is None else None
    max_y1_g, max_cagr_g = _consensus_growth_bounds(company["base_revenue"], consensus, as_of=as_of)

    _emit_stage(
        on_stage,
        "agent2_valuation",
        "Agent 2: Story-to-Numbers Parameterization",
        "running",
        4,
        7,
        "Generating Bear / Base / Bull drivers and signposts...",
    )
    ai_params = sanitize_parameters(
        get_valuation_parameters(
            company,
            industry,
            evidence_dossier,
            historical_dna,
            current_adj_margin,
            adj_invested_capital,
            rf,
            initial_wacc=initial_wacc,
            consensus=consensus,
            as_of=as_of,
            anonymize=anonymize,
        ),
        max_y1_growth=max_y1_g,
        max_cagr_2_5=max_cagr_g,
    )
    _emit_stage(
        on_stage,
        "agent2_valuation",
        "Agent 2: Story-to-Numbers Parameterization",
        "done",
        4,
        7,
        f"Base drivers: g={ai_params.base_case.revenue_cagr_2_5:.1%}, margin={ai_params.base_case.target_operating_margin:.1%}.",
    )

    _emit_stage(
        on_stage,
        "dcf_and_3p",
        "Compiling Ginzu DCF, Monte Carlo & 3P Diagnostics",
        "running",
        5,
        7,
        "Running 10-year Ginzu DCF, 5,000-draw Monte Carlo, and 3P checks...",
    )
    context = _build_study_context(
        ticker,
        company,
        industry,
        ai_params,
        as_of,
        anonymize,
        evidence_dossier=evidence_dossier,
        historical_dna=historical_dna,
        consensus_estimates=consensus,
    )
    study = model.study(
        bear=_scenario_assumptions(
            ai_params.bear_case, company=company, policy=policy,
            industry=industry, initial_wacc=initial_wacc, risk_free_rate=rf,
        ),
        base=_scenario_assumptions(
            ai_params.base_case, company=company, policy=policy,
            industry=industry, initial_wacc=initial_wacc, risk_free_rate=rf,
        ),
        bull=_scenario_assumptions(
            ai_params.bull_case, company=company, policy=policy,
            industry=industry, initial_wacc=initial_wacc, risk_free_rate=rf,
        ),
        context=context,
        include_sensitivity=False,
    )

    diagnostics = evaluate_3p_diagnostics(study)
    initial_flags = [c.code for c in diagnostics.checks if c.flagged]
    critique_revision = {
        "triggered": bool(diagnostics.flagged),
        "revised": False,
        "critique_summary": "",
        "initial_flags": list(initial_flags),
        "final_flags": list(initial_flags),
    }
    _emit_stage(
        on_stage,
        "dcf_and_3p",
        "Compiling Ginzu DCF, Monte Carlo & 3P Diagnostics",
        "done",
        5,
        7,
        f"Base value ${study.base.intrinsic_value_per_share:,.2f} ({study.base.upside_downside:+.1%}); 3P severity: {diagnostics.highest_severity}.",
    )

    if diagnostics.flagged:
        log(f"[{ticker}] 3P Diagnostics flagged ({diagnostics.highest_severity}): {', '.join(initial_flags)}")
        _emit_stage(
            on_stage,
            "critique_refine",
            "3P Critique & Refinement",
            "running",
            6,
            7,
            f"Reviewing flagged 3P checks ({', '.join(initial_flags)})...",
        )
        refinement = critique_and_refine_parameters(
            company,
            industry,
            evidence_dossier,
            historical_dna,
            ai_params,
            diagnostics,
            as_of=as_of,
            anonymize=anonymize,
        )
        critique_revision["critique_summary"] = refinement.critique_summary
        if refinement.revision_needed and refinement.revised_parameters is not None:
            ai_params = sanitize_parameters(
                refinement.revised_parameters,
                max_y1_growth=max_y1_g,
                max_cagr_2_5=max_cagr_g,
            )
            context = _build_study_context(
                ticker,
                company,
                industry,
                ai_params,
                as_of,
                anonymize,
                evidence_dossier=evidence_dossier,
                historical_dna=historical_dna,
                consensus_estimates=consensus,
                critique_revision=critique_revision,
            )
            study = model.study(
                bear=_scenario_assumptions(
                    ai_params.bear_case, company=company, policy=policy,
                    industry=industry, initial_wacc=initial_wacc, risk_free_rate=rf,
                ),
                base=_scenario_assumptions(
                    ai_params.base_case, company=company, policy=policy,
                    industry=industry, initial_wacc=initial_wacc, risk_free_rate=rf,
                ),
                bull=_scenario_assumptions(
                    ai_params.bull_case, company=company, policy=policy,
                    industry=industry, initial_wacc=initial_wacc, risk_free_rate=rf,
                ),
                context=context,
                include_sensitivity=False,
            )
            diagnostics = evaluate_3p_diagnostics(study)
            critique_revision["revised"] = True
            critique_revision["final_flags"] = [c.code for c in diagnostics.checks if c.flagged]
        _emit_stage(
            on_stage,
            "critique_refine",
            "3P Critique & Refinement",
            "done",
            6,
            7,
            "3P critique revised parameters." if critique_revision["revised"] else "3P critique affirmed initial assumptions.",
        )
    else:
        _emit_stage(
            on_stage,
            "critique_refine",
            "3P Critique & Refinement",
            "skipped",
            6,
            7,
            "All 3P diagnostic checks passed; critique skipped.",
        )

    market_story_synthesis = None
    if as_of is None:
        _emit_stage(
            on_stage,
            "market_story",
            "Market Story Synthesis",
            "running",
            7,
            7,
            "Comparing Base narrative against market-implied expectations...",
        )
        market_story_synthesis = synthesize_market_story(
            company,
            industry,
            study,
            evidence_dossier,
            consensus=consensus,
        )
        _emit_stage(
            on_stage,
            "market_story",
            "Market Story Synthesis",
            "done",
            7,
            7,
            "Market story synthesis complete.",
        )
    else:
        _emit_stage(
            on_stage,
            "market_story",
            "Market Story Synthesis",
            "skipped",
            7,
            7,
            f"Skipped in point-in-time mode (as_of={as_of}).",
        )

    final_context = _build_study_context(
        ticker,
        company,
        industry,
        ai_params,
        as_of,
        anonymize,
        evidence_dossier=evidence_dossier,
        historical_dna=historical_dna,
        consensus_estimates=consensus,
        critique_revision=critique_revision,
        market_story_synthesis=market_story_synthesis,
    )
    study = dataclasses.replace(study, context=final_context, diagnostics=diagnostics)

    for name, res in study.valuations.items():
        log(f"[{ticker}] {name:4s}: ${res.intrinsic_value_per_share:,.2f} "
            f"({res.upside_downside:+.1%}) | WACC {res.initial_wacc:.2%} | "
            f"g {res.scenario.revenue_cagr_2_5:.1%} | margin {res.scenario.target_operating_margin:.1%} | "
            f"S/C {res.scenario.sales_to_capital_ratio:.2f}")
    if study.market_implied_growth is not None:
        log(f"[{ticker}] Market-Implied 5Y Growth (Reverse-DCF at ${company['current_price']:,.2f}): {study.market_implied_growth:.1%}")
    return study.to_dict(include_sensitivity=False)


if __name__ == "__main__":
    symbol = sys.argv[1] if len(sys.argv) > 1 else "CRM"
    try:
        result = value_company(symbol)
        print(f"\nCurrent price: ${result['market_price']:,.2f}")
        print(f"Story: {result['narrative']['reasoning']}")
        print(f"Numbers: {result['narrative']['numbers_rationale']}")
    except SkipTicker as e:
        print(f"Skipped {symbol}: {e}")
