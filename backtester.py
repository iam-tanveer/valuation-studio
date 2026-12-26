"""
Blind (De-Identified) Multi-Year Fundamental & Valuation Backtester.

How this solves traditional LLM backtest flaws:
  1. NON-MEGA-CAP / DIVERSIFIED OPERATING UNIVERSE: Tests obscure mid-cap B2B/industrial/specialty
     companies plus diversified multi-segment operating companies across 15+ Damodaran industries.
  2. BLIND ANONYMIZATION (`anonymize=True`): Scrubs company names, tickers, brand words, URLs,
     filing dates, and explicit calendar years (2018-2027) from SEC 10-K/8-K excerpts before Agent 1
     and Agent 2 run.
  3. THREE-PILLAR EVALUATION:
     - Pillar A (Fundamental Accuracy): Compares Model-Predicted Revenue Growth & Target Operating Margin
       against the company's ACTUAL realized post-cutoff Revenue CAGR and R&D-Adjusted Operating Margin
       strictly as of `forward`.
     - Pillar B (Reverse-DCF Market Benchmark): Solves for the Market-Implied Growth Rate embedded in the
       historical stock price on `as_of` and tests whether the model's growth forecast was closer to
       realized growth than the market's implied forecast.
     - Pillar C (Portfolio Alpha vs. S&P 500): Measures realized stock return, excess return (alpha) vs.
       SPY, Spearman Rank IC (predicted upside vs. forward alpha), strict excess-return hit rate,
       and Long-Undervalued vs. Short-Overvalued portfolio spread.

Run:
    .venv\\Scripts\\python.exe backtester.py                  # single-cohort blind mid-cap backtest
    .venv\\Scripts\\python.exe backtester.py --fresh          # ignore cached CSV and re-run from scratch
    .venv\\Scripts\\python.exe backtester.py --ab             # resumable multi-cohort A/B blind backtest
    .venv\\Scripts\\python.exe backtester.py --ab --limit 5   # smoke-test first 5 (ticker, cohort) pairs
"""
import argparse
import concurrent.futures
import contextlib
import copy
import csv
import inspect
import json
import math
import os
import threading
import time

import pandas as pd
import yfinance as yf

import config
from main import (
    SkipTicker,
    _extract_sec_filings,
    _price_on,
    fetch_company_data,
    value_company,
)
from valuation_logic import capitalize_rnd

AS_OF_DATE = "2024-05-01"       # FY2021-FY2023 annuals + Q1 2024 filings public (~2.5 yr forward window)
FORWARD_DATE = "2026-10-30"
OUTPUT_FILE = "historical_backtest_results.csv"
AB_OUTPUT_FILE = "ab_backtest_results.csv"
AB_SUMMARY_FILE = "ab_backtest_summary.json"
DELAY_SECONDS = 1.5
SEC_DELAY_SECONDS = 1.2

# Mid-cap / less famous B2B operating companies across diverse Damodaran industries
DEFAULT_MIDCAP_UNIVERSE = [
    "GGG",    # Graco Inc. (Fluid handling pumps / industrial machinery)
    "SON",    # Sonoco Products (Industrial & consumer packaging)
    "FUL",    # H.B. Fuller (Industrial adhesives & specialty chemicals)
    "TTC",    # The Toro Company (Turf & landscape equipment)
    "LECO",   # Lincoln Electric (Welding & cutting equipment)
    "QLYS",   # Qualys Inc. (Mid-cap cloud vulnerability management)
    "SNX",    # TD SYNNEX (B2B IT hardware/software distribution)
    "SANM",   # Sanmina Corp. (Contract electronics manufacturing)
    "OSK",    # Oshkosh Corp. (Specialty vocational & access vehicles)
    "UHS",    # Universal Health Services (Acute care & behavioral hospitals)
]

# 40 non-financial operating companies across 18+ Damodaran industries
# (starting with the 10 existing mid-caps + 30 diversified multi-segment & single-segment firms)
DEFAULT_AB_UNIVERSE = [
    # Existing 10 mid-caps
    "GGG", "SON", "FUL", "TTC", "LECO", "QLYS", "SNX", "SANM", "OSK", "UHS",
    # Diversified multi-segment & industrial machinery / electrical equipment
    "HON", "ETN", "ITW", "DOV", "AME",
    # Specialty chemicals
    "SHW", "PPG", "ECL",
    # Healthcare products & hospital facilities
    "DHR", "TMO", "SYK", "ABT", "HCA",
    # Application / infrastructure software
    "ADBE", "CRM", "NOW",
    # Semiconductors & semiconductor equipment
    "TXN", "ADI", "AMAT",
    # Specialty & general retail
    "HD", "TJX",
    # Building materials & packaging
    "CARR", "VMC", "AVY", "BALL",
    # Aerospace & defense
    "GD", "LMT",
    # Transportation, food processing & environmental services
    "UNP", "CSX", "MDLZ",
]

DEFAULT_AB_COHORTS = [
    "2023-05-01",
    "2024-05-01",
    "2025-05-01",
]

LEGACY_BACKTEST_HEADERS = [
    "Ticker", "Industry", "As_Of_Date", "Forward_Date", "Anonymized",
    "Historical_Price", "Actual_Forward_Price",
    "Model_Bear_Intrinsic", "Model_Base_Intrinsic", "Model_Bull_Intrinsic",
    "Signal", "Model_Predicted_Upside", "Realized_Return_Pct", "SPY_Return_Pct", "Excess_Return_vs_SPY",
    "Directional_Hit",
    "Model_Pred_Growth", "Market_Implied_Growth", "Actual_Realized_Rev_CAGR", "Beat_Market_Growth_Forecast",
    "Hist_Adj_Margin_AsOf", "Model_Pred_Margin", "Actual_Realized_Margin",
]

BACKTEST_HEADERS = [
    "Ticker", "Industry", "As_Of_Date", "Forward_Date", "Anonymized",
    "Historical_Price", "Actual_Forward_Price",
    "Model_Bear_Intrinsic", "Model_Base_Intrinsic", "Model_Bull_Intrinsic",
    "Signal", "Model_Predicted_Upside", "Realized_Return_Pct", "SPY_Return_Pct", "Excess_Return_vs_SPY",
    "Directional_Hit", "Excess_Return_Hit",
    "Model_Pred_Growth", "Market_Implied_Growth", "Actual_Realized_Rev_CAGR", "Beat_Market_Growth_Forecast",
    "Hist_Adj_Margin_AsOf", "Model_Pred_Margin", "Actual_Realized_Margin",
]

AB_HEADERS = ["Variant", "Use_R1_Upgrades"] + BACKTEST_HEADERS


def _years_between(d1, d2):
    return max((pd.to_datetime(d2) - pd.to_datetime(d1)).days / 365.25, 0.5)


def _spy_return(as_of, forward):
    spy = yf.Ticker("SPY")
    p0 = _price_on(spy, as_of)
    p1 = _price_on(spy, forward)
    return (p1 - p0) / p0 if (p0 > 0 and p1 > 0) else 0.0


def _average_ranks(values):
    """Assign 1-based average ranks to numeric values, handling ties."""
    indexed = sorted(enumerate(values), key=lambda pair: pair[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i + 1
        while j < len(indexed) and indexed[j][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[indexed[k][0]] = avg_rank
        i = j
    return ranks


def _spearman_rank_ic(xs, ys) -> float | None:
    """Pure-Python Spearman rank correlation returning None if < 2 valid pairs or zero variance."""
    pairs = []
    for x, y in zip(xs, ys):
        if x is None or y is None or isinstance(x, bool) or isinstance(y, bool):
            continue
        try:
            fx = float(x)
            fy = float(y)
        except (TypeError, ValueError):
            continue
        if math.isfinite(fx) and math.isfinite(fy):
            pairs.append((fx, fy))
    if len(pairs) < 2:
        return None
    rx = _average_ranks([p[0] for p in pairs])
    ry = _average_ranks([p[1] for p in pairs])
    mean_x = sum(rx) / len(rx)
    mean_y = sum(ry) / len(ry)
    num = sum((a - mean_x) * (b - mean_y) for a, b in zip(rx, ry))
    den_x = sum((a - mean_x) ** 2 for a in rx)
    den_y = sum((b - mean_y) ** 2 for b in ry)
    denom = math.sqrt(den_x * den_y)
    if denom <= 0.0:
        return None
    corr = num / denom
    return max(-1.0, min(1.0, corr))


def _strict_excess_return_hit(predicted_upside, excess_vs_spy) -> bool:
    """
    Strict excess-return directional hit:
      - predicted_upside > 0 -> excess_vs_spy > 0
      - predicted_upside < 0 -> excess_vs_spy < 0
      - predicted_upside == 0 -> False
    """
    try:
        pred = float(predicted_upside)
        alpha = float(excess_vs_spy)
    except (TypeError, ValueError):
        return False
    if not (math.isfinite(pred) and math.isfinite(alpha)):
        return False
    if pred > 0.0:
        return alpha > 0.0
    if pred < 0.0:
        return alpha < 0.0
    return False


def _parse_bool_flag(val):
    if isinstance(val, bool):
        return val
    if val is None:
        return None
    if isinstance(val, (int, float)):
        if isinstance(val, float) and math.isnan(val):
            return None
        return bool(val)
    s = str(val).strip().lower()
    if s in ("true", "1", "yes"):
        return True
    if s in ("false", "0", "no"):
        return False
    return None


def _compute_metrics_dict(df, spy_ret=None):
    """Compute aggregate scorecard metrics for a DataFrame of backtest rows."""
    if df is None or df.empty:
        return {
            "count": 0,
            "growth_mae": None,
            "mkt_growth_mae": None,
            "beat_mkt_pct": None,
            "margin_mae": None,
            "spearman_rank_ic": None,
            "excess_hit_rate": None,
            "directional_hit_rate": None,
            "long_short_spread": None,
            "undervalued_count": 0,
            "overvalued_count": 0,
            "undervalued_avg_return": None,
            "overvalued_avg_return": None,
            "undervalued_avg_alpha": None,
            "overvalued_avg_alpha": None,
            "spy_return": spy_ret,
        }

    n = len(df)
    model_growth_mae = float((df["Model_Pred_Growth"] - df["Actual_Realized_Rev_CAGR"]).abs().mean())
    mkt_growth_mae = float((df["Market_Implied_Growth"] - df["Actual_Realized_Rev_CAGR"]).abs().mean())
    beat_mkt_pct = float((df["Beat_Market_Growth_Forecast"] == True).mean())
    margin_mae = float((df["Model_Pred_Margin"] - df["Actual_Realized_Margin"]).abs().mean())

    undervalued = df[df["Model_Predicted_Upside"] > 0]
    overvalued = df[df["Model_Predicted_Upside"] <= 0]

    long_ret = float(undervalued["Realized_Return_Pct"].mean()) if not undervalued.empty else 0.0
    short_ret = float(overvalued["Realized_Return_Pct"].mean()) if not overvalued.empty else 0.0
    long_alpha = float(undervalued["Excess_Return_vs_SPY"].mean()) if not undervalued.empty else 0.0
    short_alpha = float(overvalued["Excess_Return_vs_SPY"].mean()) if not overvalued.empty else 0.0
    ls_spread = long_ret - short_ret

    if "Excess_Return_Hit" in df.columns:
        excess_hits = []
        for idx, row in df.iterrows():
            parsed = _parse_bool_flag(row["Excess_Return_Hit"])
            if parsed is None:
                parsed = _strict_excess_return_hit(
                    row["Model_Predicted_Upside"],
                    row["Excess_Return_vs_SPY"],
                )
            excess_hits.append(parsed)
    else:
        excess_hits = [
            _strict_excess_return_hit(row["Model_Predicted_Upside"], row["Excess_Return_vs_SPY"])
            for _, row in df.iterrows()
        ]
    excess_hit_rate = float(sum(1 for h in excess_hits if h) / n)

    if "Directional_Hit" in df.columns:
        dir_hit_rate = float(sum(1 for v in df["Directional_Hit"] if _parse_bool_flag(v) is True) / n)
    else:
        dir_hit_rate = None

    spearman_ic = _spearman_rank_ic(
        df["Model_Predicted_Upside"].tolist(),
        df["Excess_Return_vs_SPY"].tolist(),
    )

    avg_spy = (
        float(spy_ret)
        if spy_ret is not None
        else (float(df["SPY_Return_Pct"].mean()) if "SPY_Return_Pct" in df.columns else 0.0)
    )

    return {
        "count": int(n),
        "growth_mae": model_growth_mae,
        "mkt_growth_mae": mkt_growth_mae,
        "beat_mkt_pct": beat_mkt_pct,
        "margin_mae": margin_mae,
        "spearman_rank_ic": spearman_ic,
        "excess_hit_rate": excess_hit_rate,
        "directional_hit_rate": dir_hit_rate,
        "long_short_spread": ls_spread,
        "undervalued_count": int(len(undervalued)),
        "overvalued_count": int(len(overvalued)),
        "undervalued_avg_return": long_ret,
        "overvalued_avg_return": short_ret,
        "undervalued_avg_alpha": long_alpha,
        "overvalued_avg_alpha": short_alpha,
        "spy_return": avg_spy,
    }


def print_scorecard(df, spy_ret=None, *, title=None):
    if df.empty:
        print("\nNo backtest rows to summarize.")
        return

    m = _compute_metrics_dict(df, spy_ret=spy_ret)
    n = m["count"]
    unique_as_of = sorted({str(x) for x in df["As_Of_Date"].dropna().tolist()}) if "As_Of_Date" in df.columns else []
    unique_fwd = sorted({str(x) for x in df["Forward_Date"].dropna().tolist()}) if "Forward_Date" in df.columns else []
    is_multi = len(unique_as_of) > 1
    window_lbl = (
        f"{unique_as_of[0]} -> {unique_fwd[0]}"
        if len(unique_as_of) == 1 and unique_fwd
        else f"{', '.join(unique_as_of)} -> {', '.join(unique_fwd)}"
    )
    ic_str = f"{m['spearman_rank_ic']:+.3f}" if m["spearman_rank_ic"] is not None else "n/a"
    excess_hits_int = int(round(m["excess_hit_rate"] * n))
    header_title = title or f"BLIND FUNDAMENTAL & VALUATION BACKTEST SCORECARD ({n} Evaluations)"

    print("\n" + "=" * 96)
    print(f"  {header_title}")
    print(f"  Window: {window_lbl} | S&P 500 (SPY) Return: {m['spy_return']:+.1%}")
    print("=" * 96)

    print("\n1. PILLAR A & B — FUNDAMENTAL FORECAST ACCURACY (Blind Model vs. Market Implied)")
    print(f"   - Model Revenue Growth MAE vs. Actual CAGR     : {m['growth_mae']:.2%}")
    print(f"   - Market-Implied Growth MAE vs. Actual CAGR    : {m['mkt_growth_mae']:.2%}")
    print(f"   - Model Beat Market's Implied Growth Forecast  : {m['beat_mkt_pct']:.1%} ({int(round(m['beat_mkt_pct'] * n))}/{n} runs)")
    print(f"   - Model Target Operating Margin MAE vs. Actual : {m['margin_mae']:.2%}")

    print("\n2. PILLAR C — VALUATION SIGNAL & PORTFOLIO PERFORMANCE")
    print(f"   - Undervalued Basket ({m['undervalued_count']} runs) Avg Return     : {m['undervalued_avg_return']:+.1%} (Alpha vs SPY: {m['undervalued_avg_alpha']:+.1%})")
    print(f"   - Overvalued Basket  ({m['overvalued_count']} runs) Avg Return     : {m['overvalued_avg_return']:+.1%} (Alpha vs SPY: {m['overvalued_avg_alpha']:+.1%})")
    print(f"   - Long Undervalued / Short Overvalued Spread   : {m['long_short_spread']:+.1%}")
    print(f"   - Spearman Rank IC (Pred Upside vs Alpha)      : {ic_str}")
    print(f"   - Strict Excess-Return Hit Rate                : {m['excess_hit_rate']:.1%} ({excess_hits_int}/{n} runs)")
    if m["directional_hit_rate"] is not None:
        dir_hits_int = int(round(m["directional_hit_rate"] * n))
        print(f"   - Directional Hit Rate (Legacy)                : {m['directional_hit_rate']:.1%} ({dir_hits_int}/{n} runs)")

    print("\n3. COMPANY-BY-COMPANY BREAKDOWN")
    print("-" * 96)
    if is_multi:
        print(f"{'Ticker':<6} {'As_Of':<10} {'Signal':<11} {'Pred_g':>7} {'Mkt_g':>7} {'Act_g':>7} | {'Pred_Mgn':>8} {'Act_Mgn':>8} | {'Pred_Up':>8} {'Act_Ret':>8} {'vs_SPY':>8}")
    else:
        print(f"{'Ticker':<6} {'Signal':<11} {'Pred_g':>7} {'Mkt_g':>7} {'Act_g':>7} | {'Pred_Mgn':>8} {'Act_Mgn':>8} | {'Pred_Up':>8} {'Act_Ret':>8} {'vs_SPY':>8}")
    print("-" * 96)
    for _, r in df.iterrows():
        prefix = f"{r['Ticker']:<6} {str(r['As_Of_Date']):<10} " if is_multi else f"{r['Ticker']:<6} "
        print(
            f"{prefix}{r['Signal']:<11} "
            f"{r['Model_Pred_Growth']:>6.1%} {r['Market_Implied_Growth']:>6.1%} {r['Actual_Realized_Rev_CAGR']:>6.1%} | "
            f"{r['Model_Pred_Margin']:>7.1%} {r['Actual_Realized_Margin']:>7.1%} | "
            f"{r['Model_Predicted_Upside']:>+7.1%} {r['Realized_Return_Pct']:>+7.1%} {r['Excess_Return_vs_SPY']:>+7.1%}"
        )
    print("=" * 96 + "\n")


def _build_backtest_row(
    *,
    ticker,
    as_of,
    forward,
    anonymize,
    hist_price,
    fwd_price,
    spy_ret,
    years_elapsed,
    result,
    now_data,
):
    bear_val = result["valuations"]["Bear"]["intrinsic_value"]
    base_val = result["valuations"]["Base"]["intrinsic_value"]
    bull_val = result["valuations"]["Bull"]["intrinsic_value"]

    pred_g = result["valuations"]["Base"]["assigned_growth"]
    pred_margin = result["valuations"]["Base"]["assigned_margin"]
    mkt_g = result.get("market_implied_growth")
    if mkt_g is None:
        mkt_g = pred_g

    rev_then = result["fundamentals"]["base_revenue"]
    margin_then = result["fundamentals"]["current_adj_margin"]
    rnd_life = result["fundamentals"]["rnd_life"]

    rev_now = now_data["base_revenue"]
    rnd_now = capitalize_rnd(now_data["base_ebit"], now_data["rnd_history"], rnd_life)
    actual_margin_now = rnd_now.adjusted_ebit / rev_now if rev_now > 0 else 0.0
    actual_rev_cagr = (
        (rev_now / rev_then) ** (1.0 / years_elapsed) - 1.0
        if (rev_then > 0 and rev_now > 0)
        else 0.0
    )

    realized_return = (fwd_price - hist_price) / hist_price
    excess_vs_spy = realized_return - spy_ret
    predicted_upside = (base_val - hist_price) / hist_price

    if predicted_upside > 0.05:
        signal = "UNDERVALUED"
    elif predicted_upside < -0.05:
        signal = "OVERVALUED"
    else:
        signal = "FAIR_VALUE"

    # Legacy directional hit: if undervalued, did it rise (or beat SPY)? If overvalued, did it lag SPY (or fall)?
    if predicted_upside >= 0:
        directional_hit = (realized_return > 0) or (excess_vs_spy > 0)
    else:
        directional_hit = (realized_return < 0) or (excess_vs_spy < 0)

    excess_return_hit = _strict_excess_return_hit(predicted_upside, excess_vs_spy)
    beat_mkt_growth = abs(pred_g - actual_rev_cagr) <= abs(mkt_g - actual_rev_cagr)

    return [
        ticker, result["industry"], as_of, forward, anonymize,
        round(hist_price, 4), round(fwd_price, 4),
        round(bear_val, 4), round(base_val, 4), round(bull_val, 4),
        signal, round(predicted_upside, 4), round(realized_return, 4),
        round(spy_ret, 4), round(excess_vs_spy, 4),
        directional_hit, excess_return_hit,
        round(pred_g, 4), round(mkt_g, 4), round(actual_rev_cagr, 4), beat_mkt_growth,
        round(margin_then, 4), round(pred_margin, 4), round(actual_margin_now, 4),
    ]


def _call_value_company(
    ticker,
    *,
    as_of,
    verbose,
    anonymize,
    use_r1_upgrades=None,
    prefetched_company=None,
    prefetched_sec=None,
):
    """Invoke `value_company` cleanly across both current and R1-upgraded signatures/mocks."""
    sig = inspect.signature(value_company)
    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    kwargs = {"as_of": as_of, "verbose": verbose, "anonymize": anonymize}
    if use_r1_upgrades is not None and (has_var_kw or "use_r1_upgrades" in params):
        kwargs["use_r1_upgrades"] = use_r1_upgrades
    if prefetched_company is not None and (has_var_kw or "prefetched_company" in params):
        kwargs["prefetched_company"] = prefetched_company
    if prefetched_sec is not None and (has_var_kw or "prefetched_sec" in params):
        kwargs["prefetched_sec"] = prefetched_sec
    return value_company(ticker, **kwargs)


def run_historical_backtest(tickers, as_of=AS_OF_DATE, forward=FORWARD_DATE, anonymize=True, fresh=False):
    if fresh and os.path.exists(OUTPUT_FILE):
        os.remove(OUTPUT_FILE)

    existing = set()
    if os.path.exists(OUTPUT_FILE):
        try:
            df_existing = pd.read_csv(OUTPUT_FILE)
            if set(BACKTEST_HEADERS).issubset(df_existing.columns):
                existing = set(zip(df_existing["Ticker"].astype(str), df_existing["As_Of_Date"].astype(str)))
            elif set(LEGACY_BACKTEST_HEADERS).issubset(df_existing.columns):
                df_existing["Excess_Return_Hit"] = [
                    _strict_excess_return_hit(r["Model_Predicted_Upside"], r["Excess_Return_vs_SPY"])
                    for _, r in df_existing.iterrows()
                ]
                df_existing = df_existing[BACKTEST_HEADERS]
                tmp_path = OUTPUT_FILE + ".tmp"
                df_existing.to_csv(tmp_path, index=False)
                os.replace(tmp_path, OUTPUT_FILE)
                existing = set(zip(df_existing["Ticker"].astype(str), df_existing["As_Of_Date"].astype(str)))
            else:
                os.remove(OUTPUT_FILE)
        except Exception:
            if os.path.exists(OUTPUT_FILE):
                os.remove(OUTPUT_FILE)

    if not os.path.exists(OUTPUT_FILE):
        with open(OUTPUT_FILE, mode="w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(BACKTEST_HEADERS)
            f.flush()

    spy_ret = _spy_return(as_of, forward)
    years_elapsed = _years_between(as_of, forward)
    print(f"Benchmark SPY Return ({as_of} -> {forward}, {years_elapsed:.2f} yrs): {spy_ret:+.2%}")

    for ticker in tickers:
        if (ticker, as_of) in existing:
            print(f"[{ticker}] Already backtested for {as_of}; skipping.")
            continue
        try:
            stock = yf.Ticker(ticker)
            hist_price = _price_on(stock, as_of)
            fwd_price = _price_on(stock, forward)
            if hist_price <= 0 or fwd_price <= 0:
                print(f"[{ticker}] Missing historical or forward price; skipping.")
                continue

            # 1. Run blind point-in-time valuation strictly as of `as_of`
            result = _call_value_company(ticker, as_of=as_of, verbose=True, anonymize=anonymize)

            # 2. Fetch actual realized fundamentals strictly as of `forward`
            now_data = fetch_company_data(ticker, as_of=forward)

            # 3. Compute return & accuracy metrics
            row = _build_backtest_row(
                ticker=ticker,
                as_of=as_of,
                forward=forward,
                anonymize=anonymize,
                hist_price=hist_price,
                fwd_price=fwd_price,
                spy_ret=spy_ret,
                years_elapsed=years_elapsed,
                result=result,
                now_data=now_data,
            )
            with open(OUTPUT_FILE, mode="a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(row)
                f.flush()
            existing.add((ticker, as_of))

            base_val = result["valuations"]["Base"]["intrinsic_value"]
            pred_g = result["valuations"]["Base"]["assigned_growth"]
            pred_margin = result["valuations"]["Base"]["assigned_margin"]
            mkt_g = result.get("market_implied_growth")
            if mkt_g is None:
                mkt_g = pred_g
            signal = row[10]
            predicted_upside = row[11]
            realized_return = row[12]
            excess_vs_spy = row[14]
            actual_rev_cagr = row[19]
            actual_margin_now = row[23]
            print(
                f"[{ticker}] {signal} | Base ${base_val:,.2f} vs Px ${hist_price:,.2f} ({predicted_upside:+.1%}) "
                f"| Return: {realized_return:+.1%} (vs SPY {excess_vs_spy:+.1%})\n"
                f"      Growth: Pred {pred_g:.1%} vs Mkt-Implied {mkt_g:.1%} vs Actual {actual_rev_cagr:.1%} "
                f"| Margin: Pred {pred_margin:.1%} vs Actual {actual_margin_now:.1%}"
            )
        except SkipTicker as e:
            print(f"[{ticker}] Skipped: {e}")
        except Exception as e:
            print(f"[{ticker}] Failed backtest: {e}")

        time.sleep(DELAY_SECONDS)

    if os.path.exists(OUTPUT_FILE):
        df_final = pd.read_csv(OUTPUT_FILE)
        df_final = df_final[df_final["As_Of_Date"] == as_of]
        print_scorecard(df_final, spy_ret)


def _is_transient_sec_error(exc_or_warnings):
    text = str(exc_or_warnings).lower()
    return any(tok in text for tok in ("429", "503", "too many requests", "rate limit", "timeout", "timed out"))


def _extract_sec_with_rate_limit(ticker, company, as_of, anonymize, last_sec_ts_ref, max_retries=3, sec_lock=None):
    """Fetch SEC filings once per (ticker, as_of) while respecting SEC_IDENTITY, >=1.2s delay, and backoff."""
    lock_ctx = sec_lock if sec_lock is not None else contextlib.nullcontext()
    with lock_ctx:
        try:
            from edgar import set_identity
            set_identity(config.SEC_IDENTITY)
        except Exception:
            pass

        for attempt in range(max_retries + 1):
            elapsed = time.monotonic() - last_sec_ts_ref[0]
            if last_sec_ts_ref[0] > 0.0 and elapsed < SEC_DELAY_SECONDS:
                time.sleep(SEC_DELAY_SECONDS - elapsed)
            last_sec_ts_ref[0] = time.monotonic()
            try:
                sec = _extract_sec_filings(ticker, company, as_of=as_of, anonymize=anonymize)
                warnings = (sec or {}).get("extraction_warnings") or []
                has_text = any((sec or {}).get(k, "").strip() for k in ("item1", "item1a", "item7", "tenq_mda", "eightk_text"))
                if (not has_text) and warnings and any(_is_transient_sec_error(w) for w in warnings) and attempt < max_retries:
                    time.sleep(2.0 * (2 ** attempt))
                    continue
                return sec
            except Exception as exc:
                if _is_transient_sec_error(exc) and attempt < max_retries:
                    time.sleep(2.0 * (2 ** attempt))
                    continue
                raise
        return _extract_sec_filings(ticker, company, as_of=as_of, anonymize=anonymize)


def compute_ab_summary(df_ab):
    """Compute overall and per-cohort A (baseline) vs B (upgraded) comparison summary."""
    def _compare(sub_df):
        base_df = sub_df[sub_df["Variant"] == "baseline"]
        upg_df = sub_df[sub_df["Variant"] == "upgraded"]
        base_m = _compute_metrics_dict(base_df)
        upg_m = _compute_metrics_dict(upg_df)
        delta = {}
        for k in (
            "growth_mae",
            "mkt_growth_mae",
            "beat_mkt_pct",
            "margin_mae",
            "spearman_rank_ic",
            "excess_hit_rate",
            "directional_hit_rate",
            "long_short_spread",
        ):
            bv = base_m.get(k)
            uv = upg_m.get(k)
            delta[k] = (uv - bv) if (bv is not None and uv is not None) else None
        return {
            "baseline": base_m,
            "upgraded": upg_m,
            "delta_upgraded_minus_baseline": delta,
        }

    if df_ab is None or df_ab.empty:
        return {"overall": _compare(pd.DataFrame(columns=AB_HEADERS)), "by_cohort": {}}

    by_cohort = {}
    for as_of_val, grp in df_ab.groupby("As_Of_Date", sort=True):
        by_cohort[str(as_of_val)] = _compare(grp)

    return {
        "overall": _compare(df_ab),
        "by_cohort": by_cohort,
    }


def print_ab_scorecard(summary):
    overall = summary.get("overall") or {}
    base = overall.get("baseline") or {}
    upg = overall.get("upgraded") or {}
    delta = overall.get("delta_upgraded_minus_baseline") or {}

    def _fmt(val, fmt_str):
        return format(val, fmt_str) if val is not None else "n/a"

    print("\n" + "=" * 96)
    print(f"  MULTI-COHORT A/B BLIND BACKTEST SCORECARD (Baseline n={base.get('count', 0)} vs Upgraded n={upg.get('count', 0)})")
    print("=" * 96)
    print(f"{'Metric':<42} {'Baseline (A)':>14} {'Upgraded (B)':>14} {'Delta (B - A)':>16}")
    print("-" * 96)
    rows = [
        ("Revenue Growth MAE", "growth_mae", ".2%", "+.2%"),
        ("Market-Implied Growth MAE", "mkt_growth_mae", ".2%", "+.2%"),
        ("Beat Market Growth Forecast %", "beat_mkt_pct", ".1%", "+.1%"),
        ("Operating Margin MAE", "margin_mae", ".2%", "+.2%"),
        ("Spearman Rank IC (Upside vs Alpha)", "spearman_rank_ic", "+.3f", "+.3f"),
        ("Strict Excess-Return Hit Rate", "excess_hit_rate", ".1%", "+.1%"),
        ("Directional Hit Rate (Legacy)", "directional_hit_rate", ".1%", "+.1%"),
        ("Long / Short Portfolio Spread", "long_short_spread", "+.1%", "+.1%"),
    ]
    for label, key, fmt_s, dfmt_s in rows:
        print(f"{label:<42} {_fmt(base.get(key), fmt_s):>14} {_fmt(upg.get(key), fmt_s):>14} {_fmt(delta.get(key), dfmt_s):>16}")

    by_cohort = summary.get("by_cohort") or {}
    if by_cohort:
        print("\nPER-COHORT BREAKDOWN:")
        print("-" * 96)
        for cohort, c_data in sorted(by_cohort.items()):
            cb = c_data.get("baseline") or {}
            cu = c_data.get("upgraded") or {}
            print(
                f"  Cohort {cohort}: "
                f"Baseline (n={cb.get('count', 0)}, GrowthMAE={_fmt(cb.get('growth_mae'), '.2%')}, MarginMAE={_fmt(cb.get('margin_mae'), '.2%')}, IC={_fmt(cb.get('spearman_rank_ic'), '+.3f')}, AlphaHit={_fmt(cb.get('excess_hit_rate'), '.1%')}) | "
                f"Upgraded (n={cu.get('count', 0)}, GrowthMAE={_fmt(cu.get('growth_mae'), '.2%')}, MarginMAE={_fmt(cu.get('margin_mae'), '.2%')}, IC={_fmt(cu.get('spearman_rank_ic'), '+.3f')}, AlphaHit={_fmt(cu.get('excess_hit_rate'), '.1%')})"
            )
    print("=" * 96 + "\n")


def _atomic_write_json(path, payload):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


def _atomic_write_csv(path, df, columns):
    tmp = path + ".tmp"
    df[columns].to_csv(tmp, index=False)
    os.replace(tmp, path)


def run_ab_backtest(
    tickers=None,
    cohorts=None,
    forward=FORWARD_DATE,
    anonymize=True,
    fresh=False,
    limit=None,
    workers=1,
    output_file=AB_OUTPUT_FILE,
    summary_file=AB_SUMMARY_FILE,
    dashboard_file=OUTPUT_FILE,
    update_dashboard=True,
):
    """
    Resumable multi-cohort A/B blind backtest comparing:
      - `baseline`: `use_r1_upgrades=False`
      - `upgraded`: `use_r1_upgrades=True`
    Fetches yfinance as-of, forward realized data (`as_of=forward`), prices, and SEC filings
    once per `(ticker, as_of)` and flushes every `(Variant, Ticker, As_Of_Date)` row immediately.
    Supports thread-safe parallel execution via `workers > 1` with serialized SEC rate-limiting
    (`sec_lock`) and locked CSV row appends (`csv_lock`).
    """
    tickers = list(tickers or DEFAULT_AB_UNIVERSE)
    cohorts = list(cohorts or DEFAULT_AB_COHORTS)
    pairs = [(t, c) for c in cohorts for t in tickers]
    if limit is not None and limit > 0:
        pairs = pairs[:limit]

    max_workers = max(1, int(workers or 1))

    if fresh and os.path.exists(output_file):
        os.remove(output_file)

    existing_keys = set()
    if os.path.exists(output_file):
        try:
            df_existing = pd.read_csv(output_file)
            if set(AB_HEADERS).issubset(df_existing.columns):
                existing_keys = set(
                    zip(
                        df_existing["Variant"].astype(str),
                        df_existing["Ticker"].astype(str),
                        df_existing["As_Of_Date"].astype(str),
                    )
                )
            else:
                os.remove(output_file)
        except Exception:
            if os.path.exists(output_file):
                os.remove(output_file)

    if not os.path.exists(output_file):
        with open(output_file, mode="w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(AB_HEADERS)
            f.flush()

    active_cohorts = []
    for _, c in pairs:
        if c not in active_cohorts:
            active_cohorts.append(c)

    spy_returns = {}
    years_by_cohort = {}
    for as_of in active_cohorts:
        spy_returns[as_of] = _spy_return(as_of, forward)
        years_by_cohort[as_of] = _years_between(as_of, forward)
        print(f"Benchmark SPY Return ({as_of} -> {forward}, {years_by_cohort[as_of]:.2f} yrs): {spy_returns[as_of]:+.2%}")

    last_sec_ts_ref = [0.0]
    sec_lock = threading.Lock()
    csv_lock = threading.Lock()
    print_lock = threading.Lock()

    def _safe_print(msg):
        with print_lock:
            print(msg, flush=True)

    def _process_pair(idx, ticker, as_of):
        with csv_lock:
            need_baseline = ("baseline", ticker, as_of) not in existing_keys
            need_upgraded = ("upgraded", ticker, as_of) not in existing_keys
        if not need_baseline and not need_upgraded:
            _safe_print(f"[{idx}/{len(pairs)}] [{ticker} @ {as_of}] Both A/B variants already completed; skipping.")
            return

        try:
            stock = yf.Ticker(ticker)
            hist_price = _price_on(stock, as_of)
            fwd_price = _price_on(stock, forward)
            if hist_price <= 0 or fwd_price <= 0:
                _safe_print(f"[{idx}/{len(pairs)}] [{ticker} @ {as_of}] Missing historical or forward price; skipping.")
                return

            company_asof = fetch_company_data(ticker, as_of=as_of)
            now_data = fetch_company_data(ticker, as_of=forward)
            prefetched_sec = _extract_sec_with_rate_limit(
                ticker,
                company_asof,
                as_of=as_of,
                anonymize=anonymize,
                last_sec_ts_ref=last_sec_ts_ref,
                sec_lock=sec_lock,
            )

            spy_ret = spy_returns[as_of]
            years_elapsed = years_by_cohort[as_of]

            for variant, use_r1 in (("baseline", False), ("upgraded", True)):
                with csv_lock:
                    if (variant, ticker, as_of) in existing_keys:
                        continue
                try:
                    result = _call_value_company(
                        ticker,
                        as_of=as_of,
                        verbose=False,
                        anonymize=anonymize,
                        use_r1_upgrades=use_r1,
                        prefetched_company=copy.deepcopy(company_asof),
                        prefetched_sec=copy.deepcopy(prefetched_sec),
                    )
                    row = _build_backtest_row(
                        ticker=ticker,
                        as_of=as_of,
                        forward=forward,
                        anonymize=anonymize,
                        hist_price=hist_price,
                        fwd_price=fwd_price,
                        spy_ret=spy_ret,
                        years_elapsed=years_elapsed,
                        result=result,
                        now_data=now_data,
                    )
                    with csv_lock:
                        if (variant, ticker, as_of) not in existing_keys:
                            with open(output_file, mode="a", newline="", encoding="utf-8") as f:
                                csv.writer(f).writerow([variant, use_r1] + row)
                                f.flush()
                            existing_keys.add((variant, ticker, as_of))

                    _safe_print(
                        f"[{idx}/{len(pairs)}] [{ticker} @ {as_of}] ({variant}) {row[10]} | "
                        f"Upside {row[11]:+.1%} | Ret {row[12]:+.1%} (Alpha {row[14]:+.1%})"
                    )
                except SkipTicker as e:
                    _safe_print(f"[{idx}/{len(pairs)}] [{ticker} @ {as_of}] ({variant}) Skipped: {e}")
                except Exception as e:
                    _safe_print(f"[{idx}/{len(pairs)}] [{ticker} @ {as_of}] ({variant}) Failed: {e}")
        except SkipTicker as e:
            _safe_print(f"[{idx}/{len(pairs)}] [{ticker} @ {as_of}] Skipped prefetch: {e}")
        except Exception as e:
            _safe_print(f"[{idx}/{len(pairs)}] [{ticker} @ {as_of}] Failed prefetch: {e}")

        if max_workers == 1:
            time.sleep(DELAY_SECONDS)

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(_process_pair, idx, ticker, as_of)
            for idx, (ticker, as_of) in enumerate(pairs, start=1)
        ]
        for fut in futures:
            fut.result()

    if os.path.exists(output_file):
        df_ab = pd.read_csv(output_file)
        summary = compute_ab_summary(df_ab)
        _atomic_write_json(summary_file, summary)
        print_ab_scorecard(summary)

        if update_dashboard and not df_ab.empty:
            df_upgraded = df_ab[df_ab["Variant"] == "upgraded"].copy()
            if not df_upgraded.empty:
                _atomic_write_csv(dashboard_file, df_upgraded, BACKTEST_HEADERS)
                print(f"Updated dashboard CSV `{dashboard_file}` with {len(df_upgraded)} upgraded multi-cohort rows.")
        return summary
    return {}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Blind Historical Fundamental & Valuation Backtester")
    parser.add_argument("--tickers", nargs="+", default=None, help="Tickers to backtest")
    parser.add_argument("--as-of", default=AS_OF_DATE, help="Historical cutoff date (YYYY-MM-DD)")
    parser.add_argument("--forward", default=FORWARD_DATE, help="Forward evaluation date (YYYY-MM-DD)")
    parser.add_argument("--no-anonymize", action="store_true", help="Disable company name/date scrubbing")
    parser.add_argument("--fresh", action="store_true", help="Overwrite existing backtest CSV")
    parser.add_argument("--ab", action="store_true", help="Run resumable multi-cohort A/B blind backtest")
    parser.add_argument("--cohorts", nargs="+", default=DEFAULT_AB_COHORTS, help="Cutoff dates for --ab mode")
    parser.add_argument("--limit", type=int, default=None, help="Max (ticker, cohort) pairs in --ab mode")
    parser.add_argument("--workers", type=int, default=1, help="Number of concurrent worker threads for --ab mode (default: 1)")
    parser.add_argument(
        "--update-dashboard",
        dest="update_dashboard",
        action="store_true",
        default=True,
        help="Write upgraded multi-cohort rows to historical_backtest_results.csv after --ab (default: True)",
    )
    parser.add_argument(
        "--no-update-dashboard",
        dest="update_dashboard",
        action="store_false",
        help="Do not overwrite historical_backtest_results.csv after --ab",
    )
    args = parser.parse_args()

    if args.ab:
        run_ab_backtest(
            tickers=args.tickers or DEFAULT_AB_UNIVERSE,
            cohorts=args.cohorts,
            forward=args.forward,
            anonymize=not args.no_anonymize,
            fresh=args.fresh,
            limit=args.limit,
            workers=args.workers,
            update_dashboard=args.update_dashboard,
        )
    else:
        run_historical_backtest(
            args.tickers or DEFAULT_MIDCAP_UNIVERSE,
            as_of=args.as_of,
            forward=args.forward,
            anonymize=not args.no_anonymize,
            fresh=args.fresh,
        )
