"""
Interactive Damodaran Valuation Web Dashboard Server.

Features:
  - Serves the single-page visual dashboard at http://localhost:8050
  - Browses all 400+ companies in `valuation_results_matrix.json`
  - Auto-hydrates full 10-year Ginzu DCF tables, ROIC trajectories, Equity Bridges,
    Reverse-DCF implied growth, and 2D sensitivity heatmaps on click (no LLM wait required
    for existing tickers)
  - Runs full live AI valuations (SEC Evidence Extractor -> Evidence-Grounded Valuation -> 3P Critique -> Ginzu DCF)
  - Provides a <5ms `/api/simulate` endpoint for live What-If sliders & 5x5 Sensitivity Heatmaps
  - Visualizes the 3-Pillar Blind Backtest Scorecard (`historical_backtest_results.csv`)

Run:
    .venv\\Scripts\\python.exe app.py
"""
import gzip
import importlib.util
import json
import math
import os
import shutil
import sys
import tempfile
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import pandas as pd

import config
from config import get_risk_free_rate
from main import (
    INDUSTRY_CACHE_FILE,
    MissingDependencyError,
    SkipTicker,
    _industry_stats,
    company_snapshot_from_data,
    fetch_company_data,
    has_real_sec_sources,
    industry_benchmarks_from_stats,
    load_industry_table,
    value_company,
)
from storage import ValuationStore
from valuation_logic import (
    NarrativeStory,
    ScenarioAssumptions,
    StudyContext,
    ValuationModel,
    ValuationStudy,
    _diagnostic_card_from_mapping,
    ginzu_demo_study,
    shift_legacy_gaap_margin,
    simulate_what_if,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MATRIX_FILE = os.path.join(BASE_DIR, "valuation_results_matrix.json")
DB_FILE = None
GZIP_DB_SNAPSHOT = os.path.join(BASE_DIR, "data", "valuation_studio.db.gz")
BACKTEST_FILE = os.path.join(BASE_DIR, "historical_backtest_results.csv")
TEMPLATE_FILE = os.path.join(BASE_DIR, "templates", "index.html")
PORT = 8050

_DB_PREPARE_LOCK = threading.Lock()
_TMP_RUNTIME_DB = os.path.join(tempfile.gettempdir(), "valuation_studio_runtime.db")

SHOWCASE_MODE_MESSAGE = (
    "Live AI valuations are disabled in the public showcase to protect API credits. "
    "Explore all 347 pre-computed studies, interactive What-If & Reverse-DCF heatmaps, "
    "and the 110-equity Blind Backtest Lab — or clone github.com/iam-tanveer/valuation-studio "
    "to run live Gemini + SEC EDGAR valuations locally."
)


def is_showcase_mode() -> bool:
    """Return True when live LLM/SEC valuations should be disabled (default on Vercel)."""
    raw = (os.getenv("VALUATION_SHOWCASE_MODE") or "").strip().lower()
    if raw in ("1", "true", "yes"):
        return True
    if raw in ("0", "false", "no"):
        return False
    return bool(os.getenv("VERCEL"))


def _ensure_writable_runtime_db(source_db: str) -> str:
    """Materialize a writable SQLite copy in temp storage for read-only deployments."""
    with _DB_PREPARE_LOCK:
        if os.path.exists(_TMP_RUNTIME_DB) and os.path.getsize(_TMP_RUNTIME_DB) > 0:
            return _TMP_RUNTIME_DB
        tmp_stage = f"{_TMP_RUNTIME_DB}.{os.getpid()}.tmp"
        if os.path.exists(source_db):
            shutil.copyfile(source_db, tmp_stage)
            os.replace(tmp_stage, _TMP_RUNTIME_DB)
        elif os.path.exists(GZIP_DB_SNAPSHOT):
            with gzip.open(GZIP_DB_SNAPSHOT, "rb") as src, open(tmp_stage, "wb") as dst:
                shutil.copyfileobj(src, dst)
            os.replace(tmp_stage, _TMP_RUNTIME_DB)
        return _TMP_RUNTIME_DB


def _active_db_path():
    if DB_FILE:
        return DB_FILE
    local_db = os.path.join(os.path.dirname(os.path.abspath(MATRIX_FILE)), "valuation_studio.db")
    is_default_matrix = os.path.abspath(MATRIX_FILE) == os.path.abspath(
        os.path.join(BASE_DIR, "valuation_results_matrix.json")
    )
    if os.getenv("VERCEL") and is_default_matrix:
        return _ensure_writable_runtime_db(local_db)
    if not os.path.exists(local_db) and is_default_matrix and os.path.exists(GZIP_DB_SNAPSHOT):
        return _ensure_writable_runtime_db(local_db)
    return local_db


def _get_store():
    store = ValuationStore(_active_db_path())
    store.import_legacy_matrix_json(MATRIX_FILE)
    return store


def _load_json(path, default):
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return default


def _scenario_from_saved_study(scen_dict, base_v, industry, model, *, is_legacy_study):
    """Build ScenarioAssumptions from a saved Bear/Base/Bull Valuation Result."""
    def _pick(key, default):
        if scen_dict.get(key) is not None:
            return scen_dict[key]
        if base_v.get(key) is not None:
            return base_v[key]
        return default

    g_cagr = float(_pick("assigned_growth", 0.06))
    g_y1_raw = scen_dict.get("assigned_growth_y1")
    g_y1 = float(g_y1_raw) if g_y1_raw is not None else g_cagr

    default_margin = max(model.base.accounting.current_adj_margin, 0.10)
    raw_margin = float(_pick("assigned_margin", default_margin))
    # Legacy batch Valuation Studies estimated GAAP margins before R&D capitalization; shift to R&D-adjusted basis
    target_margin = (
        shift_legacy_gaap_margin(raw_margin, model.base)
        if is_legacy_study
        else raw_margin
    )

    s2c = float(_pick("assigned_sales_to_cap", industry.get("sales_to_capital") or 1.5))
    conv = int(_pick("year_of_convergence", 5))
    raw_p_fail = scen_dict.get("probability_of_failure")
    p_fail = (
        None
        if (raw_p_fail is None or ("equity_bridge" not in scen_dict and raw_p_fail == 0.0))
        else float(raw_p_fail)
    )
    raw_adv = scen_dict.get("has_sustainable_advantage")
    has_adv = raw_adv if isinstance(raw_adv, bool) else None

    return ScenarioAssumptions(
        revenue_growth_next_year=g_y1,
        revenue_cagr_2_5=g_cagr,
        target_operating_margin=target_margin,
        year_of_convergence=conv,
        sales_to_capital_ratio=s2c,
        has_sustainable_advantage=has_adv,
        probability_of_failure=p_fail,
    )


def _context_from_saved_study(ticker, saved_study, company, industry, base_scen):
    """Build StudyContext from a saved Valuation Study, fetched company metadata, and industry anchors."""
    narr = saved_study.get("narrative") or {}
    moat_class = narr["moat_class"] if narr.get("moat_class") is not None else "strong_moat"
    raw_adv = narr.get("has_sustainable_advantage")
    has_moat = bool(raw_adv) if raw_adv is not None else (moat_class in ("strong_moat", "monopoly_pricing"))
    ind_name = industry["industry"]

    benchmarks = industry_benchmarks_from_stats(industry)
    story = NarrativeStory(
        lifecycle=narr["lifecycle"] if narr.get("lifecycle") is not None else "mature_stable",
        tam_growth=narr["tam_growth"] if narr.get("tam_growth") is not None else "moderate_growth",
        moat_class=moat_class,
        capital_intensity=narr["capital_intensity"] if narr.get("capital_intensity") is not None else "moderate_capex",
        reasoning=narr.get("reasoning") or (
            f"Saved {ind_name} valuation hydrated with live TTM financials and R&D capitalization."
        ),
        has_sustainable_advantage=has_moat,
        numbers_rationale=narr.get("numbers_rationale") or (
            f"Base case projects {base_scen.revenue_cagr_2_5:.1%} 5-year revenue CAGR, "
            f"{base_scen.target_operating_margin:.1%} target operating margin, and "
            f"{base_scen.sales_to_capital_ratio:.2f}x sales-to-capital."
        ),
        driver_hypotheses=narr.get("driver_hypotheses"),
        signposts=tuple(narr.get("signposts") or ()),
        scenario_narratives=narr.get("scenario_narratives"),
    )
    return StudyContext(
        ticker=ticker,
        name=company.get("name") or ticker,
        as_of=saved_study.get("as_of"),
        anonymized=bool(saved_study.get("anonymized", False)),
        industry_benchmarks=benchmarks,
        narrative=story,
        hist_revenue_cagr=company.get("hist_revenue_cagr", 0.0),
        hist_avg_margin=company.get("hist_avg_margin", 0.0),
        fcf_margin=company.get("fcf_margin", 0.0),
        evidence_dossier=saved_study.get("evidence_dossier"),
        historical_dna=saved_study.get("historical_dna"),
        consensus_estimates=saved_study.get("consensus_estimates"),
        critique_revision=saved_study.get("critique_revision"),
        market_story_synthesis=saved_study.get("market_story_synthesis"),
    )


def hydrate_saved_company(ticker, saved_study):
    """
    Refresh a cached modern `ValuationStudy` via `ValuationStudy.from_dict`, or reconstruct a
    legacy `Valuation Study` from live financials and saved Bear/Base/Bull drivers via `ValuationModel`.
    """
    vals_raw = saved_study.get("valuations") or {}
    base_v = vals_raw.get("Base") or {}
    if base_v.get("projection") and saved_study.get("base_payload"):
        study_data = saved_study if saved_study.get("ticker") else {**saved_study, "ticker": ticker}
        return ValuationStudy.from_dict(
            study_data,
            fallback_policy=config.VALUATION_POLICY,
            include_sensitivity=True,
            include_monte_carlo=True,
        ).to_dict(include_sensitivity=True)

    company = fetch_company_data(ticker, saved_study.get("as_of"))
    rf = saved_study.get("risk_free_rate") or get_risk_free_rate(saved_study.get("as_of"))
    df_ind = load_industry_table()
    ind_cache = _load_json(INDUSTRY_CACHE_FILE, {})
    ind_name = saved_study.get("industry") or ind_cache.get(ticker) or "Total Market (without financials)"
    if ind_name not in df_ind.index:
        ind_name = "Total Market (without financials)"
    industry = _industry_stats(df_ind, ind_name)

    is_legacy_study = "fundamentals" not in saved_study
    snapshot = company_snapshot_from_data(company, industry, rf)
    model = ValuationModel(snapshot, config.VALUATION_POLICY)

    scenarios = {
        name: _scenario_from_saved_study(
            vals_raw.get(name) or base_v,
            base_v,
            industry,
            model,
            is_legacy_study=is_legacy_study,
        )
        for name in ("Bear", "Base", "Bull")
    }
    context = _context_from_saved_study(ticker, saved_study, company, industry, scenarios["Base"])
    diagnostics = _diagnostic_card_from_mapping(saved_study.get("diagnostics"))
    study = model.study(
        bear=scenarios["Bear"],
        base=scenarios["Base"],
        bull=scenarios["Bull"],
        context=context,
        include_sensitivity=True,
        diagnostics=diagnostics,
        include_monte_carlo=True,
    )

    with ValuationStore(_active_db_path()) as store:
        store.save_study(
            ticker,
            study.to_dict(include_sensitivity=False),
            source="hydrate",
            record_history=False,
        )
    return study.to_dict(include_sensitivity=True)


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


def _spearman_rank_ic(xs, ys):
    """Pure-Python Spearman rank correlation returning None when < 2 valid pairs or zero variance."""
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


def _strict_excess_hit(pred_upside, excess_vs_spy):
    """Strict directional alpha hit: >0 pred needs >0 alpha; <0 pred needs <0 alpha; 0 is False."""
    try:
        pred = float(pred_upside)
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


def _parse_bool_cell(val):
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


def load_overview_data():
    with _get_store() as store:
        screener = store.list_screener_rows()
    ind_cache = _load_json(INDUSTRY_CACHE_FILE, {})
    if ind_cache:
        for row in screener:
            if row.get("industry") == "Unmapped" and row["ticker"] in ind_cache:
                row["industry"] = ind_cache[row["ticker"]]

    backtest_rows = []
    backtest_summary = {}
    if os.path.exists(BACKTEST_FILE):
        try:
            df = pd.read_csv(BACKTEST_FILE)
            backtest_rows = df.where(pd.notna(df), None).to_dict(orient="records")
            if not df.empty:
                n = len(df)
                under = df[df["Model_Predicted_Upside"] > 0]
                over = df[df["Model_Predicted_Upside"] <= 0]
                long_ret = float(under["Realized_Return_Pct"].mean()) if not under.empty else 0.0
                short_ret = float(over["Realized_Return_Pct"].mean()) if not over.empty else 0.0

                windows = []
                grouped = df.groupby(["As_Of_Date", "Forward_Date"], sort=True)
                for (as_of_val, fwd_val), grp in grouped:
                    as_of_str = str(as_of_val)
                    fwd_str = str(fwd_val)
                    try:
                        span_yrs = round(max((pd.to_datetime(fwd_str) - pd.to_datetime(as_of_str)).days / 365.25, 0.0), 2)
                    except Exception:
                        span_yrs = 0.0
                    spy_series = grp["SPY_Return_Pct"].dropna() if "SPY_Return_Pct" in grp.columns else pd.Series(dtype=float)
                    spy_val = float(spy_series.mean()) if not spy_series.empty else 0.0
                    windows.append({
                        "as_of": as_of_str,
                        "forward": fwd_str,
                        "count": int(len(grp)),
                        "spy_return": spy_val,
                        "years_span": span_yrs,
                    })

                windows.sort(key=lambda w: (w["as_of"], w["forward"]))
                is_multi_cohort = len(windows) > 1
                if windows:
                    as_of_label = (
                        windows[0]["as_of"]
                        if len(windows) == 1
                        else f"{windows[0]['as_of']} to {windows[-1]['as_of']}"
                    )
                    unique_fwds = sorted({w["forward"] for w in windows})
                    forward_label = (
                        unique_fwds[0]
                        if len(unique_fwds) == 1
                        else f"{unique_fwds[0]} to {unique_fwds[-1]}"
                    )
                    try:
                        overall_span = round(
                            max((pd.to_datetime(windows[-1]["forward"]) - pd.to_datetime(windows[0]["as_of"])).days / 365.25, 0.0),
                            2,
                        )
                    except Exception:
                        overall_span = windows[0]["years_span"]
                    spy_ret_summary = (
                        windows[0]["spy_return"]
                        if len(windows) == 1
                        else float(df["SPY_Return_Pct"].mean())
                    )
                else:
                    as_of_label = ""
                    forward_label = ""
                    overall_span = 0.0
                    spy_ret_summary = 0.0

                excess_hits = []
                has_excess_col = "Excess_Return_Hit" in df.columns
                for _, row in df.iterrows():
                    parsed_hit = _parse_bool_cell(row["Excess_Return_Hit"]) if has_excess_col else None
                    if parsed_hit is None:
                        parsed_hit = _strict_excess_hit(
                            row.get("Model_Predicted_Upside"),
                            row.get("Excess_Return_vs_SPY"),
                        )
                    excess_hits.append(parsed_hit)
                excess_hit_rate = float(sum(1 for h in excess_hits if h) / n) if n > 0 else 0.0

                dir_hit_rate = (
                    float(sum(1 for v in df["Directional_Hit"] if _parse_bool_cell(v) is True) / n)
                    if "Directional_Hit" in df.columns and n > 0
                    else excess_hit_rate
                )

                spearman_ic = _spearman_rank_ic(
                    df["Model_Predicted_Upside"].tolist(),
                    df["Excess_Return_vs_SPY"].tolist(),
                )
                unique_tickers = int(df["Ticker"].nunique())

                backtest_summary = {
                    "count": n,
                    "unique_tickers": unique_tickers,
                    "as_of": as_of_label,
                    "forward": forward_label,
                    "spy_return": spy_ret_summary,
                    "model_growth_mae": float((df["Model_Pred_Growth"] - df["Actual_Realized_Rev_CAGR"]).abs().mean()),
                    "mkt_growth_mae": float((df["Market_Implied_Growth"] - df["Actual_Realized_Rev_CAGR"]).abs().mean()),
                    "beat_mkt_pct": float((df["Beat_Market_Growth_Forecast"] == True).mean()),
                    "margin_mae": float((df["Model_Pred_Margin"] - df["Actual_Realized_Margin"]).abs().mean()),
                    "undervalued_count": int(len(under)),
                    "overvalued_count": int(len(over)),
                    "undervalued_avg_return": long_ret,
                    "overvalued_avg_return": short_ret,
                    "long_short_spread": long_ret - short_ret,
                    "directional_hit_rate": dir_hit_rate,
                    "excess_hit_rate": excess_hit_rate,
                    "spearman_rank_ic": spearman_ic,
                    "cohorts": {
                        "windows": windows,
                        "years_span": overall_span,
                        "is_multi_cohort": is_multi_cohort,
                        "unique_tickers": unique_tickers,
                    },
                }
        except Exception as e:
            print(f"Warning loading backtest CSV: {e}")

    return {
        "screener": screener,
        "backtest_rows": backtest_rows,
        "backtest_summary": backtest_summary,
        "ginzu_demo": ginzu_demo_study().to_dict(include_sensitivity=True),
        "showcase_mode": is_showcase_mode(),
    }


def check_runtime_dependencies() -> list[tuple[str, str]]:
    """Return list of missing `(import_name, pip_package)` required for full live valuations."""
    required = [
        ("edgar", "edgartools"),
        ("google.genai", "google-genai"),
        ("yfinance", "yfinance"),
        ("pydantic", "pydantic"),
    ]
    missing = []
    for mod_name, pkg_name in required:
        if importlib.util.find_spec(mod_name) is None:
            missing.append((mod_name, pkg_name))
    return missing


def _save_live_study_safely(store, ticker: str, res: dict) -> bool:
    """
    Persist a live valuation while refusing to overwrite an existing SEC-grounded live study
    with a degraded Business-summary-only fallback run. Returns True if the live study row
    was updated, False if only recorded to `valuation_history`.
    """
    new_dossier = res.get("evidence_dossier")
    new_sources = (new_dossier or {}).get("sources_used") if isinstance(new_dossier, dict) else None
    new_has_sec = has_real_sec_sources(new_sources)

    existing = store.get_study(ticker)
    existing_sources = (
        ((existing.get("evidence_dossier") or {}).get("sources_used"))
        if isinstance(existing, dict)
        else None
    )
    existing_has_sec = has_real_sec_sources(existing_sources)

    if existing_has_sec and not new_has_sec:
        if isinstance(new_dossier, dict):
            warns = list(new_dossier.get("extraction_warnings") or [])
            guard_msg = (
                "Degraded run (no SEC filings extracted); preserved prior SEC-grounded valuation in the screener."
            )
            if guard_msg not in warns:
                warns.append(guard_msg)
            new_dossier["extraction_warnings"] = warns
        store.save_study(ticker, res, source="live", record_history=True, save_live=False)
        return False

    store.save_study(ticker, res, source="live", record_history=True, save_live=True)
    return True


class DashboardHandler(BaseHTTPRequestHandler):
    def _send_json(self, data, status=200):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _wants_sse(self, parsed, body=None):
        accept = (self.headers.get("Accept") or "").lower()
        if "text/event-stream" in accept:
            return True
        if isinstance(body, dict) and body.get("stream") is True:
            return True
        qs = parse_qs(parsed.query)
        stream_q = (qs.get("stream", [""])[0] or "").strip().lower()
        return stream_q in ("1", "true", "yes")

    def _send_sse_headers(self):
        self.close_connection = True
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

    def _send_sse_event(self, event_name, payload):
        data_line = json.dumps(payload, separators=(",", ":"))
        frame = f"event: {event_name}\ndata: {data_line}\n\n".encode("utf-8")
        self.wfile.write(frame)
        self.wfile.flush()

    def _handle_value_request(self, ticker, as_of, *, stream):
        if is_showcase_mode():
            if not stream:
                self._send_json(
                    {"error": SHOWCASE_MODE_MESSAGE, "showcase_mode": True},
                    status=403,
                )
                return
            self._send_sse_headers()
            try:
                self._send_sse_event(
                    "error",
                    {"error": SHOWCASE_MODE_MESSAGE, "status": 403, "showcase_mode": True},
                )
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            return

        if not stream:
            if not ticker:
                self._send_json({"error": "Ticker is required."}, status=400)
                return
            try:
                res = value_company(ticker, as_of=as_of, verbose=True)
                if not as_of:
                    with _get_store() as store:
                        _save_live_study_safely(store, ticker, res)
                enriched = ValuationStudy.from_dict(
                    res,
                    fallback_policy=config.VALUATION_POLICY,
                    include_sensitivity=True,
                    include_monte_carlo=True,
                ).to_dict(include_sensitivity=True)
                self._send_json(enriched)
            except MissingDependencyError as e:
                self._send_json({"error": str(e)}, status=500)
            except SkipTicker as e:
                self._send_json({"error": f"Skipped {ticker}: {e}"}, status=400)
            except Exception as e:
                traceback.print_exc()
                self._send_json({"error": f"Valuation failed for {ticker}: {e}"}, status=500)
            return

        self._send_sse_headers()
        disconnected = False
        if not ticker:
            try:
                self._send_sse_event("error", {"error": "Ticker is required.", "status": 400})
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            return

        def on_stage(event):
            nonlocal disconnected
            if disconnected:
                return
            try:
                self._send_sse_event("stage", event)
            except (BrokenPipeError, ConnectionResetError, OSError):
                disconnected = True

        try:
            res = value_company(ticker, as_of=as_of, verbose=True, on_stage=on_stage)
            if not as_of:
                with _get_store() as store:
                    _save_live_study_safely(store, ticker, res)
            enriched = ValuationStudy.from_dict(
                res,
                fallback_policy=config.VALUATION_POLICY,
                include_sensitivity=True,
                include_monte_carlo=True,
            ).to_dict(include_sensitivity=True)
            if not disconnected:
                try:
                    self._send_sse_event("result", enriched)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    disconnected = True
        except MissingDependencyError as e:
            if not disconnected:
                try:
                    self._send_sse_event("error", {"error": str(e), "status": 500})
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
        except SkipTicker as e:
            if not disconnected:
                try:
                    self._send_sse_event("error", {"error": f"Skipped {ticker}: {e}", "status": 400})
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
        except Exception as e:
            traceback.print_exc()
            if not disconnected:
                try:
                    self._send_sse_event("error", {"error": f"Valuation failed for {ticker}: {e}", "status": 500})
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            with open(TEMPLATE_FILE, "rb") as f:
                content = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
            return

        if parsed.path == "/api/overview":
            self._send_json(load_overview_data())
            return

        if parsed.path == "/api/company":
            qs = parse_qs(parsed.query)
            ticker = (qs.get("ticker", [""])[0] or "").strip().upper()
            if not ticker or ticker == "GINZU_DEMO":
                self._send_json(ginzu_demo_study().to_dict(include_sensitivity=True))
                return
            with _get_store() as store:
                saved = store.get_study(ticker)
            if saved is not None:
                try:
                    hydrated = hydrate_saved_company(ticker, saved)
                    self._send_json(hydrated)
                except Exception as e:
                    self._send_json({"error": f"Could not hydrate {ticker}: {e}"}, status=400)
                return
            self._send_json({"error": f"Ticker {ticker} not in saved matrix. Click 'Run Live AI Valuation' to value it."}, status=404)
            return

        if parsed.path == "/api/history":
            qs = parse_qs(parsed.query)
            ticker = (qs.get("ticker", [""])[0] or "").strip().upper()
            if not ticker:
                self._send_json({"error": "Ticker is required."}, status=400)
                return
            limit_raw = (qs.get("limit", [""])[0] or "").strip()
            limit = 50
            if limit_raw:
                try:
                    limit = max(1, min(500, int(limit_raw)))
                except ValueError:
                    limit = 50
            with _get_store() as store:
                history = store.get_history(ticker, limit=limit)
            self._send_json({"ticker": ticker, "history": history})
            return

        if parsed.path == "/api/value":
            qs = parse_qs(parsed.query)
            ticker = (qs.get("ticker", [""])[0] or "").strip().upper()
            as_of = (qs.get("as_of", [""])[0] or "").strip() or None
            stream = self._wants_sse(parsed, None)
            self._handle_value_request(ticker, as_of, stream=stream)
            return

        self.send_error(404, "Not found")

    def do_POST(self):
        parsed = urlparse(self.path)
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
        body = json.loads(raw or "{}")

        if parsed.path == "/api/value":
            ticker = (body.get("ticker") or "").strip().upper()
            as_of = (body.get("as_of") or "").strip() or None
            stream = self._wants_sse(parsed, body)
            self._handle_value_request(ticker, as_of, stream=stream)
            return

        if parsed.path == "/api/simulate":
            try:
                sim = simulate_what_if(
                    body.get("base_payload") or {},
                    body.get("overrides") or {},
                    fallback_policy=config.VALUATION_POLICY,
                )
                self._send_json(sim.to_dict())
            except (ValueError, KeyError, TypeError) as e:
                self._send_json({"error": f"Simulation error: {e}"}, status=400)
            return

        self.send_error(404, "Not found")

    def log_message(self, fmt, *args):
        pass


if __name__ == "__main__":
    missing_deps = check_runtime_dependencies()
    if missing_deps:
        pkg_list = ", ".join(f"{mod} ({pkg})" for mod, pkg in missing_deps)
        print("======================================================================")
        print("  ERROR: Wrong Python environment — missing required dependencies:")
        print(f"    Missing : {pkg_list}")
        print(f"    Active  : {sys.executable}")
        print("    Expected: .venv\\Scripts\\python.exe")
        print("")
        print("  Start the studio using:")
        print("    .venv\\Scripts\\python.exe app.py   (or run .\\run_app.ps1)")
        print("======================================================================")
        sys.exit(1)

    server = ThreadingHTTPServer(("127.0.0.1", PORT), DashboardHandler)
    print("======================================================================")
    print(f"  Damodaran Ginzu Valuation Studio running at: http://localhost:{PORT}")
    print(f"  Python env: {sys.executable} (edgartools OK)")
    print("======================================================================")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server.")
        server.server_close()

