"""
Vercel ASGI entrypoint for Damodaran Valuation Studio.

Wraps the core dashboard logic in `app.py` with FastAPI so the full 4-tab
interactive studio (347 saved studies, What-If / Reverse-DCF simulator,
5x5 sensitivity heatmaps, Monte Carlo, and 110-equity Blind Backtest Lab)
runs natively on Vercel Functions with Fluid Compute.
"""
from __future__ import annotations

import json
import traceback
from typing import Any

from fastapi import FastAPI, Query, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

import app as studio
import config
from main import MissingDependencyError, SkipTicker, value_company
from valuation_logic import ValuationStudy, ginzu_demo_study, simulate_what_if

app = FastAPI(
    title="Damodaran Valuation Studio",
    description="Automated Equity Valuation & Reverse-DCF Platform (FCFF Ginzu Engine)",
    version="1.0.0",
)

_CACHED_HTML: str | None = None


def _read_template_html() -> str:
    global _CACHED_HTML
    if _CACHED_HTML is None:
        with open(studio.TEMPLATE_FILE, "r", encoding="utf-8") as f:
            _CACHED_HTML = f.read()
    return _CACHED_HTML


def _wants_sse(request: Request, body: dict[str, Any] | None = None) -> bool:
    accept = (request.headers.get("accept") or "").lower()
    if "text/event-stream" in accept:
        return True
    if isinstance(body, dict) and body.get("stream") is True:
        return True
    stream_q = (request.query_params.get("stream") or "").strip().lower()
    return stream_q in ("1", "true", "yes")


def _sse_frame(event_name: str, payload: dict[str, Any]) -> str:
    data_line = json.dumps(payload, separators=(",", ":"))
    return f"event: {event_name}\ndata: {data_line}\n\n"


@app.get("/", response_class=HTMLResponse)
@app.get("/index.html", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(
        content=_read_template_html(),
        headers={"Cache-Control": "public, max-age=60, s-maxage=300"},
    )


@app.get("/api/health")
def health() -> dict[str, Any]:
    with studio._get_store() as store:
        study_count = len(store.list_screener_rows())
    return {
        "status": "ok",
        "showcase_mode": studio.is_showcase_mode(),
        "saved_studies": study_count,
    }


@app.get("/api/overview")
def api_overview(response: Response) -> dict[str, Any]:
    if studio.is_showcase_mode():
        response.headers["Cache-Control"] = "public, max-age=60, s-maxage=300"
    return studio.load_overview_data()


@app.get("/api/company")
def api_company(
    response: Response,
    ticker: str = Query(default=""),
) -> JSONResponse:
    norm = (ticker or "").strip().upper()
    headers = (
        {"Cache-Control": "public, max-age=60, s-maxage=300"}
        if studio.is_showcase_mode()
        else {}
    )
    if not norm or norm == "GINZU_DEMO":
        return JSONResponse(
            content=ginzu_demo_study().to_dict(include_sensitivity=True),
            headers=headers,
        )
    with studio._get_store() as store:
        saved = store.get_study(norm)
    if saved is not None:
        try:
            hydrated = studio.hydrate_saved_company(norm, saved)
            return JSONResponse(content=hydrated, headers=headers)
        except Exception as exc:
            return JSONResponse(
                content={"error": f"Could not hydrate {norm}: {exc}"},
                status_code=400,
            )
    return JSONResponse(
        content={
            "error": (
                f"Ticker {norm} is not in the saved universe. "
                + (
                    studio.SHOWCASE_MODE_MESSAGE
                    if studio.is_showcase_mode()
                    else "Click 'Run Live AI Valuation' to value it."
                )
            )
        },
        status_code=404,
    )


@app.get("/api/history")
def api_history(
    ticker: str = Query(default=""),
    limit: int = Query(default=50, ge=1, le=500),
) -> JSONResponse:
    norm = (ticker or "").strip().upper()
    if not norm:
        return JSONResponse(content={"error": "Ticker is required."}, status_code=400)
    with studio._get_store() as store:
        history = store.get_history(norm, limit=limit)
    return JSONResponse(content={"ticker": norm, "history": history})


@app.post("/api/simulate")
async def api_simulate(request: Request) -> JSONResponse:
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}
    try:
        sim = simulate_what_if(
            body.get("base_payload") or {},
            body.get("overrides") or {},
            fallback_policy=config.VALUATION_POLICY,
        )
        return JSONResponse(content=sim.to_dict())
    except (ValueError, KeyError, TypeError) as exc:
        return JSONResponse(content={"error": f"Simulation error: {exc}"}, status_code=400)


def _handle_value_response(ticker: str, as_of: str | None, *, stream: bool) -> Response:
    if studio.is_showcase_mode():
        if stream:
            return StreamingResponse(
                iter([
                    _sse_frame(
                        "error",
                        {
                            "error": studio.SHOWCASE_MODE_MESSAGE,
                            "status": 403,
                            "showcase_mode": True,
                        },
                    )
                ]),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        return JSONResponse(
            content={"error": studio.SHOWCASE_MODE_MESSAGE, "showcase_mode": True},
            status_code=403,
        )

    if not ticker:
        if stream:
            return StreamingResponse(
                iter([_sse_frame("error", {"error": "Ticker is required.", "status": 400})]),
                media_type="text/event-stream",
            )
        return JSONResponse(content={"error": "Ticker is required."}, status_code=400)

    if not stream:
        try:
            res = value_company(ticker, as_of=as_of, verbose=True)
            if not as_of:
                with studio._get_store() as store:
                    studio._save_live_study_safely(store, ticker, res)
            enriched = ValuationStudy.from_dict(
                res,
                fallback_policy=config.VALUATION_POLICY,
                include_sensitivity=True,
                include_monte_carlo=True,
            ).to_dict(include_sensitivity=True)
            return JSONResponse(content=enriched)
        except MissingDependencyError as exc:
            return JSONResponse(content={"error": str(exc)}, status_code=500)
        except SkipTicker as exc:
            return JSONResponse(content={"error": f"Skipped {ticker}: {exc}"}, status_code=400)
        except Exception as exc:
            traceback.print_exc()
            return JSONResponse(
                content={"error": f"Valuation failed for {ticker}: {exc}"},
                status_code=500,
            )

    def _event_iter():
        events: list[str] = []

        def on_stage(event: dict[str, Any]) -> None:
            events.append(_sse_frame("stage", event))

        try:
            res = value_company(ticker, as_of=as_of, verbose=True, on_stage=on_stage)
            for frame in events:
                yield frame
            if not as_of:
                with studio._get_store() as store:
                    studio._save_live_study_safely(store, ticker, res)
            enriched = ValuationStudy.from_dict(
                res,
                fallback_policy=config.VALUATION_POLICY,
                include_sensitivity=True,
                include_monte_carlo=True,
            ).to_dict(include_sensitivity=True)
            yield _sse_frame("result", enriched)
        except MissingDependencyError as exc:
            yield _sse_frame("error", {"error": str(exc), "status": 500})
        except SkipTicker as exc:
            yield _sse_frame("error", {"error": f"Skipped {ticker}: {exc}", "status": 400})
        except Exception as exc:
            traceback.print_exc()
            yield _sse_frame("error", {"error": f"Valuation failed for {ticker}: {exc}", "status": 500})

    return StreamingResponse(
        _event_iter(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/value")
def api_value_get(
    request: Request,
    ticker: str = Query(default=""),
    as_of: str | None = Query(default=None),
) -> Response:
    norm = (ticker or "").strip().upper()
    as_of_clean = (as_of or "").strip() or None
    return _handle_value_response(norm, as_of_clean, stream=_wants_sse(request))


@app.post("/api/value")
async def api_value_post(request: Request) -> Response:
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}
    norm = (body.get("ticker") or "").strip().upper()
    as_of_clean = (body.get("as_of") or "").strip() or None
    return _handle_value_response(norm, as_of_clean, stream=_wants_sse(request, body))
