"""
Integration tests for SSE streaming on `/api/value`, stage callbacks, error frames,
client disconnect handling, and synchronous JSON backward compatibility.

Run:
    $env:NO_PROXY="127.0.0.1,localhost"; .venv\\Scripts\\python.exe -m unittest tests.test_sse_streaming -v
"""
import contextlib
import http.client
import json
import os
import socket
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app
import config
import main
from storage import ValuationStore
from valuation_logic import (
    CompanySnapshot,
    IndustryBenchmarks,
    NarrativeStory,
    ScenarioAssumptions,
    StudyContext,
    ValuationModel,
)


def _sample_study_dict(ticker="CRM"):
    snap = CompanySnapshot(
        base_revenue=35000.0,
        base_ebit=7000.0,
        shares_outstanding=950.0,
        current_price=240.0,
        risk_free_rate=0.043,
        unlevered_beta=1.05,
        effective_tax_rate=0.18,
        interest_expense=150.0,
        total_debt=8500.0,
        cash=12000.0,
        book_equity=55000.0,
        rnd_history=[4500.0, 4100.0, 3800.0],
        rnd_amortization_years=3,
    )
    ctx = StudyContext(
        ticker=ticker,
        name=f"{ticker} Platform Corp",
        industry_benchmarks=IndustryBenchmarks("Software (System & Application)", unlevered_beta=1.05),
        narrative=NarrativeStory(
            lifecycle="",
            tam_growth="",
            moat_class="",
            capital_intensity="",
            reasoning="Workflow lock-in sustains enterprise expansion.",
            has_sustainable_advantage=True,
            numbers_rationale="10% CAGR and 30% R&D-adjusted margin.",
            signposts=("cRPO growth >= 10%", "Operating margin >= 30%"),
        ),
        market_story_synthesis={
            "market_implied_narrative": "Market implies 8% growth.",
            "divergence_thesis": "Filing evidence supports 10% growth.",
            "what_would_change_our_mind": "cRPO deceleration below 8%.",
        },
    )
    base = ScenarioAssumptions(0.10, 0.30, 2.2, has_sustainable_advantage=True)
    return ValuationModel(snap, config.VALUATION_POLICY).study(
        bear=base.with_overrides(revenue_cagr_2_5=0.05, target_operating_margin=0.24, has_sustainable_advantage=False),
        base=base,
        bull=base.with_overrides(revenue_cagr_2_5=0.15, target_operating_margin=0.34, has_sustainable_advantage=True),
        context=ctx,
        include_sensitivity=False,
    ).to_dict(include_sensitivity=False)


def _emit_all_7_stages(on_stage, *, as_of=None):
    stages = [
        ("fetch_financials", "Fetching Market & Financial Data", "running"),
        ("fetch_financials", "Fetching Market & Financial Data", "done"),
        ("sec_extraction", "Extracting SEC 10-K / 10-Q / 8-K Filings", "running"),
        ("sec_extraction", "Extracting SEC 10-K / 10-Q / 8-K Filings", "done"),
        ("evidence_dossier", "Synthesizing Evidence Dossier & Segment Beta", "running"),
        ("evidence_dossier", "Synthesizing Evidence Dossier & Segment Beta", "done"),
        ("agent2_valuation", "Agent 2: Story-to-Numbers Parameterization", "running"),
        ("agent2_valuation", "Agent 2: Story-to-Numbers Parameterization", "done"),
        ("dcf_and_3p", "Compiling Ginzu DCF, Monte Carlo & 3P Diagnostics", "running"),
        ("dcf_and_3p", "Compiling Ginzu DCF, Monte Carlo & 3P Diagnostics", "done"),
        ("critique_refine", "3P Critique & Refinement", "skipped"),
        ("market_story", "Market Story Synthesis", "skipped" if as_of else "running"),
    ]
    if not as_of:
        stages.append(("market_story", "Market Story Synthesis", "done"))

    step_map = {
        "fetch_financials": 1,
        "sec_extraction": 2,
        "evidence_dossier": 3,
        "agent2_valuation": 4,
        "dcf_and_3p": 5,
        "critique_refine": 6,
        "market_story": 7,
    }
    for stage, label, status in stages:
        on_stage({
            "stage": stage,
            "label": label,
            "status": status,
            "step": step_map[stage],
            "total": 7,
            "message": f"{label}: {status}",
        })


def _parse_sse_stream(raw_text):
    events = []
    normalized = raw_text.replace("\r\n", "\n")
    for block in normalized.split("\n\n"):
        block = block.strip()
        if not block:
            continue
        event_name = "message"
        data_lines = []
        for line in block.split("\n"):
            if line.startswith("event:"):
                event_name = line[len("event:"):].strip()
            elif line.startswith("data:"):
                data_lines.append(line[len("data:"):].strip())
        # Verify single-line JSON framing per SSE data line
        assert len(data_lines) == 1, f"Expected single-line JSON data frame, got: {data_lines!r}"
        events.append((event_name, json.loads(data_lines[0])))
    return events


class TestSSEStreaming(unittest.TestCase):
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

    def _request_raw(self, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            req_headers = dict(headers or {})
            payload = None
            if body is not None:
                payload = json.dumps(body).encode("utf-8")
                req_headers.setdefault("Content-Type", "application/json")
            conn.request(method, path, body=payload, headers=req_headers)
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8")
            return resp.status, dict(resp.getheaders()), raw
        finally:
            conn.close()

    def test_post_value_sse_streams_ordered_stages_and_persists_sqlite_result(self):
        study = _sample_study_dict("CRM")

        def fake_val(ticker, as_of=None, verbose=True, on_stage=None):
            self.assertEqual(ticker, "CRM")
            self.assertIsNotNone(on_stage)
            _emit_all_7_stages(on_stage, as_of=as_of)
            return study

        with mock.patch.object(app, "value_company", side_effect=fake_val):
            status, headers, raw = self._request_raw(
                "POST",
                "/api/value",
                body={"ticker": "crm", "stream": True},
                headers={"Accept": "text/event-stream"},
            )

        self.assertEqual(status, 200)
        hdrs_lower = {k.lower(): v.lower() for k, v in headers.items()}
        self.assertIn("text/event-stream", hdrs_lower["content-type"])
        self.assertEqual(hdrs_lower["cache-control"], "no-cache")

        events = _parse_sse_stream(raw)
        stage_events = [payload for name, payload in events if name == "stage"]
        result_events = [payload for name, payload in events if name == "result"]
        error_events = [payload for name, payload in events if name == "error"]

        self.assertEqual(error_events, [])
        self.assertEqual(len(result_events), 1)
        self.assertEqual(events[-1][0], "result")

        steps = [e["step"] for e in stage_events]
        self.assertEqual(steps, sorted(steps))
        self.assertEqual(set(steps), set(range(1, 8)))
        self.assertEqual(
            [e["stage"] for e in stage_events if e["status"] in ("done", "skipped")],
            [
                "fetch_financials",
                "sec_extraction",
                "evidence_dossier",
                "agent2_valuation",
                "dcf_and_3p",
                "critique_refine",
                "market_story",
            ],
        )

        res = result_events[0]
        self.assertEqual(res["ticker"], "CRM")
        self.assertIn("sensitivity", res)
        self.assertIn("monte_carlo", res)
        mc = res["monte_carlo"]
        self.assertEqual(mc["draws"], 5000)
        self.assertLessEqual(mc["p10"], mc["p50"])
        self.assertLessEqual(mc["p50"], mc["p90"])
        self.assertTrue(0.0 <= mc["prob_undervalued"] <= 1.0)

        with ValuationStore(app._active_db_path()) as store:
            saved = store.get_study("CRM")
            hist = store.get_history("CRM")
        self.assertIsNotNone(saved)
        self.assertNotIn("sensitivity", saved)
        self.assertIn("monte_carlo", saved)
        self.assertEqual(len(hist), 1)
        self.assertEqual(hist[0]["source"], "live")
        self.assertEqual(hist[0]["signposts"], ["cRPO growth >= 10%", "Operating margin >= 30%"])

    def test_get_value_eventsource_stream_supports_query_and_accept_header(self):
        study = _sample_study_dict("MSFT")

        def fake_val(ticker, as_of=None, verbose=True, on_stage=None):
            _emit_all_7_stages(on_stage, as_of=as_of)
            return study

        with mock.patch.object(app, "value_company", side_effect=fake_val):
            status, headers, raw = self._request_raw(
                "GET",
                "/api/value?ticker=msft&stream=1",
                headers={"Accept": "text/event-stream"},
            )

        self.assertEqual(status, 200)
        self.assertIn("text/event-stream", headers["Content-Type"].lower())
        events = _parse_sse_stream(raw)
        self.assertEqual(events[-1][0], "result")
        self.assertEqual(events[-1][1]["ticker"], "MSFT")
        self.assertIn("monte_carlo", events[-1][1])

    def test_sse_error_events_on_skip_ticker_missing_ticker_and_exception(self):
        def fake_skip(ticker, as_of=None, verbose=True, on_stage=None):
            on_stage({"stage": "fetch_financials", "label": "Fetching", "status": "running", "step": 1, "total": 7, "message": "..."})
            raise main.SkipTicker("Financial firm")

        with mock.patch.object(app, "value_company", side_effect=fake_skip):
            status_skip, _, raw_skip = self._request_raw(
                "POST", "/api/value", body={"ticker": "JPM", "stream": True}
            )
        self.assertEqual(status_skip, 200)
        ev_skip = _parse_sse_stream(raw_skip)
        self.assertEqual(ev_skip[-1][0], "error")
        self.assertEqual(ev_skip[-1][1]["status"], 400)
        self.assertIn("Skipped JPM", ev_skip[-1][1]["error"])

        # Empty ticker via SSE
        status_empty, _, raw_empty = self._request_raw(
            "POST", "/api/value", body={"ticker": "", "stream": True}
        )
        self.assertEqual(status_empty, 200)
        ev_empty = _parse_sse_stream(raw_empty)
        self.assertEqual(ev_empty[-1][0], "error")
        self.assertEqual(ev_empty[-1][1]["status"], 400)

        # Unexpected exception -> status 500 in error event
        with mock.patch.object(app, "value_company", side_effect=RuntimeError("boom")):
            status_err, _, raw_err = self._request_raw(
                "POST", "/api/value?stream=1", body={"ticker": "FAIL"}
            )
        self.assertEqual(status_err, 200)
        ev_err = _parse_sse_stream(raw_err)
        self.assertEqual(ev_err[-1][0], "error")
        self.assertEqual(ev_err[-1][1]["status"], 500)
        self.assertIn("boom", ev_err[-1][1]["error"])

    def test_non_streaming_json_parity_does_not_pass_on_stage(self):
        study = _sample_study_dict("JSONCO")
        with mock.patch.object(app, "value_company", return_value=study) as mock_val:
            status, headers, raw = self._request_raw(
                "POST", "/api/value", body={"ticker": "JSONCO"}
            )
        self.assertEqual(status, 200)
        self.assertIn("application/json", headers["Content-Type"].lower())
        mock_val.assert_called_once_with("JSONCO", as_of=None, verbose=True)
        parsed = json.loads(raw)
        self.assertEqual(parsed["ticker"], "JSONCO")
        self.assertIn("monte_carlo", parsed)
        self.assertIn("sensitivity", parsed)

    def test_client_disconnect_mid_stream_is_handled_cleanly(self):
        study = _sample_study_dict("DISC")
        first_stage_sent = threading.Event()
        client_closed = threading.Event()
        completed = threading.Event()

        def slow_val(ticker, as_of=None, verbose=True, on_stage=None):
            on_stage({
                "stage": "fetch_financials",
                "label": "Fetching Market & Financial Data",
                "status": "running",
                "step": 1,
                "total": 7,
                "message": "starting",
            })
            first_stage_sent.set()
            client_closed.wait(timeout=5)
            # Emit remaining stages after client socket closed; server must not crash
            _emit_all_7_stages(on_stage, as_of=None)
            completed.set()
            return study

        body_bytes = json.dumps({"ticker": "DISC", "stream": True}).encode("utf-8")
        req_bytes = (
            f"POST /api/value HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{self.port}\r\n"
            f"Accept: text/event-stream\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(body_bytes)}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("utf-8") + body_bytes

        with mock.patch.object(app, "value_company", side_effect=slow_val):
            sock = socket.create_connection(("127.0.0.1", self.port), timeout=5)
            sock.sendall(req_bytes)
            first_stage_sent.wait(timeout=5)
            # Read at least the HTTP headers + first frame, then abruptly close
            chunk = sock.recv(4096)
            self.assertIn(b"text/event-stream", chunk)
            sock.close()
            client_closed.set()
            self.assertTrue(completed.wait(timeout=5))

        # Verify server remains healthy for subsequent requests
        status_ok, _, raw_ok = self._request_raw("GET", "/api/company?ticker=GINZU_DEMO")
        self.assertEqual(status_ok, 200)
        self.assertEqual(json.loads(raw_ok)["ticker"], "GINZU_DEMO")


if __name__ == "__main__":
    unittest.main()
