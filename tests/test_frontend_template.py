"""
Frontend template behavioral tests executing `templates/index.html` script in Node.js
against real `valuation_logic` / `app` Valuation Studies and un-hydrated legacy Valuation Studies.

Run:  .venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""
import contextlib
from html.parser import HTMLParser
from http.server import ThreadingHTTPServer
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import unittest
from unittest import mock
import urllib.request

import app
from valuation_logic import (
    CompanySnapshot,
    DiagnosticCard,
    DiagnosticCheck,
    EmployeeOptions,
    IndustryBenchmarks,
    NarrativeStory,
    OperatingLeases,
    ScenarioAssumptions,
    StudyContext,
    ValuationModel,
    ValuationPolicy,
    ginzu_demo_study,
    simulate_what_if,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEMPLATE_PATH = os.path.join(REPO_ROOT, "templates", "index.html")


class _TemplateHtmlInspector(HTMLParser):
    """Extract element IDs, input attributes, card subtitles, and inline script text."""

    def __init__(self):
        super().__init__()
        self.elements_by_id = {}
        self.scripts = []
        self._in_script = False
        self._script_chunks = []

    def handle_starttag(self, tag, attrs):
        attr_map = dict(attrs)
        elem_id = attr_map.get("id")
        if elem_id:
            self.elements_by_id[elem_id] = {"tag": tag, "attrs": attr_map}
        if tag == "script" and "src" not in attr_map:
            self._in_script = True
            self._script_chunks = []

    def handle_endtag(self, tag):
        if tag == "script" and self._in_script:
            self._in_script = False
            self.scripts.append("".join(self._script_chunks))

    def handle_data(self, data):
        if self._in_script:
            self._script_chunks.append(data)


def _load_template():
    with open(TEMPLATE_PATH, "r", encoding="utf-8") as f:
        html = f.read()
    parser = _TemplateHtmlInspector()
    parser.feed(html)
    return html, parser


def _strip_html_tags(fragment):
    return re.sub(r"<[^>]+>", "", fragment)


def _extract_dcf_rows(table_html):
    """Parse rendered DCF `<table>` HTML into `{row_label: [cell_texts...]}`."""
    rows = {}
    for row_html in re.findall(r"<tr[^>]*>(.*?)</tr>", table_html, flags=re.DOTALL):
        cells = [
            _strip_html_tags(cell).strip()
            for cell in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row_html, flags=re.DOTALL)
        ]
        if cells:
            rows[cells[0]] = cells[1:]
    return rows


_NODE_HARNESS = r"""
const fs = require('fs');
const vm = require('vm');

const spec = JSON.parse(fs.readFileSync(0, 'utf-8'));

function makeElement(id) {
  const classes = new Set();
  return {
    id,
    textContent: '',
    innerHTML: '',
    value: '',
    disabled: false,
    _className: '',
    get className() { return this._className; },
    set className(val) {
      this._className = String(val || '');
      classes.clear();
      this._className.split(/\s+/).filter(Boolean).forEach(c => classes.add(c));
    },
    classList: {
      add: (...cs) => cs.forEach(c => classes.add(c)),
      remove: (...cs) => cs.forEach(c => classes.delete(c)),
      toggle: (c, force) => {
        if (force === undefined) {
          if (classes.has(c)) classes.delete(c); else classes.add(c);
        } else if (force) {
          classes.add(c);
        } else {
          classes.delete(c);
        }
      },
      contains: c => classes.has(c),
    },
    style: {},
    children: [],
    appendChild(child) { this.children.push(child); return child; },
  };
}

const elements = {};
const plotlyCalls = {};
const document = {
  getElementById(id) {
    if (!elements[id]) elements[id] = makeElement(id);
    return elements[id];
  },
  querySelectorAll() { return []; },
  createElement(tag) { return makeElement(tag); },
};

const windowObj = {
  addEventListener() {},
  dispatchEvent() {},
};
function Event(name) { this.type = name; }

const Plotly = {
  newPlot(divId, data, layout, config) {
    plotlyCalls[divId] = { data, layout, config };
  },
};

const nativeFetch = globalThis.fetch;
const fetchQueue = (spec.fetchResponses || []).slice();
const sandboxFetch = async (url, opts) => {
  if (spec.baseUrl) {
    return nativeFetch(spec.baseUrl + url, opts);
  }
  if (!fetchQueue.length) {
    throw new Error('Unexpected fetch call to ' + url);
  }
  const next = fetchQueue.shift();
  if (next.reject) {
    throw new Error(next.reject);
  }
  const respHeaders = {};
  for (const [k, v] of Object.entries(next.headers || {})) {
    respHeaders[String(k).toLowerCase()] = String(v);
  }
  if (Array.isArray(next.sseChunks) && !respHeaders['content-type']) {
    respHeaders['content-type'] = 'text/event-stream; charset=utf-8';
  }
  let bodyObj = undefined;
  if (Array.isArray(next.sseChunks)) {
    const chunks = next.sseChunks.slice();
    bodyObj = {
      getReader() {
        return {
          async read() {
            if (!chunks.length) return { value: undefined, done: true };
            const chunk = chunks.shift();
            return { value: Uint8Array.from(Buffer.from(String(chunk), 'utf-8')), done: false };
          },
        };
      },
    };
  }
  return {
    ok: next.status >= 200 && next.status < 300,
    status: next.status,
    headers: {
      get(name) { return respHeaders[String(name || '').toLowerCase()] || null; },
    },
    body: bodyObj,
    async json() { return next.body; },
  };
};

const context = vm.createContext({
  console,
  document,
  window: windowObj,
  Event,
  Plotly,
  fetch: sandboxFetch,
  TextDecoder: globalThis.TextDecoder,
  Uint8Array: globalThis.Uint8Array,
  setTimeout,
  clearTimeout,
  Math,
  Number,
  String,
  Boolean,
  Array,
  Object,
  JSON,
  parseFloat,
  parseInt,
  isNaN,
  encodeURIComponent,
  __inputs: spec.inputs || {},
  __plotlyCalls: plotlyCalls,
});

vm.runInContext(spec.script, context);

(async () => {
  const result = await vm.runInContext(`(async () => { ${spec.action} })()`, context);
  const serializedElements = {};
  for (const [id, el] of Object.entries(elements)) {
    serializedElements[id] = {
      textContent: el.textContent,
      innerHTML: el.innerHTML,
      value: el.value,
      className: el.className,
      style: el.style,
      active: el.classList.contains('active'),
    };
  }
  process.stdout.write(JSON.stringify({ result, elements: serializedElements, plotlyCalls }));
})().catch(err => {
  process.stderr.write(err && err.stack ? err.stack : String(err));
  process.exit(1);
});
"""


def _run_template_action(action_js, inputs=None, fetch_responses=None, base_url=None):
    node_exe = shutil.which("node")
    if not node_exe:
        raise RuntimeError("node executable is required to run frontend template tests")
    _, parser = _load_template()
    script = "\n".join(parser.scripts)
    payload = {
        "script": script,
        "action": action_js,
        "inputs": inputs or {},
        "fetchResponses": fetch_responses or [],
        "baseUrl": base_url,
    }
    proc = subprocess.run(
        [node_exe, "-e", _NODE_HARNESS],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(f"Node execution failed ({proc.returncode}):\n{proc.stderr}")
    return json.loads(proc.stdout)


class TestFrontendTemplate(unittest.TestCase):
    """Behavior tests for `templates/index.html` client rendering and sandbox flows."""

    def test_moat_sustain_badge_uses_backend_moat_excess_return_and_safe_fallbacks(self):
        demo = ginzu_demo_study().to_dict(include_sensitivity=True)

        moat_snap = CompanySnapshot(
            base_revenue=1000.0,
            base_ebit=180.0,
            shares_outstanding=50.0,
            current_price=40.0,
            risk_free_rate=0.045,
            unlevered_beta=1.0,
            effective_tax_rate=0.20,
        )
        moat_ctx = StudyContext(
            ticker="MOAT",
            name="Moat Policy Corp",
            industry_benchmarks=IndustryBenchmarks("Software", unlevered_beta=1.0),
            narrative=NarrativeStory(lifecycle="mature_stable", has_sustainable_advantage=True),
        )
        moat_scen = ScenarioAssumptions(0.08, 0.20, 2.0)
        default_moat_study = ValuationModel(moat_snap).study(
            bear=moat_scen, base=moat_scen, bull=moat_scen, context=moat_ctx
        ).to_dict()
        custom_study = ValuationModel(
            moat_snap,
            ValuationPolicy(moat_excess_return=0.025),
        ).study(bear=moat_scen, base=moat_scen, bull=moat_scen, context=moat_ctx).to_dict()

        legacy_with_moat = json.loads(json.dumps(default_moat_study))
        legacy_with_moat.pop("moat_excess_return", None)
        for v in legacy_with_moat["valuations"].values():
            v.pop("moat_excess_return", None)

        out = _run_template_action(
            """
            setCompanyData(__inputs.demo);
            const demoBadge = {
              text: document.getElementById('moatSustainBadge').textContent,
              cls: document.getElementById('moatSustainBadge').className,
            };
            setCompanyData(__inputs.defaultMoat);
            const defaultMoatBadge = {
              text: document.getElementById('moatSustainBadge').textContent,
              cls: document.getElementById('moatSustainBadge').className,
            };
            setCompanyData(__inputs.custom);
            const customBadge = {
              text: document.getElementById('moatSustainBadge').textContent,
              cls: document.getElementById('moatSustainBadge').className,
            };
            setCompanyData(__inputs.legacy);
            const legacyBadge = {
              text: document.getElementById('moatSustainBadge').textContent,
              cls: document.getElementById('moatSustainBadge').className,
            };
            return { demoBadge, defaultMoatBadge, customBadge, legacyBadge };
            """,
            inputs={
                "demo": demo,
                "defaultMoat": default_moat_study,
                "custom": custom_study,
                "legacy": legacy_with_moat,
            },
        )["result"]

        self.assertEqual(out["demoBadge"], {"text": "Terminal ROC = WACC", "cls": "badge slate"})
        self.assertEqual(out["defaultMoatBadge"], {"text": "Terminal ROC > WACC (+4.0%)", "cls": "badge green"})
        self.assertEqual(out["customBadge"], {"text": "Terminal ROC > WACC (+2.5%)", "cls": "badge green"})
        self.assertEqual(out["legacyBadge"], {"text": "Terminal ROC > WACC", "cls": "badge green"})

    def test_dcf_table_renders_backend_base_nopat_and_terminal_tax_rate_with_fallbacks(self):
        loss_snap = CompanySnapshot(
            base_revenue=500.0,
            base_ebit=-100.0,
            shares_outstanding=50.0,
            current_price=12.0,
            risk_free_rate=0.045,
            unlevered_beta=1.1,
            effective_tax_rate=0.21,
        )
        loss_ctx = StudyContext(
            ticker="LOSS",
            name="Lossmaker Inc",
            industry_benchmarks=IndustryBenchmarks("Software", unlevered_beta=1.1),
            narrative=NarrativeStory(lifecycle="young_growth", has_sustainable_advantage=False),
        )
        loss_scen = ScenarioAssumptions(0.20, 0.15, 2.0)
        loss_study = ValuationModel(
            loss_snap,
            ValuationPolicy(marginal_tax_rate=0.28),
        ).study(bear=loss_scen, base=loss_scen, bull=loss_scen, context=loss_ctx).to_dict()

        study_level_tax_only = json.loads(json.dumps(loss_study))
        study_level_tax_only["marginal_tax_rate"] = 0.27
        for sv in study_level_tax_only["valuations"].values():
            sv.pop("marginal_tax_rate", None)
            sv["terminal_year"].pop("tax_rate", None)

        legacy_proj_only = json.loads(json.dumps(loss_study))
        legacy_proj_only.pop("marginal_tax_rate", None)
        legacy_proj_only["fundamentals"].pop("base_nopat", None)
        for sv in legacy_proj_only["valuations"].values():
            sv.pop("base_nopat", None)
            sv.pop("marginal_tax_rate", None)
            sv["terminal_year"].pop("tax_rate", None)
            sv["projection"][-1]["tax_rate"] = 0.24

        legacy_no_tax = json.loads(json.dumps(legacy_proj_only))
        for sv in legacy_no_tax["valuations"].values():
            sv["projection"][-1].pop("tax_rate", None)

        out = _run_template_action(
            """
            const tables = {};
            for (const [k, comp] of Object.entries(__inputs)) {
              setCompanyData(comp);
              tables[k] = document.getElementById('dcfTable').innerHTML;
            }
            return tables;
            """,
            inputs={
                "lossModern": loss_study,
                "studyLevelTaxOnly": study_level_tax_only,
                "legacyProjOnly": legacy_proj_only,
                "legacyNoTax": legacy_no_tax,
            },
        )["result"]

        loss_rows = _extract_dcf_rows(out["lossModern"])
        self.assertEqual(loss_rows["EBIT (1 - t) [NOPAT]"][0], "$-100")
        self.assertEqual(loss_rows["Effective Tax Rate"][-1], "28.0%")

        study_tax_rows = _extract_dcf_rows(out["studyLevelTaxOnly"])
        self.assertEqual(study_tax_rows["Effective Tax Rate"][-1], "27.0%")

        legacy_proj_rows = _extract_dcf_rows(out["legacyProjOnly"])
        self.assertEqual(legacy_proj_rows["EBIT (1 - t) [NOPAT]"][0], "—")
        self.assertEqual(legacy_proj_rows["Effective Tax Rate"][-1], "24.0%")

        legacy_no_tax_rows = _extract_dcf_rows(out["legacyNoTax"])
        self.assertEqual(legacy_no_tax_rows["EBIT (1 - t) [NOPAT]"][0], "—")
        self.assertEqual(legacy_no_tax_rows["Effective Tax Rate"][-1], "—")

    def test_waterfall_renders_full_backend_equity_bridge_and_legacy_fallback(self):
        html, parser = _load_template()
        self.assertEqual(parser.elements_by_id["chartWaterfall"]["tag"], "div")
        waterfall_card_match = re.search(
            r"Ginzu Equity Bridge Waterfall</div>\s*<div class=\"card-subtitle\">(.*?)</div>",
            html,
            flags=re.DOTALL,
        )
        self.assertIsNotNone(waterfall_card_match)
        subtitle = waterfall_card_match.group(1)
        self.assertNotIn("PV of Cash Flows + PV of Terminal Value + Cash &minus; Total Debt = Common Equity", subtitle)
        self.assertIn("Failure Risk", subtitle)
        self.assertIn("Options", subtitle)

        full_snap = CompanySnapshot(
            base_revenue=2000.0,
            base_ebit=300.0,
            shares_outstanding=100.0,
            current_price=35.0,
            risk_free_rate=0.045,
            unlevered_beta=1.0,
            effective_tax_rate=0.20,
            interest_expense=10.0,
            total_debt=120.0,
            cash=400.0,
            non_operating_assets=50.0,
            minority_interests=30.0,
            book_equity=600.0,
            trapped_cash=200.0,
            foreign_tax_rate=0.10,
            leases=OperatingLeases(
                commitments=(100.0, 100.0, 100.0),
                current_expense=90.0,
                discount_rate=0.05,
            ),
            options=EmployeeOptions(
                options_outstanding=5.0,
                strike_price=10.0,
                expiration_years=4.0,
                volatility=0.35,
            ),
        )
        full_ctx = StudyContext(
            ticker="FULL",
            name="Full Bridge Corp",
            industry_benchmarks=IndustryBenchmarks("Software", unlevered_beta=1.0),
            narrative=NarrativeStory(lifecycle="mature_stable", has_sustainable_advantage=True),
        )
        full_scen = ScenarioAssumptions(
            0.08, 0.20, 2.0, probability_of_failure=0.15, distress_proceeds_pct=0.50
        )
        full_study = ValuationModel(full_snap).study(
            bear=full_scen, base=full_scen, bull=full_scen, context=full_ctx
        ).to_dict()
        bridge = full_study["valuations"]["Base"]["equity_bridge"]

        clean_snap = CompanySnapshot(
            base_revenue=1000.0,
            base_ebit=150.0,
            shares_outstanding=50.0,
            current_price=20.0,
            risk_free_rate=0.045,
            unlevered_beta=1.0,
            effective_tax_rate=0.20,
            total_debt=0.0,
            cash=100.0,
        )
        clean_scen = ScenarioAssumptions(0.06, 0.16, 2.0, probability_of_failure=0.0)
        clean_study = ValuationModel(clean_snap).study(
            bear=clean_scen, base=clean_scen, bull=clean_scen, context=full_ctx
        ).to_dict()

        legacy_full = {
            "ticker": "LEG1",
            "market_price": 20.0,
            "fundamentals": {
                "total_debt": 100e6,
                "cash": 40e6,
                "non_operating_assets": 10e6,
                "minority_interests": 20e6,
                "shares_outstanding": 10e6,
                "market_cap": 200e6,
            },
            "narrative": {},
            "valuations": {
                "Base": {
                    "intrinsic_value": 93.0,
                    "upside_downside": 0.1,
                    "pv_cash_flows": 300e6,
                    "pv_terminal_value": 700e6,
                    "value_of_operating_assets": 1000e6,
                    "value_of_equity": 930e6,
                    "projection": [],
                }
            },
        }
        legacy_sparse = {
            "ticker": "LEG2",
            "market_price": 20.0,
            "fundamentals": {"total_debt": 0.0, "cash": 40e6, "non_operating_assets": 0.0},
            "narrative": {},
            "valuations": {
                "Base": {
                    "intrinsic_value": 10.0,
                    "upside_downside": 0.0,
                    "pv_cash_flows": 300e6,
                    "pv_terminal_value": 700e6,
                    "projection": [],
                }
            },
        }

        out = _run_template_action(
            """
            const traces = {};
            for (const [k, comp] of Object.entries(__inputs)) {
              setCompanyData(comp);
              traces[k] = __plotlyCalls.chartWaterfall.data[0];
            }
            return traces;
            """,
            inputs={
                "full": full_study,
                "clean": clean_study,
                "legacyFull": legacy_full,
                "legacySparse": legacy_sparse,
            },
        )["result"]

        full_t = out["full"]
        self.assertEqual(
            full_t["x"],
            [
                "PV 10Y FCFF",
                "PV Terminal",
                "Failure Risk",
                "Op. Assets",
                "- Book Debt",
                "- Lease Debt",
                "- Minority Int.",
                "+ Eff. Cash",
                "+ Non-Op. Assets",
                "- Emp. Options",
                "Common Equity",
            ],
        )
        self.assertEqual(
            full_t["measure"],
            [
                "relative",
                "relative",
                "relative",
                "total",
                "relative",
                "relative",
                "relative",
                "relative",
                "relative",
                "relative",
                "total",
            ],
        )
        expected_y = [
            bridge["pv_cash_flows"],
            bridge["pv_terminal_value"],
            bridge["failure_risk_adjustment"],
            0,
            -bridge["book_debt"],
            -bridge["lease_debt"],
            -bridge["minority_interests"],
            bridge["effective_cash"],
            bridge["non_operating_assets"],
            -bridge["employee_options"],
            0,
        ]
        for actual, exp in zip(full_t["y"], expected_y):
            self.assertAlmostEqual(actual, exp, delta=1e-6)
        self.assertAlmostEqual(sum(full_t["y"][:3]), bridge["operating_assets"], delta=1e-6)
        self.assertAlmostEqual(sum(full_t["y"]), bridge["common_equity"], delta=1e-6)

        clean_t = out["clean"]
        self.assertEqual(
            clean_t["x"],
            ["PV 10Y FCFF", "PV Terminal", "Op. Assets", "- Book Debt", "+ Eff. Cash", "Common Equity"],
        )
        self.assertNotIn("$-0", clean_t["text"])

        leg1_t = out["legacyFull"]
        self.assertEqual(
            leg1_t["x"],
            ["PV 10Y FCFF", "PV Terminal", "Op. Assets", "+ Cash", "- Total Debt", "Common Equity"],
        )
        self.assertEqual(leg1_t["y"], [300e6, 700e6, 0, 50e6, -120e6, 0])
        self.assertAlmostEqual(sum(leg1_t["y"]), legacy_full["valuations"]["Base"]["value_of_equity"], delta=1e-6)
        self.assertEqual(leg1_t["text"][2], "$1.00B")
        self.assertEqual(leg1_t["text"][5], "$930.0M")

        leg2_t = out["legacySparse"]
        self.assertEqual(leg2_t["text"][2], "—")
        self.assertEqual(leg2_t["text"][5], "—")
        self.assertNotIn("$-0", leg2_t["text"])

    def test_heatmap_null_cells_slider_max_and_simulation_error_handling(self):
        _, parser = _load_template()
        termg_attrs = parser.elements_by_id["sl-termg"]["attrs"]
        self.assertEqual(termg_attrs["max"], "0.10")
        self.assertEqual(termg_attrs["step"], "0.001")

        demo = ginzu_demo_study().to_dict(include_sensitivity=True)
        sim_hi_g = simulate_what_if(
            demo["base_payload"],
            {"terminal_growth_rate": 0.081},
        ).to_dict()
        ws_vals = sim_hi_g["sensitivity"]["wacc_s2c"]["values"]
        self.assertTrue(any(cell is None for row in ws_vals for cell in row))

        gm_with_null = json.loads(json.dumps(sim_hi_g["sensitivity"]))
        gm_with_null["growth_margin"]["values"][0][0] = None
        gm_with_null["growth_margin"]["upside"][0][0] = None

        try:
            simulate_what_if(demo["base_payload"], {"terminal_growth_rate": 0.09})
            self.fail("Expected ValueError for terminal_growth_rate >= terminal_cost_of_capital")
        except ValueError as exc:
            err_msg = f"Simulation error: {exc}"

        out = _run_template_action(
            """
            setCompanyData(__inputs.demo);
            const initialSimText = document.getElementById('simIntrinsic').textContent;

            // 1. Null-cell heatmaps render 'N/A' cleanly in both GM and WS grids
            renderHeatmaps(__inputs.gmWithNull);
            const gmText = __plotlyCalls.chartHeatmapGM.data[0].text;
            const wsText = __plotlyCalls.chartHeatmapWS.data[0].text;
            const directNa = formatHeatmapCell(null, null);
            const directNum = formatHeatmapCell(123.4, 0.15);

            // 2. HTTP 400 error from /api/simulate shows status error and keeps prior value
            document.getElementById('sl-termg').value = '0.09';
            await runSimulation();
            const after400 = {
              display: document.getElementById('statusBanner').style.display,
              cls: document.getElementById('statusBanner').className,
              msg: document.getElementById('statusText').textContent,
              simIntrinsic: document.getElementById('simIntrinsic').textContent,
            };

            // 3. Valid HTTP 200 simulation with null heatmap cells hides error banner & updates value
            document.getElementById('sl-termg').value = '0.081';
            await runSimulation();
            const after200 = {
              display: document.getElementById('statusBanner').style.display,
              simIntrinsic: document.getElementById('simIntrinsic').textContent,
              wsAfter200Text: __plotlyCalls.chartHeatmapWS.data[0].text,
            };

            // 4. Network rejection is caught cleanly
            await runSimulation();
            const afterReject = {
              display: document.getElementById('statusBanner').style.display,
              cls: document.getElementById('statusBanner').className,
              msg: document.getElementById('statusText').textContent,
            };

            return { initialSimText, gmText, wsText, directNa, directNum, after400, after200, afterReject };
            """,
            inputs={"demo": demo, "gmWithNull": gm_with_null},
            fetch_responses=[
                {"status": 400, "body": {"error": err_msg}},
                {"status": 200, "body": sim_hi_g},
                {"reject": "Network offline"},
            ],
        )["result"]

        self.assertEqual(out["directNa"], "N/A")
        self.assertEqual(out["directNum"], "$123<br>(+15%)")
        self.assertEqual(out["gmText"][0][0], "N/A")
        for r_idx, row in enumerate(ws_vals):
            for c_idx, cell in enumerate(row):
                if cell is None:
                    self.assertEqual(out["wsText"][r_idx][c_idx], "N/A")
                    self.assertEqual(out["after200"]["wsAfter200Text"][r_idx][c_idx], "N/A")
                else:
                    self.assertIn("$", out["wsText"][r_idx][c_idx])

        self.assertEqual(out["after400"]["display"], "flex")
        self.assertEqual(out["after400"]["cls"], "status-banner error")
        self.assertEqual(out["after400"]["msg"], err_msg)
        self.assertEqual(out["after400"]["simIntrinsic"], out["initialSimText"])

        self.assertEqual(out["after200"]["display"], "none")
        self.assertNotEqual(out["after200"]["simIntrinsic"], out["initialSimText"])

        self.assertEqual(out["afterReject"]["display"], "flex")
        self.assertEqual(out["afterReject"]["cls"], "status-banner error")
        self.assertIn("Network offline", out["afterReject"]["msg"])

    def test_live_http_dashboard_ginzu_demo_and_what_if_roundtrip(self):
        with contextlib.ExitStack() as stack:
            tmpdir = stack.enter_context(tempfile.TemporaryDirectory())
            stack.enter_context(mock.patch.object(app, "MATRIX_FILE", os.path.join(tmpdir, "matrix.json")))
            stack.enter_context(mock.patch.object(app, "BACKTEST_FILE", os.path.join(tmpdir, "backtest.csv")))
            stack.enter_context(mock.patch.object(app, "INDUSTRY_CACHE_FILE", os.path.join(tmpdir, "ind.json")))

            server = ThreadingHTTPServer(("127.0.0.1", 0), app.DashboardHandler)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            stack.callback(thread.join, 2)
            stack.callback(server.server_close)
            stack.callback(server.shutdown)

            base_url = f"http://127.0.0.1:{port}"
            with urllib.request.urlopen(base_url + "/", timeout=5) as resp:
                served_html = resp.read().decode("utf-8")
            self.assertIn('id="sl-termg" min="0.01" max="0.10" step="0.001"', served_html)

            out = _run_template_action(
                """
                await initDashboard();
                const demoState = {
                  title: document.getElementById('compTitle').textContent,
                  moatBadge: document.getElementById('moatSustainBadge').textContent,
                  dcfHtml: document.getElementById('dcfTable').innerHTML,
                  waterfallX: __plotlyCalls.chartWaterfall.data[0].x,
                  statusDisplay: document.getElementById('statusBanner').style.display,
                  simBefore: document.getElementById('simIntrinsic').textContent,
                };

                document.getElementById('sl-termg').value = '0.081';
                await runSimulation();
                const afterHighG = {
                  simAfter: document.getElementById('simIntrinsic').textContent,
                  statusDisplay: document.getElementById('statusBanner').style.display,
                  wsText: __plotlyCalls.chartHeatmapWS.data[0].text,
                };

                document.getElementById('sl-termg').value = '0.095';
                await runSimulation();
                const afterInvalidG = {
                  statusDisplay: document.getElementById('statusBanner').style.display,
                  statusCls: document.getElementById('statusBanner').className,
                  statusText: document.getElementById('statusText').textContent,
                  simAfterErr: document.getElementById('simIntrinsic').textContent,
                };

                return { demoState, afterHighG, afterInvalidG };
                """,
                base_url=base_url,
            )["result"]

        self.assertIn("GINZU_DEMO", out["demoState"]["title"])
        self.assertEqual(out["demoState"]["moatBadge"], "Terminal ROC = WACC")
        self.assertEqual(out["demoState"]["statusDisplay"], "none")
        dcf_rows = _extract_dcf_rows(out["demoState"]["dcfHtml"])
        self.assertEqual(dcf_rows["Effective Tax Rate"][-1], "25.0%")
        self.assertEqual(dcf_rows["EBIT (1 - t) [NOPAT]"][0], "$2,525.2")
        self.assertIn("- Minority Int.", out["demoState"]["waterfallX"])
        self.assertIn("+ Non-Op. Assets", out["demoState"]["waterfallX"])

        self.assertNotEqual(out["afterHighG"]["simAfter"], out["demoState"]["simBefore"])
        self.assertEqual(out["afterHighG"]["statusDisplay"], "none")
        self.assertTrue(any(cell == "N/A" for row in out["afterHighG"]["wsText"] for cell in row))

        self.assertEqual(out["afterInvalidG"]["statusDisplay"], "flex")
        self.assertEqual(out["afterInvalidG"]["statusCls"], "status-banner error")
        self.assertIn("Simulation error", out["afterInvalidG"]["statusText"])
        self.assertEqual(out["afterInvalidG"]["simAfterErr"], out["afterHighG"]["simAfter"])

    def _build_new_schema_study_dict(self, *, flagged=False, xss=False, as_of=None):
        snap = CompanySnapshot(
            base_revenue=5000.0,
            base_ebit=1100.0,
            shares_outstanding=200.0,
            current_price=60.0,
            risk_free_rate=0.043,
            unlevered_beta=1.05,
            effective_tax_rate=0.19,
            interest_expense=25.0,
            total_debt=400.0,
            cash=600.0,
            book_equity=2000.0,
            rnd_history=[400.0, 350.0, 300.0],
            rnd_amortization_years=3,
        )
        xss_tag = '<script>alert("xss")</script>' if xss else ""
        xss_img = '<img src=x onerror="alert(2)">' if xss else ""
        ctx = StudyContext(
            ticker="NEWCO",
            name="New Schema Corp",
            as_of=as_of,
            industry_benchmarks=IndustryBenchmarks("Software (System & Application)", unlevered_beta=1.05),
            narrative=NarrativeStory(
                lifecycle="",
                tam_growth="",
                moat_class="",
                capital_intensity="",
                reasoning=f"Workflow lock-in sustains returns {xss_tag}".strip(),
                has_sustainable_advantage=True,
                numbers_rationale="Base case projects 12% growth and 26% margin.",
                driver_hypotheses={
                    "growth_thesis": f"Enterprise seat expansion {xss_tag}".strip(),
                    "margin_thesis": f"Gross margin expansion {xss_img}".strip(),
                    "reinvestment_thesis": "Capital-light reinvestment at 2.4x sales-to-capital.",
                },
                signposts=(
                    f"Net retention stays >= 112% {xss_tag}".strip(),
                    "Operating margin expands >= 100 bps YoY.",
                    "CapEx remains <= 5% of revenue.",
                ),
                scenario_narratives={
                    "Bear": f"Seat compression erodes moat {xss_img}".strip(),
                    "Base": f"Workflow lock-in defends pricing {xss_tag}".strip(),
                    "Bull": "AI attach accelerates expansion.",
                },
            ),
            evidence_dossier={
                "sources_used": [f"10-K {xss_tag}".strip(), "8-K Item 2.02"],
            },
            critique_revision=(
                {
                    "triggered": True,
                    "revised": True,
                    "critique_summary": f"Trimmed Year-10 multiple {xss_tag}".strip(),
                    "initial_flags": ["margin_above_p75"],
                    "final_flags": [],
                }
                if flagged
                else None
            ),
            market_story_synthesis=(
                None
                if as_of is not None
                else {
                    "market_implied_narrative": f"Market assumes 9% growth {xss_tag}".strip(),
                    "divergence_thesis": f"Filing evidence supports 12% growth {xss_img}".strip(),
                    "what_would_change_our_mind": "Retention below 105%.",
                }
            ),
        )
        diag = DiagnosticCard(
            year10_revenue=14000.0,
            year10_revenue_multiple=2.8,
            year10_roic=0.25,
            terminal_roc=0.125,
            roic_roc_cliff=0.125,
            checks=(
                DiagnosticCheck(
                    code="margin_above_p75",
                    title=f"Target Margin Check {xss_tag}".strip(),
                    severity="probable" if flagged else "ok",
                    message=f"Margin exceeds p75 {xss_img}".strip(),
                    metric_value=0.30,
                    threshold=0.25,
                ),
            ),
            flagged=flagged,
            highest_severity="probable" if flagged else "ok",
        )
        bear = ScenarioAssumptions(0.06, 0.20, 2.0, has_sustainable_advantage=False)
        base = ScenarioAssumptions(0.12, 0.26, 2.4, has_sustainable_advantage=True)
        bull = ScenarioAssumptions(0.17, 0.30, 2.8, has_sustainable_advantage=True)
        return ValuationModel(snap, ValuationPolicy()).study(
            bear=bear,
            base=base,
            bull=bull,
            context=ctx,
            include_sensitivity=True,
            diagnostics=diag,
        ).to_dict(include_sensitivity=True)

    def test_template_has_no_deepseek_labels_and_defines_new_tab1_sections(self):
        html, parser = _load_template()
        lower = html.lower()
        self.assertNotIn("deepseek", lower)
        self.assertNotIn("agent 2 (deepseek", lower)
        self.assertNotIn("gemini storyteller", lower)
        self.assertNotIn("dual-agent synthesis from sec 10-k", lower)
        self.assertIn("Evidence-grounded valuation synthesis from SEC 10-K, 10-Q &amp; 8-K filings", html)

        for elem_id in (
            "diagnosticsSummary",
            "driverHypothesesSection",
            "driverHypothesesGrid",
            "scenarioThesesSection",
            "scenarioThesesGrid",
            "signpostsSection",
            "signpostsList",
            "marketStorySection",
            "marketStoryBody",
        ):
            self.assertIn(elem_id, parser.elements_by_id, f"Missing element #{elem_id} in templates/index.html")

    def test_tab1_renders_new_schema_sections_scenario_moat_toggling_and_xss_escaping(self):
        clean_study = self._build_new_schema_study_dict(flagged=False, xss=False)
        flagged_study = self._build_new_schema_study_dict(flagged=True, xss=False)
        xss_study = self._build_new_schema_study_dict(flagged=True, xss=True)

        out = _run_template_action(
            """
            setCompanyData(__inputs.clean);
            const clean = {
              storyTagsHtml: document.getElementById('storyTags').innerHTML,
              diagDisplay: document.getElementById('diagnosticsSummary').style.display,
              diagHtml: document.getElementById('diagnosticsSummary').innerHTML,
              dhDisplay: document.getElementById('driverHypothesesSection').style.display,
              dhHtml: document.getElementById('driverHypothesesGrid').innerHTML,
              stDisplay: document.getElementById('scenarioThesesSection').style.display,
              stHtmlBase: document.getElementById('scenarioThesesGrid').innerHTML,
              spDisplay: document.getElementById('signpostsSection').style.display,
              spHtml: document.getElementById('signpostsList').innerHTML,
              msDisplay: document.getElementById('marketStorySection').style.display,
              msHtml: document.getElementById('marketStoryBody').innerHTML,
              moatBaseText: document.getElementById('moatSustainBadge').textContent,
              moatBaseCls: document.getElementById('moatSustainBadge').className,
            };

            setScenarioView('Bear');
            const bearView = {
              moatText: document.getElementById('moatSustainBadge').textContent,
              moatCls: document.getElementById('moatSustainBadge').className,
              stHtml: document.getElementById('scenarioThesesGrid').innerHTML,
            };

            setScenarioView('Bull');
            const bullView = {
              moatText: document.getElementById('moatSustainBadge').textContent,
              moatCls: document.getElementById('moatSustainBadge').className,
              stHtml: document.getElementById('scenarioThesesGrid').innerHTML,
            };

            setCompanyData(__inputs.flagged);
            const flaggedDiagHtml = document.getElementById('diagnosticsSummary').innerHTML;

            setCompanyData(__inputs.xss);
            const xssHtml = [
              document.getElementById('storyTags').innerHTML,
              document.getElementById('diagnosticsSummary').innerHTML,
              document.getElementById('driverHypothesesGrid').innerHTML,
              document.getElementById('scenarioThesesGrid').innerHTML,
              document.getElementById('signpostsList').innerHTML,
              document.getElementById('marketStoryBody').innerHTML,
            ].join('\\n');

            return { clean, bearView, bullView, flaggedDiagHtml, xssHtml };
            """,
            inputs={"clean": clean_study, "flagged": flagged_study, "xss": xss_study},
        )["result"]

        c = out["clean"]
        self.assertIn("SEC Sources: 10-K, 8-K Item 2.02", c["storyTagsHtml"])
        self.assertIn("3P Checks: Passed", c["storyTagsHtml"])
        self.assertNotIn("Lifecycle: —", c["storyTagsHtml"])

        self.assertEqual(c["diagDisplay"], "block")
        self.assertIn("Passed 3P Checks", c["diagHtml"])
        self.assertEqual(c["dhDisplay"], "block")
        self.assertIn("Enterprise seat expansion", c["dhHtml"])
        self.assertIn("Gross margin expansion", c["dhHtml"])
        self.assertIn("Capital-light reinvestment", c["dhHtml"])

        self.assertEqual(c["stDisplay"], "block")
        self.assertIn("Base Case (Active)", c["stHtmlBase"])
        self.assertIn("Seat compression erodes moat", c["stHtmlBase"])
        self.assertIn("Workflow lock-in defends pricing", c["stHtmlBase"])
        self.assertIn("AI attach accelerates expansion.", c["stHtmlBase"])
        self.assertIn("ROC = WACC", c["stHtmlBase"])
        self.assertIn("Sustainable Moat", c["stHtmlBase"])

        self.assertEqual(c["spDisplay"], "block")
        self.assertIn("Net retention stays &gt;= 112%", c["spHtml"])
        self.assertIn("CapEx remains &lt;= 5% of revenue.", c["spHtml"])

        self.assertEqual(c["msDisplay"], "block")
        self.assertIn("Market assumes 9% growth", c["msHtml"])
        self.assertIn("Filing evidence supports 12% growth", c["msHtml"])
        self.assertIn("Retention below 105%.", c["msHtml"])

        self.assertEqual(c["moatBaseText"], "Terminal ROC > WACC (+4.0%)")
        self.assertEqual(c["moatBaseCls"], "badge green")

        self.assertEqual(out["bearView"]["moatText"], "Terminal ROC = WACC")
        self.assertEqual(out["bearView"]["moatCls"], "badge slate")
        self.assertIn("Bear Case (Active)", out["bearView"]["stHtml"])

        self.assertEqual(out["bullView"]["moatText"], "Terminal ROC > WACC (+4.0%)")
        self.assertEqual(out["bullView"]["moatCls"], "badge green")
        self.assertIn("Bull Case (Active)", out["bullView"]["stHtml"])

        self.assertIn("3P Diagnostic Flag (PROBABLE)", out["flaggedDiagHtml"])
        self.assertIn("Critic/Refiner: Revised (1/1)", out["flaggedDiagHtml"])
        self.assertIn("Trimmed Year-10 multiple", out["flaggedDiagHtml"])

        self.assertNotIn("<script>", out["xssHtml"])
        self.assertNotIn("<img ", out["xssHtml"])
        self.assertIn("&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;", out["xssHtml"])
        self.assertIn("&lt;img src=x onerror=&quot;alert(2)&quot;&gt;", out["xssHtml"])

    def test_tab1_and_screener_render_legacy_modern_and_backtest_records_gracefully(self):
        legacy_record = {
            "ticker": "LEG469",
            "market_price": 40.0,
            "industry": "Machinery",
            "narrative": {
                "lifecycle": "mature_stable",
                "tam_growth": "moderate_growth",
                "moat_class": "narrow_moat",
                "capital_intensity": "moderate_capex",
                "reasoning": "Legacy summary",
                "has_sustainable_advantage": False,
                "numbers_rationale": "Legacy numbers",
            },
            "valuations": {
                "Base": {
                    "intrinsic_value": 45.0,
                    "upside_downside": 0.125,
                    "assigned_growth": 0.05,
                    "assigned_margin": 0.14,
                    "assigned_sales_to_cap": 1.6,
                    "projection": [],
                }
            },
        }
        modern_pre_upgrade = ginzu_demo_study().to_dict(include_sensitivity=True)
        backtest_new = self._build_new_schema_study_dict(flagged=False, xss=False, as_of="2024-05-01")
        screener_rows = [
            {
                "ticker": "LEG469",
                "industry": "Machinery",
                "market_price": 40.0,
                "bear_value": 30.0,
                "base_value": 45.0,
                "bull_value": 60.0,
                "upside": 0.125,
                "growth": 0.05,
                "margin": 0.14,
                "sales_to_cap": 1.6,
                "moat": "narrow_moat",
                "lifecycle": "mature_stable",
            },
            {
                "ticker": "NEWCO",
                "industry": "Software",
                "market_price": 60.0,
                "bear_value": 50.0,
                "base_value": 75.0,
                "bull_value": 95.0,
                "upside": 0.25,
                "growth": 0.12,
                "margin": 0.26,
                "sales_to_cap": 2.4,
                "moat": "",
                "lifecycle": "",
                "has_sustainable_advantage": True,
            },
        ]

        out = _run_template_action(
            """
            setCompanyData(__inputs.legacy);
            const leg = {
              tagsHtml: document.getElementById('storyTags').innerHTML,
              diagDisplay: document.getElementById('diagnosticsSummary').style.display,
              dhDisplay: document.getElementById('driverHypothesesSection').style.display,
              stDisplay: document.getElementById('scenarioThesesSection').style.display,
              spDisplay: document.getElementById('signpostsSection').style.display,
              msBody: document.getElementById('marketStoryBody').innerHTML,
            };

            setCompanyData(__inputs.modern);
            const mod = {
              tagsHtml: document.getElementById('storyTags').innerHTML,
              diagDisplay: document.getElementById('diagnosticsSummary').style.display,
              dhDisplay: document.getElementById('driverHypothesesSection').style.display,
              msBody: document.getElementById('marketStoryBody').innerHTML,
            };

            setCompanyData(__inputs.backtest);
            const bt = {
              tagsHtml: document.getElementById('storyTags').innerHTML,
              msBody: document.getElementById('marketStoryBody').innerHTML,
            };

            STATE.screener = __inputs.screener;
            renderScreenerTable();
            const screenerHtml = document.getElementById('screenerTable').innerHTML;

            return { leg, mod, bt, screenerHtml };
            """,
            inputs={
                "legacy": legacy_record,
                "modern": modern_pre_upgrade,
                "backtest": backtest_new,
                "screener": screener_rows,
            },
        )["result"]

        self.assertIn("Lifecycle: mature_stable", out["leg"]["tagsHtml"])
        self.assertEqual(out["leg"]["diagDisplay"], "none")
        self.assertEqual(out["leg"]["dhDisplay"], "none")
        self.assertEqual(out["leg"]["stDisplay"], "none")
        self.assertEqual(out["leg"]["spDisplay"], "none")
        self.assertIn("Unavailable in historical backtest / legacy saved record.", out["leg"]["msBody"])

        self.assertIn("Lifecycle: mature_stable", out["mod"]["tagsHtml"])
        self.assertEqual(out["mod"]["diagDisplay"], "none")
        self.assertEqual(out["mod"]["dhDisplay"], "none")
        self.assertIn("Unavailable in historical backtest / legacy saved record.", out["mod"]["msBody"])

        self.assertIn("As-Of: 2024-05-01", out["bt"]["tagsHtml"])
        self.assertIn("Unavailable in historical backtest (as_of: 2024-05-01)", out["bt"]["msBody"])

        self.assertIn("narrow_moat", out["screenerHtml"])
        self.assertIn("Sustainable Moat", out["screenerHtml"])

    def test_screener_row_uses_data_ticker_attribute_and_prevents_inline_onclick_injection(self):
        xss_ticker = "BAD'<img src=x onerror=alert(1)>"
        out = _run_template_action(
            """
            STATE.screener = [
              {
                ticker: __inputs.ticker,
                industry: "Software",
                market_price: 50.0,
                bear_value: 40.0,
                base_value: 60.0,
                bull_value: 80.0,
                upside: 0.2,
                growth: 0.1,
                margin: 0.2,
                sales_to_cap: 2.0,
                moat: "narrow_moat",
                lifecycle: "mature_stable",
              }
            ];
            renderScreenerTable();
            return document.getElementById('screenerTable').innerHTML;
            """,
            inputs={"ticker": xss_ticker},
        )["result"]

        self.assertIn('onclick="openFromScreener(this.dataset.ticker)"', out)
        self.assertIn("data-ticker=\"BAD&#39;&lt;img src=x onerror=alert(1)&gt;\"", out)
        self.assertNotIn("openFromScreener('", out)
        self.assertNotIn("<img ", out)

    def test_live_sse_stepper_chunks_fallback_error_and_xss_escaping(self):
        _, parser = _load_template()
        expected_ids = [
            "livePipelineProgress",
            "pipelineStepsGrid",
            "pipelineCounter",
            "monteCarloSection",
            "chartMonteCarlo",
            "historySection",
            "chartHistory",
            "historyTable",
        ]
        for stage_id in (
            "fetch_financials",
            "sec_extraction",
            "evidence_dossier",
            "agent2_valuation",
            "dcf_and_3p",
            "critique_refine",
            "market_story",
        ):
            expected_ids.extend([f"stage-{stage_id}", f"stagePill-{stage_id}", f"stageMsg-{stage_id}"])
        for elem_id in expected_ids:
            self.assertIn(elem_id, parser.elements_by_id, f"Missing #{elem_id} in templates/index.html")

        study = self._build_new_schema_study_dict(flagged=False, xss=False)
        stage_frames = [
            ("fetch_financials", "Fetching Market & Financial Data", "running", 1, "Fetching — starting"),
            ("fetch_financials", "Fetching Market & Financial Data", "done", 1, "Loaded financials <script>alert(1)</script>"),
            ("sec_extraction", "Extracting SEC 10-K / 10-Q / 8-K Filings", "done", 2, "SEC extracted"),
            ("evidence_dossier", "Synthesizing Evidence Dossier & Segment Beta", "done", 3, "Beta 1.05"),
            ("agent2_valuation", "Agent 2: Story-to-Numbers Parameterization", "done", 4, "Base 12%"),
            ("dcf_and_3p", "Compiling Ginzu DCF, Monte Carlo & 3P Diagnostics", "done", 5, "MC ready"),
            ("critique_refine", "3P Critique & Refinement", "skipped", 6, "Checks passed"),
            ("market_story", "Market Story Synthesis", "done", 7, "Market story complete"),
        ]
        sse_text = "".join(
            f"event: stage\ndata: {json.dumps({'stage': st, 'label': lbl, 'status': status, 'step': step, 'total': 7, 'message': msg})}\n\n"
            for st, lbl, status, step, msg in stage_frames
        ) + f"event: result\ndata: {json.dumps(study)}\n\n"

        # Split intentionally mid-frame & mid-JSON across multiple chunks
        mid1 = len(sse_text) // 3
        mid2 = (2 * len(sse_text)) // 3
        sse_chunks = [sse_text[:mid1], sse_text[mid1:mid2], sse_text[mid2:]]

        err_sse_chunks = [
            "event: stage\ndata: " + json.dumps({
                "stage": "sec_extraction",
                "label": "Extracting SEC",
                "status": "running",
                "step": 2,
                "total": 7,
                "message": "Fetching 10-K...",
            }) + "\n\n",
            "event: error\ndata: " + json.dumps({"error": "Skipped JPM: Financial firm", "status": 400}) + "\n\n",
        ]

        out = _run_template_action(
            """
            // 1. Chunked SSE live run + history fetch
            document.getElementById('liveTickerInput').value = 'NEWCO';
            await runLiveValuation();
            // Flush microtasks for fetchTickerHistory
            await Promise.resolve();
            await Promise.resolve();
            const sseOut = {
              progressDisplay: document.getElementById('livePipelineProgress').style.display,
              counter: document.getElementById('pipelineCounter').textContent,
              fetchDonePill: document.getElementById('stagePill-fetch_financials').textContent,
              fetchMsgHtml: document.getElementById('stageMsg-fetch_financials').innerHTML,
              critiquePill: document.getElementById('stagePill-critique_refine').textContent,
              title: document.getElementById('compTitle').textContent,
              statusDisplay: document.getElementById('statusBanner').style.display,
              savedVal: document.getElementById('savedSelect').value,
            };

            // 2. SSE error event marks running stage as error and shows statusBanner
            document.getElementById('liveTickerInput').value = 'JPM';
            await runLiveValuation();
            const errOut = {
              secPill: document.getElementById('stagePill-sec_extraction').textContent,
              secCls: document.getElementById('stage-sec_extraction').className,
              statusDisplay: document.getElementById('statusBanner').style.display,
              statusCls: document.getElementById('statusBanner').className,
              statusText: document.getElementById('statusText').textContent,
            };

            // 3. JSON fallback mode (e.g. non-SSE mock fetch)
            document.getElementById('liveTickerInput').value = 'NEWCO';
            await runLiveValuation();
            await Promise.resolve();
            await Promise.resolve();
            const jsonOut = {
              statusDisplay: document.getElementById('statusBanner').style.display,
              title: document.getElementById('compTitle').textContent,
              counter: document.getElementById('pipelineCounter').textContent,
            };

            return { sseOut, errOut, jsonOut };
            """,
            fetch_responses=[
                {"status": 200, "sseChunks": sse_chunks},
                {"status": 200, "body": {"ticker": "NEWCO", "history": []}},
                {"status": 200, "sseChunks": err_sse_chunks},
                {"status": 200, "headers": {"content-type": "application/json"}, "body": study},
                {"status": 200, "body": {"ticker": "NEWCO", "history": []}},
            ],
        )["result"]

        self.assertEqual(out["sseOut"]["progressDisplay"], "block")
        self.assertEqual(out["sseOut"]["counter"], "7 / 7")
        self.assertEqual(out["sseOut"]["fetchDonePill"], "Done")
        self.assertNotIn("<script>", out["sseOut"]["fetchMsgHtml"])
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", out["sseOut"]["fetchMsgHtml"])
        self.assertEqual(out["sseOut"]["critiquePill"], "Skipped")
        self.assertIn("NEWCO", out["sseOut"]["title"])
        self.assertEqual(out["sseOut"]["statusDisplay"], "none")
        self.assertEqual(out["sseOut"]["savedVal"], "NEWCO")

        self.assertEqual(out["errOut"]["secPill"], "Error")
        self.assertIn("error", out["errOut"]["secCls"])
        self.assertEqual(out["errOut"]["statusDisplay"], "flex")
        self.assertEqual(out["errOut"]["statusCls"], "status-banner error")
        self.assertIn("Skipped JPM", out["errOut"]["statusText"])

        self.assertEqual(out["jsonOut"]["statusDisplay"], "none")
        self.assertIn("NEWCO", out["jsonOut"]["title"])
        self.assertEqual(out["jsonOut"]["counter"], "7 / 7")

    def test_monte_carlo_card_renders_kpis_histogram_reference_lines_and_legacy_fallback(self):
        study = self._build_new_schema_study_dict(flagged=False, xss=False)
        mc = study["monte_carlo"]
        legacy = json.loads(json.dumps(study))
        legacy.pop("monte_carlo", None)

        out = _run_template_action(
            """
            setCompanyData(__inputs.study);
            const modern = {
              secDisplay: document.getElementById('monteCarloSection').style.display,
              contentDisplay: document.getElementById('monteCarloContent').style.display,
              fallbackDisplay: document.getElementById('monteCarloFallback').style.display,
              prob: document.getElementById('mcProbUndervalued').textContent,
              p10: document.getElementById('mcP10').textContent,
              p50: document.getElementById('mcP50').textContent,
              p90: document.getElementById('mcP90').textContent,
              draws: document.getElementById('mcDraws').textContent,
              corrBadge: document.getElementById('mcCorrBadge').textContent,
              plotData: __plotlyCalls.chartMonteCarlo.data,
              plotShapes: __plotlyCalls.chartMonteCarlo.layout.shapes,
              plotAnnotations: __plotlyCalls.chartMonteCarlo.layout.annotations,
            };

            setCompanyData(__inputs.legacy);
            const leg = {
              secDisplay: document.getElementById('monteCarloSection').style.display,
              contentDisplay: document.getElementById('monteCarloContent').style.display,
              fallbackDisplay: document.getElementById('monteCarloFallback').style.display,
            };
            return { modern, leg };
            """,
            inputs={"study": study, "legacy": legacy},
        )["result"]

        m = out["modern"]
        self.assertEqual(m["secDisplay"], "block")
        self.assertEqual(m["contentDisplay"], "block")
        self.assertEqual(m["fallbackDisplay"], "none")
        self.assertEqual(m["draws"], "5,000")
        self.assertIn("%", m["prob"])
        self.assertIn("$", m["p10"])
        self.assertIn("$", m["p50"])
        self.assertIn("$", m["p90"])
        self.assertIn("0.35", m["corrBadge"])
        self.assertEqual(len(m["plotData"][0]["y"]), len(mc["histogram_counts"]))
        self.assertEqual(sum(m["plotData"][0]["y"]), 5000)
        shape_xs = [round(s["x0"], 4) for s in m["plotShapes"]]
        for expected_x in (mc["p10"], mc["p50"], mc["p90"], study["market_price"]):
            self.assertIn(round(expected_x, 4), shape_xs)
        ann_texts = " ".join(a["text"] for a in m["plotAnnotations"])
        self.assertIn("P10", ann_texts)
        self.assertIn("P50", ann_texts)
        self.assertIn("P90", ann_texts)
        self.assertIn("Mkt", ann_texts)

        self.assertEqual(out["leg"]["secDisplay"], "block")
        self.assertEqual(out["leg"]["contentDisplay"], "none")
        self.assertEqual(out["leg"]["fallbackDisplay"], "block")

    def test_ticker_history_panel_renders_table_chart_and_escapes_signposts(self):
        demo = ginzu_demo_study().to_dict(include_sensitivity=True)
        study = self._build_new_schema_study_dict(flagged=False, xss=False)
        hist_one = [
            {
                "id": 1,
                "ticker": "NEWCO",
                "recorded_at": "2026-12-10T10:00:00+00:00",
                "as_of": None,
                "source": "live",
                "market_price": 60.0,
                "bear_value": 48.0,
                "base_value": 72.0,
                "bull_value": 94.0,
                "upside_downside": 0.20,
                "market_implied_growth": 0.09,
                "assigned_growth": 0.12,
                "assigned_margin": 0.26,
                "signposts": ['NDR >= 112% <script>alert("sp")</script>'],
            }
        ]
        hist_two = [
            {
                "id": 2,
                "ticker": "NEWCO",
                "recorded_at": "2026-12-14T10:00:00+00:00",
                "as_of": None,
                "source": "live",
                "market_price": 62.0,
                "bear_value": 52.0,
                "base_value": 78.0,
                "bull_value": 102.0,
                "upside_downside": 0.258,
                "market_implied_growth": 0.095,
                "assigned_growth": 0.13,
                "assigned_margin": 0.27,
                "signposts": ["Gross margin >= 78%"],
            },
            hist_one[0],
        ]

        out = _run_template_action(
            """
            // GINZU_DEMO must NOT trigger /api/history fetch
            setCompanyData(__inputs.demo);
            await Promise.resolve();
            const demoHistDisplay = document.getElementById('historySection').style.display;

            // Real ticker with 1 snapshot -> table shown, chart hidden, signposts escaped
            setCompanyData(__inputs.study);
            await new Promise(r => setTimeout(r, 10));
            const oneSnap = {
              secDisplay: document.getElementById('historySection').style.display,
              chartDisplay: document.getElementById('chartHistory').style.display,
              badge: document.getElementById('historyCountBadge').textContent,
              tableHtml: document.getElementById('historyTable').innerHTML,
            };

            // Real ticker with 2 snapshots -> chartHistory plotted & table shows both
            await fetchTickerHistory('NEWCO');
            const twoSnap = {
              secDisplay: document.getElementById('historySection').style.display,
              chartDisplay: document.getElementById('chartHistory').style.display,
              badge: document.getElementById('historyCountBadge').textContent,
              tableHtml: document.getElementById('historyTable').innerHTML,
              chartTraces: __plotlyCalls.chartHistory.data.map(t => ({ name: t.name, y: t.y })),
            };

            // Offline error is silently ignored without showing statusBanner
            await fetchTickerHistory('NEWCO');
            const offlineBanner = document.getElementById('statusBanner').style.display || 'none';

            return { demoHistDisplay, oneSnap, twoSnap, offlineBanner };
            """,
            inputs={"demo": demo, "study": study},
            fetch_responses=[
                {"status": 200, "body": {"ticker": "NEWCO", "history": hist_one}},
                {"status": 200, "body": {"ticker": "NEWCO", "history": hist_two}},
                {"reject": "Offline"},
            ],
        )["result"]

        self.assertEqual(out["demoHistDisplay"], "none")
        self.assertEqual(out["oneSnap"]["secDisplay"], "block")
        self.assertEqual(out["oneSnap"]["chartDisplay"], "none")
        self.assertEqual(out["oneSnap"]["badge"], "1 snapshot")
        self.assertNotIn("<script>", out["oneSnap"]["tableHtml"])
        self.assertIn("&lt;script&gt;alert(&quot;sp&quot;)&lt;/script&gt;", out["oneSnap"]["tableHtml"])

        self.assertEqual(out["twoSnap"]["secDisplay"], "block")
        self.assertEqual(out["twoSnap"]["chartDisplay"], "block")
        self.assertEqual(out["twoSnap"]["badge"], "2 snapshots")
        self.assertIn("$78.00", out["twoSnap"]["tableHtml"])
        self.assertIn("$72.00", out["twoSnap"]["tableHtml"])
        trace_names = [t["name"] for t in out["twoSnap"]["chartTraces"]]
        self.assertIn("Base Intrinsic Value ($)", trace_names)
        self.assertIn("Market Price ($)", trace_names)
        self.assertIn("Market-Implied Growth (%)", trace_names)
        base_trace = next(t for t in out["twoSnap"]["chartTraces"] if t["name"] == "Base Intrinsic Value ($)")
        # Chronological order (oldest -> newest): 72.0 then 78.0
        self.assertEqual(base_trace["y"], [72.0, 78.0])
        self.assertEqual(out["offlineBanner"], "none")


if __name__ == "__main__":
    unittest.main()
