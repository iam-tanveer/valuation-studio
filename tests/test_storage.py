"""
Comprehensive unit, concurrency, idempotency, and Windows cleanup tests for `storage.py`.

Run:
    .venv\\Scripts\\python.exe -m unittest tests.test_storage -v
"""
from __future__ import annotations

import ast
import json
import multiprocessing
import os
import sqlite3
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import storage
from storage import ValuationStore


def _make_study(
    ticker: str,
    *,
    name: str | None = None,
    industry: str = "Software (System & Application)",
    market_price: float = 100.0,
    bear_val: float = 80.0,
    base_val: float = 120.0,
    bull_val: float = 160.0,
    upside: float | None = 0.20,
    growth: float = 0.12,
    margin: float = 0.24,
    s2c: float = 2.0,
    wacc: float | None = 0.085,
    implied_growth: float | None = 0.09,
    has_adv: bool | None = True,
    lifecycle: str = "mature_stable",
    moat_class: str = "strong_moat",
    has_projection: bool = True,
    include_sensitivity: bool = False,
    signposts: list[str] | tuple[str, ...] = ("NDR >= 110%", "Operating margin >= 24%"),
    monte_carlo: dict | None = None,
    as_of: str | None = None,
) -> dict:
    base_dict: dict = {
        "intrinsic_value": base_val,
        "upside_downside": upside,
        "assigned_growth": growth,
        "assigned_margin": margin,
        "assigned_sales_to_cap": s2c,
        "wacc": wacc,
        "has_sustainable_advantage": has_adv,
    }
    if has_projection:
        base_dict["projection"] = [{"year": 1, "revenue": 1120.0}]

    study: dict = {
        "ticker": ticker,
        "name": name or f"{ticker} Corp",
        "industry": industry,
        "as_of": as_of,
        "market_price": market_price,
        "market_implied_growth": implied_growth,
        "fundamentals": {"base_revenue": 1000.0},
        "base_payload": {"base_revenue": 1000.0},
        "narrative": {
            "lifecycle": lifecycle,
            "moat_class": moat_class,
            "has_sustainable_advantage": has_adv,
            "signposts": list(signposts),
        },
        "valuations": {
            "Bear": {"intrinsic_value": bear_val, "upside_downside": (bear_val / market_price) - 1.0},
            "Base": base_dict,
            "Bull": {"intrinsic_value": bull_val, "upside_downside": (bull_val / market_price) - 1.0},
        },
    }
    if include_sensitivity:
        study["sensitivity"] = {
            "growth_margin": {"g_axis": [0.1], "m_axis": [0.2], "values": [[100.0]], "upside": [[0.0]]},
            "wacc_s2c": {"s2c_axis": [2.0], "wacc_axis": [0.08], "values": [[100.0]], "upside": [[0.0]]},
        }
    if monte_carlo is not None:
        study["monte_carlo"] = monte_carlo
    return study


def _mp_worker_save(db_path: str, worker_id: int, iterations: int) -> None:
    """Top-level multiprocessing worker for concurrent SQLite stress test."""
    store = ValuationStore(db_path)
    try:
        for i in range(iterations):
            t_shared = "SHARED"
            t_own = f"PROC{worker_id}_{i}"
            store.save_study(
                t_shared,
                _make_study(t_shared, base_val=100.0 + worker_id * 10 + i, upside=0.1 + i * 0.01),
                source=f"proc_{worker_id}",
                record_history=True,
            )
            store.save_study(
                t_own,
                _make_study(t_own, base_val=50.0 + i, upside=0.05 * i),
                source=f"proc_{worker_id}",
                record_history=True,
            )
            store.set_batch_status(t_own, "done", f"worker={worker_id}")
            _ = store.get_study(t_shared)
            _ = store.list_screener_rows()
    finally:
        store.close()


class TestValuationStore(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmpdir = self._tmpdir.name
        self.db_path = os.path.join(self.tmpdir, "valuation_studio.db")
        self.store = ValuationStore(self.db_path)

    def tearDown(self) -> None:
        self.store.close()
        self._tmpdir.cleanup()

    def test_pure_stdlib_imports_only(self) -> None:
        with open(storage.__file__, "r", encoding="utf-8") as f:
            tree = ast.parse(f.read(), filename=storage.__file__)
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertTrue(
            imported <= sys.stdlib_module_names,
            f"Non-stdlib imports found in storage.py: {sorted(imported - sys.stdlib_module_names)}",
        )

    def test_schema_wal_and_indexes_initialized(self) -> None:
        conn = sqlite3.connect(self.db_path)
        try:
            mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
            self.assertEqual(str(mode).lower(), "wal")
            tables = {
                row[0]
                for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table';").fetchall()
            }
            self.assertTrue({"studies", "valuation_history", "batch_state", "meta"} <= tables)
            indexes = {
                row[0]
                for row in conn.execute("SELECT name FROM sqlite_master WHERE type='index';").fetchall()
            }
            self.assertIn("idx_history_ticker_time", indexes)
        finally:
            conn.close()

    def test_save_get_strip_sensitivity_and_preserve_monte_carlo_and_signposts(self) -> None:
        mc = {
            "draws": 5000,
            "seed": 42,
            "growth_margin_corr": 0.35,
            "current_price": 100.0,
            "mean": 124.5,
            "std_dev": 18.2,
            "p10": 98.0,
            "p50": 122.0,
            "p90": 152.0,
            "prob_undervalued": 0.88,
            "histogram_bins": [80.0, 100.0, 120.0, 140.0, 160.0],
            "histogram_counts": [200, 1800, 2200, 800],
        }
        study = _make_study(
            "crm",
            include_sensitivity=True,
            monte_carlo=mc,
            signposts=["cRPO growth >= 11%", "Operating margin >= 33%"],
        )
        self.store.save_study("crm", study, source="live", record_history=True)

        # Caller dict must not be mutated
        self.assertIn("sensitivity", study)

        loaded = self.store.get_study("CRM")
        self.assertIsNotNone(loaded)
        assert loaded is not None
        self.assertEqual(loaded["ticker"], "CRM")
        self.assertNotIn("sensitivity", loaded)
        self.assertEqual(loaded["monte_carlo"], mc)
        self.assertEqual(loaded["narrative"]["signposts"], ["cRPO growth >= 11%", "Operating margin >= 33%"])

        all_studies = self.store.get_all_studies()
        self.assertEqual(list(all_studies.keys()), ["CRM"])
        self.assertNotIn("sensitivity", all_studies["CRM"])
        self.assertIsNone(self.store.get_study("NONEXISTENT"))

    def test_save_live_false_records_history_without_clobbering_live_studies(self) -> None:
        live_study = _make_study("AAPL", base_val=230.0, upside=0.15, as_of=None)
        self.store.save_study("AAPL", live_study, source="live", record_history=True, save_live=True)

        hist_study = _make_study("AAPL", base_val=175.0, upside=-0.05, as_of="2024-05-01")
        self.store.save_study("AAPL", hist_study, source="as_of", record_history=True, save_live=False)

        # Live studies row remains untouched
        current = self.store.get_study("AAPL")
        assert current is not None
        self.assertEqual(current["valuations"]["Base"]["intrinsic_value"], 230.0)
        self.assertIsNone(current["as_of"])

        # Both snapshots exist in valuation_history, newest-first
        history = self.store.get_history("AAPL")
        self.assertEqual(len(history), 2)
        self.assertEqual(history[0]["source"], "as_of")
        self.assertEqual(history[0]["as_of"], "2024-05-01")
        self.assertEqual(history[0]["base_value"], 175.0)
        self.assertEqual(history[1]["source"], "live")
        self.assertEqual(history[1]["base_value"], 230.0)

    def test_list_screener_rows_matches_app_shape_and_sorting(self) -> None:
        legacy = {
            "ticker": "LEGX",
            "market_price": 50.0,
            "industry": "Machinery",
            "narrative": {"lifecycle": "mature_stable", "moat_class": "narrow_moat"},
            "valuations": {
                "Bear": {"intrinsic_value": 40.0},
                "Base": {
                    "intrinsic_value": 55.0,
                    "upside_downside": 0.10,
                    "assigned_growth": 0.05,
                    "assigned_margin": 0.12,
                    "assigned_sales_to_cap": 1.5,
                },
                "Bull": {"intrinsic_value": 70.0},
            },
        }
        new_schema = _make_study(
            "NEWX",
            industry="",
            upside=0.35,
            has_adv=True,
            lifecycle="",
            moat_class="",
            has_projection=True,
        )
        none_upside = _make_study("NONEUP", upside=None, has_adv=False, has_projection=False)

        self.store.save_study("LEGX", legacy, record_history=False)
        self.store.save_study("NEWX", new_schema, record_history=False)
        self.store.save_study("NONEUP", none_upside, record_history=False)

        rows = self.store.list_screener_rows()
        self.assertEqual([r["ticker"] for r in rows], ["NEWX", "LEGX", "NONEUP"])

        expected_keys = {
            "ticker",
            "name",
            "industry",
            "market_price",
            "bear_value",
            "base_value",
            "bull_value",
            "upside",
            "growth",
            "margin",
            "sales_to_cap",
            "wacc",
            "lifecycle",
            "moat",
            "has_sustainable_advantage",
            "has_full_table",
        }
        for row in rows:
            self.assertEqual(set(row.keys()), expected_keys)

        by_t = {r["ticker"]: r for r in rows}
        self.assertFalse(by_t["LEGX"]["has_full_table"])
        self.assertIsNone(by_t["LEGX"]["has_sustainable_advantage"])
        self.assertEqual(by_t["LEGX"]["moat"], "narrow_moat")
        self.assertEqual(by_t["LEGX"]["lifecycle"], "mature_stable")
        self.assertIsNone(by_t["LEGX"]["wacc"])

        self.assertTrue(by_t["NEWX"]["has_full_table"])
        self.assertIs(by_t["NEWX"]["has_sustainable_advantage"], True)
        self.assertEqual(by_t["NEWX"]["industry"], "Unmapped")
        self.assertEqual(by_t["NEWX"]["moat"], "")

        self.assertIs(by_t["NONEUP"]["has_sustainable_advantage"], False)
        self.assertIsNone(by_t["NONEUP"]["upside"])

    def test_valuation_history_ordering_limit_and_decoded_fields(self) -> None:
        mc1 = {"draws": 5000, "p10": 90.0, "p50": 110.0, "p90": 130.0, "prob_undervalued": 0.70}
        mc2 = {"draws": 5000, "p10": 95.0, "p50": 125.0, "p90": 150.0, "prob_undervalued": 0.85}

        self.store.save_study(
            "MSFT",
            _make_study("MSFT", base_val=410.0, implied_growth=0.09, signposts=["Azure >= 25%"], monte_carlo=mc1),
            source="import",
        )
        time.sleep(0.002)
        self.store.save_study(
            "MSFT",
            _make_study("MSFT", base_val=440.0, implied_growth=0.11, signposts=["Azure >= 28%", "CapEx <= 22%"], monte_carlo=mc2),
            source="live",
        )

        full_hist = self.store.get_history("MSFT", limit=50)
        self.assertEqual(len(full_hist), 2)
        self.assertEqual(full_hist[0]["source"], "live")
        self.assertEqual(full_hist[0]["base_value"], 440.0)
        self.assertEqual(full_hist[0]["market_implied_growth"], 0.11)
        self.assertEqual(full_hist[0]["signposts"], ["Azure >= 28%", "CapEx <= 22%"])
        self.assertEqual(full_hist[0]["monte_carlo"], mc2)

        self.assertEqual(full_hist[1]["source"], "import")
        self.assertEqual(full_hist[1]["base_value"], 410.0)
        self.assertEqual(full_hist[1]["signposts"], ["Azure >= 25%"])
        self.assertEqual(full_hist[1]["monte_carlo"], mc1)

        limited = self.store.get_history("MSFT", limit=1)
        self.assertEqual(len(limited), 1)
        self.assertEqual(limited[0]["base_value"], 440.0)

    def test_idempotent_matrix_import_including_corrupt_and_mid_test_updates(self) -> None:
        matrix_path = os.path.join(self.tmpdir, "valuation_results_matrix.json")

        # 1. Missing file -> 0
        self.assertEqual(self.store.import_legacy_matrix_json(matrix_path), 0)

        # 2. Empty file -> 0
        with open(matrix_path, "w", encoding="utf-8") as f:
            f.write("   ")
        with self.assertLogs(storage.logger, level="WARNING"):
            self.assertEqual(self.store.import_legacy_matrix_json(matrix_path), 0)

        # 3. Corrupt JSON -> 0, logs warning, no crash
        with open(matrix_path, "w", encoding="utf-8") as f:
            f.write("{corrupt json")
        with self.assertLogs(storage.logger, level="WARNING"):
            self.assertEqual(self.store.import_legacy_matrix_json(matrix_path), 0)

        # 4. Valid initial JSON import
        initial = {
            "AAPL": _make_study("AAPL", base_val=200.0, include_sensitivity=True),
            "NVDA": _make_study("NVDA", base_val=140.0),
        }
        with open(matrix_path, "w", encoding="utf-8") as f:
            json.dump(initial, f)

        self.assertEqual(self.store.import_legacy_matrix_json(matrix_path), 2)
        self.assertEqual(len(self.store.get_history("AAPL")), 1)
        self.assertEqual(self.store.get_history("AAPL")[0]["source"], "import")
        self.assertNotIn("sensitivity", self.store.get_study("AAPL"))  # type: ignore[arg-type]

        # 5. Repeated call on unchanged file -> O(1) no-op, zero duplicate history
        self.assertEqual(self.store.import_legacy_matrix_json(matrix_path), 0)
        self.assertEqual(len(self.store.get_history("AAPL")), 1)
        self.assertEqual(len(self.store.get_history("NVDA")), 1)

        # 6. Live update to AAPL, then mid-test modification of matrix_path adding ORCL + stale AAPL
        self.store.save_study("AAPL", _make_study("AAPL", base_val=225.0), source="live")
        modified = {
            "AAPL": _make_study("AAPL", base_val=190.0),  # stale compared to live DB
            "ORCL": _make_study("ORCL", base_val=180.0),  # brand new mid-test ticker
        }
        time.sleep(0.01)
        with open(matrix_path, "w", encoding="utf-8") as f:
            json.dump(modified, f)

        imported = self.store.import_legacy_matrix_json(matrix_path)
        self.assertEqual(imported, 1)  # only ORCL inserted into studies
        self.assertEqual(self.store.get_study("AAPL")["valuations"]["Base"]["intrinsic_value"], 225.0)  # type: ignore[index]
        self.assertEqual(self.store.get_study("ORCL")["valuations"]["Base"]["intrinsic_value"], 180.0)  # type: ignore[index]
        self.assertEqual(len(self.store.get_history("AAPL")), 2)  # 1 import + 1 live, no extra import
        self.assertEqual(len(self.store.get_history("ORCL")), 1)  # 1 import row for new ticker

    def test_checkpoint_import_and_batch_state_crud_and_export(self) -> None:
        cp_path = os.path.join(self.tmpdir, "batch_checkpoint.json")
        self.assertEqual(self.store.import_legacy_checkpoint_json(cp_path), 0)

        with open(cp_path, "w", encoding="utf-8") as f:
            f.write("{broken")
        with self.assertLogs(storage.logger, level="WARNING"):
            self.assertEqual(self.store.import_legacy_checkpoint_json(cp_path), 0)

        payload = {
            "done": ["AAPL", "MSFT"],
            "skipped": {"JPM": "Financial firm"},
            "failed": {"SHW": "Timeout"},
        }
        with open(cp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f)

        self.assertEqual(self.store.import_legacy_checkpoint_json(cp_path), 4)
        self.assertEqual(self.store.import_legacy_checkpoint_json(cp_path), 0)
        self.assertEqual(self.store.get_batch_state(), payload)

        # Retry SHW -> done
        self.store.set_batch_status("SHW", "done", "")
        state = self.store.get_batch_state()
        self.assertEqual(state["done"], ["AAPL", "MSFT", "SHW"])
        self.assertEqual(state["failed"], {})
        self.assertEqual(state["skipped"], {"JPM": "Financial firm"})

        with self.assertRaises(ValueError):
            self.store.set_batch_status("SHW", "invalid_status")

        # Export matrix JSON atomically
        self.store.save_study("AAPL", _make_study("AAPL", base_val=215.0))
        export_path = os.path.join(self.tmpdir, "exported_matrix.json")
        self.store.export_matrix_json(export_path)
        self.assertTrue(os.path.exists(export_path))
        with open(export_path, "r", encoding="utf-8") as f:
            exported = json.load(f)
        self.assertEqual(list(exported.keys()), ["AAPL"])
        self.assertEqual(exported["AAPL"]["valuations"]["Base"]["intrinsic_value"], 215.0)
        leftovers = [n for n in os.listdir(self.tmpdir) if n.endswith(".tmp")]
        self.assertEqual(leftovers, [])

    def test_transient_lock_retry_recovers_and_bounded_failure(self) -> None:
        attempts = {"count": 0}

        def flaky_write(_conn: sqlite3.Connection) -> str:
            attempts["count"] += 1
            if attempts["count"] < 3:
                raise sqlite3.OperationalError("database is locked")
            return "ok"

        res = self.store._run_write(flaky_write)
        self.assertEqual(res, "ok")
        self.assertEqual(attempts["count"], 3)

        fast_fail_store = ValuationStore(self.db_path, max_retries=2, initial_backoff=0.001, max_backoff=0.002)
        try:
            def always_busy(_conn: sqlite3.Connection) -> None:
                raise sqlite3.OperationalError("database table is locked: busy")

            with self.assertRaises(sqlite3.OperationalError):
                fast_fail_store._run_write(always_busy)
        finally:
            fast_fail_store.close()

    def test_multithread_concurrent_writes_and_reads_zero_errors(self) -> None:
        errors: list[BaseException] = []
        writer_threads = 6
        writes_per_thread = 15

        def writer(tid: int) -> None:
            local_store = ValuationStore(self.db_path)
            try:
                for i in range(writes_per_thread):
                    t_own = f"THR{tid}_{i}"
                    local_store.save_study(t_own, _make_study(t_own, base_val=100.0 + i), source=f"t{tid}")
                    local_store.save_study("HOT", _make_study("HOT", base_val=200.0 + tid + i), source=f"t{tid}")
                    local_store.set_batch_status(t_own, "done")
            except BaseException as exc:
                errors.append(exc)
            finally:
                local_store.close()

        def reader() -> None:
            local_store = ValuationStore(self.db_path)
            try:
                for _ in range(30):
                    _ = local_store.list_screener_rows()
                    _ = local_store.get_history("HOT", limit=20)
                    _ = local_store.get_batch_state()
            except BaseException as exc:
                errors.append(exc)
            finally:
                local_store.close()

        threads = [threading.Thread(target=writer, args=(idx,)) for idx in range(writer_threads)]
        threads += [threading.Thread(target=reader) for _ in range(4)]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=30)

        self.assertEqual(errors, [])
        all_studies = self.store.get_all_studies()
        expected_tickers = {f"THR{tid}_{i}" for tid in range(writer_threads) for i in range(writes_per_thread)} | {"HOT"}
        self.assertEqual(set(all_studies.keys()), expected_tickers)
        self.assertEqual(len(self.store.get_history("HOT", limit=500)), writer_threads * writes_per_thread)
        self.assertEqual(len(self.store.get_batch_state()["done"]), writer_threads * writes_per_thread)

    def test_multiprocess_concurrent_writes_zero_errors(self) -> None:
        ctx = multiprocessing.get_context("spawn")
        num_procs = 4
        iters = 8
        procs = [
            ctx.Process(target=_mp_worker_save, args=(self.db_path, pid, iters))
            for pid in range(num_procs)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join(timeout=45)
            self.assertEqual(p.exitcode, 0, f"Worker process exited with {p.exitcode}")

        all_studies = self.store.get_all_studies()
        expected_own = {f"PROC{pid}_{i}" for pid in range(num_procs) for i in range(iters)}
        self.assertTrue(expected_own <= set(all_studies.keys()))
        self.assertIn("SHARED", all_studies)
        self.assertEqual(len(self.store.get_history("SHARED", limit=500)), num_procs * iters)
        self.assertEqual(len(self.store.get_batch_state()["done"]), num_procs * iters)

    def test_windows_temporary_directory_cleanup_after_close(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "cleanup_test.db")
            with ValuationStore(db) as store:
                store.save_study("CLEAN", _make_study("CLEAN"), source="live")
                store.set_batch_status("CLEAN", "done")
                _ = store.get_study("CLEAN")
                _ = store.get_history("CLEAN")
            # Leaving `with ValuationStore(db)` ran close() -> PRAGMA wal_checkpoint(TRUNCATE)
            self.assertTrue(os.path.exists(db))

            # Also verify short-lived connections don't leak handles even if close() wasn't called
            db2 = os.path.join(tmp, "unclosed_test.db")
            store2 = ValuationStore(db2)
            store2.save_study("SHORT", _make_study("SHORT"), source="live")
            _ = store2.get_all_studies()
        # No PermissionError raised on TemporaryDirectory.__exit__ on Windows!
        self.assertFalse(os.path.exists(tmp))


if __name__ == "__main__":
    unittest.main()
