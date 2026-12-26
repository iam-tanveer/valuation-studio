"""
Pure-stdlib atomic SQLite persistence and historical valuation tracking (R3.2).

Provides `ValuationStore` backed by Python's built-in `sqlite3` in WAL mode with
short-lived per-operation connections, `BEGIN IMMEDIATE` write transactions,
bounded exponential backoff on transient SQLite lock/busy errors, idempotent
legacy JSON auto-import, and Windows-safe `close()` WAL checkpointing.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import logging
import math
import os
import sqlite3
import tempfile
import threading
import time
from typing import Any, Callable, Iterator, TypeVar

logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DB_FILE = os.path.join(BASE_DIR, "valuation_studio.db")

_VALID_BATCH_STATUSES = ("done", "skipped", "failed")
_T = TypeVar("_T")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalize_ticker(ticker: Any) -> str:
    return str(ticker or "").strip().upper()


def _safe_float(value: Any, default: float | None = None) -> float | None:
    if value is None or isinstance(value, bool):
        return default
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(num):
        return default
    return num


def _is_transient_lock_error(exc: sqlite3.OperationalError) -> bool:
    msg = str(exc).lower()
    return "locked" in msg or "busy" in msg


def _compact_study_copy(ticker: str, study_dict: dict[str, Any]) -> dict[str, Any]:
    """Return a shallow-copied study dict stripped of `sensitivity` with normalized ticker."""
    compact = dict(study_dict)
    compact.pop("sensitivity", None)
    compact["ticker"] = ticker
    return compact


def _extract_study_fields(ticker: str, study_dict: dict[str, Any]) -> dict[str, Any]:
    """Extract normalized relational columns from a ValuationStudy dictionary."""
    vals = study_dict.get("valuations")
    if not isinstance(vals, dict):
        vals = {}
    base = vals.get("Base")
    if not isinstance(base, dict):
        base = {}
    bear = vals.get("Bear")
    if not isinstance(bear, dict):
        bear = {}
    bull = vals.get("Bull")
    if not isinstance(bull, dict):
        bull = {}
    narr = study_dict.get("narrative")
    if not isinstance(narr, dict):
        narr = {}

    has_adv = base.get("has_sustainable_advantage")
    if has_adv is None:
        has_adv = narr.get("has_sustainable_advantage")
    if isinstance(has_adv, bool):
        has_adv_int: int | None = 1 if has_adv else 0
    else:
        has_adv_int = None

    raw_upside = base["upside_downside"] if "upside_downside" in base else 0.0
    upside = _safe_float(raw_upside, default=None)

    raw_signposts = narr.get("signposts")
    if isinstance(raw_signposts, (list, tuple)):
        signposts_list = [str(item) for item in raw_signposts]
    else:
        signposts_list = []

    raw_mc = study_dict.get("monte_carlo")
    monte_carlo_json = json.dumps(raw_mc) if isinstance(raw_mc, dict) else None

    compact = _compact_study_copy(ticker, study_dict)
    study_json = json.dumps(compact)

    return {
        "ticker": ticker,
        "name": str(study_dict.get("name") or ticker),
        "industry": str(study_dict.get("industry") or ""),
        "as_of": str(study_dict["as_of"]) if study_dict.get("as_of") is not None else None,
        "market_price": _safe_float(study_dict.get("market_price"), default=0.0) or 0.0,
        "bear_value": _safe_float(bear.get("intrinsic_value"), default=0.0) or 0.0,
        "base_value": _safe_float(base.get("intrinsic_value"), default=0.0) or 0.0,
        "bull_value": _safe_float(bull.get("intrinsic_value"), default=0.0) or 0.0,
        "upside": upside,
        "assigned_growth": _safe_float(base.get("assigned_growth"), default=0.0) or 0.0,
        "assigned_margin": _safe_float(base.get("assigned_margin"), default=0.0) or 0.0,
        "assigned_sales_to_cap": _safe_float(base.get("assigned_sales_to_cap"), default=0.0) or 0.0,
        "wacc": _safe_float(base.get("wacc"), default=None),
        "market_implied_growth": _safe_float(study_dict.get("market_implied_growth"), default=None),
        "has_sustainable_advantage": has_adv_int,
        "lifecycle": str(narr.get("lifecycle") or ""),
        "moat_class": str(narr.get("moat_class") or ""),
        "has_full_table": 1 if bool(base.get("projection")) else 0,
        "signposts_json": json.dumps(signposts_list),
        "monte_carlo_json": monte_carlo_json,
        "study_json": study_json,
    }


class ValuationStore:
    """Thread-safe and multi-process-safe SQLite store for studies, history, and batch state."""

    def __init__(
        self,
        db_path: str | None = None,
        *,
        max_retries: int = 8,
        initial_backoff: float = 0.01,
        max_backoff: float = 0.5,
    ) -> None:
        resolved = os.path.abspath(db_path or DEFAULT_DB_FILE)
        parent = os.path.dirname(resolved)
        if parent:
            os.makedirs(parent, exist_ok=True)
        self.db_path = resolved
        self._max_retries = max(0, int(max_retries))
        self._initial_backoff = max(0.001, float(initial_backoff))
        self._max_backoff = max(self._initial_backoff, float(max_backoff))
        self._lock = threading.RLock()
        self._init_schema()

    def __enter__(self) -> "ValuationStore":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _connect_raw(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=30000;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect_raw()
        try:
            yield conn
        finally:
            conn.close()

    def _run_with_retry(self, fn: Callable[[], _T]) -> _T:
        delay = self._initial_backoff
        for attempt in range(self._max_retries + 1):
            try:
                return fn()
            except sqlite3.OperationalError as exc:
                if not _is_transient_lock_error(exc) or attempt >= self._max_retries:
                    raise
                time.sleep(min(delay, self._max_backoff))
                delay = min(delay * 2.0, self._max_backoff)
        raise RuntimeError("Unreachable retry exhaustion")

    def _run_write(self, fn: Callable[[sqlite3.Connection], _T]) -> _T:
        def _execute() -> _T:
            with self._lock:
                with self._connection() as conn:
                    conn.execute("BEGIN IMMEDIATE;")
                    try:
                        result = fn(conn)
                        conn.execute("COMMIT;")
                        return result
                    except Exception:
                        try:
                            conn.execute("ROLLBACK;")
                        except sqlite3.Error:
                            pass
                        raise

        return self._run_with_retry(_execute)

    def _run_read(self, fn: Callable[[sqlite3.Connection], _T]) -> _T:
        def _execute() -> _T:
            with self._connection() as conn:
                return fn(conn)

        return self._run_with_retry(_execute)

    def _init_schema(self) -> None:
        def _create() -> None:
            with self._lock:
                with self._connection() as conn:
                    conn.execute("PRAGMA journal_mode=WAL;")
                    conn.execute("BEGIN IMMEDIATE;")
                    try:
                        conn.execute(
                            """
                            CREATE TABLE IF NOT EXISTS studies (
                                ticker TEXT PRIMARY KEY,
                                name TEXT,
                                industry TEXT,
                                as_of TEXT,
                                market_price REAL,
                                bear_value REAL,
                                base_value REAL,
                                bull_value REAL,
                                upside REAL,
                                assigned_growth REAL,
                                assigned_margin REAL,
                                assigned_sales_to_cap REAL,
                                wacc REAL,
                                market_implied_growth REAL,
                                has_sustainable_advantage INTEGER,
                                lifecycle TEXT,
                                moat_class TEXT,
                                has_full_table INTEGER NOT NULL DEFAULT 0,
                                study_json TEXT NOT NULL,
                                updated_at TEXT NOT NULL
                            );
                            """
                        )
                        conn.execute(
                            """
                            CREATE TABLE IF NOT EXISTS valuation_history (
                                id INTEGER PRIMARY KEY AUTOINCREMENT,
                                ticker TEXT NOT NULL,
                                recorded_at TEXT NOT NULL,
                                as_of TEXT,
                                source TEXT NOT NULL,
                                market_price REAL,
                                bear_value REAL,
                                base_value REAL,
                                bull_value REAL,
                                upside_downside REAL,
                                market_implied_growth REAL,
                                assigned_growth REAL,
                                assigned_margin REAL,
                                wacc REAL,
                                signposts_json TEXT,
                                monte_carlo_json TEXT,
                                study_json TEXT
                            );
                            """
                        )
                        conn.execute(
                            """
                            CREATE INDEX IF NOT EXISTS idx_history_ticker_time
                                ON valuation_history(ticker, recorded_at DESC, id DESC);
                            """
                        )
                        conn.execute(
                            """
                            CREATE TABLE IF NOT EXISTS batch_state (
                                ticker TEXT PRIMARY KEY,
                                status TEXT NOT NULL CHECK(status IN ('done', 'skipped', 'failed')),
                                detail TEXT,
                                updated_at TEXT NOT NULL
                            );
                            """
                        )
                        conn.execute(
                            """
                            CREATE TABLE IF NOT EXISTS meta (
                                key TEXT PRIMARY KEY,
                                value TEXT NOT NULL
                            );
                            """
                        )
                        conn.execute("COMMIT;")
                    except Exception:
                        try:
                            conn.execute("ROLLBACK;")
                        except sqlite3.Error:
                            pass
                        raise

        self._run_with_retry(_create)

    def close(self) -> None:
        """Checkpoint and truncate WAL files so Windows temp directory cleanup succeeds."""
        if not os.path.exists(self.db_path):
            return
        with self._lock:
            try:
                with self._connection() as conn:
                    conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            except sqlite3.Error as exc:
                logger.debug("WAL checkpoint during close skipped: %s", exc)

    def _insert_history_row(
        self,
        conn: sqlite3.Connection,
        fields: dict[str, Any],
        *,
        source: str,
        recorded_at: str,
    ) -> None:
        conn.execute(
            """
            INSERT INTO valuation_history (
                ticker, recorded_at, as_of, source,
                market_price, bear_value, base_value, bull_value,
                upside_downside, market_implied_growth,
                assigned_growth, assigned_margin, wacc,
                signposts_json, monte_carlo_json, study_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                fields["ticker"],
                recorded_at,
                fields["as_of"],
                source,
                fields["market_price"],
                fields["bear_value"],
                fields["base_value"],
                fields["bull_value"],
                fields["upside"],
                fields["market_implied_growth"],
                fields["assigned_growth"],
                fields["assigned_margin"],
                fields["wacc"],
                fields["signposts_json"],
                fields["monte_carlo_json"],
                fields["study_json"],
            ),
        )

    def save_study(
        self,
        ticker: str,
        study_dict: dict[str, Any],
        *,
        source: str = "live",
        record_history: bool = True,
        save_live: bool = True,
    ) -> None:
        """
        Persist a ValuationStudy dict atomically.

        - Strips `sensitivity` from stored JSON while preserving `monte_carlo` and `narrative.signposts`.
        - When `save_live=True`, upserts the live `studies` table. Set `save_live=False` for
          historical `as_of` runs that should only append to `valuation_history` without
          overwriting live `studies`.
        - When `record_history=True`, appends a snapshot to `valuation_history`.
        """
        norm_ticker = _normalize_ticker(ticker)
        if not norm_ticker:
            raise ValueError("ticker must be non-empty")
        if not isinstance(study_dict, dict):
            raise TypeError("study_dict must be a dict")

        fields = _extract_study_fields(norm_ticker, study_dict)
        now = _utc_now_iso()

        def _tx(conn: sqlite3.Connection) -> None:
            if save_live:
                conn.execute(
                    """
                    INSERT INTO studies (
                        ticker, name, industry, as_of,
                        market_price, bear_value, base_value, bull_value, upside,
                        assigned_growth, assigned_margin, assigned_sales_to_cap, wacc,
                        market_implied_growth, has_sustainable_advantage,
                        lifecycle, moat_class, has_full_table, study_json, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(ticker) DO UPDATE SET
                        name = excluded.name,
                        industry = excluded.industry,
                        as_of = excluded.as_of,
                        market_price = excluded.market_price,
                        bear_value = excluded.bear_value,
                        base_value = excluded.base_value,
                        bull_value = excluded.bull_value,
                        upside = excluded.upside,
                        assigned_growth = excluded.assigned_growth,
                        assigned_margin = excluded.assigned_margin,
                        assigned_sales_to_cap = excluded.assigned_sales_to_cap,
                        wacc = excluded.wacc,
                        market_implied_growth = excluded.market_implied_growth,
                        has_sustainable_advantage = excluded.has_sustainable_advantage,
                        lifecycle = excluded.lifecycle,
                        moat_class = excluded.moat_class,
                        has_full_table = excluded.has_full_table,
                        study_json = excluded.study_json,
                        updated_at = excluded.updated_at;
                    """,
                    (
                        fields["ticker"],
                        fields["name"],
                        fields["industry"],
                        fields["as_of"],
                        fields["market_price"],
                        fields["bear_value"],
                        fields["base_value"],
                        fields["bull_value"],
                        fields["upside"],
                        fields["assigned_growth"],
                        fields["assigned_margin"],
                        fields["assigned_sales_to_cap"],
                        fields["wacc"],
                        fields["market_implied_growth"],
                        fields["has_sustainable_advantage"],
                        fields["lifecycle"],
                        fields["moat_class"],
                        fields["has_full_table"],
                        fields["study_json"],
                        now,
                    ),
                )
            if record_history:
                self._insert_history_row(conn, fields, source=str(source or "live"), recorded_at=now)

        self._run_write(_tx)

    def get_study(self, ticker: str) -> dict[str, Any] | None:
        """Return the stored study dictionary for `ticker`, or None if absent."""
        norm_ticker = _normalize_ticker(ticker)
        if not norm_ticker:
            return None

        def _query(conn: sqlite3.Connection) -> dict[str, Any] | None:
            row = conn.execute(
                "SELECT study_json FROM studies WHERE ticker = ?;",
                (norm_ticker,),
            ).fetchone()
            if row is None:
                return None
            return json.loads(row["study_json"])

        return self._run_read(_query)

    def list_screener_rows(self) -> list[dict[str, Any]]:
        """
        Return screener summary rows matching `app.py` `load_overview_data()` shape,
        sorted by `upside` descending (treating None as -999).
        """
        def _query(conn: sqlite3.Connection) -> list[dict[str, Any]]:
            rows = conn.execute(
                """
                SELECT
                    ticker, name, industry,
                    market_price, bear_value, base_value, bull_value, upside,
                    assigned_growth, assigned_margin, assigned_sales_to_cap, wacc,
                    lifecycle, moat_class, has_sustainable_advantage, has_full_table
                FROM studies;
                """
            ).fetchall()
            out: list[dict[str, Any]] = []
            for row in rows:
                adv_raw = row["has_sustainable_advantage"]
                has_adv: bool | None = None if adv_raw is None else bool(adv_raw)
                out.append(
                    {
                        "ticker": row["ticker"],
                        "name": row["name"] or row["ticker"],
                        "industry": row["industry"] or "Unmapped",
                        "market_price": row["market_price"] if row["market_price"] is not None else 0.0,
                        "bear_value": row["bear_value"] if row["bear_value"] is not None else 0.0,
                        "base_value": row["base_value"] if row["base_value"] is not None else 0.0,
                        "bull_value": row["bull_value"] if row["bull_value"] is not None else 0.0,
                        "upside": row["upside"],
                        "growth": row["assigned_growth"] if row["assigned_growth"] is not None else 0.0,
                        "margin": row["assigned_margin"] if row["assigned_margin"] is not None else 0.0,
                        "sales_to_cap": (
                            row["assigned_sales_to_cap"] if row["assigned_sales_to_cap"] is not None else 0.0
                        ),
                        "wacc": row["wacc"],
                        "lifecycle": row["lifecycle"] or "",
                        "moat": row["moat_class"] or "",
                        "has_sustainable_advantage": has_adv,
                        "has_full_table": bool(row["has_full_table"]),
                    }
                )
            out.sort(key=lambda r: (r["upside"] if r["upside"] is not None else -999.0), reverse=True)
            return out

        return self._run_read(_query)

    def get_all_studies(self) -> dict[str, dict[str, Any]]:
        """Return `{ticker: study_dict}` for all live studies."""
        def _query(conn: sqlite3.Connection) -> dict[str, dict[str, Any]]:
            rows = conn.execute(
                "SELECT ticker, study_json FROM studies ORDER BY ticker ASC;"
            ).fetchall()
            return {row["ticker"]: json.loads(row["study_json"]) for row in rows}

        return self._run_read(_query)

    def get_history(self, ticker: str, limit: int = 50) -> list[dict[str, Any]]:
        """
        Return historical valuation snapshots for `ticker` ordered newest-first
        (`ORDER BY recorded_at DESC, id DESC`), with decoded `signposts` and `monte_carlo`.
        """
        norm_ticker = _normalize_ticker(ticker)
        if not norm_ticker or limit <= 0:
            return []

        def _query(conn: sqlite3.Connection) -> list[dict[str, Any]]:
            rows = conn.execute(
                """
                SELECT
                    id, ticker, recorded_at, as_of, source,
                    market_price, bear_value, base_value, bull_value,
                    upside_downside, market_implied_growth,
                    assigned_growth, assigned_margin, wacc,
                    signposts_json, monte_carlo_json
                FROM valuation_history
                WHERE ticker = ?
                ORDER BY recorded_at DESC, id DESC
                LIMIT ?;
                """,
                (norm_ticker, int(limit)),
            ).fetchall()
            out: list[dict[str, Any]] = []
            for row in rows:
                signposts: list[str] = []
                if row["signposts_json"]:
                    try:
                        decoded_sp = json.loads(row["signposts_json"])
                        if isinstance(decoded_sp, list):
                            signposts = [str(s) for s in decoded_sp]
                    except json.JSONDecodeError:
                        signposts = []

                monte_carlo: dict[str, Any] | None = None
                if row["monte_carlo_json"]:
                    try:
                        decoded_mc = json.loads(row["monte_carlo_json"])
                        if isinstance(decoded_mc, dict):
                            monte_carlo = decoded_mc
                    except json.JSONDecodeError:
                        monte_carlo = None

                out.append(
                    {
                        "id": row["id"],
                        "ticker": row["ticker"],
                        "recorded_at": row["recorded_at"],
                        "as_of": row["as_of"],
                        "source": row["source"],
                        "market_price": row["market_price"],
                        "bear_value": row["bear_value"],
                        "base_value": row["base_value"],
                        "bull_value": row["bull_value"],
                        "upside_downside": row["upside_downside"],
                        "market_implied_growth": row["market_implied_growth"],
                        "assigned_growth": row["assigned_growth"],
                        "assigned_margin": row["assigned_margin"],
                        "wacc": row["wacc"],
                        "signposts": signposts,
                        "monte_carlo": monte_carlo,
                    }
                )
            return out

        return self._run_read(_query)

    def _get_meta(self, conn: sqlite3.Connection, key: str) -> str | None:
        row = conn.execute("SELECT value FROM meta WHERE key = ?;", (key,)).fetchone()
        return row["value"] if row is not None else None

    def _set_meta(self, conn: sqlite3.Connection, key: str, value: str) -> None:
        conn.execute(
            """
            INSERT INTO meta (key, value) VALUES (?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value;
            """,
            (key, value),
        )

    def import_legacy_matrix_json(self, matrix_path: str) -> int:
        """
        Idempotently auto-import a legacy `valuation_results_matrix.json` file.

        Tracks `(abspath, mtime_ns, size)` in `meta['matrix_import_sig']` so repeated
        calls on an unchanged file are an O(1) stat + meta check. Uses `INSERT OR IGNORE`
        into `studies` and inserts at most one `'import'` `valuation_history` row only
        when the ticker has 0 history rows. Safe on missing, empty, or corrupt JSON.
        """
        if not matrix_path or not os.path.exists(matrix_path):
            return 0
        try:
            st = os.stat(matrix_path)
        except OSError as exc:
            logger.warning("Unable to stat legacy matrix file %s: %s", matrix_path, exc)
            return 0

        sig = f"{os.path.abspath(matrix_path)}|{st.st_mtime_ns}|{st.st_size}"
        existing_sig = self._run_read(lambda conn: self._get_meta(conn, "matrix_import_sig"))
        if existing_sig == sig:
            return 0

        try:
            with open(matrix_path, "r", encoding="utf-8") as f:
                raw_text = f.read()
        except OSError as exc:
            logger.warning("Unable to read legacy matrix file %s: %s", matrix_path, exc)
            return 0

        if not raw_text.strip():
            logger.warning("Legacy matrix file %s is empty; skipping import.", matrix_path)
            return 0

        try:
            data = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            logger.warning("Legacy matrix file %s is corrupt JSON (%s); skipping import.", matrix_path, exc)
            return 0

        if not isinstance(data, dict):
            logger.warning("Legacy matrix file %s root is not a JSON object; skipping import.", matrix_path)
            return 0

        now = _utc_now_iso()

        def _tx(conn: sqlite3.Connection) -> int:
            if self._get_meta(conn, "matrix_import_sig") == sig:
                return 0
            imported_count = 0
            for raw_ticker, study_dict in data.items():
                norm_ticker = _normalize_ticker(raw_ticker)
                if not norm_ticker or not isinstance(study_dict, dict):
                    continue
                fields = _extract_study_fields(norm_ticker, study_dict)
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO studies (
                        ticker, name, industry, as_of,
                        market_price, bear_value, base_value, bull_value, upside,
                        assigned_growth, assigned_margin, assigned_sales_to_cap, wacc,
                        market_implied_growth, has_sustainable_advantage,
                        lifecycle, moat_class, has_full_table, study_json, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        fields["ticker"],
                        fields["name"],
                        fields["industry"],
                        fields["as_of"],
                        fields["market_price"],
                        fields["bear_value"],
                        fields["base_value"],
                        fields["bull_value"],
                        fields["upside"],
                        fields["assigned_growth"],
                        fields["assigned_margin"],
                        fields["assigned_sales_to_cap"],
                        fields["wacc"],
                        fields["market_implied_growth"],
                        fields["has_sustainable_advantage"],
                        fields["lifecycle"],
                        fields["moat_class"],
                        fields["has_full_table"],
                        fields["study_json"],
                        now,
                    ),
                )
                if cur.rowcount > 0:
                    imported_count += 1

                has_hist = conn.execute(
                    "SELECT 1 FROM valuation_history WHERE ticker = ? LIMIT 1;",
                    (norm_ticker,),
                ).fetchone()
                if has_hist is None:
                    self._insert_history_row(conn, fields, source="import", recorded_at=now)

            self._set_meta(conn, "matrix_import_sig", sig)
            return imported_count

        return self._run_write(_tx)

    def import_legacy_checkpoint_json(self, checkpoint_path: str) -> int:
        """
        Idempotently auto-import a legacy `batch_checkpoint.json` file into `batch_state`
        using `INSERT OR IGNORE`. Safe on missing, empty, or corrupt JSON.
        """
        if not checkpoint_path or not os.path.exists(checkpoint_path):
            return 0
        try:
            st = os.stat(checkpoint_path)
        except OSError as exc:
            logger.warning("Unable to stat legacy checkpoint file %s: %s", checkpoint_path, exc)
            return 0

        sig = f"{os.path.abspath(checkpoint_path)}|{st.st_mtime_ns}|{st.st_size}"
        existing_sig = self._run_read(lambda conn: self._get_meta(conn, "checkpoint_import_sig"))
        if existing_sig == sig:
            return 0

        try:
            with open(checkpoint_path, "r", encoding="utf-8") as f:
                raw_text = f.read()
        except OSError as exc:
            logger.warning("Unable to read legacy checkpoint file %s: %s", checkpoint_path, exc)
            return 0

        if not raw_text.strip():
            logger.warning("Legacy checkpoint file %s is empty; skipping import.", checkpoint_path)
            return 0

        try:
            data = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            logger.warning("Legacy checkpoint file %s is corrupt JSON (%s); skipping import.", checkpoint_path, exc)
            return 0

        if not isinstance(data, dict):
            logger.warning("Legacy checkpoint file %s root is not a JSON object; skipping import.", checkpoint_path)
            return 0

        now = _utc_now_iso()

        def _tx(conn: sqlite3.Connection) -> int:
            if self._get_meta(conn, "checkpoint_import_sig") == sig:
                return 0
            inserted = 0

            done_list = data.get("done")
            if isinstance(done_list, list):
                for raw_t in done_list:
                    norm_t = _normalize_ticker(raw_t)
                    if not norm_t:
                        continue
                    cur = conn.execute(
                        """
                        INSERT OR IGNORE INTO batch_state (ticker, status, detail, updated_at)
                        VALUES (?, 'done', '', ?);
                        """,
                        (norm_t, now),
                    )
                    inserted += cur.rowcount

            for status_key in ("skipped", "failed"):
                mapping = data.get(status_key)
                if isinstance(mapping, dict):
                    for raw_t, detail in mapping.items():
                        norm_t = _normalize_ticker(raw_t)
                        if not norm_t:
                            continue
                        cur = conn.execute(
                            """
                            INSERT OR IGNORE INTO batch_state (ticker, status, detail, updated_at)
                            VALUES (?, ?, ?, ?);
                            """,
                            (norm_t, status_key, str(detail or ""), now),
                        )
                        inserted += cur.rowcount

            self._set_meta(conn, "checkpoint_import_sig", sig)
            return inserted

        return self._run_write(_tx)

    def get_batch_state(self) -> dict[str, Any]:
        """Return batch checkpoint state in legacy format: `{'done': [...], 'skipped': {...}, 'failed': {...}}`."""
        def _query(conn: sqlite3.Connection) -> dict[str, Any]:
            rows = conn.execute(
                "SELECT ticker, status, detail FROM batch_state ORDER BY ticker ASC;"
            ).fetchall()
            done: list[str] = []
            skipped: dict[str, str] = {}
            failed: dict[str, str] = {}
            for row in rows:
                t = row["ticker"]
                status = row["status"]
                detail = row["detail"] or ""
                if status == "done":
                    done.append(t)
                elif status == "skipped":
                    skipped[t] = detail
                elif status == "failed":
                    failed[t] = detail
            return {"done": done, "skipped": skipped, "failed": failed}

        return self._run_read(_query)

    def set_batch_status(self, ticker: str, status: str, detail: str = "") -> None:
        """Atomically upsert batch processing status for `ticker`."""
        norm_ticker = _normalize_ticker(ticker)
        if not norm_ticker:
            raise ValueError("ticker must be non-empty")
        if status not in _VALID_BATCH_STATUSES:
            raise ValueError(f"status must be one of {_VALID_BATCH_STATUSES}, got {status!r}")

        now = _utc_now_iso()

        def _tx(conn: sqlite3.Connection) -> None:
            conn.execute(
                """
                INSERT INTO batch_state (ticker, status, detail, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(ticker) DO UPDATE SET
                    status = excluded.status,
                    detail = excluded.detail,
                    updated_at = excluded.updated_at;
                """,
                (norm_ticker, status, str(detail or ""), now),
            )

        self._run_write(_tx)

    def clear_batch_state(self, *, skip_checkpoint_path: str | None = None) -> None:
        """Atomically clear `batch_state` (for `--fresh` runs) and optionally mark a legacy checkpoint as superseded."""
        sig = None
        if skip_checkpoint_path and os.path.exists(skip_checkpoint_path):
            try:
                st = os.stat(skip_checkpoint_path)
                sig = f"{os.path.abspath(skip_checkpoint_path)}|{st.st_mtime_ns}|{st.st_size}"
            except OSError:
                sig = None

        def _tx(conn: sqlite3.Connection) -> None:
            conn.execute("DELETE FROM batch_state;")
            if sig is not None:
                self._set_meta(conn, "checkpoint_import_sig", sig)

        self._run_write(_tx)

    def export_matrix_json(self, output_path: str) -> None:
        """Atomically export all stored live studies to `valuation_results_matrix.json` format."""
        studies = self.get_all_studies()
        abs_out = os.path.abspath(output_path)
        parent = os.path.dirname(abs_out)
        if parent:
            os.makedirs(parent, exist_ok=True)

        fd, tmp_path = tempfile.mkstemp(
            prefix=".matrix_export_",
            suffix=".tmp",
            dir=parent or ".",
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(studies, f, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, abs_out)
        except Exception:
            try:
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)
            except OSError:
                pass
            raise


__all__ = ["DEFAULT_DB_FILE", "ValuationStore"]
