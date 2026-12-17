"""SQLite working store, rebuilt from the permanent CSV history kept in the GitHub repo.

Permanent store (committed to the repo, survives Streamlit Cloud reboots):
    data/history/catalog.csv                index list + whether full history was backfilled
    data/history/gsec_10y.csv               India 10Y G-Sec yield (FRED, monthly)
    data/history/daily/YYYY/YYYY-MM.csv.gz  one file per month: OHLC, P/E, P/B, div yield

Working store (local, rebuilt automatically, not committed):
    data/nifty_indices.db                   SQLite used by the app for fast queries

(c) Dr Shantanu Samanta. For education only - not investment advice.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from .nifty_client import IndexInfo

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEFAULT_DB_PATH = DATA_DIR / "nifty_indices.db"
HISTORY_DIR = DATA_DIR / "history"
DAILY_DIR = HISTORY_DIR / "daily"
CATALOG_CSV = HISTORY_DIR / "catalog.csv"
GSEC_CSV = HISTORY_DIR / "gsec_10y.csv"

DAILY_COLS = ["index_name", "trade_date", "open", "high", "low", "close", "pe", "pb", "div_yield"]


def _num(v: str | None) -> float | None:
    if v is None or v == "":
        return None
    try:
        return float(v)
    except ValueError:
        return None


def _fmt(v: Any) -> str:
    if v is None:
        return ""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return ""
    if f != f:  # NaN
        return ""
    return f"{f:.4f}".rstrip("0").rstrip(".")


def _file_sig(p: Path) -> str:
    st = p.stat()
    return f"{st.st_size}:{st.st_mtime_ns}"


def _file_hash(p: Path) -> str:
    return hashlib.sha1(p.read_bytes()).hexdigest()


def _history_files() -> list[Path]:
    files: list[Path] = []
    if CATALOG_CSV.exists():
        files.append(CATALOG_CSV)
    if GSEC_CSV.exists():
        files.append(GSEC_CSV)
    if DAILY_DIR.exists():
        files.extend(sorted(DAILY_DIR.glob("*/*.csv.gz")))
    return files


class IndexStorage:
    """Thread-safe SQLite store for index catalog, daily price/PE/PB series, and 10Y G-Sec yield."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
        self.sync_from_history()

    # ------------------------------------------------------------------ schema
    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS indices (
                    index_name TEXT PRIMARY KEY,
                    trading_name TEXT NOT NULL,
                    category TEXT NOT NULL,
                    last_synced_at TEXT,
                    data_start TEXT,
                    data_end TEXT,
                    row_count INTEGER DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS daily_data (
                    index_name TEXT NOT NULL,
                    trade_date TEXT NOT NULL,
                    open REAL,
                    high REAL,
                    low REAL,
                    close REAL,
                    pe REAL,
                    pb REAL,
                    div_yield REAL,
                    PRIMARY KEY (index_name, trade_date)
                );

                CREATE INDEX IF NOT EXISTS idx_daily_date ON daily_data (trade_date);

                CREATE TABLE IF NOT EXISTS gsec_yield (
                    obs_date TEXT PRIMARY KEY,
                    yield_pct REAL NOT NULL,
                    fetched_at TEXT
                );

                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    value TEXT
                );
                """
            )
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(indices)")}
            if "backfilled" not in cols:
                conn.execute("ALTER TABLE indices ADD COLUMN backfilled INTEGER DEFAULT 0")

    def _get_meta(self, conn: sqlite3.Connection, key: str) -> str | None:
        row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else None

    def _set_meta(self, conn: sqlite3.Connection, key: str, value: str) -> None:
        conn.execute(
            "INSERT INTO meta (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )

    # ------------------------------------------------- permanent history -> db
    def sync_from_history(self) -> bool:
        """Import any history file that is new or changed since the last import.

        Cheap when nothing changed (only file stats are compared). Returns True if data was imported.
        """
        files = _history_files()
        if not files:
            return False
        with self._connect() as conn:
            known = json.loads(self._get_meta(conn, "history_files") or "{}")
            changed: list[tuple[Path, str, str]] = []
            for p in files:
                rel = p.relative_to(HISTORY_DIR).as_posix()
                sig = _file_sig(p)
                prev = known.get(rel) or {}
                if prev.get("sig") == sig:
                    continue
                h = _file_hash(p)
                if prev.get("hash") == h:
                    known[rel] = {"sig": sig, "hash": h}
                    continue
                changed.append((p, rel, h))
            if not changed:
                self._set_meta(conn, "history_files", json.dumps(known))
                return False

            touched: set[str] = set()
            for p, rel, h in changed:
                if p == CATALOG_CSV:
                    self._import_catalog_csv(conn, p)
                elif p == GSEC_CSV:
                    self._import_gsec_csv(conn, p)
                else:
                    touched |= self._import_daily_file(conn, p)
                known[rel] = {"sig": _file_sig(p), "hash": h}
            self._refresh_stats(conn, touched or None)
            self._set_meta(conn, "history_files", json.dumps(known))
        return True

    def _import_catalog_csv(self, conn: sqlite3.Connection, p: Path) -> None:
        with open(p, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        conn.executemany(
            """
            INSERT INTO indices (index_name, trading_name, category, backfilled)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(index_name) DO UPDATE SET
                trading_name = excluded.trading_name,
                category = excluded.category,
                backfilled = MAX(indices.backfilled, excluded.backfilled)
            """,
            [(r["index_name"], r["trading_name"], r["category"], int(r.get("backfilled") or 0)) for r in rows],
        )

    def _import_gsec_csv(self, conn: sqlite3.Connection, p: Path) -> None:
        with open(p, newline="", encoding="utf-8") as fh:
            rows = [(r["obs_date"], _num(r["yield_pct"])) for r in csv.DictReader(fh)]
        now_iso = datetime.now(timezone.utc).isoformat()
        conn.executemany(
            "INSERT INTO gsec_yield (obs_date, yield_pct, fetched_at) VALUES (?, ?, ?) "
            "ON CONFLICT(obs_date) DO UPDATE SET yield_pct = excluded.yield_pct",
            [(d, y, now_iso) for d, y in rows if y is not None],
        )

    def _import_daily_file(self, conn: sqlite3.Connection, p: Path) -> set[str]:
        with gzip.open(p, "rt", newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        conn.executemany(
            """
            INSERT INTO daily_data (index_name, trade_date, open, high, low, close, pe, pb, div_yield)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(index_name, trade_date) DO UPDATE SET
                open = COALESCE(excluded.open, daily_data.open),
                high = COALESCE(excluded.high, daily_data.high),
                low = COALESCE(excluded.low, daily_data.low),
                close = COALESCE(excluded.close, daily_data.close),
                pe = COALESCE(excluded.pe, daily_data.pe),
                pb = COALESCE(excluded.pb, daily_data.pb),
                div_yield = COALESCE(excluded.div_yield, daily_data.div_yield)
            """,
            [
                (r["index_name"], r["trade_date"], _num(r["open"]), _num(r["high"]), _num(r["low"]),
                 _num(r["close"]), _num(r["pe"]), _num(r["pb"]), _num(r["div_yield"]))
                for r in rows
            ],
        )
        return {r["index_name"] for r in rows}

    def _refresh_stats(self, conn: sqlite3.Connection, names: Iterable[str] | None = None) -> None:
        sql = """
            UPDATE indices SET
                data_start = (SELECT MIN(trade_date) FROM daily_data d WHERE d.index_name = indices.index_name),
                data_end   = (SELECT MAX(trade_date) FROM daily_data d WHERE d.index_name = indices.index_name),
                row_count  = (SELECT COUNT(*)        FROM daily_data d WHERE d.index_name = indices.index_name)
        """
        if names is None:
            conn.execute(sql)
        else:
            conn.executemany(sql + " WHERE index_name = ?", [(n,) for n in names])

    # ------------------------------------------------- db -> permanent history
    def export_history(self, months: Iterable[str] | None = None) -> list[Path]:
        """Write monthly history files (all months if `months` is None) plus catalog and G-Sec.

        Files are written byte-for-byte deterministically, so unchanged months produce no git diff.
        Returns the paths that were actually changed.
        """
        HISTORY_DIR.mkdir(parents=True, exist_ok=True)
        changed: list[Path] = []
        with self._connect() as conn:
            if months is None:
                months = [r[0] for r in conn.execute(
                    "SELECT DISTINCT substr(trade_date, 1, 7) FROM daily_data ORDER BY 1")]
            for ym in sorted(set(months)):
                rows = conn.execute(
                    f"SELECT {', '.join(DAILY_COLS)} FROM daily_data "
                    "WHERE trade_date >= ? AND trade_date < ? ORDER BY index_name, trade_date",
                    (f"{ym}-01", f"{ym}-32"),
                ).fetchall()
                if not rows:
                    continue
                buf = io.StringIO()
                w = csv.writer(buf, lineterminator="\n")
                w.writerow(DAILY_COLS)
                for r in rows:
                    w.writerow([r["index_name"], r["trade_date"]] + [_fmt(r[c]) for c in DAILY_COLS[2:]])
                raw = io.BytesIO()
                with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, compresslevel=9) as gz:
                    gz.write(buf.getvalue().encode("utf-8"))
                out = DAILY_DIR / ym[:4] / f"{ym}.csv.gz"
                if self._write_if_changed(out, raw.getvalue()):
                    changed.append(out)

            buf = io.StringIO()
            w = csv.writer(buf, lineterminator="\n")
            w.writerow(["index_name", "trading_name", "category", "backfilled"])
            for r in conn.execute(
                "SELECT index_name, trading_name, category, backfilled FROM indices ORDER BY category, index_name"
            ):
                w.writerow([r["index_name"], r["trading_name"], r["category"], int(r["backfilled"] or 0)])
            if self._write_if_changed(CATALOG_CSV, buf.getvalue().encode("utf-8")):
                changed.append(CATALOG_CSV)

            buf = io.StringIO()
            w = csv.writer(buf, lineterminator="\n")
            w.writerow(["obs_date", "yield_pct"])
            for r in conn.execute("SELECT obs_date, yield_pct FROM gsec_yield ORDER BY obs_date"):
                w.writerow([r["obs_date"], _fmt(r["yield_pct"])])
            if self._write_if_changed(GSEC_CSV, buf.getvalue().encode("utf-8")):
                changed.append(GSEC_CSV)

            # Remember what we wrote so the next sync_from_history doesn't re-import it
            known = json.loads(self._get_meta(conn, "history_files") or "{}")
            for p in _history_files():
                known[p.relative_to(HISTORY_DIR).as_posix()] = {"sig": _file_sig(p), "hash": _file_hash(p)}
            self._set_meta(conn, "history_files", json.dumps(known))
        return changed

    @staticmethod
    def _write_if_changed(path: Path, data: bytes) -> bool:
        if path.exists() and path.read_bytes() == data:
            return False
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
        return True

    # ------------------------------------------------------------- catalog
    def upsert_catalog(self, catalog: list[IndexInfo]) -> None:
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO indices (index_name, trading_name, category)
                VALUES (?, ?, ?)
                ON CONFLICT(index_name) DO UPDATE SET
                    trading_name = excluded.trading_name,
                    category = excluded.category
                """,
                [(item.index_name, item.trading_name, item.category) for item in catalog],
            )

    def upsert_index_info(self, info: IndexInfo) -> None:
        self.upsert_catalog([info])

    def mark_backfilled(self, index_name: str) -> None:
        with self._connect() as conn:
            conn.execute("UPDATE indices SET backfilled = 1 WHERE index_name = ?", (index_name,))

    # ------------------------------------------------------------- daily data
    def save_daily_rows(self, index_name: str, rows: list[dict[str, Any]]) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            if rows:
                conn.executemany(
                    """
                    INSERT INTO daily_data (
                        index_name, trade_date, open, high, low, close, pe, pb, div_yield
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(index_name, trade_date) DO UPDATE SET
                        open = COALESCE(excluded.open, daily_data.open),
                        high = COALESCE(excluded.high, daily_data.high),
                        low = COALESCE(excluded.low, daily_data.low),
                        close = COALESCE(excluded.close, daily_data.close),
                        pe = COALESCE(excluded.pe, daily_data.pe),
                        pb = COALESCE(excluded.pb, daily_data.pb),
                        div_yield = COALESCE(excluded.div_yield, daily_data.div_yield)
                    """,
                    [
                        (
                            index_name,
                            r["trade_date"],
                            r.get("open"),
                            r.get("high"),
                            r.get("low"),
                            r.get("close"),
                            r.get("pe"),
                            r.get("pb"),
                            r.get("div_yield"),
                        )
                        for r in rows
                    ],
                )
            self._refresh_stats(conn, [index_name])
            conn.execute("UPDATE indices SET last_synced_at = ? WHERE index_name = ?", (now_iso, index_name))

    def get_catalog(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT index_name, trading_name, category, last_synced_at,
                       data_start, data_end, row_count, backfilled
                FROM indices
                ORDER BY category, index_name
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def get_index_meta(self, index_name: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT index_name, trading_name, category, last_synced_at,
                       data_start, data_end, row_count, backfilled
                FROM indices
                WHERE index_name = ?
                """,
                (index_name,),
            ).fetchone()
            return dict(row) if row else None

    def get_daily_df(self, index_name: str) -> pd.DataFrame:
        with self._connect() as conn:
            return pd.read_sql_query(
                """
                SELECT trade_date, open, high, low, close, pe, pb, div_yield
                FROM daily_data
                WHERE index_name = ?
                ORDER BY trade_date ASC
                """,
                conn,
                params=(index_name,),
            )

    def get_all_daily_df(self, since: str | None = None) -> pd.DataFrame:
        """All indices' daily rows, optionally only from `since` (ISO date) onwards."""
        with self._connect() as conn:
            return pd.read_sql_query(
                """
                SELECT index_name, trade_date, close, pe, pb, div_yield
                FROM daily_data
                WHERE trade_date >= ?
                ORDER BY index_name ASC, trade_date ASC
                """,
                conn,
                params=(since or "0000-00-00",),
            )

    # ------------------------------------------------------------- G-Sec
    def save_gsec_rows(self, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO gsec_yield (obs_date, yield_pct, fetched_at)
                VALUES (?, ?, ?)
                ON CONFLICT(obs_date) DO UPDATE SET
                    yield_pct = excluded.yield_pct,
                    fetched_at = excluded.fetched_at
                """,
                [(r["obs_date"], r["yield_pct"], now_iso) for r in rows],
            )

    def get_gsec_df(self) -> pd.DataFrame:
        with self._connect() as conn:
            return pd.read_sql_query(
                """
                SELECT obs_date, yield_pct, fetched_at
                FROM gsec_yield
                ORDER BY obs_date ASC
                """,
                conn,
            )
