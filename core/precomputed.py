"""Nightly precomputed outputs for the index app, published to the repo's `cache` branch.

scan_latest.csv.gz: latest two days of every Backtest-Lab metric for every index (both benchmarks),
used by "Who meets this rule today?". Not committed to main (it changes completely every night).

(c) Dr Shantanu Samanta. For education only - not investment advice.
"""

from __future__ import annotations

import gzip
import io
import os
from pathlib import Path

import pandas as pd

from .scan import build_scan
from .storage import DATA_DIR, IndexStorage

CACHE_DIR = DATA_DIR / "cache"
SCAN_FILE = CACHE_DIR / "scan_latest.csv.gz"
CACHE_URL = os.environ.get("PRECOMPUTED_URL",
                           "https://raw.githubusercontent.com/drshantanusamanta-cell/nifty-peg-z/cache")
PEG_ZWIN = 10


def _fetch(path: Path) -> bool:
    try:
        import requests

        r = requests.get(f"{CACHE_URL}/{path.name}", timeout=20)
        if r.status_code != 200 or not r.content:
            return False
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(r.content)
        return True
    except Exception:
        return False


def write_scan(st: IndexStorage, log=print) -> int:
    cat = st.get_catalog()
    bm = {b: st.get_daily_df(b) for b in ("NIFTY 500", "NIFTY 50")}
    items = ((m["index_name"], st.get_daily_df(m["index_name"])) for m in cat)
    df = build_scan(items, bm, st.get_gsec_df(), peg_zwin=PEG_ZWIN, log=log)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    raw = io.BytesIO()
    with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
        gz.write(df.to_csv(index=False).encode("utf-8"))
    SCAN_FILE.write_bytes(raw.getvalue())
    return len(df)


def read_scan() -> pd.DataFrame | None:
    """Freshest snapshot: download from the cache branch, fall back to a local copy."""
    if not _fetch(SCAN_FILE) and not SCAN_FILE.exists():
        return None
    try:
        df = pd.read_csv(SCAN_FILE, compression="gzip")
        return df if not df.empty else None
    except (OSError, ValueError):
        return None
