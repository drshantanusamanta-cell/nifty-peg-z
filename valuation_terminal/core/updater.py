"""Fetch-once-then-incremental updater for NiftyIndices history.

- First time an index is seen: fetch its full history from FULL_HISTORY_START (one time only),
  then mark it `backfilled`.
- Every later run: fetch only from a few days before the last stored date up to today.

(c) Dr Shantanu Samanta. For education only - not investment advice.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

from .nifty_client import NiftyIndicesClient
from .storage import IndexStorage

FULL_HISTORY_START = date(1995, 1, 1)  # earliest NiftyIndices data (P/E, P/B start ~1997-99)
OVERLAP_DAYS = 10  # re-fetch a few recent days to pick up late P/E/P/B revisions


def update_index(
    client: NiftyIndicesClient,
    storage: IndexStorage,
    meta: dict[str, Any],
    force_full: bool = False,
) -> dict[str, Any]:
    """Update one index. Returns {'index_name', 'mode', 'rows', 'months'}."""
    today = date.today()
    name = meta["index_name"]
    needs_full = force_full or not meta.get("backfilled") or not (meta.get("row_count") or 0)

    if needs_full:
        start = FULL_HISTORY_START
        mode = "full"
    else:
        last = date.fromisoformat(meta["data_end"])
        start = last - timedelta(days=OVERLAP_DAYS)
        mode = "incremental"

    rows = client.fetch_index_history(
        index_name=name,
        trading_name=meta.get("trading_name"),
        start_date=start,
        end_date=today,
    )
    storage.save_daily_rows(name, rows)
    if needs_full:
        storage.mark_backfilled(name)
    months = {r["trade_date"][:7] for r in rows}
    return {"index_name": name, "mode": mode, "rows": len(rows), "months": months}


def update_gsec(client: NiftyIndicesClient, storage: IndexStorage) -> int:
    rows = client.fetch_india_10y_gsec()
    storage.save_gsec_rows(rows)
    return len(rows)
