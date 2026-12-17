"""'Who meets this rule today?' — latest values of every Backtest-Lab metric for every instrument.

Nightly, update_data.py computes the last two trading days' metric values (two days so that
"crosses above/below" can be evaluated) for every instrument and both benchmarks, at default
settings, and publishes them with the other precomputed files on the repo's `cache` branch.

(c) Dr Shantanu Samanta. For education only - not investment advice.
"""

from __future__ import annotations

from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd

from .analytics import compute_series_and_summary
from .backtest import METRICS, build_frame
from .rs_analytics import compute_relative_strength_series

SCAN_DEFAULTS = {"lookback_years": 3.0, "window_mode": "calendar", "peg_years": 3}
VAL_COLS = ["trade_date", "open", "high", "low", "close", "pe", "pb", "div_yield"]


def build_scan(items: Iterable[tuple[str, pd.DataFrame]], benchmarks: dict[str, pd.DataFrame], gsec: pd.DataFrame,
               peg_zwin: int, log: Callable[[str], None] = print) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    n = 0
    for name, idx in items:
        n += 1
        if idx is None or len(idx) < 60:
            continue
        try:
            ser = compute_series_and_summary(idx[[c for c in VAL_COLS if c in idx.columns]],
                                             SCAN_DEFAULTS["lookback_years"], SCAN_DEFAULTS["window_mode"], gsec)["series"]
            for bname, bdf in benchmarks.items():
                if name == bname:
                    continue
                rs = compute_relative_strength_series(idx, bdf, benchmark_name=bname, val_series=None)
                d = build_frame(ser, rs["series"], idx, bdf, peg_years=SCAN_DEFAULTS["peg_years"], peg_zwin=peg_zwin)
                if d.empty:
                    continue
                tail = d.tail(2)
                for tag, (dt, r) in zip(("t1", "t0") if len(tail) == 2 else ("t0",), tail.iterrows()):
                    rec = {"name": name, "benchmark": bname, "day": tag, "date": dt.strftime("%Y-%m-%d"),
                           "quadrant": r.get("quadrant", ""), "close": r.get("close")}
                    for k in METRICS:
                        v = r.get(k)
                        rec[k] = None if v is None or (isinstance(v, float) and not np.isfinite(v)) else round(float(v), 4)
                    rows.append(rec)
        except Exception as exc:  # one bad instrument must not stop the scan
            log(f"  ! scan {name}: {exc}")
        if n % 100 == 0:
            log(f"  scan {n} done")
    return pd.DataFrame(rows)


def evaluate_latest(scan: pd.DataFrame, benchmark: str, rules: list[tuple[str, str, float]], join: str,
                    quads: list[str] | None) -> pd.DataFrame:
    """Rows (one per instrument, today's values) where the rule holds today."""
    s = scan[scan["benchmark"] == benchmark]
    t0 = s[s["day"] == "t0"].set_index("name")
    t1 = s[s["day"] == "t1"].set_index("name").reindex(t0.index)
    masks = []
    for key, op, val in rules:
        if key not in t0.columns:
            continue
        x = pd.to_numeric(t0[key], errors="coerce")
        xp = pd.to_numeric(t1[key], errors="coerce")
        m = {"<": x < val, "≤": x <= val, ">": x > val, "≥": x >= val,
             "crosses below": (x < val) & (xp >= val), "crosses above": (x > val) & (xp <= val)}.get(op)
        if m is not None:
            masks.append(m.fillna(False))
    if masks:
        out = masks[0]
        for m in masks[1:]:
            out = (out & m) if join == "AND" else (out | m)
    else:
        out = pd.Series(True, index=t0.index)
    if quads:
        out = out & t0["quadrant"].isin(quads)
    return t0[out.fillna(False)]
