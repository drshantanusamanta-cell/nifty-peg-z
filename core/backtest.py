"""Backtest Lab: custom entry rules on valuation + momentum metrics, forward-return statistics.

Builds one daily frame per instrument with every metric the app shows, evaluates a user rule
(conditions joined by AND / OR, optional RRG-quadrant filter), takes "fresh" entries with a
cool-down, and measures forward returns at 1M/3M/6M/1Y/3Y/5Y, absolute and vs the benchmark.

(c) Dr Shantanu Samanta. For education only - not investment advice.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .peg_cagr import build_peg

# key -> (label, group). Groups only organise the picker.
METRICS: dict[str, tuple[str, str]] = {
    # valuation (levels)
    "pe": ("P/E", "Valuation"),
    "pb": ("P/B", "Valuation"),
    "peg": ("PEG (YoY growth)", "Valuation"),
    "peg_cagr": ("PEG (N-yr EPS CAGR)", "Valuation"),
    "pbg": ("P/B-to-growth", "Valuation"),
    "div_yield": ("Dividend yield %", "Valuation"),
    "ey": ("Earnings yield %", "Valuation"),
    "bond_equity_gap": ("Bond-equity gap (pp)", "Valuation"),
    # valuation Z-scores
    "pe_z": ("P/E Z", "Valuation Z"),
    "pb_z": ("P/B Z", "Valuation Z"),
    "peg_z": ("PEG (YoY) Z", "Valuation Z"),
    "peg_cagr_z": ("PEG (CAGR) Z", "Valuation Z"),
    "pbg_z": ("P/B-to-growth Z", "Valuation Z"),
    "div_yield_z": ("Dividend yield Z", "Valuation Z"),
    "ey_z": ("Earnings yield Z", "Valuation Z"),
    "bond_equity_gap_z": ("Bond-equity gap Z", "Valuation Z"),
    "eps_growth": ("EPS growth YoY %", "Growth"),
    "eps_cagr": ("EPS CAGR (N-yr) %", "Growth"),
    # relative strength
    "rs_ratio": ("RS-Ratio (RRG, 100 = neutral)", "Relative strength"),
    "rs_momentum": ("RS-Momentum (RRG, 100 = neutral)", "Relative strength"),
    "rs_vs_50dma": ("RS vs its 50-DMA %", "Relative strength"),
    "rs_vs_200dma": ("RS vs its 200-DMA %", "Relative strength"),
    "mansfield_rs": ("Mansfield RS %", "Relative strength"),
    "alpha_1m": ("1M alpha vs benchmark %", "Relative strength"),
    "alpha_3m": ("3M alpha vs benchmark %", "Relative strength"),
    "alpha_6m": ("6M alpha vs benchmark %", "Relative strength"),
    # price momentum
    "ret_1m": ("1M return %", "Price momentum"),
    "ret_3m": ("3M return %", "Price momentum"),
    "ret_6m": ("6M return %", "Price momentum"),
    "ret_12m": ("12M return %", "Price momentum"),
    "px_vs_50dma": ("Price vs 50-DMA %", "Price momentum"),
    "px_vs_200dma": ("Price vs 200-DMA %", "Price momentum"),
    "rsi14": ("RSI (14)", "Price momentum"),
    "from_52w_high": ("% below 52-week high", "Price momentum"),
}
LABEL_TO_KEY = {v[0]: k for k, v in METRICS.items()}
OPS = ["<", "≤", ">", "≥", "crosses below", "crosses above"]
QUADRANTS = ["Leading", "Improving", "Weakening", "Lagging"]
HORIZONS = [("1M", 21), ("3M", 63), ("6M", 126), ("1Y", 252), ("3Y", 756), ("5Y", 1260)]

PRESETS: dict[str, dict[str, Any]] = {
    "PEG (CAGR) Z < −1  (original back-test)": {
        "rules": [("PEG (CAGR) Z", "<", -1.0)], "join": "AND", "quads": []},
    "Value Inflection: cheap + RS turning up": {
        "rules": [("P/E Z", "≤", -0.8)], "join": "AND", "quads": ["Improving", "Leading"]},
    "Value Inflection (strict): cheap + already outperforming": {
        "rules": [("P/E Z", "≤", -0.8), ("1M alpha vs benchmark %", ">", 0.0), ("RS vs its 50-DMA %", ">", 0.0)],
        "join": "AND", "quads": ["Improving", "Leading"]},
    "Momentum Leader: fair value + strong RS": {
        "rules": [("P/E Z", "<", 1.2), ("P/E Z", ">", -0.8), ("RS vs its 50-DMA %", ">", 0.0),
                  ("RS vs its 200-DMA %", ">", 0.0), ("3M alpha vs benchmark %", ">", 0.0)],
        "join": "AND", "quads": []},
    "Value Trap (for comparison): cheap + lagging": {
        "rules": [("P/E Z", "≤", -0.8), ("RS vs its 50-DMA %", "<", 0.0)], "join": "AND", "quads": ["Lagging", "Weakening"]},
    "Deep value + price uptrend": {
        "rules": [("P/B Z", "<", -1.5), ("Price vs 200-DMA %", ">", 0.0)], "join": "AND", "quads": []},
    "Oversold quality dip": {
        "rules": [("RSI (14)", "<", 35.0), ("Price vs 200-DMA %", ">", 0.0), ("P/E Z", "<", 0.5)], "join": "AND", "quads": []},
    "Bond-equity gap cheap (equity risk premium high)": {
        "rules": [("Bond-equity gap Z", ">", 1.0)], "join": "AND", "quads": []},
}


def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def build_frame(series: list[dict[str, Any]], rs_series: list[dict[str, Any]], raw_df: pd.DataFrame,
                bmk_df: pd.DataFrame, peg_years: int = 3, peg_zwin: int = 10) -> pd.DataFrame:
    """Daily frame (index = date) with every metric in METRICS plus close and benchmark close."""
    d = pd.DataFrame(series)
    if d.empty:
        return d
    d["date"] = pd.to_datetime(d["date"])
    d = d.set_index("date").sort_index()
    if rs_series:
        r = pd.DataFrame(rs_series)
        r["date"] = pd.to_datetime(r["date"])
        r = r.set_index("date")[["rs_norm", "rs_sma50", "rs_sma200", "mansfield_rs", "rs_ratio", "rs_momentum"]]
        d = d.drop(columns=[c for c in r.columns if c in d.columns]).join(r, how="left")
    for c in ("rs_norm", "rs_sma50", "rs_sma200", "mansfield_rs", "rs_ratio", "rs_momentum"):
        if c not in d.columns:
            d[c] = np.nan
    d["rs_vs_50dma"] = (d["rs_norm"] / d["rs_sma50"] - 1) * 100
    d["rs_vs_200dma"] = (d["rs_norm"] / d["rs_sma200"] - 1) * 100

    # PEG on N-year EPS CAGR (daily, own Z baseline)
    peg = build_peg(raw_df, years=peg_years, freq="Daily", zmode="rolling", zwin=peg_zwin)
    if not peg.empty:
        p = peg[["peg", "peg_z", "cagr"]].rename(columns={"peg": "peg_cagr", "peg_z": "peg_cagr_z", "cagr": "eps_cagr"})
        d = d.join(p, how="left")
    for c in ("peg_cagr", "peg_cagr_z", "eps_cagr"):
        if c not in d.columns:
            d[c] = np.nan

    # Benchmark close aligned
    b = bmk_df[["trade_date", "close"]].copy()
    b["date"] = pd.to_datetime(b["trade_date"])
    b = b.set_index("date")["close"].rename("bmk")
    d = d.join(b, how="left")
    d["bmk"] = d["bmk"].ffill()

    c = d["close"].astype(float)
    for lab, n in (("1m", 21), ("3m", 63), ("6m", 126), ("12m", 252)):
        d[f"ret_{lab}"] = (c / c.shift(n) - 1) * 100
    for lab, n in (("1m", 21), ("3m", 63), ("6m", 126)):
        d[f"alpha_{lab}"] = d[f"ret_{lab}"] - (d["bmk"] / d["bmk"].shift(n) - 1) * 100
    d["px_vs_50dma"] = (c / c.rolling(50, min_periods=40).mean() - 1) * 100
    d["px_vs_200dma"] = (c / c.rolling(200, min_periods=150).mean() - 1) * 100
    d["rsi14"] = _rsi(c)
    d["from_52w_high"] = (1 - c / c.rolling(252, min_periods=120).max()) * 100

    # Quadrant
    rr, rm = d["rs_ratio"], d["rs_momentum"]
    d["quadrant"] = np.select(
        [(rr >= 100) & (rm >= 100), (rr >= 100) & (rm < 100), (rr < 100) & (rm < 100), (rr < 100) & (rm >= 100)],
        QUADRANTS, default="")

    # Forward returns (trading-day offsets), absolute and excess vs benchmark
    for lab, n in HORIZONS:
        f = c.shift(-n) / c - 1
        fb = d["bmk"].shift(-n) / d["bmk"] - 1
        d[f"fwd_{lab}"] = f * 100
        d[f"xs_{lab}"] = (f - fb) * 100
    return d


def evaluate(d: pd.DataFrame, rules: list[tuple[str, str, float]], join: str = "AND",
             quads: list[str] | None = None) -> pd.Series:
    """Boolean Series: rule true on each day. rules = [(metric key, op, value)]."""
    masks = []
    for key, op, val in rules:
        if key not in d.columns:
            continue
        x = d[key].astype(float)
        if op == "<":
            m = x < val
        elif op == "≤":
            m = x <= val
        elif op == ">":
            m = x > val
        elif op == "≥":
            m = x >= val
        elif op == "crosses below":
            m = (x < val) & (x.shift(1) >= val)
        elif op == "crosses above":
            m = (x > val) & (x.shift(1) <= val)
        else:
            continue
        masks.append(m.fillna(False))
    if masks:
        out = masks[0]
        for m in masks[1:]:
            out = (out & m) if join == "AND" else (out | m)
    else:
        out = pd.Series(True, index=d.index)
    if quads:
        out = out & d["quadrant"].isin(quads)
    return out.fillna(False)


def fresh_entries(mask: pd.Series, cool_months: int) -> list[pd.Timestamp]:
    out, last = [], None
    for dt in mask.index[mask.to_numpy()]:
        if last is None or dt >= last + pd.DateOffset(months=cool_months):
            out.append(dt)
            last = dt
    return out


def stats(d: pd.DataFrame, entries: list[pd.Timestamp], mask: pd.Series) -> pd.DataFrame:
    rows = []
    groups = [("Fresh signals", d.loc[entries]), ("Every day rule is true", d.loc[mask]), ("All days (baseline)", d)]
    for lab, n in HORIZONS:
        yrs = n / 252
        for gname, g in groups:
            v = g[f"fwd_{lab}"].dropna()
            x = g[f"xs_{lab}"].dropna()
            ann = (((1 + v / 100) ** (1 / yrs) - 1) * 100) if yrs >= 1 else v
            rows.append({
                "Horizon": lab, "Entries": gname, "N": len(v),
                "Avg return %": v.mean() if len(v) else np.nan,
                "Median return %": v.median() if len(v) else np.nan,
                "Avg CAGR %": ann.mean() if (len(v) and yrs >= 1) else np.nan,
                "% positive": (v > 0).mean() * 100 if len(v) else np.nan,
                "Avg excess vs bmk %": x.mean() if len(x) else np.nan,
                "% beat bmk": (x > 0).mean() * 100 if len(x) else np.nan,
                "Worst %": v.min() if len(v) else np.nan,
                "Best %": v.max() if len(v) else np.nan,
            })
    return pd.DataFrame(rows).round(1)
