"""Relative Strength (RS), RRG quadrant rotation, and combined valuation-momentum signals.

(c) Dr Shantanu Samanta. For education only - not investment advice.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

LOWER_IS_CHEAPER = {
    "pe": True,
    "pb": True,
    "peg": True,
    "pbg": True,
    "composite": True,
    "div_yield": False,
    "ey": False,
    "bond_equity_gap": False,
}


def _clean(val: Any, decimals: int = 2) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return round(f, decimals)


def _quadrant(rs_ratio: float | None, rs_momentum: float | None) -> str:
    if rs_ratio is None or rs_momentum is None:
        return "Unknown"
    if rs_ratio >= 100.0 and rs_momentum >= 100.0:
        return "Leading"
    if rs_ratio >= 100.0 and rs_momentum < 100.0:
        return "Weakening"
    if rs_ratio < 100.0 and rs_momentum < 100.0:
        return "Lagging"
    return "Improving"


def _aligned_alpha(idx_close: pd.Series, bmk_close: pd.Series, periods: int) -> float | None:
    if len(idx_close) <= periods:
        return None
    i_now = float(idx_close.iloc[-1])
    i_prev = float(idx_close.iloc[-1 - periods])
    b_now = float(bmk_close.iloc[-1])
    b_prev = float(bmk_close.iloc[-1 - periods])
    if i_prev <= 0 or b_prev <= 0:
        return None
    i_ret = (i_now / i_prev - 1.0) * 100.0
    b_ret = (b_now / b_prev - 1.0) * 100.0
    return i_ret - b_ret


def _compute_rs_frame(idx_df: pd.DataFrame, bmk_df: pd.DataFrame) -> pd.DataFrame:
    """Align index and benchmark prices and compute RS indicators."""
    if idx_df.empty or bmk_df.empty:
        return pd.DataFrame()

    left = idx_df[["trade_date", "close"]].dropna(subset=["close"]).copy()
    right = bmk_df[["trade_date", "close"]].dropna(subset=["close"]).copy()
    left["close"] = pd.to_numeric(left["close"], errors="coerce")
    right["close"] = pd.to_numeric(right["close"], errors="coerce")
    left = left[(left["close"] > 0)].sort_values("trade_date")
    right = right[(right["close"] > 0)].sort_values("trade_date")

    merged = pd.merge(left, right, on="trade_date", how="inner", suffixes=("", "_bmk"))
    if len(merged) < 30:
        return pd.DataFrame()

    merged["rs_raw"] = merged["close"] / merged["close_bmk"]
    base = float(merged["rs_raw"].iloc[0])
    merged["rs_norm"] = (merged["rs_raw"] / base) * 100.0

    sma50_raw = merged["rs_raw"].rolling(50, min_periods=20).mean()
    sma200_raw = merged["rs_raw"].rolling(200, min_periods=80).mean()
    merged["rs_sma50"] = (sma50_raw / base) * 100.0
    merged["rs_sma200"] = (sma200_raw / base) * 100.0

    sma252_raw = merged["rs_raw"].rolling(252, min_periods=90).mean()
    merged["mansfield_rs"] = ((merged["rs_raw"] / sma252_raw) - 1.0) * 100.0

    # RRG RS-Ratio & RS-Momentum centered at 100
    rs_ema = merged["rs_raw"].ewm(span=10, adjust=False).mean()
    rs_base = merged["rs_raw"].rolling(120, min_periods=50).mean()
    rs_rel = (rs_ema / rs_base) - 1.0
    rel_mean = rs_rel.rolling(252, min_periods=75).mean()
    rel_std = rs_rel.rolling(252, min_periods=75).std(ddof=1)
    merged["rs_ratio"] = np.where(
        rel_std > 1e-9, 100.0 + 10.0 * ((rs_rel - rel_mean) / rel_std), np.nan
    )

    mom_diff = merged["rs_ratio"] - merged["rs_ratio"].shift(15)
    mom_mean = mom_diff.rolling(252, min_periods=60).mean()
    mom_std = mom_diff.rolling(252, min_periods=60).std(ddof=1)
    merged["rs_momentum"] = np.where(
        mom_std > 1e-9, 100.0 + 10.0 * ((mom_diff - mom_mean) / mom_std), np.nan
    )

    return merged


def _summarize_rs_frame(merged: pd.DataFrame, benchmark_name: str) -> dict[str, Any]:
    if merged.empty:
        return {}

    last = merged.iloc[-1]
    rs_norm = _clean(last["rs_norm"], 2)
    rs_sma50 = _clean(last["rs_sma50"], 2)
    rs_sma200 = _clean(last["rs_sma200"], 2)
    mansfield = _clean(last["mansfield_rs"], 2)
    rs_ratio = _clean(last["rs_ratio"], 2)
    rs_momentum = _clean(last["rs_momentum"], 2)
    quadrant = _quadrant(rs_ratio, rs_momentum)

    # 52W RS high / rank
    win = merged["rs_raw"].tail(252)
    hi = float(win.max())
    lo = float(win.min())
    cur = float(last["rs_raw"])
    is_52w_high = bool(len(win) >= 60 and cur >= hi * 0.995)
    rs_52w_rank = _clean(((cur - lo) / (hi - lo)) * 100.0, 1) if hi > lo else None

    # 1Y Beta
    tail = merged.tail(253).copy()
    r_i = tail["close"].pct_change().dropna()
    r_b = tail["close_bmk"].pct_change().dropna()
    beta_1y = None
    if len(r_i) >= 40:
        var_b = float(np.var(r_b, ddof=1))
        if var_b > 1e-12:
            cov = float(np.cov(r_i, r_b, ddof=1)[0, 1])
            beta_1y = _clean(cov / var_b, 2)

    # 6-point trailing RRG tail (sampled every 5 trading days)
    n = len(merged)
    tail_indices = [i for i in range(max(0, n - 26), n, 5)]
    if tail_indices and tail_indices[-1] != n - 1:
        tail_indices.append(n - 1)
    rrg_tail = []
    for idx_pos in tail_indices:
        row = merged.iloc[idx_pos]
        r_rat = _clean(row["rs_ratio"], 2)
        r_mom = _clean(row["rs_momentum"], 2)
        if r_rat is not None and r_mom is not None:
            rrg_tail.append(
                {
                    "date": str(row["trade_date"]),
                    "rs_ratio": r_rat,
                    "rs_momentum": r_mom,
                }
            )

    above_50 = bool(rs_norm is not None and rs_sma50 is not None and rs_norm > rs_sma50)
    above_200 = bool(rs_norm is not None and rs_sma200 is not None and rs_norm > rs_sma200)

    return {
        "benchmark": benchmark_name,
        "latest_date": str(last["trade_date"]),
        "rs_norm": rs_norm,
        "rs_sma50": rs_sma50,
        "rs_sma200": rs_sma200,
        "rs_above_50dma": above_50,
        "rs_above_200dma": above_200,
        "mansfield_rs": mansfield,
        "rs_ratio": rs_ratio,
        "rs_momentum": rs_momentum,
        "quadrant": quadrant,
        "alpha_1w": _clean(_aligned_alpha(merged["close"], merged["close_bmk"], 5), 2),
        "alpha_1m": _clean(_aligned_alpha(merged["close"], merged["close_bmk"], 21), 2),
        "alpha_3m": _clean(_aligned_alpha(merged["close"], merged["close_bmk"], 63), 2),
        "alpha_6m": _clean(_aligned_alpha(merged["close"], merged["close_bmk"], 126), 2),
        "alpha_1y": _clean(_aligned_alpha(merged["close"], merged["close_bmk"], 252), 2),
        "is_52w_rs_high": is_52w_high,
        "rs_52w_rank_pct": rs_52w_rank,
        "beta_1y": beta_1y,
        "rrg_tail": rrg_tail,
    }


def classify_combined_signal(
    val_summary: dict[str, Any] | None,
    rs_summary: dict[str, Any],
    metric: str = "composite",
) -> dict[str, Any]:
    """Combine valuation Z-score with RS trend & RRG quadrant into an actionable signal."""
    if not rs_summary:
        return {"signal": "Insufficient Data", "signal_reason": "Missing benchmark overlap.", "val_z": None}

    if metric == "composite":
        val_z = val_summary.get("composite_z") if val_summary else None
    else:
        val_z = val_summary.get(f"{metric}_z") if val_summary else None

    lower_cheaper = LOWER_IS_CHEAPER.get(metric, True)
    # Normalize so negative = cheap, positive = expensive
    signed_z = (val_z if lower_cheaper else -val_z) if val_z is not None else None

    quad = rs_summary.get("quadrant", "Unknown")
    above50 = bool(rs_summary.get("rs_above_50dma"))
    above200 = bool(rs_summary.get("rs_above_200dma"))
    a1m = rs_summary.get("alpha_1m")
    a3m = rs_summary.get("alpha_3m")
    is_hi = bool(rs_summary.get("is_52w_rs_high"))
    bmk = rs_summary.get("benchmark", "NIFTY 500")

    z_str = f"{val_z:+.2f}σ" if val_z is not None else "N/A"
    a1_str = f"{a1m:+.1f}%" if a1m is not None else "N/A"

    if signed_z is not None and signed_z <= -0.8:
        if quad in ("Improving", "Leading") or (above50 and (a1m or 0) > 0):
            return {
                "signal": "Value Inflection",
                "val_z": val_z,
                "signal_reason": f"Cheap valuation ({z_str}) with improving relative strength ({quad}, 1M alpha {a1_str} vs {bmk}).",
            }
        return {
            "signal": "Value Trap",
            "val_z": val_z,
            "signal_reason": f"Cheap valuation ({z_str}) but still lagging {bmk} ({quad}, 1M alpha {a1_str}). Wait for RS reversal.",
        }

    if signed_z is not None and signed_z >= 1.2:
        if quad in ("Weakening", "Lagging") or not above50:
            return {
                "signal": "Exhaustion / Trim",
                "val_z": val_z,
                "signal_reason": f"Stretched valuation ({z_str}) while RS is losing momentum ({quad}, 1M alpha {a1_str} vs {bmk}).",
            }
        return {
            "signal": "Extended Leader",
            "val_z": val_z,
            "signal_reason": f"Leading RS vs {bmk} ({quad}, 1M alpha {a1_str}), but valuation is expensive ({z_str}); use trailing stops.",
        }

    if quad == "Leading" or (above50 and above200 and (a3m or 0) > 0):
        hi_txt = " near 52W RS high" if is_hi else ""
        return {
            "signal": "Momentum Leader",
            "val_z": val_z,
            "signal_reason": f"Outperforming {bmk} above 50 & 200-DMA{hi_txt} ({quad}, 1M alpha {a1_str}) at fair valuation ({z_str}).",
        }

    if quad == "Improving" and above50:
        return {
            "signal": "Momentum Emerging",
            "val_z": val_z,
            "signal_reason": f"RS turning up above 50-DMA ({quad}, 1M alpha {a1_str} vs {bmk}) at fair valuation ({z_str}).",
        }

    return {
        "signal": "Neutral / Hold",
        "val_z": val_z,
        "signal_reason": f"Fair valuation ({z_str}) with {quad} RS vs {bmk} (1M alpha {a1_str}).",
    }


def compute_relative_strength_series(
    idx_df: pd.DataFrame,
    bmk_df: pd.DataFrame,
    benchmark_name: str,
    val_series: list[dict[str, Any]] | None = None,
    metric: str = "pe",
) -> dict[str, Any]:
    """Return RS time series, RS summary, and historical regime forward returns."""
    merged = _compute_rs_frame(idx_df, bmk_df)
    if merged.empty:
        return {"series": [], "summary": {}, "backtest": []}

    rs_summary = _summarize_rs_frame(merged, benchmark_name)
    series_rows = []
    for row in merged.itertuples(index=False):
        series_rows.append(
            {
                "date": str(row.trade_date),
                "rs_norm": _clean(row.rs_norm, 2),
                "rs_sma50": _clean(row.rs_sma50, 2),
                "rs_sma200": _clean(row.rs_sma200, 2),
                "mansfield_rs": _clean(row.mansfield_rs, 2),
                "rs_ratio": _clean(row.rs_ratio, 2),
                "rs_momentum": _clean(row.rs_momentum, 2),
            }
        )

    # Walk-forward historical validation across the aligned series
    backtest = _compute_regime_backtest(merged, val_series or [], metric)
    return {
        "series": series_rows,
        "summary": rs_summary,
        "backtest": backtest,
    }


def _compute_regime_backtest(
    merged: pd.DataFrame, val_series: list[dict[str, Any]], metric: str
) -> list[dict[str, Any]]:
    if len(merged) < 260 or not val_series:
        return []

    z_key = "pe_z" if metric == "composite" else f"{metric}_z"
    lower_cheaper = LOWER_IS_CHEAPER.get(metric, True)
    val_map = {pt["date"]: pt.get(z_key) for pt in val_series}

    work = merged.copy()
    work["z"] = work["trade_date"].map(val_map)
    work["fwd_63d_alpha"] = (
        (work["close"].shift(-63) / work["close"] - 1.0)
        - (work["close_bmk"].shift(-63) / work["close_bmk"] - 1.0)
    ) * 100.0
    work["fwd_126d_alpha"] = (
        (work["close"].shift(-126) / work["close"] - 1.0)
        - (work["close_bmk"].shift(-126) / work["close_bmk"] - 1.0)
    ) * 100.0
    work["above50"] = work["rs_norm"] > work["rs_sma50"]

    # Sample weekly (every 5 trading days) to avoid overlapping-day noise inflation
    sampled = work.iloc[::5].dropna(subset=["z", "rs_ratio", "rs_momentum"]).copy()
    if sampled.empty:
        return []

    def label_row(r: pd.Series) -> str:
        sz = float(r["z"]) if lower_cheaper else -float(r["z"])
        q = _quadrant(float(r["rs_ratio"]), float(r["rs_momentum"]))
        ab50 = bool(r["above50"])
        if sz <= -0.8 and (q in ("Improving", "Leading") or ab50):
            return "Value Inflection"
        if sz <= -0.8:
            return "Value Trap"
        if sz >= 1.2 and (q in ("Weakening", "Lagging") or not ab50):
            return "Exhaustion / Trim"
        if q == "Leading" and sz < 1.2:
            return "Momentum Leader"
        return "Neutral"

    sampled["regime"] = sampled.apply(label_row, axis=1)

    results = []
    for reg in ("Value Inflection", "Momentum Leader", "Value Trap", "Exhaustion / Trim"):
        sub = sampled[sampled["regime"] == reg]
        f3 = sub["fwd_63d_alpha"].dropna()
        f6 = sub["fwd_126d_alpha"].dropna()
        results.append(
            {
                "regime": reg,
                "samples": int(len(sub)),
                "avg_alpha_3m": _clean(f3.mean(), 2) if len(f3) >= 3 else None,
                "win_rate_3m": _clean((f3 > 0).mean() * 100.0, 1) if len(f3) >= 3 else None,
                "avg_alpha_6m": _clean(f6.mean(), 2) if len(f6) >= 3 else None,
                "win_rate_6m": _clean((f6 > 0).mean() * 100.0, 1) if len(f6) >= 3 else None,
            }
        )
    return results


def compute_universe_relative_strength(
    all_daily_df: pd.DataFrame,
    benchmark_name: str,
    catalog_map: dict[str, dict[str, Any]],
    val_summaries: dict[str, dict[str, Any]],
    metric: str = "composite",
) -> dict[str, Any]:
    """Compute RS, RRG coordinates, combined trading signals, and sectoral summary across all indices."""
    if all_daily_df.empty:
        return {"items": [], "sectoral_summary": None}

    bmk_df = all_daily_df[all_daily_df["index_name"] == benchmark_name][
        ["trade_date", "close"]
    ].copy()
    if bmk_df.empty:
        return {"items": [], "sectoral_summary": None}

    items: list[dict[str, Any]] = []
    for index_name, grp in all_daily_df.groupby("index_name", sort=False):
        name = str(index_name)
        meta = catalog_map.get(name, {})
        val_sum = val_summaries.get(name)

        if name == benchmark_name:
            continue

        merged = _compute_rs_frame(grp, bmk_df)
        if merged.empty:
            continue
        rs_sum = _summarize_rs_frame(merged, benchmark_name)
        sig = classify_combined_signal(val_sum, rs_sum, metric=metric)

        items.append(
            {
                "index_name": name,
                "category": meta.get("category", "Other"),
                "latest_close": val_sum.get("latest_close") if val_sum else None,
                "return_1y_pct": val_sum.get("return_1y_pct") if val_sum else None,
                "latest_pe": val_sum.get("latest_pe") if val_sum else None,
                "latest_pb": val_sum.get("latest_pb") if val_sum else None,
                "composite_z": val_sum.get("composite_z") if val_sum else None,
                "regime": val_sum.get("regime") if val_sum else None,
                **rs_sum,
                **sig,
            }
        )

    sectoral_summary = build_sectoral_plain_summary(items, benchmark_name)
    return {"items": items, "sectoral_summary": sectoral_summary}


def build_sectoral_plain_summary(
    items: list[dict[str, Any]], benchmark_name: str
) -> dict[str, Any]:
    """Generate a plain-English summary of today's sectoral strengths and rotation."""
    sectoral = [it for it in items if it.get("category") == "Sectoral Indices"]
    if not sectoral:
        return {
            "headline": f"No sectoral indices synced yet to compare against {benchmark_name}.",
            "paragraphs": [],
            "breadth": {},
            "highlights": {},
        }

    total_sec = len(sectoral)
    outperf_1m = [s for s in sectoral if (s.get("alpha_1m") or -999) > 0]
    outperf_3m = [s for s in sectoral if (s.get("alpha_3m") or -999) > 0]
    above_50 = [s for s in sectoral if s.get("rs_above_50dma")]

    leading = sorted(
        [s for s in sectoral if s.get("quadrant") == "Leading"],
        key=lambda x: x.get("alpha_3m") or -999,
        reverse=True,
    )
    improving = sorted(
        [s for s in sectoral if s.get("quadrant") == "Improving"],
        key=lambda x: x.get("alpha_1m") or -999,
        reverse=True,
    )
    weakening = sorted(
        [s for s in sectoral if s.get("quadrant") == "Weakening"],
        key=lambda x: x.get("alpha_1m") or 0,
    )
    lagging = sorted(
        [s for s in sectoral if s.get("quadrant") == "Lagging"],
        key=lambda x: x.get("alpha_3m") or 999,
    )

    value_inflections = [s for s in sectoral if s.get("signal") == "Value Inflection"]
    exhaustion = [s for s in sectoral if s.get("signal") == "Exhaustion / Trim"]
    value_traps = [s for s in sectoral if s.get("signal") == "Value Trap"]

    pct_1m = round((len(outperf_1m) / total_sec) * 100)
    pct_50 = round((len(above_50) / total_sec) * 100)

    if pct_1m >= 60:
        breadth_tone = "broad-based market strength where most sectors are beating"
    elif pct_1m >= 40:
        breadth_tone = "selective rotation where roughly half of sectors are beating"
    else:
        breadth_tone = "narrow market leadership where only a minority of sectors are beating"

    top_lead_names = ", ".join(
        f"{s['index_name']} ({s['alpha_3m']:+.1f}% 3M alpha)"
        for s in leading[:4]
        if s.get("alpha_3m") is not None
    )
    imp_names = ", ".join(
        f"{s['index_name']} ({s['alpha_1m']:+.1f}% 1M alpha)"
        for s in improving[:4]
        if s.get("alpha_1m") is not None
    )
    weak_names = ", ".join(
        f"{s['index_name']} ({s['alpha_1m']:+.1f}% 1M alpha)"
        for s in weakening[:4]
        if s.get("alpha_1m") is not None
    )
    lag_names = ", ".join(
        f"{s['index_name']} ({s['alpha_3m']:+.1f}% 3M alpha)"
        for s in lagging[:4]
        if s.get("alpha_3m") is not None
    )

    latest_date = sectoral[0].get("latest_date", "today")
    headline = (
        f"As of {latest_date}, {len(outperf_1m)} of {total_sec} sectors ({pct_1m}%) "
        f"are outperforming {benchmark_name} over the past month, showing {breadth_tone} {benchmark_name}."
    )

    paragraphs = [
        headline,
        (
            f"Current Sector Leaders: {top_lead_names}."
            if top_lead_names
            else "No sectors are currently in the Leading quadrant."
        ),
        (
            f"Early Rotation / Improving Sectors: {imp_names}."
            if imp_names
            else "Few sectors are currently rotating from Lagging into Improving."
        ),
        (
            f"Tiring or Weakening Leaders: {weak_names}."
            if weak_names
            else "No major sectors are currently rolling over in the Weakening quadrant."
        ),
        (
            f"Weakest Laggards: {lag_names}."
            if lag_names
            else "No sectors are deeply lagging right now."
        ),
    ]

    if value_inflections:
        vi_list = ", ".join(
            f"{s['index_name']} (Z {s['val_z']:+.2f}σ)" if s.get("val_z") is not None else s["index_name"]
            for s in value_inflections[:4]
        )
        paragraphs.append(f"Actionable Value + Momentum Inflections: {vi_list} combine cheap valuation with improving relative strength.")
    if exhaustion:
        ex_list = ", ".join(
            f"{s['index_name']} (Z {s['val_z']:+.2f}σ)" if s.get("val_z") is not None else s["index_name"]
            for s in exhaustion[:4]
        )
        paragraphs.append(f"Profit-Taking / Caution Areas: {ex_list} look expensive while relative strength is softening.")
    if value_traps:
        vt_list = ", ".join(s["index_name"] for s in value_traps[:4])
        paragraphs.append(f"Value Traps (Wait for Turn): {vt_list} are cheap on multiples but remain in relative downtrends.")

    return {
        "latest_date": latest_date,
        "benchmark": benchmark_name,
        "headline": headline,
        "paragraphs": paragraphs,
        "breadth": {
            "total_sectors": total_sec,
            "outperforming_1m": len(outperf_1m),
            "outperforming_3m": len(outperf_3m),
            "above_50dma": len(above_50),
            "pct_outperforming_1m": pct_1m,
            "pct_above_50dma": pct_50,
            "leading_count": len(leading),
            "improving_count": len(improving),
            "weakening_count": len(weakening),
            "lagging_count": len(lagging),
        },
        "highlights": {
            "top_leading": [s["index_name"] for s in leading[:5]],
            "top_improving": [s["index_name"] for s in improving[:5]],
            "top_weakening": [s["index_name"] for s in weakening[:5]],
            "top_lagging": [s["index_name"] for s in lagging[:5]],
            "value_inflections": [s["index_name"] for s in value_inflections[:5]],
            "exhaustion": [s["index_name"] for s in exhaustion[:5]],
            "value_traps": [s["index_name"] for s in value_traps[:5]],
        },
    }
