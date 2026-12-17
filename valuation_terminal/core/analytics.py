"""Rolling Z-score and multi-metric valuation analytics for Nifty Indices.

(c) Dr Shantanu Samanta. For education only - not investment advice.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

METRICS = (
    "pe",
    "pb",
    "peg",
    "pbg",
    "div_yield",
    "ey",
    "bond_equity_gap",
)


def _clean_num(val: Any, decimals: int = 4) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return round(f, decimals)


def _classify_regime(z: float | None) -> str:
    if z is None:
        return "Insufficient Data"
    if z <= -2.0:
        return "Deep Value"
    if z <= -1.0:
        return "Undervalued"
    if z < 1.0:
        return "Fair Value"
    if z < 2.0:
        return "Elevated"
    return "Expensive"


def _compute_rolling_stats(
    series: pd.Series,
    dates: pd.DatetimeIndex,
    lookback_years: float,
    window_mode: str,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Compute rolling mean, std, and Z-score for a numeric series."""
    valid = series.dropna()
    if valid.empty:
        empty = pd.Series(np.nan, index=series.index, dtype="float64")
        return empty, empty, empty

    if window_mode == "trading_days":
        win = max(20, int(round(lookback_years * 252)))
        min_p = max(15, min(win, int(round(window_mode_ratio(win)))))
        roll = series.rolling(window=win, min_periods=min_p)
        mean = roll.mean()
        std = roll.std(ddof=1)
    else:
        days = max(30, int(round(lookback_years * 365.25)))
        min_p = max(15, min(252, int(round(lookback_years * 90))))
        indexed = pd.Series(series.to_numpy(dtype="float64"), index=dates)
        roll = indexed.rolling(f"{days}D", min_periods=min_p)
        mean = pd.Series(roll.mean().to_numpy(), index=series.index)
        std = pd.Series(roll.std(ddof=1).to_numpy(), index=series.index)

    z = pd.Series(np.nan, index=series.index, dtype="float64")
    mask = series.notna() & mean.notna() & std.notna() & (std > 1e-9)
    z.loc[mask] = (series.loc[mask] - mean.loc[mask]) / std.loc[mask]
    return mean, std, z


def window_mode_ratio(win: int) -> float:
    return win * 0.35


def _attach_derived_metrics(
    work: pd.DataFrame,
    gsec_df: pd.DataFrame | None = None,
    gsec_override: float | None = None,
) -> pd.DataFrame:
    """Attach Earnings Yield, implied EPS/Book growth, PEG, PB-to-growth, and Bond-Equity Gap."""
    work = work.copy()
    work["dt"] = pd.to_datetime(work["trade_date"])
    work = work.sort_values("dt").reset_index(drop=True)

    for col in ("open", "high", "low", "close", "pe", "pb", "div_yield"):
        if col not in work.columns:
            work[col] = np.nan
        work[col] = pd.to_numeric(work[col], errors="coerce")

    # Earnings Yield % = 100 / PE
    work["ey"] = np.where(work["pe"] > 0, 100.0 / work["pe"], np.nan)

    # Implied Index EPS = Close / PE -> YoY EPS Growth (%)
    work["eps_implied"] = np.where(
        (work["close"] > 0) & (work["pe"] > 0), work["close"] / work["pe"], np.nan
    )
    eps_valid = work.loc[work["eps_implied"].notna(), ["dt", "eps_implied"]].copy()
    if not eps_valid.empty:
        eps_valid["dt_match"] = eps_valid["dt"] + pd.Timedelta(days=365)
        eps_matched = pd.merge_asof(
            work[["dt"]].sort_values("dt"),
            eps_valid[["dt_match", "eps_implied"]].sort_values("dt_match"),
            left_on="dt",
            right_on="dt_match",
            direction="backward",
            tolerance=pd.Timedelta(days=20),
        )
        eps_1y = eps_matched["eps_implied"].to_numpy()
        work["eps_growth"] = np.where(
            (eps_1y > 0) & work["eps_implied"].notna(),
            ((work["eps_implied"].to_numpy() / eps_1y) - 1.0) * 100.0,
            np.nan,
        )
    else:
        work["eps_growth"] = np.nan

    # PEG = PE / EPS Growth (%) when growth >= 1%
    work["peg"] = np.where(
        (work["pe"] > 0) & (work["eps_growth"] >= 1.0),
        work["pe"] / work["eps_growth"],
        np.nan,
    )

    # Implied Book Value = Close / PB -> YoY Book Growth (%)
    work["bvps_implied"] = np.where(
        (work["close"] > 0) & (work["pb"] > 0), work["close"] / work["pb"], np.nan
    )
    bv_valid = work.loc[work["bvps_implied"].notna(), ["dt", "bvps_implied"]].copy()
    if not bv_valid.empty:
        bv_valid["dt_match"] = bv_valid["dt"] + pd.Timedelta(days=365)
        bv_matched = pd.merge_asof(
            work[["dt"]].sort_values("dt"),
            bv_valid[["dt_match", "bvps_implied"]].sort_values("dt_match"),
            left_on="dt",
            right_on="dt_match",
            direction="backward",
            tolerance=pd.Timedelta(days=20),
        )
        bv_1y = bv_matched["bvps_implied"].to_numpy()
        work["book_growth"] = np.where(
            (bv_1y > 0) & work["bvps_implied"].notna(),
            ((work["bvps_implied"].to_numpy() / bv_1y) - 1.0) * 100.0,
            np.nan,
        )
    else:
        work["book_growth"] = np.nan

    # P/B-to-growth = PB / Book Growth (%) when growth >= 1%
    work["pbg"] = np.where(
        (work["pb"] > 0) & (work["book_growth"] >= 1.0),
        work["pb"] / work["book_growth"],
        np.nan,
    )

    # India 10Y G-Sec Yield (%) & Bond-Equity Gap = EY - 10Y G-Sec
    if gsec_override is not None:
        work["gsec_10y"] = float(gsec_override)
    elif gsec_df is not None and not gsec_df.empty:
        gsec = gsec_df.copy()
        gsec["gsec_dt"] = pd.to_datetime(gsec["obs_date"])
        gsec["yield_pct"] = pd.to_numeric(gsec["yield_pct"], errors="coerce")
        gsec = gsec.dropna(subset=["gsec_dt", "yield_pct"]).sort_values("gsec_dt")
        if not gsec.empty:
            merged_gsec = pd.merge_asof(
                work[["dt"]].sort_values("dt"),
                gsec[["gsec_dt", "yield_pct"]],
                left_on="dt",
                right_on="gsec_dt",
                direction="backward",
            )
            filled = merged_gsec["yield_pct"].bfill()
            work["gsec_10y"] = filled.to_numpy()
        else:
            work["gsec_10y"] = 7.0
    else:
        work["gsec_10y"] = 7.0

    work["bond_equity_gap"] = np.where(
        work["ey"].notna() & work["gsec_10y"].notna(),
        work["ey"] - work["gsec_10y"],
        np.nan,
    )

    return work


def _apply_all_rolling_zscores(
    work: pd.DataFrame, lookback_years: float, window_mode: str
) -> pd.DataFrame:
    dates = pd.DatetimeIndex(work["dt"])
    for metric in METRICS:
        mean, std, z = _compute_rolling_stats(
            work[metric], dates, lookback_years, window_mode
        )
        work[f"{metric}_mean"] = mean
        work[f"{metric}_std"] = std
        work[f"{metric}_z"] = z
    return work


def _period_return(df: pd.DataFrame, days_back: int) -> float | None:
    valid = df.dropna(subset=["close"])
    if len(valid) < 2:
        return None
    latest_dt = valid["dt"].iloc[-1]
    latest_close = float(valid["close"].iloc[-1])
    if latest_close <= 0:
        return None
    target_dt = latest_dt - pd.Timedelta(days=days_back)
    past = valid[valid["dt"] <= target_dt]
    if past.empty:
        return None
    prev_close = float(past["close"].iloc[-1])
    if prev_close <= 0:
        return None
    return ((latest_close / prev_close) - 1.0) * 100.0


def _latest_1d_return(df: pd.DataFrame) -> float | None:
    valid = df.dropna(subset=["close"])
    if len(valid) < 2:
        return None
    c1 = float(valid["close"].iloc[-1])
    c0 = float(valid["close"].iloc[-2])
    if c0 <= 0:
        return None
    return ((c1 / c0) - 1.0) * 100.0


def _last_valid_row(work: pd.DataFrame, col: str) -> pd.Series | None:
    sub = work.dropna(subset=[col])
    return sub.iloc[-1] if not sub.empty else None


def _build_summary_from_work(
    work: pd.DataFrame, lookback_years: float, window_mode: str
) -> dict[str, Any]:
    last_close_row = _last_valid_row(work, "close")
    last_gsec_row = _last_valid_row(work, "gsec_10y")
    last_eps_g_row = _last_valid_row(work, "eps_growth")
    last_bv_g_row = _last_valid_row(work, "book_growth")

    summary: dict[str, Any] = {
        "latest_date": str(work["trade_date"].iloc[-1]),
        "latest_close": _clean_num(last_close_row["close"], 2) if last_close_row is not None else None,
        "change_1d_pct": _clean_num(_latest_1d_return(work), 2),
        "return_1y_pct": _clean_num(_period_return(work, 365), 2),
        "return_3y_pct": _clean_num(_period_return(work, 1095), 2),
        "latest_gsec_10y": _clean_num(last_gsec_row["gsec_10y"], 2) if last_gsec_row is not None else None,
        "latest_eps_growth": _clean_num(last_eps_g_row["eps_growth"], 2) if last_eps_g_row is not None else None,
        "latest_book_growth": _clean_num(last_bv_g_row["book_growth"], 2) if last_bv_g_row is not None else None,
        "lookback_years": lookback_years,
        "window_mode": window_mode,
    }

    for metric in METRICS:
        row = _last_valid_row(work, metric)
        summary[f"latest_{metric}"] = _clean_num(row[metric], 2) if row is not None else None
        summary[f"{metric}_mean"] = _clean_num(row[f"{metric}_mean"], 2) if row is not None else None
        summary[f"{metric}_std"] = _clean_num(row[f"{metric}_std"], 2) if row is not None else None
        summary[f"{metric}_z"] = _clean_num(row[f"{metric}_z"], 3) if row is not None else None
        summary[f"{metric}_points"] = int(work[metric].notna().sum())

    z_parts = [z for z in (summary.get("pe_z"), summary.get("pb_z")) if z is not None]
    composite_z = _clean_num(sum(z_parts) / len(z_parts), 3) if z_parts else None
    summary["composite_z"] = composite_z
    summary["regime"] = _classify_regime(composite_z)
    return summary


def compute_series_and_summary(
    df: pd.DataFrame,
    lookback_years: float = 3.0,
    window_mode: str = "calendar",
    gsec_df: pd.DataFrame | None = None,
    gsec_override: float | None = None,
) -> dict[str, Any]:
    """Compute all 7 valuation metrics, rolling Z-scores, and summary for a single index."""
    if df.empty:
        return {"series": [], "summary": {}}

    work = _attach_derived_metrics(df, gsec_df=gsec_df, gsec_override=gsec_override)
    work = _apply_all_rolling_zscores(work, lookback_years, window_mode)

    series = []
    for row in work.itertuples(index=False):
        series.append(
            {
                "date": row.trade_date,
                "open": _clean_num(row.open, 2),
                "high": _clean_num(row.high, 2),
                "low": _clean_num(row.low, 2),
                "close": _clean_num(row.close, 2),
                "eps_growth": _clean_num(row.eps_growth, 2),
                "book_growth": _clean_num(row.book_growth, 2),
                "gsec_10y": _clean_num(row.gsec_10y, 2),
                # P/E
                "pe": _clean_num(row.pe, 2),
                "pe_mean": _clean_num(row.pe_mean, 2),
                "pe_std": _clean_num(row.pe_std, 2),
                "pe_z": _clean_num(row.pe_z, 3),
                # P/B
                "pb": _clean_num(row.pb, 2),
                "pb_mean": _clean_num(row.pb_mean, 2),
                "pb_std": _clean_num(row.pb_std, 2),
                "pb_z": _clean_num(row.pb_z, 3),
                # PEG
                "peg": _clean_num(row.peg, 2),
                "peg_mean": _clean_num(row.peg_mean, 2),
                "peg_std": _clean_num(row.peg_std, 2),
                "peg_z": _clean_num(row.peg_z, 3),
                # P/B-to-growth
                "pbg": _clean_num(row.pbg, 2),
                "pbg_mean": _clean_num(row.pbg_mean, 2),
                "pbg_std": _clean_num(row.pbg_std, 2),
                "pbg_z": _clean_num(row.pbg_z, 3),
                # Dividend Yield %
                "div_yield": _clean_num(row.div_yield, 2),
                "div_yield_mean": _clean_num(row.div_yield_mean, 2),
                "div_yield_std": _clean_num(row.div_yield_std, 2),
                "div_yield_z": _clean_num(row.div_yield_z, 3),
                # Earnings Yield %
                "ey": _clean_num(row.ey, 2),
                "ey_mean": _clean_num(row.ey_mean, 2),
                "ey_std": _clean_num(row.ey_std, 2),
                "ey_z": _clean_num(row.ey_z, 3),
                # Bond-Equity Gap (EY - 10Y G-Sec)
                "bond_equity_gap": _clean_num(row.bond_equity_gap, 2),
                "bond_equity_gap_mean": _clean_num(row.bond_equity_gap_mean, 2),
                "bond_equity_gap_std": _clean_num(row.bond_equity_gap_std, 2),
                "bond_equity_gap_z": _clean_num(row.bond_equity_gap_z, 3),
            }
        )

    summary = _build_summary_from_work(work, lookback_years, window_mode)
    return {"series": series, "summary": summary}


def compute_screener_summaries(
    all_df: pd.DataFrame,
    lookback_years: float = 3.0,
    window_mode: str = "calendar",
    gsec_df: pd.DataFrame | None = None,
    gsec_override: float | None = None,
) -> dict[str, dict[str, Any]]:
    """Compute latest valuation summary & Z-scores across all 7 metrics for every cached index."""
    if all_df.empty:
        return {}

    summaries: dict[str, dict[str, Any]] = {}
    for index_name, group in all_df.groupby("index_name", sort=False):
        work = _attach_derived_metrics(group, gsec_df=gsec_df, gsec_override=gsec_override)
        work = _apply_all_rolling_zscores(work, lookback_years, window_mode)
        summaries[str(index_name)] = _build_summary_from_work(
            work, lookback_years, window_mode
        )

    return summaries
