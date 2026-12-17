"""PEG on rolling 3Y/5Y EPS CAGR, its Z-score, and the 1/3/5-year forward-return entry back-test.

Ported from the original NIFTY PEG Z-Score app (repo history, commit 0eaf9bd).
Index EPS = Close / PE; PEG = PE / (N-year EPS CAGR in % points).

(c) Dr Shantanu Samanta. For education only - not investment advice.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ZONES = [  # (lower, upper, label, colour)
    (-np.inf, -2.0, "Deep value", "#16a34a"),
    (-2.0, -1.0, "Cheap", "#4ade80"),
    (-1.0, 1.0, "Fair", "#94a3b8"),
    (1.0, 2.0, "Expensive", "#fb923c"),
    (2.0, np.inf, "Very expensive", "#ef4444"),
]


def zone_of(z) -> tuple[str, str]:
    if z is None or pd.isna(z):
        return "N/A", "#94a3b8"
    for lo, hi, lab, col in ZONES:
        if lo <= z < hi:
            return lab, col
    return "N/A", "#94a3b8"


def eps_cagr(eps: pd.Series, years: int) -> pd.Series:
    """CAGR of a series between each date and the last available date <= (date - N years)."""
    s = eps.dropna()
    if s.empty:
        return pd.Series(index=eps.index, dtype=float)
    left = pd.DataFrame({"lag_date": s.index, "eps_past": s.values})
    right = pd.DataFrame({"lag_date": s.index - pd.DateOffset(years=years), "date": s.index})
    past = pd.merge_asof(right.sort_values("lag_date"), left.sort_values("lag_date"),
                         on="lag_date", direction="backward", tolerance=pd.Timedelta(days=10))
    past = past.set_index("date")["eps_past"].reindex(s.index)
    with np.errstate(invalid="ignore", divide="ignore"):
        cagr = (s / past) ** (1.0 / years) - 1.0
    cagr[(past <= 0) | (s <= 0)] = np.nan
    return cagr.reindex(eps.index)


def zscore(x: pd.Series, mode: str, window_years: int, bpy: int) -> tuple[pd.Series, pd.Series, pd.Series]:
    """mode 'expanding' = full history so far; otherwise rolling `window_years`. bpy = bars per year."""
    if mode == "expanding":
        mu = x.expanding(min_periods=bpy).mean()
        sd = x.expanding(min_periods=bpy).std()
    else:
        w = f"{int(window_years * 365)}D"
        minp = int(window_years * bpy * 0.6)
        mu = x.rolling(w, min_periods=minp).mean()
        sd = x.rolling(w, min_periods=minp).std()
    return (x - mu) / sd, mu, sd


def build_peg(
    df: pd.DataFrame,
    years: int = 3,
    min_growth: float = 2.0,
    cap: float | None = 5.0,
    smooth_days: int = 21,
    freq: str = "Weekly",
    zmode: str = "rolling",
    zwin: int = 10,
    bridge_gaps: bool = True,
) -> pd.DataFrame:
    """df: trade_date, close, pe (daily). Returns a frame indexed by date with PEG, PEG Z and forward returns."""
    d = df[["trade_date", "close", "pe"]].copy()
    d["date"] = pd.to_datetime(d["trade_date"])
    d = d.dropna(subset=["close", "pe"])
    d = d[(d["pe"] > 0) & (d["close"] > 0)].set_index("date").sort_index()[["close", "pe"]]
    if d.empty:
        return d
    if freq == "Weekly":
        d = d.resample("W-FRI").last().dropna()
    elif freq == "Monthly":
        d = d.resample("ME").last().dropna()
    bpy = {"Daily": 250, "Weekly": 52, "Monthly": 12}[freq]

    d["eps"] = d["close"] / d["pe"]
    d["eps_used"] = d["eps"].rolling(f"{smooth_days}D", min_periods=1).median() if smooth_days > 1 else d["eps"]
    d["cagr"] = eps_cagr(d["eps_used"], years) * 100.0
    g = d["cagr"].where(d["cagr"] >= min_growth)
    d["peg"] = d["pe"] / g
    if cap:
        d["peg"] = d["peg"].clip(upper=cap)

    src = d["peg"].interpolate(limit=5, limit_area="inside") if bridge_gaps else d["peg"]
    d["peg_z"], d["peg_mu"], d["peg_sd"] = zscore(src, zmode, zwin, bpy)
    d["pe_z"], _, _ = zscore(d["pe"], zmode, zwin, bpy)

    # Forward price returns (annualised) 1, 3, 5 years after each date
    base = d["close"]
    last_dt = d.index.max()
    for yrs in (1, 3, 5):
        fwd = pd.DataFrame({"date": d.index + pd.DateOffset(years=yrs)})
        look = pd.merge_asof(fwd, base.rename("fwd").reset_index().dropna(), on="date",
                             direction="backward", tolerance=pd.Timedelta(days=10))
        val = look["fwd"].to_numpy(dtype=float, copy=True)
        val[(d.index + pd.DateOffset(years=yrs)) > last_dt] = np.nan
        d[f"fwd{yrs}y"] = ((val / base.to_numpy(dtype=float)) ** (1 / yrs) - 1) * 100
    return d


def entry_backtest(d: pd.DataFrame, thr: float, cool_m: int, zcol: str = "peg_z") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Entries when Z closes below `thr`; a fresh signal needs `cool_m` months since the previous one."""
    z = d[zcol]
    below = (z < thr).fillna(False)
    sig_dates, last_sig = [], None
    for dt in d.index[below.to_numpy()]:
        if last_sig is None or dt >= last_sig + pd.DateOffset(months=cool_m):
            sig_dates.append(dt)
            last_sig = dt
    sig = d.loc[sig_dates, ["close", "peg", "peg_z", "fwd1y", "fwd3y", "fwd5y"]].copy()
    every = d.loc[below]
    allb = d.dropna(subset=[zcol])
    rows = []
    for h in (1, 3, 5):
        col = f"fwd{h}y"
        for lab, src in (("Fresh signals", sig), (f"Every bar Z < {thr:g}", every), ("All bars (baseline)", allb)):
            v = src[col].dropna()
            tot = ((1 + v / 100) ** h - 1) * 100
            rows.append({"Horizon": f"{h}Y", "Entries": lab, "N": len(v),
                         "Avg CAGR %": v.mean(), "Median CAGR %": v.median(),
                         "Avg total return %": tot.mean(),
                         "% positive": (v > 0).mean() * 100 if len(v) else np.nan,
                         "Worst CAGR %": v.min(), "Best CAGR %": v.max()})
    return sig, pd.DataFrame(rows).round(1)
