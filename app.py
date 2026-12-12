"""
NIFTY 50 PEG Z-Score
--------------------
Pulls NIFTY 50 P/E, P/B, dividend yield and closing values from NiftyIndices
(or from uploaded CSVs / a bundled data file), derives index EPS = Close / PE,
computes a rolling 3-year and 5-year EPS CAGR, PEG = PE / growth (in % points)
and charts the Z-score of PEG over the full history (P/E data starts 1999).

(c) Dr Shantanu Samanta. For education only - not investment advice.
"""

# ---------------------------------------------------------------- 1. Imports
import io
import json
import os
import time
from datetime import date, datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from plotly.subplots import make_subplots

# ---------------------------------------------------------------- 2. Page config
st.set_page_config(page_title="NIFTY PEG Z-Score", page_icon="📈", layout="wide")

APP_DIR = os.path.dirname(os.path.abspath(__file__))
BUNDLED_CSV = os.path.join(APP_DIR, "data", "nifty50_valuation.csv")

NI_BASE = "https://www.niftyindices.com"
NI_PEPB = NI_BASE + "/BackPage/getpepbHistoricaldataDBtoString"
NI_PRICE = NI_BASE + "/BackPage/getHistoricaldatatabletoString"
NI_HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"),
    "Accept": "application/json, text/javascript, */*; q=0.01",
    "Content-Type": "application/json; charset=UTF-8",
    "Origin": NI_BASE,
    "Referer": NI_BASE + "/reports/historical-data",
    "X-Requested-With": "XMLHttpRequest",
}
NI_MAPPING = "https://liveindexsa.niftyindices.com/assets/json/IndexMapping.json"
FIRST_PE_YEAR = 1999
CHUNK_YEARS = 5  # multi-year ranges are accepted; 5-year chunks keep each response small  # NiftyIndices P/E history for NIFTY 50 begins Jan 1999

ZONES = [  # (lower, upper, label, colour)
    (-np.inf, -2.0, "Deep value", "#1b7f3b"),
    (-2.0, -1.0, "Cheap", "#58b368"),
    (-1.0, 1.0, "Fair", "#9e9e9e"),
    (1.0, 2.0, "Expensive", "#f08c3a"),
    (2.0, np.inf, "Very expensive", "#d62828"),
]


# ---------------------------------------------------------------- 3. Helpers
def zone_of(z):
    if z is None or pd.isna(z):
        return "N/A", "#9e9e9e"
    for lo, hi, lab, col in ZONES:
        if lo <= z < hi:
            return lab, col
    return "N/A", "#9e9e9e"


def _norm(c: str) -> str:
    return "".join(ch for ch in str(c).lower() if ch.isalnum())


def standardise(df: pd.DataFrame) -> pd.DataFrame:
    """Map whatever column names a NiftyIndices CSV/JSON uses to date/close/pe/pb/dy."""
    mapping = {}
    for c in df.columns:
        n = _norm(c)
        if n in ("date", "historicaldate", "datetime", "timestamp"):
            mapping[c] = "date"
        elif n in ("close", "closingindexvalue", "closeprice", "nifty", "nifty50", "eodcloseindexval"):
            mapping[c] = "close"
        elif n in ("pe", "peratio", "p/e"):
            mapping[c] = "pe"
        elif n in ("pb", "pbratio"):
            mapping[c] = "pb"
        elif n.startswith("divyield") or n in ("dy", "dividendyield"):
            mapping[c] = "dy"
    out = df.rename(columns=mapping)
    keep = [c for c in ["date", "close", "pe", "pb", "dy"] if c in out.columns]
    out = out[keep].copy()
    if "date" not in out.columns:
        raise ValueError("No date column found.")
    out["date"] = pd.to_datetime(out["date"].astype(str).str.replace(r"^[A-Za-z]{3},\s*", "", regex=True),
                                 errors="coerce", dayfirst=True)
    for c in ["close", "pe", "pb", "dy"]:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c].astype(str).str.replace(",", "").str.strip(), errors="coerce")
    out = out.dropna(subset=["date"]).drop_duplicates("date").sort_values("date")
    return out


def merge_frames(frames):
    """Outer-join several standardised frames on date, first non-null wins per column."""
    base = None
    for f in frames:
        if f is None or f.empty:
            continue
        f = f.set_index("date")
        base = f if base is None else base.combine_first(f)
    if base is None:
        return pd.DataFrame()
    return base.reset_index().sort_values("date")


def _ni_session():
    s = requests.Session()
    s.headers.update({k: v for k, v in NI_HEADERS.items() if k != "Content-Type"})
    return s


def _trading_name(session, index_name: str) -> str:
    """NiftyIndices expects the 'trading' index name; map it from their public mapping file."""
    try:
        r = session.get(NI_MAPPING, timeout=20)
        mp = {str(i.get("Index_long_name", "")).strip().lower(): str(i.get("Trading_Index_Name", "")).strip()
              for i in r.json() if isinstance(i, dict)}
        return mp.get(index_name.strip().lower()) or index_name
    except Exception:
        return index_name


def _ni_post(session, url, trading_name, start, end):
    # cinfo must be a JSON string (double quotes) inside a JSON body - the current /BackPage/ API format
    cinfo = json.dumps({"name": trading_name, "startDate": start.strftime("%d-%b-%Y"),
                        "endDate": end.strftime("%d-%b-%Y"), "indexName": trading_name})
    r = session.post(url, json={"cinfo": cinfo}, timeout=40,
                     headers={"Content-Type": "application/json; charset=UTF-8"})
    r.raise_for_status()
    txt = r.content.decode("utf-8-sig", errors="replace").strip()
    if txt.startswith("<"):
        raise PermissionError("NiftyIndices returned a web page instead of data (blocked or redirected)")
    js = json.loads(txt)
    payload = js.get("d", js) if isinstance(js, dict) else js
    rows = json.loads(payload) if isinstance(payload, str) else payload
    if isinstance(rows, dict) and "error" in rows:
        raise ValueError(f"NiftyIndices error: {rows['error']}")
    return pd.DataFrame(rows)


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def fetch_niftyindices(index_name: str, start_year: int):
    """Fetch P/E-P/B-DY and closing values from NiftyIndices in multi-year chunks."""
    s = _ni_session()
    tname = _trading_name(s, index_name)
    pe_parts, px_parts, errors = [], [], []
    today = date.today()
    for y0 in range(start_year, today.year + 1, CHUNK_YEARS):
        a = date(y0, 1, 1)
        b = min(date(y0 + CHUNK_YEARS - 1, 12, 31), today)
        for url, bucket, lab in ((NI_PEPB, pe_parts, "P/E"), (NI_PRICE, px_parts, "Close")):
            for attempt in range(2):
                try:
                    d = _ni_post(s, url, tname, a, b)
                    if not d.empty:
                        bucket.append(standardise(d))
                    break
                except PermissionError as e:  # blocked: no point trying further chunks
                    errors.append(f"{a:%Y}-{b:%Y} {lab}: {e}")
                    pe = pd.concat(pe_parts) if pe_parts else pd.DataFrame()
                    px = pd.concat(px_parts) if px_parts else pd.DataFrame()
                    return merge_frames([pe, px]), errors
                except Exception as e:
                    if attempt == 1:
                        errors.append(f"{a:%Y}-{b:%Y} {lab}: {e}")
                    time.sleep(1.5)
            time.sleep(0.3)
    pe = pd.concat(pe_parts) if pe_parts else pd.DataFrame()
    px = pd.concat(px_parts) if px_parts else pd.DataFrame()
    return merge_frames([pe, px]), errors


def load_bundled():
    if os.path.exists(BUNDLED_CSV):
        try:
            return standardise(pd.read_csv(BUNDLED_CSV))
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()


def eps_cagr(eps: pd.Series, years: int) -> pd.Series:
    """CAGR of EPS between each date and the last available date <= (date - N years)."""
    s = eps.dropna()
    if s.empty:
        return pd.Series(index=eps.index, dtype=float)
    left = pd.DataFrame({"date": s.index, "eps": s.values})
    right = pd.DataFrame({"lag_date": s.index - pd.DateOffset(years=years), "date": s.index})
    past = pd.merge_asof(right.sort_values("lag_date"),
                         left.rename(columns={"date": "lag_date", "eps": "eps_past"}).sort_values("lag_date"),
                         on="lag_date", direction="backward", tolerance=pd.Timedelta(days=10))
    past = past.set_index("date")["eps_past"].reindex(s.index)
    with np.errstate(invalid="ignore", divide="ignore"):
        cagr = (s / past) ** (1.0 / years) - 1.0
    cagr[(past <= 0) | (s <= 0)] = np.nan
    return cagr.reindex(eps.index)


def zscore(x: pd.Series, mode: str, window_years: int, bpy: int = 250) -> tuple:
    """bpy = bars per year (250 daily, 52 weekly, 12 monthly)."""
    if mode == "Full history (expanding)":
        mu = x.expanding(min_periods=bpy).mean()
        sd = x.expanding(min_periods=bpy).std()
    else:
        w = f"{int(window_years * 365)}D"
        minp = int(window_years * bpy * 0.6)
        mu = x.rolling(w, min_periods=minp).mean()
        sd = x.rolling(w, min_periods=minp).std()
    return (x - mu) / sd, mu, sd


def build(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    d = df.dropna(subset=["close", "pe"]).copy()
    d = d[(d["pe"] > 0) & (d["close"] > 0)].set_index("date").sort_index()
    if cfg["freq"] == "Weekly":
        d = d.resample("W-FRI").last().dropna(subset=["close", "pe"])
    elif cfg["freq"] == "Monthly":
        d = d.resample("ME").last().dropna(subset=["close", "pe"])
    d["eps"] = d["close"] / d["pe"]
    if cfg["smooth"] > 1:
        d["eps_used"] = d["eps"].rolling(f"{cfg['smooth']}D", min_periods=1).median()
    else:
        d["eps_used"] = d["eps"]
    n = cfg["years"]
    d["cagr"] = eps_cagr(d["eps_used"], n) * 100.0          # % points
    g = d["cagr"].where(d["cagr"] >= cfg["min_growth"])
    d["peg"] = d["pe"] / g
    if cfg["cap"]:
        d["peg"] = d["peg"].clip(upper=cfg["cap"])
    bpy = {"Daily": 250, "Weekly": 52, "Monthly": 12}[cfg["freq"]]
    z, mu, sd = zscore(d["peg"].interpolate(limit=5, limit_area="inside") if cfg["fill"] else d["peg"],
                       cfg["zmode"], cfg["zwin"], bpy)
    d["peg_z"], d["peg_mu"], d["peg_sd"] = z, mu, sd
    pz, _, _ = zscore(d["pe"], cfg["zmode"], cfg["zwin"], bpy)
    d["pe_z"] = pz
    # forward returns for the back-test table
    for yrs in (1, 3, 5):
        fwd = pd.DataFrame({"date": d.index + pd.DateOffset(years=yrs)})
        look = pd.merge_asof(fwd, d["close"].rename("fwd").reset_index(), on="date",
                             direction="backward", tolerance=pd.Timedelta(days=10))
        val = look["fwd"].to_numpy(dtype=float, copy=True)
        val[(d.index + pd.DateOffset(years=yrs)) > d.index.max()] = np.nan
        d[f"fwd{yrs}y"] = ((val / d["close"].to_numpy()) ** (1 / yrs) - 1) * 100
    return d


def pct_bands(x: pd.Series, mode: str, window_years: int, bpy: int, qs=(0.10, 0.25, 0.50, 0.75, 0.90)):
    """Rolling or expanding percentile bands of a series."""
    out = {}
    for q in qs:
        if mode == "Full history (expanding)":
            out[q] = x.expanding(min_periods=bpy).quantile(q)
        else:
            out[q] = x.rolling(f"{int(window_years * 365)}D", min_periods=int(window_years * bpy * 0.6)).quantile(q)
    return pd.DataFrame(out)


def pct_rank_now(x: pd.Series, mode: str, window_years: int):
    s = x.dropna()
    if s.empty:
        return np.nan
    if mode != "Full history (expanding)":
        s = s[s.index >= s.index.max() - pd.DateOffset(years=window_years)]
    return (s < s.iloc[-1]).mean() * 100


def drawdown_episodes(d: pd.DataFrame, thresh_pct: float) -> pd.DataFrame:
    """NIFTY falls of at least thresh_pct from a closing high, with PEG Z at peak and trough."""
    close = d["close"]
    peak = close.cummax()
    seg = (close >= peak).cumsum()
    rows = []
    starts = close.groupby(seg).apply(lambda s: s.index[0])
    for k, s in close.groupby(seg):
        p_date = s.index[0]
        dd = s / s.iloc[0] - 1
        if dd.min() <= -thresh_pct / 100:
            t_date = dd.idxmin()
            nxt = starts[starts.index > k]
            rec = nxt.iloc[0] if len(nxt) else pd.NaT
            rows.append({
                "Peak date": p_date.date(), "Peak": round(s.iloc[0]), "Trough date": t_date.date(),
                "Trough": round(s.loc[t_date]), "Fall %": round(dd.min() * 100, 1),
                "PEG Z at peak": round(d.loc[p_date, "peg_z"], 2) if pd.notna(d.loc[p_date, "peg_z"]) else None,
                "PEG Z at trough": round(d.loc[t_date, "peg_z"], 2) if pd.notna(d.loc[t_date, "peg_z"]) else None,
                "Recovered on": rec.date() if pd.notna(rec) else "not yet",
                "_p": p_date, "_t": t_date,
            })
    return pd.DataFrame(rows)


def entry_backtest(d: pd.DataFrame, thr: float, cool_m: int):
    """Entries when PEG Z closes below thr. A fresh signal is the first close below thr at least
    cool_m months after the previous signal (a long cheap spell re-signals every cool_m months). Returns signals and a stats table."""
    z = d["peg_z"]
    below = z < thr
    sig_dates, last_sig = [], None
    for dt in d.index[below.fillna(False).to_numpy()]:
        if last_sig is None or dt >= last_sig + pd.DateOffset(months=cool_m):
            sig_dates.append(dt)
            last_sig = dt
    sig = d.loc[sig_dates, ["close", "peg", "peg_z", "fwd1y", "fwd3y", "fwd5y"]].copy()
    every = d.loc[below.fillna(False)]
    allb = d.dropna(subset=["peg_z"])
    rows = []
    for h in (1, 3, 5):
        col = f"fwd{h}y"
        for lab, src in (("Fresh signals", sig), (f"Every day Z < {thr:g}", every), ("All days (baseline)", allb)):
            v = src[col].dropna()
            tot = ((1 + v / 100) ** h - 1) * 100
            rows.append({"Horizon": f"{h}Y", "Entries": lab, "N": len(v),
                         "Avg CAGR %": v.mean(), "Median CAGR %": v.median(),
                         "Avg total return %": tot.mean(), "% positive": (v > 0).mean() * 100 if len(v) else np.nan,
                         "Worst CAGR %": v.min(), "Best CAGR %": v.max()})
    return sig, pd.DataFrame(rows).round(1)


def summary_table(d: pd.DataFrame, cfg: dict, fwd: dict) -> pd.DataFrame:
    v = d.dropna(subset=["peg"])
    last = d.dropna(subset=["peg_z"]).iloc[-1]
    zl, _ = zone_of(last["peg_z"])
    rows = [
        ("As of", f"{last.name:%d %b %Y}"),
        ("NIFTY close", f"{last['close']:,.0f}"),
        ("P/E  (Z)", f"{last['pe']:.2f}  ({last['pe_z']:+.2f})" if pd.notna(last["pe_z"]) else f"{last['pe']:.2f}"),
        ("Implied EPS (Close ÷ P/E)", f"{last['eps']:,.0f}"),
        (f"{cfg['years']}-year EPS CAGR", f"{last['cagr']:.1f}%"),
        ("PEG", f"{last['peg']:.2f}"),
        ("PEG Z-score", f"{last['peg_z']:+.2f}  → {zl}"),
        ("PEG percentile (baseline)", f"{pct_rank_now(d['peg'], cfg['zmode'], cfg['zwin']):.0f}th"),
        ("Baseline mean ± σ", f"{last['peg_mu']:.2f} ± {last['peg_sd']:.2f}"),
        ("PEG median (all history)", f"{v['peg'].median():.2f}"),
        ("PEG low (date)", f"{v['peg'].min():.2f}  ({v['peg'].idxmin():%b %Y})"),
        ("PEG high (date)", f"{v['peg'].max():.2f}  ({v['peg'].idxmax():%b %Y})"),
        ("History used", f"{d.index.min():%b %Y} – {d.index.max():%b %Y}"),
    ]
    if fwd:
        rows += [("Forward EPS growth (your estimate)", f"{fwd['g']:.1f}%"),
                 ("Forward PEG  (Z vs history)", f"{fwd['peg']:.2f}  ({fwd['z']:+.2f} → {zone_of(fwd['z'])[0]})")]
    return pd.DataFrame(rows, columns=["Metric", "Value"])


def make_pdf(d, cfg, summ, episodes, zone_tbl, sig=None, bt=None) -> bytes:
    """Colour PDF report: summary, charts (matplotlib), zone back-test, drawdowns."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak

    def fig_png(fig):
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        return buf

    # chart 1: NIFTY + PEG Z
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True, gridspec_kw={"height_ratios": [1, 1.2]})
    a1.semilogy(d.index, d["close"], color="#1f3b73", lw=1)
    for _, r in episodes.iterrows():
        a1.scatter([r["_t"]], [r["Trough"]], color="#d62828", marker="v", s=28, zorder=3)
    a1.set_title("NIFTY 50 (log) · ▼ drawdown troughs")
    for lo, hi, _, c in ZONES:
        a2.axhspan(max(lo, -4.5), min(hi, 4.5), color=c, alpha=0.12, lw=0)
    a2.plot(d.index, d["peg_z"].clip(-4.5, 4.5), color="#1f3b73", lw=1.1)
    a2.axhline(0, color="#555", lw=0.8)
    a2.set_ylim(-4.5, 4.5)
    a2.set_title(f"PEG Z-score ({cfg['years']}Y EPS CAGR, {cfg['zmode'].lower()}"
                 f"{'' if cfg['zmode'] != 'Rolling window' else f', {cfg['zwin']}Y'})")
    c1 = fig_png(fig)
    # chart 2: PEG with percentile bands
    pb = pct_bands(d["peg"], cfg["zmode"], cfg["zwin"], {"Daily": 250, "Weekly": 52, "Monthly": 12}[cfg["freq"]])
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.fill_between(pb.index, pb[0.10], pb[0.90], color="#9ecae1", alpha=0.35, label="10–90th pct")
    ax.fill_between(pb.index, pb[0.25], pb[0.75], color="#4292c6", alpha=0.35, label="25–75th pct")
    ax.plot(pb.index, pb[0.50], color="#555", lw=0.8, ls="--", label="median")
    ax.plot(d.index, d["peg"], color="#1f3b73", lw=1.1, label="PEG")
    ax.legend(loc="upper left", fontsize=7, ncol=4)
    ax.set_title("PEG with percentile bands")
    c2 = fig_png(fig)

    ss = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=ss["Title"], textColor=colors.HexColor("#1f3b73"), fontSize=18)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], textColor=colors.HexColor("#1f3b73"))
    small = ParagraphStyle("s", parent=ss["Normal"], fontSize=7.5, textColor=colors.HexColor("#555555"))

    def tbl(df, col_w=None, zone_col=None):
        data = [list(df.columns)] + [[str(x) for x in r] for r in df.values.tolist()]
        t = Table(data, colWidths=col_w, repeatRows=1)
        st_ = [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f3b73")),
               ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
               ("FONTSIZE", (0, 0), (-1, -1), 8),
               ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#c8d1e0")),
               ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f3f6fb")])]
        if zone_col is not None:
            for i, r in enumerate(df.values.tolist(), 1):
                col = dict((z[2], z[3]) for z in ZONES).get(str(r[zone_col]))
                if col:
                    st_.append(("BACKGROUND", (zone_col, i), (zone_col, i), colors.HexColor(col)))
                    st_.append(("TEXTCOLOR", (zone_col, i), (zone_col, i), colors.white))
        t.setStyle(TableStyle(st_))
        return t

    last_z = d["peg_z"].dropna().iloc[-1]
    zl, zc = zone_of(last_z)
    banner = Table([[f"{zl}   ·   PEG Z = {last_z:+.2f}"]], colWidths=[180 * mm])
    banner.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(zc)),
                                ("TEXTCOLOR", (0, 0), (-1, -1), colors.white),
                                ("FONTSIZE", (0, 0), (-1, -1), 13), ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                                ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    zt = zone_tbl.reset_index().rename(columns={"zone": "Zone"})
    ep = episodes.drop(columns=["_p", "_t"]) if not episodes.empty else episodes

    story = [Paragraph("NIFTY 50 — PEG Z-Score Report", h1),
             Paragraph(f"Generated {datetime.now():%d %b %Y %H:%M} · Data: NSE Indices Ltd (niftyindices.com)", small),
             Spacer(1, 6), banner, Spacer(1, 8),
             Paragraph("Summary", h2), tbl(summ, [70 * mm, 110 * mm]), Spacer(1, 6),
             Image(c1, width=180 * mm, height=111 * mm), PageBreak(),
             Image(c2, width=180 * mm, height=65 * mm),
             Paragraph("Forward NIFTY returns by PEG zone", h2), tbl(zt, zone_col=0),
             Paragraph("Overlapping windows, price return only; descriptive, not a statistically independent test.", small)]
    if bt is not None and sig is not None and not sig.empty:
        fig, ax = plt.subplots(figsize=(10, 3.4))
        labs = list(dict.fromkeys(bt["Entries"]))
        cols_ = ["#1b7f3b", "#58b368", "#9e9e9e"]
        for i, lab in enumerate(labs):
            sub = bt[bt["Entries"] == lab]
            xs = np.arange(3) + (i - 1) * 0.27
            ax.bar(xs, sub["Avg CAGR %"], width=0.26, color=cols_[i], label=lab)
            for x_, v_ in zip(xs, sub["Avg CAGR %"]):
                if pd.notna(v_):
                    ax.text(x_, v_, f"{v_:.1f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(range(3), ["1Y", "3Y", "5Y"]); ax.axhline(0, color="#333", lw=0.8)
        ax.set_ylabel("Avg CAGR %"); ax.legend(fontsize=7)
        ax.set_title(f"NIFTY return after entry when PEG Z < {cfg['thr']:g}")
        c3 = fig_png(fig)
        story += [PageBreak(), Paragraph(f"Entry back-test: buy when PEG Z < {cfg['thr']:g}", h2),
                  Image(c3, width=180 * mm, height=61 * mm),
                  tbl(bt[["Horizon", "Entries", "N", "Avg CAGR %", "Median CAGR %", "Avg total return %",
                          "% positive", "Worst CAGR %", "Best CAGR %"]]),
                  Spacer(1, 6)]
        sl = sig.reset_index().rename(columns={"index": "date"})
        sl = pd.DataFrame({"Signal date": [x.strftime("%d %b %Y") for x in sig.index],
                           "NIFTY": sig["close"].round(0).astype(int), "PEG Z": sig["peg_z"].round(2),
                           "1Y %": sig["fwd1y"].round(1), "3Y CAGR %": sig["fwd3y"].round(1),
                           "5Y CAGR %": sig["fwd5y"].round(1)}).fillna("—")
        story += [tbl(sl)]
    if not ep.empty:
        story += [Paragraph(f"NIFTY drawdowns of {cfg['dd']:.0f}% or more", h2), tbl(ep)]
    story += [Spacer(1, 8), Paragraph(
        "Method: implied EPS = Close ÷ P/E (rolling-median smoothed); PEG = P/E ÷ rolling "
        f"{cfg['years']}-year EPS CAGR in % points (undefined below {cfg['min_growth']}% growth"
        f"{'' if not cfg['cap'] else f', capped at {cfg['cap']}'}); Z = (PEG − mean) ÷ σ over the baseline. "
        "NSE moved NIFTY P/E from standalone to consolidated earnings from 31-Mar-2021. "
        "© Dr Shantanu Samanta · Educational tool, not investment advice.", small)]
    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm,
                      topMargin=14 * mm, bottomMargin=14 * mm).build(story)
    return buf.getvalue()


def zone_bands(fig, row, col, x0, x1):
    for lo, hi, _, colr in ZONES:
        y0 = max(lo, -4.5)
        y1 = min(hi, 4.5)
        fig.add_hrect(y0=y0, y1=y1, fillcolor=colr, opacity=0.10, line_width=0, row=row, col=col)
    for y in (-2, -1, 0, 1, 2):
        fig.add_hline(y=y, line_dash="dot" if y else "solid", line_color="#777", line_width=1,
                      row=row, col=col)


# ---------------------------------------------------------------- 4. UI
def sidebar():
    st.sidebar.header("⚙️ Settings")
    src = st.sidebar.radio("Data source",
                           ["Bundled file + live top-up", "Live fetch (NiftyIndices)", "Upload CSV(s)"],
                           help="Live fetch can be blocked from cloud servers; upload the NiftyIndices "
                                "'P/E, P/B & Div Yield' and 'Price' CSVs if so.")
    index_name = st.sidebar.text_input("Index name (as on NiftyIndices)", "NIFTY 50")
    start_year = st.sidebar.number_input("Fetch from year", FIRST_PE_YEAR, date.today().year,
                                         FIRST_PE_YEAR, step=1)
    st.sidebar.markdown("---")
    st.sidebar.subheader("PEG settings")
    years = st.sidebar.radio("EPS CAGR window", [3, 5], index=0, horizontal=True,
                             format_func=lambda v: f"{v}-year")
    min_growth = st.sidebar.number_input("Minimum growth for valid PEG (%)", 0.0, 20.0, 2.0, 0.5,
                                         help="Below this, PEG is undefined (blows up or turns negative).")
    cap = st.sidebar.number_input("Cap PEG at (0 = no cap)", 0.0, 50.0, 5.0, 0.5,
                                  help="Stops near-zero-growth spikes from dominating the Z-score.")
    smooth = st.sidebar.slider("EPS smoothing (rolling median, days)", 1, 90, 21,
                               help="Index EPS = Close/PE is noisy day to day; a median tames it.")
    freq = st.sidebar.radio("Calculation frequency", ["Daily", "Weekly", "Monthly"], index=1, horizontal=True)
    st.sidebar.markdown("---")
    st.sidebar.subheader("Z-score settings")
    zmode = st.sidebar.radio("Z-score baseline", ["Rolling window", "Full history (expanding)"])
    zwin = st.sidebar.slider("Rolling window (years)", 3, 20, 10, disabled=zmode != "Rolling window")
    fill = st.sidebar.checkbox("Bridge short PEG gaps (≤5 bars)", True)
    st.sidebar.markdown("---")
    st.sidebar.subheader("Charts & extras")
    bands = st.sidebar.radio("PEG bands", ["Percentile (10/25/50/75/90)", "Mean ± 1σ / 2σ"], index=0)
    dd = st.sidebar.slider("Mark NIFTY drawdowns of at least (%)", 10, 50, 20, 5)
    thr = st.sidebar.number_input("Entry back-test: buy when PEG Z is below", -3.0, 1.0, -1.0, 0.25)
    cool = st.sidebar.slider("Gap between fresh signals (months)", 1, 24, 6,
                             help="After a signal, ignore new ones for this long so one cheap spell isn't counted many times.")
    use_fwd = st.sidebar.checkbox("Add a forward EPS growth estimate", False,
                                  help="e.g. consensus NIFTY EPS growth for the next 1–2 years")
    fwd_g = st.sidebar.number_input("Forward EPS growth (% p.a.)", 1.0, 40.0, 12.0, 0.5, disabled=not use_fwd)
    return dict(src=src, index_name=index_name, start_year=int(start_year), years=years,
                min_growth=min_growth, cap=cap or None, smooth=smooth, freq=freq,
                zmode=zmode, zwin=zwin, fill=fill, bands=bands, dd=dd, thr=thr, cool=cool,
                fwd_g=fwd_g if use_fwd else None)


def get_data(cfg):
    errs = []
    if cfg["src"] == "Upload CSV(s)":
        files = st.file_uploader("Upload NiftyIndices CSVs (P/E-P/B-Div Yield file and Price/Close file, "
                                 "or one merged file with Date, Close, P/E)", type=["csv"],
                                 accept_multiple_files=True)
        if not files:
            st.info("Upload at least one CSV to continue. Columns needed: Date, Close and P/E "
                    "(P/B and Div Yield optional).")
            st.stop()
        frames = []
        for f in files:
            try:
                frames.append(standardise(pd.read_csv(f)))
            except Exception as e:
                st.error(f"{f.name}: {e}")
        return merge_frames(frames), errs

    if cfg["src"] == "Live fetch (NiftyIndices)":
        with st.spinner("Fetching history from NiftyIndices year by year (first run ~1 min)…"):
            df, errs = fetch_niftyindices(cfg["index_name"], cfg["start_year"])
        return df, errs

    # bundled + top-up
    base = load_bundled()
    if base.empty:
        with st.spinner("No bundled data yet — fetching full history from NiftyIndices (about 30 s)…"):
            df, errs = fetch_niftyindices(cfg["index_name"], cfg["start_year"])
        if df is None or df.empty or not {"close", "pe"}.issubset(df.columns):
            st.error("NiftyIndices didn't return data to this server. Choose **Upload CSV(s)** in the sidebar and "
                     "upload the NIFTY 50 'P/E, P/B & Div Yield' and 'Historical Index Data' CSVs "
                     "from niftyindices.com/reports/historical-data.")
            if errs:
                st.caption("Details: " + "; ".join(errs[:4]))
            st.stop()
        return df, errs
    last = base["date"].max()
    if (pd.Timestamp.today() - last).days > 3:
        with st.spinner(f"Trying to top up data after {last:%d-%b-%Y}…"):
            top, terrs = fetch_niftyindices(cfg["index_name"], last.year)
        if top is not None and not top.empty:
            base = merge_frames([base, top])
        else:
            st.info(f"Using bundled data up to {last:%d %b %Y} (NiftyIndices top-up not reachable from this server). "
                    "Upload newer CSVs in the sidebar's 'Upload CSV(s)' mode to extend it.")
    return base, errs


def main():
    st.title("📈 NIFTY 50 — PEG Z-Score")
    st.caption("PEG = P/E ÷ (rolling EPS CAGR in % points), where index EPS = Close ÷ P/E. "
               "Z-score shows how stretched today's PEG is versus its own history.")
    cfg = sidebar()
    df, errs = get_data(cfg)
    if errs:
        with st.expander(f"⚠️ {len(errs)} fetch issue(s) — click for details"):
            st.write(errs[:50])
    if df is None or df.empty or not {"close", "pe"}.issubset(df.columns):
        st.error("Could not get Date + Close + P/E data. If live fetch is blocked from this server, "
                 "download the CSVs from niftyindices.com/reports/historical-data and use 'Upload CSV(s)'.")
        st.stop()

    d = build(df, cfg)
    if d["peg_z"].dropna().empty:
        st.error("Not enough history to compute the PEG Z-score with these settings.")
        st.stop()

    last = d.dropna(subset=["peg_z"]).iloc[-1]
    last_any = d.iloc[-1]
    zl, zc = zone_of(last["peg_z"])
    bpy = {"Daily": 250, "Weekly": 52, "Monthly": 12}[cfg["freq"]]

    # forward estimate: today's P/E over your expected growth, scored on the historical PEG baseline
    fwd = {}
    if cfg["fwd_g"]:
        fpeg = last_any["pe"] / cfg["fwd_g"]
        if cfg["cap"]:
            fpeg = min(fpeg, cfg["cap"])
        fwd = {"g": cfg["fwd_g"], "peg": fpeg, "z": (fpeg - last["peg_mu"]) / last["peg_sd"]}

    episodes = drawdown_episodes(d, cfg["dd"])
    b = d.dropna(subset=["peg_z"]).copy()
    b["zone"] = [zone_of(v)[0] for v in b["peg_z"]]
    zone_tbl = (b.groupby("zone")
                .agg(**{"Share of time %": ("peg_z", lambda s_: len(s_) / len(b) * 100),
                        "Avg next-1Y return %": ("fwd1y", "mean"),
                        "% of 1Y windows positive": ("fwd1y", lambda s_: (s_.dropna() > 0).mean() * 100),
                        "Avg next-3Y CAGR %": ("fwd3y", "mean"),
                        "Avg next-5Y CAGR %": ("fwd5y", "mean"),
                        "Observations": ("peg_z", "size")})
                .reindex([z[2] for z in ZONES]).dropna(how="all").round(1))
    summ = summary_table(d, cfg, fwd)
    sig, bt = entry_backtest(d, cfg["thr"], cfg["cool"])

    # ---- headline cards
    st.markdown(
        f"<div style='padding:14px 18px;border-radius:10px;background:{zc}22;border-left:8px solid {zc}'>"
        f"<b style='font-size:1.25rem;color:{zc}'>{zl}</b> &nbsp;·&nbsp; PEG Z = <b>{last['peg_z']:+.2f}</b> "
        f"as of {last.name:%d %b %Y} &nbsp;·&nbsp; data till {d.index.max():%d %b %Y}</div>",
        unsafe_allow_html=True)
    c = st.columns(7 if fwd else 6)
    c[0].metric("NIFTY close", f"{last_any['close']:,.0f}")
    c[1].metric("P/E", f"{last_any['pe']:.2f}")
    c[2].metric("Index EPS", f"{last_any['eps']:,.0f}")
    c[3].metric(f"{cfg['years']}Y EPS CAGR", f"{last_any['cagr']:.1f}%" if pd.notna(last_any['cagr']) else "n/a")
    c[4].metric("PEG", f"{last['peg']:.2f}", help="Latest valid PEG")
    c[5].metric("PEG mean ± σ", f"{last['peg_mu']:.2f} ± {last['peg_sd']:.2f}")
    if fwd:
        c[6].metric("Forward PEG (Z)", f"{fwd['peg']:.2f}", f"Z {fwd['z']:+.2f} · {zone_of(fwd['z'])[0]}",
                    delta_color="off", help=f"Today's P/E ÷ your {fwd['g']:.1f}% forward EPS growth")

    tabs = st.tabs(["PEG Z-score", f"Entry back-test (Z < {cfg['thr']:g})", "PEG & bands", "EPS & growth",
                    "P/E · P/B · DY", "Drawdowns", "Summary & zones", "Data & export"])

    # ---- Tab 1: Z-score with NIFTY
    with tabs[0]:
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.45, 0.55], vertical_spacing=0.04,
                            subplot_titles=("NIFTY 50 (log), coloured by PEG zone", "PEG Z-score"))
        zz = d["peg_z"]
        colours = [zone_of(v)[1] for v in zz]
        fig.add_trace(go.Scatter(x=d.index, y=d["close"], mode="lines", line=dict(color="#bbb", width=1),
                                 name="NIFTY", showlegend=False), 1, 1)
        fig.add_trace(go.Scatter(x=d.index, y=d["close"], mode="markers", marker=dict(color=colours, size=3),
                                 name="Zone", showlegend=False,
                                 customdata=np.c_[zz.round(2)],
                                 hovertemplate="%{x|%d %b %Y}<br>NIFTY %{y:,.0f}<br>PEG Z %{customdata[0]}"), 1, 1)
        fig.add_trace(go.Scatter(x=d.index, y=zz.clip(-4.5, 4.5), mode="lines", line=dict(color="#1f3b73", width=1.6),
                                 name="PEG Z"), 2, 1)
        if cfg["years"] and "pe_z" in d:
            fig.add_trace(go.Scatter(x=d.index, y=d["pe_z"], mode="lines", line=dict(color="#8e44ad", width=1, dash="dot"),
                                     name="P/E Z (for comparison)", visible="legendonly"), 2, 1)
        if not episodes.empty:
            fig.add_trace(go.Scatter(x=episodes["_t"], y=episodes["Trough"], mode="markers+text",
                                     marker=dict(symbol="triangle-down", color="#d62828", size=11),
                                     text=[f"{v:.0f}%" for v in episodes["Fall %"]], textposition="bottom center",
                                     textfont=dict(size=9, color="#d62828"),
                                     name=f"Drawdown ≥{cfg['dd']}% trough",
                                     customdata=episodes[["PEG Z at peak", "PEG Z at trough"]].values,
                                     hovertemplate="Trough %{x|%d %b %Y}<br>NIFTY %{y:,.0f}<br>"
                                                   "PEG Z at peak %{customdata[0]}<br>at trough %{customdata[1]}"), 1, 1)
            fig.add_trace(go.Scatter(x=episodes["_p"], y=episodes["Peak"], mode="markers",
                                     marker=dict(symbol="triangle-up", color="#1f3b73", size=9),
                                     name="Pre-fall peak"), 1, 1)
        zone_bands(fig, 2, 1, d.index.min(), d.index.max())
        if fwd:
            fig.add_trace(go.Scatter(x=[d.index.max()], y=[max(min(fwd["z"], 4.5), -4.5)], mode="markers",
                                     marker=dict(symbol="star", size=14, color="#e07a1f"),
                                     name="Forward PEG Z (your estimate)"), 2, 1)
        fig.update_yaxes(type="log", row=1, col=1)
        fig.update_yaxes(range=[-4.5, 4.5], row=2, col=1)
        fig.update_layout(height=720, hovermode="x unified", margin=dict(t=40, b=10),
                          legend=dict(orientation="h", y=-0.05))
        st.plotly_chart(fig, width="stretch")
        st.markdown(" ".join(f"<span style='background:{col};color:white;padding:2px 8px;border-radius:6px;"
                             f"margin-right:6px'>{lab}: {'≤' if lo == -np.inf else ''}"
                             f"{hi if lo == -np.inf else lo}{'' if hi == np.inf or lo == -np.inf else ' to ' + str(hi)}"
                             f"{'+' if hi == np.inf else ''}</span>"
                             for lo, hi, lab, col in ZONES), unsafe_allow_html=True)

    # ---- Tab: entry back-test
    with tabs[1]:
        st.markdown(f"**Rule:** buy NIFTY when PEG Z closes below **{cfg['thr']:g}**; a fresh signal needs "
                    f"**{cfg['cool']} months** since the previous one. Returns are NIFTY price returns "
                    "(dividends excluded), shown as CAGR and total return.")
        if sig.empty:
            st.info("No entries at this threshold — try a higher one (e.g. −0.5).")
        else:
            # chart A: NIFTY with entry markers
            fa = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.6, 0.4], vertical_spacing=0.05,
                               subplot_titles=("NIFTY 50 (log) with entry signals", "PEG Z-score"))
            fa.add_trace(go.Scatter(x=d.index, y=d["close"], line=dict(color="#1f3b73", width=1.1), name="NIFTY"), 1, 1)
            fa.add_trace(go.Scatter(x=sig.index, y=sig["close"], mode="markers",
                                    marker=dict(symbol="triangle-up", size=12, color="#1b7f3b",
                                                line=dict(color="white", width=1)),
                                    name="Entry",
                                    customdata=sig[["peg_z", "fwd1y", "fwd3y", "fwd5y"]].round(1).values,
                                    hovertemplate="%{x|%d %b %Y} · NIFTY %{y:,.0f}<br>PEG Z %{customdata[0]}"
                                                  "<br>1Y %{customdata[1]}% · 3Y CAGR %{customdata[2]}% · "
                                                  "5Y CAGR %{customdata[3]}%<extra></extra>"), 1, 1)
            fa.add_trace(go.Scatter(x=d.index, y=d["peg_z"].clip(-4.5, 4.5), line=dict(color="#555", width=1),
                                    name="PEG Z", showlegend=False), 2, 1)
            fa.add_hline(y=cfg["thr"], line_color="#1b7f3b", line_dash="dash", row=2, col=1)
            fa.add_trace(go.Scatter(x=sig.index, y=sig["peg_z"], mode="markers",
                                    marker=dict(color="#1b7f3b", size=7), showlegend=False), 2, 1)
            fa.update_yaxes(type="log", row=1, col=1)
            fa.update_layout(height=620, hovermode="closest", legend=dict(orientation="h", y=1.06))
            st.plotly_chart(fa, width="stretch")

            # chart B: average & median CAGR by horizon vs baseline
            fb = go.Figure()
            pal = {"Fresh signals": "#1b7f3b", f"Every day Z < {cfg['thr']:g}": "#58b368",
                   "All days (baseline)": "#9e9e9e"}
            for lab, col in pal.items():
                sub = bt[bt["Entries"] == lab]
                fb.add_trace(go.Bar(x=sub["Horizon"], y=sub["Avg CAGR %"], name=lab, marker_color=col,
                                    text=[f"{v:.1f}%<br>{p:.0f}% +ve" if pd.notna(v) else "" for v, p in
                                          zip(sub["Avg CAGR %"], sub["% positive"])],
                                    textposition="outside"))
            fb.update_layout(barmode="group", height=420, yaxis_title="Average CAGR %",
                             title="Average annualised NIFTY return after entry — 1, 3 and 5 years")
            st.plotly_chart(fb, width="stretch")

            # chart C: each signal's outcome
            fc = go.Figure()
            for h, col in ((1, "#a1d99b"), (3, "#41ab5d"), (5, "#006d2c")):
                fc.add_trace(go.Bar(x=sig.index.strftime("%b %Y"), y=sig[f"fwd{h}y"], name=f"{h}Y CAGR %",
                                    marker_color=col))
            fc.add_hline(y=0, line_color="#333")
            fc.update_layout(barmode="group", height=420, yaxis_title="CAGR %",
                             title="Outcome of each fresh signal (blank = horizon not reached yet)")
            st.plotly_chart(fc, width="stretch")

            st.subheader("Return statistics")
            st.dataframe(bt, width="stretch", hide_index=True)
            st.subheader("Signal list")
            sl = sig.rename(columns={"close": "NIFTY", "peg": "PEG", "peg_z": "PEG Z", "fwd1y": "1Y return %",
                                     "fwd3y": "3Y CAGR %", "fwd5y": "5Y CAGR %"}).round(2)
            sl.index = sl.index.strftime("%d %b %Y")
            st.dataframe(sl, width="stretch")
            st.caption("‘Every day’ rows count every bar below the threshold (heavily overlapping windows); "
                       "‘Fresh signals’ are closer to what a real investor would act on. Past behaviour is "
                       "no guarantee of future returns.")

    # ---- Tab 2: PEG with percentile or sigma bands
    with tabs[2]:
        fig = go.Figure()
        if cfg["bands"].startswith("Percentile"):
            pb = pct_bands(d["peg"], cfg["zmode"], cfg["zwin"], bpy)
            for lo_q, hi_q, col in ((0.10, 0.90, "rgba(158,202,225,0.35)"), (0.25, 0.75, "rgba(66,146,198,0.35)")):
                fig.add_trace(go.Scatter(x=pb.index, y=pb[hi_q], mode="lines", line=dict(width=0),
                                         showlegend=False, hoverinfo="skip"))
                fig.add_trace(go.Scatter(x=pb.index, y=pb[lo_q], mode="lines", line=dict(width=0), fill="tonexty",
                                         fillcolor=col, name=f"{int(lo_q*100)}–{int(hi_q*100)}th percentile"))
            fig.add_trace(go.Scatter(x=pb.index, y=pb[0.5], mode="lines", line=dict(color="#555", width=1, dash="dash"),
                                     name="median"))
            st.caption(f"Current PEG sits at the **{pct_rank_now(d['peg'], cfg['zmode'], cfg['zwin']):.0f}th "
                       f"percentile** of its baseline.")
        else:
            for k, col in ((2, "#d62828"), (1, "#f08c3a"), (-1, "#58b368"), (-2, "#1b7f3b")):
                fig.add_trace(go.Scatter(x=d.index, y=d["peg_mu"] + k * d["peg_sd"], mode="lines",
                                         line=dict(color=col, width=1, dash="dash"), name=f"mean {k:+d}σ"))
            fig.add_trace(go.Scatter(x=d.index, y=d["peg_mu"], mode="lines", line=dict(color="#555", width=1),
                                     name="mean"))
        if fwd:
            fig.add_trace(go.Scatter(x=[d.index.max()], y=[fwd["peg"]], mode="markers",
                                     marker=dict(symbol="star", size=14, color="#e07a1f"), name="Forward PEG"))
        fig.add_trace(go.Scatter(x=d.index, y=d["peg"], mode="lines", line=dict(color="#1f3b73", width=1.8),
                                 name=f"PEG ({cfg['years']}Y)"))
        fig.update_layout(height=520, hovermode="x unified", yaxis_title="PEG",
                          title=f"PEG using {cfg['years']}-year EPS CAGR (capped at {cfg['cap']})"
                          if cfg["cap"] else f"PEG using {cfg['years']}-year EPS CAGR")
        st.plotly_chart(fig, width="stretch")
        other = build(df, {**cfg, "years": 5 if cfg["years"] == 3 else 3})
        f2 = go.Figure()
        f2.add_trace(go.Scatter(x=d.index, y=d["peg"], name=f"PEG {cfg['years']}Y", line=dict(color="#1f3b73")))
        f2.add_trace(go.Scatter(x=other.index, y=other["peg"], name=f"PEG {5 if cfg['years']==3 else 3}Y",
                                line=dict(color="#e07a1f")))
        f2.update_layout(height=380, hovermode="x unified", title="3-year vs 5-year PEG")
        st.plotly_chart(f2, width="stretch")

    # ---- Tab 3: EPS & growth
    with tabs[3]:
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Scatter(x=d.index, y=d["eps"], name="EPS (Close/PE)", line=dict(color="#bbb", width=1)))
        fig.add_trace(go.Scatter(x=d.index, y=d["eps_used"], name="EPS used (smoothed)",
                                 line=dict(color="#1f3b73", width=1.8)))
        fig.add_trace(go.Scatter(x=d.index, y=d["cagr"], name=f"{cfg['years']}Y EPS CAGR %",
                                 line=dict(color="#e07a1f", width=1.5)), secondary_y=True)
        fig.add_hline(y=cfg["min_growth"], line_dash="dot", line_color="#d62828", secondary_y=True)
        fig.update_yaxes(title_text="EPS (₹ index points)", type="log", secondary_y=False)
        fig.update_yaxes(title_text="CAGR %", secondary_y=True)
        fig.update_layout(height=520, hovermode="x unified")
        st.plotly_chart(fig, width="stretch")
        st.caption("Red dotted line = minimum growth; below it PEG is treated as undefined. "
                   "Note: NSE switched NIFTY P/E from standalone to consolidated earnings from 31-Mar-2021, "
                   "which shows up as a step in derived EPS and briefly lifts growth.")

    # ---- Tab 4: valuation basics
    with tabs[4]:
        cols = [c for c in ["pe", "pb", "dy"] if c in d.columns and d[c].notna().any()]
        fig = make_subplots(rows=len(cols), cols=1, shared_xaxes=True, vertical_spacing=0.05,
                            subplot_titles=[{"pe": "P/E", "pb": "P/B", "dy": "Dividend yield %"}[c] for c in cols])
        for i, c_ in enumerate(cols, 1):
            fig.add_trace(go.Scatter(x=d.index, y=d[c_], name=c_.upper(), line=dict(width=1.4)), i, 1)
            fig.add_hline(y=d[c_].mean(), line_dash="dot", line_color="#777", row=i, col=1)
        fig.update_layout(height=260 * len(cols), hovermode="x unified", showlegend=False)
        st.plotly_chart(fig, width="stretch")

    # ---- Tab 5: drawdowns
    with tabs[5]:
        ddser = (d["close"] / d["close"].cummax() - 1) * 100
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.05,
                            subplot_titles=("NIFTY drawdown from closing high (%)", "PEG Z-score"))
        fig.add_trace(go.Scatter(x=d.index, y=ddser, fill="tozeroy", line=dict(color="#d62828", width=1),
                                 name="Drawdown %"), 1, 1)
        fig.add_hline(y=-cfg["dd"], line_dash="dot", line_color="#555", row=1, col=1)
        fig.add_trace(go.Scatter(x=d.index, y=d["peg_z"].clip(-4.5, 4.5), line=dict(color="#1f3b73", width=1.3),
                                 name="PEG Z"), 2, 1)
        for _, r in episodes.iterrows():
            fig.add_vrect(x0=r["_p"], x1=r["_t"], fillcolor="#d62828", opacity=0.08, line_width=0)
        zone_bands(fig, 2, 1, d.index.min(), d.index.max())
        fig.update_yaxes(range=[-4.5, 4.5], row=2, col=1)
        fig.update_layout(height=640, hovermode="x unified", showlegend=False)
        st.plotly_chart(fig, width="stretch")
        if episodes.empty:
            st.info(f"No NIFTY falls of {cfg['dd']}% or more in this history.")
        else:
            st.dataframe(episodes.drop(columns=["_p", "_t"]), width="stretch", hide_index=True)
            st.caption("Shaded spans run from the pre-fall closing high to the trough. Compare PEG Z at the peak "
                       "with where it ended at the trough.")

    # ---- Tab 6: summary + back-test
    with tabs[6]:
        l, r = st.columns([1, 1.4])
        with l:
            st.subheader("Summary")
            st.dataframe(summ, width="stretch", hide_index=True)
        with r:
            st.subheader("Forward NIFTY returns by PEG zone")
            st.dataframe(zone_tbl, width="stretch")
            st.caption("Forward NIFTY price returns (no dividends) from each bar, grouped by that bar's PEG zone. "
                       "Overlapping windows — treat as descriptive, not a statistically independent test.")

    # ---- Tab 7: data & export
    with tabs[7]:
        show = d[[c_ for c_ in ["close", "pe", "pb", "dy", "eps", "eps_used", "cagr", "peg", "peg_mu", "peg_sd",
                                "peg_z", "pe_z"] if c_ in d.columns]]
        st.dataframe(show.iloc[::-1].round(3), width="stretch", height=420)
        c1, c2, c3 = st.columns(3)
        c1.download_button("⬇️ PEG-Z table (CSV)", show.to_csv().encode(),
                           f"nifty_peg_z_{datetime.now():%Y%m%d}.csv", "text/csv")
        raw = df[[c_ for c_ in ["date", "close", "pe", "pb", "dy"] if c_ in df.columns]]
        c2.download_button("⬇️ Raw data → data/nifty50_valuation.csv",
                           raw.to_csv(index=False).encode(), "nifty50_valuation.csv", "text/csv",
                           help="Commit this file to your repo's data/ folder so the app loads instantly "
                                "and only tops up new days.")
        if c3.button("📄 Build PDF report"):
            with st.spinner("Building PDF…"):
                try:
                    st.session_state["pdf"] = make_pdf(d, cfg, summ, episodes, zone_tbl, sig, bt)
                except Exception as e:
                    st.error(f"PDF failed: {e}")
        if st.session_state.get("pdf"):
            c3.download_button("⬇️ Download PDF", st.session_state["pdf"],
                               f"NIFTY_PEG_Z_report_{datetime.now():%Y%m%d}.pdf", "application/pdf")

    st.markdown("---")
    st.caption("Data: NSE Indices Ltd (niftyindices.com). P/E history starts 1999. "
               "© Dr Shantanu Samanta · Educational tool, not investment advice.")


# ---------------------------------------------------------------- 5. Run
if __name__ == "__main__":
    main()
