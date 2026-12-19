"""
Index (Market Cap & Sector Wise) Valuation and Relative Strength Dashboard (Streamlit App)
--------------------
All NIFTY equity indices: PEG, P/E, P/B, P/B-to-growth, dividend yield,
earnings yield and bond-equity gap Z-scores, plus relative strength / RRG
rotation vs NIFTY 500 or NIFTY 50.

(c) Dr Shantanu Samanta. For education only - not investment advice.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from core.analytics import compute_screener_summaries, compute_series_and_summary
from core.nifty_client import IndexInfo, NiftyIndicesClient
from core.rs_analytics import (
    compute_relative_strength_series,
    compute_universe_relative_strength,
)
from core.owner import owner_gate
from core.storage import IndexStorage
from core.updater import update_index
from core.peg_cagr import ZONES, build_peg, entry_backtest, zone_of

st.set_page_config(
    page_title="Index Valuation & RS Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={"About": "Index (Market Cap & Sector Wise) Valuation and Relative Strength Dashboard · © Dr Shantanu Samanta · "
                         "Educational tool, not investment advice."},
)

AUTHOR_LINE = "© Dr Shantanu Samanta · Educational tool, not investment advice."

# Pastel blue / pink / violet theme with card-style sections
st.markdown(
    """
    <style>
      /* ---------- page background ---------- */
      .stApp {
        background:
          radial-gradient(1200px 700px at 0% 0%, rgba(147, 197, 253, 0.55), transparent 60%),
          radial-gradient(1000px 700px at 100% 10%, rgba(249, 168, 212, 0.50), transparent 60%),
          radial-gradient(1100px 800px at 50% 100%, rgba(196, 181, 253, 0.55), transparent 60%),
          linear-gradient(135deg, #e0f2fe 0%, #fce7f3 50%, #ede9fe 100%);
        background-attachment: fixed;
      }
      [data-testid="stHeader"] { background: transparent; }
      .block-container { padding-top: 1.4rem; padding-bottom: 2.5rem; max-width: 1500px; }
      h1, h2, h3, h4 { color: #1e1b4b; letter-spacing: -0.01em; }

      /* ---------- sidebar ---------- */
      [data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(255,255,255,0.80), rgba(245,240,255,0.88));
        border-right: 1px solid rgba(167, 139, 250, 0.35);
        backdrop-filter: blur(8px);
      }
      [data-testid="stSidebar"] h1 { font-size: 1.25rem; line-height: 1.35; color: #4c1d95; }
      [data-testid="stSidebar"] h3 {
        font-size: 0.95rem; text-transform: uppercase; letter-spacing: 0.06em; color: #6d28d9;
        border-bottom: 2px solid rgba(167, 139, 250, 0.45); padding-bottom: 4px; margin-top: 0.4rem;
      }

      /* ---------- title banner ---------- */
      .app-banner {
        background: linear-gradient(120deg, #6366f1 0%, #8b5cf6 45%, #ec4899 100%);
        color: #ffffff; border-radius: 18px; padding: 16px 22px; margin-bottom: 14px;
        box-shadow: 0 10px 28px rgba(124, 58, 237, 0.25);
      }
      .app-banner .t { font-size: 1.45rem; font-weight: 800; line-height: 1.25; }
      .app-banner .s { font-size: 0.86rem; opacity: 0.92; margin-top: 4px; }

      /* ---------- metric cards ---------- */
      div[data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.86);
        border: 1px solid rgba(167, 139, 250, 0.35);
        border-top: 4px solid #8b5cf6;
        border-radius: 14px;
        padding: 12px 14px;
        box-shadow: 0 4px 14px rgba(99, 102, 241, 0.10);
      }
      div[data-testid="stMetric"] label { color: #6b7280 !important; font-weight: 600; }

      /* ---------- tabs ---------- */
      [data-testid="stTabs"] [role="tablist"], .stTabs [data-baseweb="tab-list"] {
        gap: 6px; background: rgba(255,255,255,0.65); padding: 6px; border-radius: 14px;
        border: 1px solid rgba(167, 139, 250, 0.30);
      }
      [data-testid="stTab"], .stTabs [data-baseweb="tab"] {
        border-radius: 10px; padding: 8px 14px; font-weight: 600; color: #4338ca;
        background: transparent;
      }
      [data-testid="stTab"][aria-selected="true"], .stTabs [aria-selected="true"] {
        background: linear-gradient(120deg, #6366f1, #a855f7) !important; color: #ffffff !important;
        box-shadow: 0 4px 12px rgba(124, 58, 237, 0.30);
      }
      .stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }
      [data-testid="stTabPanel"], .stTabs [data-baseweb="tab-panel"] {
        background: rgba(255, 255, 255, 0.72);
        border: 1px solid rgba(167, 139, 250, 0.28);
        border-radius: 18px; padding: 18px 20px 22px; margin-top: 10px;
        box-shadow: 0 8px 26px rgba(99, 102, 241, 0.10);
      }

      /* ---------- section headings inside tabs ---------- */
      [data-testid="stTabPanel"] h3, [data-testid="stTabPanel"] h4 {
        background: linear-gradient(90deg, rgba(99,102,241,0.12), rgba(236,72,153,0.08) 70%, transparent);
        border-left: 5px solid #8b5cf6; border-radius: 8px;
        padding: 8px 12px; margin: 18px 0 10px;
      }

      /* ---------- expanders, tables, charts ---------- */
      [data-testid="stExpander"] {
        background: rgba(255,255,255,0.80); border: 1px solid rgba(167,139,250,0.35);
        border-radius: 12px;
      }
      [data-testid="stDataFrame"], [data-testid="stDataEditor"] {
        border-radius: 12px; overflow: hidden; border: 1px solid rgba(167,139,250,0.30);
        box-shadow: 0 2px 10px rgba(99,102,241,0.07);
      }
      [data-testid="stPlotlyChart"] {
        background: rgba(255,255,255,0.90); border: 1px solid rgba(167,139,250,0.28);
        border-radius: 14px; padding: 6px; box-shadow: 0 4px 16px rgba(99,102,241,0.08);
      }
      [data-testid="stAlert"] { border-radius: 12px; }
      [data-testid="stTab"] p { font-weight: 600; }
      [data-testid="stTab"][aria-selected="true"] p { color: #ffffff !important; }
      [role="tablist"] { flex-wrap: wrap; }

      /* ---------- attribution ---------- */
      .app-banner .by {
        display: inline-block; margin-top: 8px; background: rgba(255,255,255,0.22);
        border: 1px solid rgba(255,255,255,0.55); border-radius: 999px; padding: 4px 14px;
        font-size: 0.95rem; font-weight: 700;
      }
      .app-footer {
        margin-top: 28px; border-radius: 16px; padding: 16px 22px; color: #ffffff; text-align: center;
        background: linear-gradient(120deg, #6366f1 0%, #8b5cf6 45%, #ec4899 100%);
        box-shadow: 0 10px 28px rgba(124, 58, 237, 0.22);
      }
      .app-footer .n { font-size: 1.15rem; font-weight: 800; }
      .app-footer .d { font-size: 0.82rem; opacity: 0.92; margin-top: 4px; }
      .side-by {
        background: linear-gradient(120deg, #6366f1, #ec4899); color: #fff; border-radius: 10px;
        padding: 6px 10px; font-weight: 700; font-size: 0.9rem; text-align: center; margin: 2px 0 8px;
      }
      .stButton > button, .stDownloadButton > button {
        border-radius: 10px; border: 1px solid rgba(124,58,237,0.35); font-weight: 600;
      }

      /* ---------- signal bucket cards ---------- */
      .signal-card {
        border-radius: 14px;
        padding: 12px 14px;
        border: 1px solid rgba(167, 139, 250, 0.45);
        background: rgba(255, 255, 255, 0.92);
        margin-bottom: 8px;
        box-shadow: 0 3px 10px rgba(99,102,241,0.08);
      }
    </style>
    """,
    unsafe_allow_html=True,
)

METRIC_SPECS: list[dict[str, Any]] = [
    {
        "key": "peg",
        "z_label": "PEG (P/E ÷ EPS growth) Z",
        "short": "PEG Z",
        "raw": "PEG Ratio",
        "unit": "x",
        "color": "#ec4899",
        "lower_is_cheaper": True,
        "desc": "P/E divided by YoY implied index EPS growth (Close/PE YoY %, min +1%)",
    },
    {
        "key": "pe",
        "z_label": "P/E Z",
        "short": "P/E Z",
        "raw": "P/E Ratio",
        "unit": "x",
        "color": "#a78bfa",
        "lower_is_cheaper": True,
        "desc": "Price-to-Earnings multiple",
    },
    {
        "key": "pb",
        "z_label": "P/B Z",
        "short": "P/B Z",
        "raw": "P/B Ratio",
        "unit": "x",
        "color": "#f59e0b",
        "lower_is_cheaper": True,
        "desc": "Price-to-Book multiple",
    },
    {
        "key": "pbg",
        "z_label": "P/B-to-growth (P/B ÷ book growth) Z",
        "short": "P/B-Growth Z",
        "raw": "P/B-to-Growth",
        "unit": "x",
        "color": "#06b6d4",
        "lower_is_cheaper": True,
        "desc": "P/B divided by YoY implied book value growth (Close/PB YoY %, min +1%)",
    },
    {
        "key": "div_yield",
        "z_label": "Dividend yield % Z",
        "short": "Div Yield Z",
        "raw": "Dividend Yield",
        "unit": "%",
        "color": "#10b981",
        "lower_is_cheaper": False,
        "desc": "Trailing index dividend yield % (higher Z-score = higher yield vs history)",
    },
    {
        "key": "ey",
        "z_label": "Earnings yield % (1/PE) Z",
        "short": "EY % Z",
        "raw": "Earnings Yield",
        "unit": "%",
        "color": "#3b82f6",
        "lower_is_cheaper": False,
        "desc": "Earnings yield 100 / P/E % (higher Z-score = cheaper valuation)",
    },
    {
        "key": "bond_equity_gap",
        "z_label": "Bond-equity gap (EY – 10Y G-Sec) Z",
        "short": "Bond-Eq Gap Z",
        "raw": "Bond-Equity Gap",
        "unit": "pp",
        "color": "#f97316",
        "lower_is_cheaper": False,
        "desc": "Earnings yield minus India 10Y G-Sec yield (higher Z-score = equities cheaper vs bonds)",
    },
]
METRIC_BY_KEY = {m["key"]: m for m in METRIC_SPECS}
METRIC_BY_LABEL = {m["z_label"]: m for m in METRIC_SPECS}

WINDOWS = ["1M", "3M", "6M", "1Y", "3Y", "5Y", "ALL"]
WINDOW_DAYS = {"1M": 31, "3M": 92, "6M": 183, "1Y": 366, "3Y": 3 * 366, "5Y": 5 * 366}


def window_picker(key: str, default: str = "1Y", label: str = "Time window") -> str:
    """1M / 3M / 6M / 1Y / 3Y / 5Y / ALL selector (display only: never changes any calculation)."""
    v = st.segmented_control(label, WINDOWS, default=default, key=key, selection_mode="single")
    return v or default


def window_start(last_date, win: str):
    return None if win == "ALL" else pd.Timestamp(last_date) - pd.Timedelta(days=WINDOW_DAYS[win])


def hide_non_trading_days(fig: go.Figure, dates) -> None:
    """Close weekend/holiday gaps so candles sit side by side."""
    d = pd.to_datetime(pd.Series(dates)).dt.normalize()
    if len(d) < 2:
        return
    full = pd.date_range(d.min(), d.max(), freq="D")
    missing = full.difference(pd.DatetimeIndex(d.unique()))
    fig.update_xaxes(rangebreaks=[dict(values=[x.strftime("%Y-%m-%d") for x in missing])])


ZONE_COLOURS = {  # signed zone (negative = cheap) -> colour
    -2: "#16a34a",  # deep value
    -1: "#4ade80",  # cheap
    0: "#94a3b8",   # fair
    1: "#fb923c",   # expensive
    2: "#ef4444",   # very expensive
}


def zone_coloured_z(x, z, lower_is_cheaper: bool = True, width: float = 2.2) -> list[go.Scatter]:
    """Split a Z-score line into segments coloured by cheap/expensive zone (hover-silent).

    For yield-type metrics (higher = cheaper) the zones are mirrored so green always means cheap."""
    zs = pd.Series(pd.to_numeric(pd.Series(z), errors="coerce").to_numpy(dtype=float))
    signed = zs if lower_is_cheaper else -zs
    zone = pd.cut(signed, [-np.inf, -2, -1, 1, 2, np.inf], labels=[-2, -1, 0, 1, 2], right=False)
    zone = zone.astype("float")
    prev = zone.shift(1)
    xs = list(x)
    out = []
    for k, col in ZONE_COLOURS.items():
        # draw point i in colour k if it is in zone k, or if the previous point was (joins segments)
        m = (zone == k) | ((prev == k) & zs.notna())
        if not m.any():
            continue
        out.append(go.Scatter(x=xs, y=zs.where(m).to_numpy(), mode="lines", hoverinfo="skip",
                              showlegend=False, connectgaps=False, line=dict(color=col, width=width)))
    return out


def zone_legend_html(lower_is_cheaper: bool = True) -> str:
    labs = [(-2, "Deep value"), (-1, "Cheap"), (0, "Fair"), (1, "Expensive"), (2, "Very expensive")]
    rng = {-2: "≤ −2σ", -1: "−2 to −1σ", 0: "−1 to +1σ", 1: "+1 to +2σ", 2: "≥ +2σ"} if lower_is_cheaper else \
          {-2: "≥ +2σ", -1: "+1 to +2σ", 0: "−1 to +1σ", 1: "−2 to −1σ", 2: "≤ −2σ"}
    return " ".join(
        f"<span style='background:{ZONE_COLOURS[k]};color:#0b1120;padding:2px 8px;border-radius:6px;"
        f"margin-right:6px;font-size:12px;font-weight:600'>{lab} {rng[k]}</span>" for k, lab in labs)


def link_crosshair(fig: go.Figure, n_rows: int) -> go.Figure:
    """Put every stacked panel on ONE shared x-axis so a single vertical crosshair runs through
    all panels and one hover box lists every series' value for the hovered date."""
    import re

    # Candlestick hover is unreliable across linked subplots: add an invisible close-line proxy
    proxies = []
    for src in fig.data:
        if src.type == "candlestick":
            proxies.append(dict(
                x=list(src.x), y=list(src.close), yaxis=src.yaxis or "y",
                ohlc=[[o, h, l] for o, h, l in zip(src.open, src.high, src.low)],
            ))
    d = fig.to_dict()
    lay = d["layout"]
    extra = []
    for pr in proxies:
        extra.append(dict(
            type="scatter", x=pr["x"], y=pr["y"], xaxis="x", yaxis=pr["yaxis"],
            mode="lines", line=dict(width=0, color="rgba(0,0,0,0)"), showlegend=False, name="OHLC",
            customdata=pr["ohlc"],
            hovertemplate="O %{customdata[0]:,.2f} · H %{customdata[1]:,.2f} · "
                          "L %{customdata[2]:,.2f} · C %{y:,.2f}",
        ))
    for tr in d["data"]:
        tr["xaxis"] = "x"
        if tr.get("type") == "candlestick":
            tr["hoverinfo"] = "skip"
            continue
        if tr.get("type", "scatter") == "scatter" and not tr.get("hovertemplate") and tr.get("hoverinfo") != "skip":
            tr["hovertemplate"] = "%{y:,.2f}"
    d["data"] = extra + list(d["data"])  # OHLC first in the hover box
    for shp in lay.get("shapes", []) or []:
        if "xref" in shp:
            shp["xref"] = re.sub(r"^x\d+", "x", shp["xref"])
    for i in range(2, n_rows + 1):
        lay.pop(f"xaxis{i}", None)
    xa = lay.setdefault("xaxis", {})
    xa.pop("matches", None)
    xa.update(
        anchor=f"y{n_rows}" if n_rows > 1 else "y",
        showticklabels=True,
        showspikes=True,
        spikemode="across",
        spikesnap="cursor",
        spikedash="dot",
        spikethickness=1,
        spikecolor="#7c3aed",
    )
    for i in range(1, n_rows + 1):
        ya = lay.setdefault("yaxis" if i == 1 else f"yaxis{i}", {})
        ya["anchor"] = "x"
    lay["hovermode"] = "x unified"
    lay["hoversubplots"] = "axis"
    lay["spikedistance"] = -1
    lay["hoverlabel"] = dict(bgcolor="rgba(255,255,255,0.96)", bordercolor="#a78bfa", font=dict(size=12, color="#1e1b4b"),
                             namelength=-1)
    lay.setdefault("xaxis", {})["hoverformat"] = "%d %b %Y"
    return go.Figure(d)


@st.cache_resource
def get_services() -> tuple[NiftyIndicesClient, IndexStorage]:
    return NiftyIndicesClient(), IndexStorage()


client, storage = get_services()

# Pick up history files updated in the repo (daily GitHub Action) without needing a reboot
if storage.sync_from_history():
    st.cache_data.clear()


def ensure_catalog(force_refresh: bool = False) -> list[dict[str, Any]]:
    cat = storage.get_catalog()
    if not cat or force_refresh:
        live = client.fetch_index_catalog()
        storage.upsert_catalog(live)
        cat = storage.get_catalog()
    return cat


def sync_one_index(meta: dict[str, Any]) -> int:
    """Fetch only data newer than what is stored (full history only for a never-fetched index)."""
    if meta.get("backfilled") and meta.get("data_end") and date.fromisoformat(meta["data_end"]) >= date.today():
        return 0
    return update_index(client, storage, meta)["rows"]


def ensure_gsec(force_refresh: bool = False) -> pd.DataFrame:
    df = storage.get_gsec_df()
    if df.empty or force_refresh:
        try:
            rows = client.fetch_india_10y_gsec()
            storage.save_gsec_rows(rows)
            df = storage.get_gsec_df()
        except Exception:
            pass
    return df


@st.cache_data(ttl=1800, show_spinner=False)
def cached_universe_analytics(
    lookback_years: float,
    window_mode: str,
    benchmark: str,
    rs_metric: str,
    gsec_override: float | None,
    cache_nonce: int,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any], float | None]:
    del cache_nonce
    catalog = ensure_catalog(force_refresh=False)
    catalog_map = {m["index_name"]: m for m in catalog}
    gsec_df = ensure_gsec(force_refresh=False)
    # Screener/RS only need the latest Z-scores: lookback + 1Y growth base + RS warm-up
    since = (date.today() - timedelta(days=int((lookback_years + 3) * 365.25))).isoformat()
    all_df = storage.get_all_daily_df(since=since)
    summaries = compute_screener_summaries(
        all_df,
        lookback_years=lookback_years,
        window_mode=window_mode,
        gsec_df=gsec_df,
        gsec_override=gsec_override,
    )
    rs_universe = compute_universe_relative_strength(
        all_df,
        benchmark_name=benchmark,
        catalog_map=catalog_map,
        val_summaries=summaries,
        metric=rs_metric,
    )
    latest_gsec = (
        gsec_override
        if gsec_override is not None
        else (round(float(gsec_df["yield_pct"].iloc[-1]), 2) if not gsec_df.empty else None)
    )
    return catalog, summaries, rs_universe, latest_gsec


if "cache_nonce" not in st.session_state:
    st.session_state.cache_nonce = 0
if "selected_index" not in st.session_state:
    st.session_state.selected_index = "NIFTY 50"

# ---------------- Sidebar ----------------
with st.sidebar:
    st.title("📈 Index (Market Cap & Sector Wise) Valuation and Relative Strength Dashboard")
    st.markdown("<div class='side-by'>by Dr Shantanu Samanta</div>", unsafe_allow_html=True)

    try:
        catalog = ensure_catalog(force_refresh=False)
    except Exception as exc:
        st.error(f"Could not load index catalog: {exc}")
        st.stop()

    all_categories = sorted({m["category"] for m in catalog})
    cat_filter = st.selectbox("Category", ["All"] + all_categories, index=0)
    search_q = st.text_input("Search index", placeholder="e.g. NIFTY IT, BANK...")

    filtered_catalog = [
        m
        for m in catalog
        if (cat_filter == "All" or m["category"] == cat_filter)
        and (not search_q.strip() or search_q.strip().lower() in m["index_name"].lower())
    ]
    index_names = [m["index_name"] for m in filtered_catalog]
    if not index_names:
        st.warning("No matching indices.")
        st.stop()

    if st.session_state.selected_index not in index_names:
        default_pos = index_names.index("NIFTY 50") if "NIFTY 50" in index_names else 0
    else:
        default_pos = index_names.index(st.session_state.selected_index)

    selected_index = st.selectbox("Active Index", index_names, index=default_pos)
    st.session_state.selected_index = selected_index

    st.divider()
    st.subheader("Z-Score & Benchmark Settings")

    lookback_mode = st.radio(
        "Lookback Window",
        ["Preset", "Custom"],
        horizontal=True,
        label_visibility="collapsed",
    )
    if lookback_mode == "Preset":
        lookback_years = float(
            st.select_slider(
                "Z-Score Lookback (Years)",
                options=[1.0, 2.0, 3.0, 5.0, 7.0],
                value=3.0,
            )
        )
    else:
        lookback_years = float(
            st.number_input(
                "Custom Lookback (Years)",
                min_value=0.5,
                max_value=10.0,
                value=3.0,
                step=0.5,
            )
        )

    window_mode_label = st.selectbox(
        "Rolling Window Mode",
        ["Calendar Window", "Trading Days (×252)"],
        index=0,
    )
    window_mode = "calendar" if window_mode_label == "Calendar Window" else "trading_days"

    selected_metric_label = st.selectbox(
        "Z-Score Metric",
        [m["z_label"] for m in METRIC_SPECS],
        index=1,  # P/E Z default
    )
    active_metric = METRIC_BY_LABEL[selected_metric_label]
    selected_metric_key = active_metric["key"]

    benchmark = st.radio(
        "Relative Strength Benchmark",
        ["NIFTY 500", "NIFTY 50"],
        index=0,
        horizontal=True,
    )

    use_gsec_override = st.checkbox("Override 10Y G-Sec %", value=False)
    gsec_override: float | None = None
    if use_gsec_override:
        gsec_override = float(
            st.number_input("Custom 10Y G-Sec (%)", min_value=0.0, max_value=20.0, value=7.0, step=0.05)
        )

    st.divider()
    with st.expander("🔒 Owner tools — data sync", expanded=bool(st.session_state.get("owner_ok"))):
        if owner_gate():
            st.caption("Fetch days newer than the stored history. The nightly job "
                       "does this automatically; on the cloud an in-app sync lasts until the app restarts.")
            col_s1, col_s2 = st.columns(2)
            with col_s1:
                if st.button("Refresh Index", width="stretch"):
                    meta = storage.get_index_meta(selected_index)
                    if meta:
                        with st.spinner(f"Fetching {selected_index}..."):
                            try:
                                sync_one_index(meta)
                                st.session_state.cache_nonce += 1
                                st.rerun()
                            except Exception as exc:
                                st.error(f"Sync failed: {exc}")
            with col_s2:
                if st.button("Refresh G-Sec", width="stretch"):
                    with st.spinner("Fetching 10Y G-Sec yield..."):
                        ensure_gsec(force_refresh=True)
                        st.session_state.cache_nonce += 1
                        st.rerun()

            if st.button("Sync / Update All Indices", width="stretch", type="primary"):
                targets = filtered_catalog if cat_filter != "All" else catalog
                prog = st.progress(0.0, text="Starting live sync...")
                ok_cnt = 0
                err_cnt = 0
                for i, meta in enumerate(targets):
                    prog.progress((i) / max(1, len(targets)), text=f"Syncing {meta['index_name']} ({i+1}/{len(targets)})")
                    try:
                        sync_one_index(meta)
                        ok_cnt += 1
                    except Exception:
                        err_cnt += 1
                prog.progress(1.0, text=f"Done: {ok_cnt} updated, {err_cnt} failed.")
                st.session_state.cache_nonce += 1
                st.rerun()


# ---------------- Load Selected Index & Universe ----------------
meta = storage.get_index_meta(selected_index)
if meta and (meta.get("row_count") or 0) == 0:
    with st.spinner(f"Fetching {selected_index}..."):
        try:
            sync_one_index(meta)
            st.session_state.cache_nonce += 1
        except Exception as exc:
            st.error(f"Failed to fetch {selected_index}: {exc}")

catalog, summaries, rs_universe, latest_gsec = cached_universe_analytics(
    lookback_years=lookback_years,
    window_mode=window_mode,
    benchmark=benchmark,
    rs_metric="composite",
    gsec_override=gsec_override,
    cache_nonce=st.session_state.cache_nonce,
)

synced_count = sum(1 for m in catalog if (m.get("row_count") or 0) > 0)
gsec_df = ensure_gsec(force_refresh=False)
idx_df = storage.get_daily_df(selected_index)
bmk_df = storage.get_daily_df(benchmark)

computed = compute_series_and_summary(
    idx_df,
    lookback_years=lookback_years,
    window_mode=window_mode,
    gsec_df=gsec_df,
    gsec_override=gsec_override,
)
series_list = computed["series"]
summary = computed["summary"]

rs_data = compute_relative_strength_series(
    idx_df,
    bmk_df,
    benchmark_name=benchmark,
    val_series=series_list,
    metric=selected_metric_key,
)
rs_summary = rs_data["summary"]
rs_backtest = rs_data["backtest"]
rs_by_date = {pt["date"]: pt for pt in rs_data["series"]}
for pt in series_list:
    r = rs_by_date.get(pt["date"])
    pt["rs_norm"] = r["rs_norm"] if r else None
    pt["rs_sma50"] = r["rs_sma50"] if r else None
    pt["rs_sma200"] = r["rs_sma200"] if r else None
    pt["mansfield_rs"] = r["mansfield_rs"] if r else None


# ---------------- Header & KPI Row ----------------
st.markdown("<div class='app-banner'><div class='t'>Index (Market Cap & Sector Wise) Valuation and Relative Strength Dashboard</div><div class='s'>Valuation Z-scores · Relative strength · Signal buckets · Backtest Lab</div><div class='by'>Created by Dr Shantanu Samanta</div></div>", unsafe_allow_html=True)
st.markdown(
    f"### {selected_index} &nbsp; "
    f"<span style='font-size:0.85rem;color:#6b7280;font-weight:500;'>"
    f"{meta['category'] if meta else ''} · {synced_count}/{len(catalog)} indices synced · "
    f"10Y G-Sec: {latest_gsec if latest_gsec is not None else '—'}%</span>",
    unsafe_allow_html=True,
)

k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    close_val = summary.get("latest_close")
    d1 = summary.get("change_1d_pct")
    st.metric(
        "Index Close",
        f"{close_val:,.2f}" if close_val is not None else "—",
        f"{d1:+.2f}% (1D)" if d1 is not None else None,
    )
with k2:
    val_raw = summary.get(f"latest_{selected_metric_key}")
    val_z = summary.get(f"{selected_metric_key}_z")
    unit_suffix = "%" if active_metric["unit"] == "%" else (" pp" if active_metric["unit"] == "pp" else "")
    st.metric(
        active_metric["short"],
        f"{val_raw:.2f}{unit_suffix}" if val_raw is not None else "—",
        f"{val_z:+.2f}σ Z" if val_z is not None else None,
        delta_color="inverse" if active_metric["lower_is_cheaper"] else "normal",
    )
with k3:
    pe_val = summary.get("latest_pe")
    pe_z = summary.get("pe_z")
    st.metric(
        "P/E & Z-Score",
        f"{pe_val:.2f}" if pe_val is not None else "—",
        f"{pe_z:+.2f}σ Z" if pe_z is not None else None,
        delta_color="inverse",
    )
with k4:
    pb_val = summary.get("latest_pb")
    pb_z = summary.get("pb_z")
    st.metric(
        "P/B & Z-Score",
        f"{pb_val:.2f}" if pb_val is not None else "—",
        f"{pb_z:+.2f}σ Z" if pb_z is not None else None,
        delta_color="inverse",
    )
with k5:
    a3 = rs_summary.get("alpha_3m") if rs_summary else None
    quad = rs_summary.get("quadrant") if rs_summary else "—"
    st.metric(
        f"RS vs {benchmark}",
        quad or "—",
        f"{a3:+.1f}% 3M alpha" if a3 is not None else None,
    )

# Quick 7-Metric Strip
strip_cols = st.columns(7)
for col, spec in zip(strip_cols, METRIC_SPECS):
    k = spec["key"]
    rv = summary.get(f"latest_{k}")
    zv = summary.get(f"{k}_z")
    col.markdown(
        f"<div style='background:rgba(255,255,255,0.88);border:1px solid {'#7c3aed' if k == selected_metric_key else 'rgba(167,139,250,0.35)'};box-shadow:0 2px 8px rgba(99,102,241,0.08);"
        f"border-radius:10px;padding:8px 10px;'>"
        f"<div style='font-size:11px;color:#6b7280;font-weight:600;'>{spec['short']}</div>"
        f"<div style='font-size:14px;font-weight:700;color:#1e1b4b;'>"
        f"{f'{rv:.2f}' if rv is not None else '—'} "
        f"<span style='font-size:12px;color:{spec['color']};'>"
        f"{f'({zv:+.2f}σ)' if zv is not None else ''}</span></div></div>",
        unsafe_allow_html=True,
    )

st.write("")

# ---------------- Main Tabs ----------------
tab_charts, tab_peg, tab_rs, tab_screener, tab_matrix = st.tabs(
    [
        "📊 Price / Candlestick & Z-Score Charts",
        "🧪 Backtest Lab (Entry Rules & Forward Returns)",
        "🧭 Relative Strength & Trading Insights",
        "📋 All Indices Screener (7 Metrics)",
        "🎯 Valuation Matrix",
    ]
)

# ==================== TAB 1: CHARTS ====================
with tab_charts:
    if not series_list:
        st.info("No historical series available for this index.")
    else:
        span = window_picker("main_window", default="1Y")
        c1, c3, c4, c5 = st.columns([1.3, 1.1, 1.1, 1.6])
        with c1:
            price_style = st.radio("Price Type", ["Candlestick", "Line / Area"], horizontal=True)
        with c3:
            overlay_pe = st.checkbox("+ Overlay P/E Z", value=False, disabled=(selected_metric_key == "pe"))
        with c4:
            overlay_pb = st.checkbox("+ Overlay P/B Z", value=False, disabled=(selected_metric_key == "pb"))
        with c5:
            show_dma = st.checkbox("Moving averages (20/50/200)", value=True)
            show_raw = st.checkbox("Show Raw vs Mean", value=True)
            show_rs_panel = st.checkbox(f"Show RS vs {benchmark}", value=True)

        df_plot = pd.DataFrame(series_list)
        df_plot["dt"] = pd.to_datetime(df_plot["date"])
        # Display-only price overlays (computed on full history before the window is applied)
        _c = pd.to_numeric(df_plot["close"], errors="coerce")
        for _n in (20, 50, 200):
            df_plot[f"dma{_n}"] = _c.rolling(_n, min_periods=_n).mean()
        if "volume" in idx_df.columns:
            df_plot = df_plot.merge(idx_df[["trade_date", "volume"]].rename(columns={"trade_date": "date"}),
                                    on="date", how="left")
        cutoff = window_start(df_plot["dt"].max(), span)
        if cutoff is not None:
            df_plot = df_plot[df_plot["dt"] >= cutoff].copy()

        # Rebase RS lines to 100 at start of visible span
        valid_rs = df_plot["rs_norm"].dropna()
        if not valid_rs.empty and valid_rs.iloc[0] > 0:
            scale = 100.0 / float(valid_rs.iloc[0])
            for rc in ("rs_norm", "rs_sma50", "rs_sma200"):
                df_plot[rc] = df_plot[rc] * scale

        panel_titles = [
            f"{selected_index} — {'OHLC Candlestick' if price_style == 'Candlestick' else 'Close Price'}",
            f"{active_metric['z_label']} ({lookback_years}Y Lookback)",
        ]
        row_heights = [0.36, 0.28]
        if show_raw:
            panel_titles.append(f"{active_metric['raw']} vs {lookback_years}Y Rolling Mean")
            row_heights.append(0.18)
        if show_rs_panel:
            panel_titles.append(f"Relative Strength vs {benchmark} (Rebased = 100)")
            row_heights.append(0.18)

        n_rows = len(panel_titles)
        fig = make_subplots(
            rows=n_rows,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.045,
            row_heights=row_heights,
            subplot_titles=panel_titles,
        )

        # Row 1: Price / Candlestick
        if price_style == "Candlestick":
            fig.add_trace(
                go.Candlestick(
                    x=df_plot["date"],
                    open=df_plot["open"],
                    high=df_plot["high"],
                    low=df_plot["low"],
                    close=df_plot["close"],
                    name="OHLC",
                    increasing=dict(line=dict(color="#059669", width=1), fillcolor="#10b981"),
                    decreasing=dict(line=dict(color="#dc2626", width=1), fillcolor="#f43f5e"),
                    whiskerwidth=0.4,
                ),
                row=1,
                col=1,
            )
        else:
            fig.add_trace(
                go.Scatter(
                    x=df_plot["date"],
                    y=df_plot["close"],
                    mode="lines",
                    name="Close",
                    line=dict(color="#38bdf8", width=2),
                    fill="tozeroy",
                    fillcolor="rgba(56, 189, 248, 0.12)",
                ),
                row=1,
                col=1,
            )

        if show_dma:
            for _n, _clr in ((20, "#f59e0b"), (50, "#3b82f6"), (200, "#7c3aed")):
                if df_plot[f"dma{_n}"].notna().any():
                    fig.add_trace(go.Scatter(x=df_plot["date"], y=df_plot[f"dma{_n}"], mode="lines",
                                             name=f"{_n}-DMA", line=dict(color=_clr, width=1.3),
                                             hovertemplate="%{y:,.2f}"), row=1, col=1)
        if "volume" in df_plot.columns and df_plot["volume"].notna().any() and price_style == "Candlestick":
            _vmax = float(df_plot["volume"].max() or 0)
            if _vmax > 0:
                _lo, _hi = float(df_plot["low"].min()), float(df_plot["high"].max())
                _band = (_hi - _lo) * 0.18  # volume drawn in the bottom 18% of the price panel
                _up = df_plot["close"] >= df_plot["open"]
                fig.add_trace(go.Bar(x=df_plot["date"], y=df_plot["volume"] / _vmax * _band,
                                     base=_lo - _band * 1.05, name="Volume",
                                     marker_color=np.where(_up, "rgba(16,185,129,0.35)", "rgba(244,63,94,0.35)"),
                                     customdata=df_plot["volume"], hovertemplate="%{customdata:,.0f}",
                                     showlegend=False), row=1, col=1)

        # Row 2: Active Z-Score
        z_col = f"{selected_metric_key}_z"
        fig.add_trace(
            go.Scatter(
                x=df_plot["date"],
                y=df_plot[z_col],
                mode="lines",
                name=active_metric["z_label"],
                line=dict(color=active_metric["color"], width=0.6),
                hovertemplate="%{y:+.2f}σ",
            ),
            row=2,
            col=1,
        )
        for seg in zone_coloured_z(df_plot["date"], df_plot[z_col], active_metric["lower_is_cheaper"]):
            fig.add_trace(seg, row=2, col=1)
        if overlay_pe and selected_metric_key != "pe":
            fig.add_trace(
                go.Scatter(
                    x=df_plot["date"],
                    y=df_plot["pe_z"],
                    mode="lines",
                    name="P/E Z",
                    line=dict(color="#a78bfa", width=1.4, dash="dot"),
                ),
                row=2,
                col=1,
            )
        if overlay_pb and selected_metric_key != "pb":
            fig.add_trace(
                go.Scatter(
                    x=df_plot["date"],
                    y=df_plot["pb_z"],
                    mode="lines",
                    name="P/B Z",
                    line=dict(color="#f59e0b", width=1.4, dash="dot"),
                ),
                row=2,
                col=1,
            )

        # Valuation bands on Row 2
        cheap_y0, cheap_y1 = (-3.5, -1.0) if active_metric["lower_is_cheaper"] else (1.0, 3.5)
        exp_y0, exp_y1 = (1.0, 3.5) if active_metric["lower_is_cheaper"] else (-3.5, -1.0)
        fig.add_hrect(y0=cheap_y0, y1=cheap_y1, fillcolor="#10b981", opacity=0.08, line_width=0, row=2, col=1)
        fig.add_hrect(y0=exp_y0, y1=exp_y1, fillcolor="#f43f5e", opacity=0.08, line_width=0, row=2, col=1)
        for lvl, dash_style in [(2, "dash"), (1, "dot"), (0, "solid"), (-1, "dot"), (-2, "dash")]:
            fig.add_hline(y=lvl, line_dash=dash_style, line_color="#64748b", opacity=0.5, row=2, col=1)

        next_row = 3
        if show_raw:
            fig.add_trace(
                go.Scatter(
                    x=df_plot["date"],
                    y=df_plot[selected_metric_key],
                    mode="lines",
                    name=active_metric["raw"],
                    line=dict(color=active_metric["color"], width=1.8),
                ),
                row=next_row,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=df_plot["date"],
                    y=df_plot[f"{selected_metric_key}_mean"],
                    mode="lines",
                    name=f"{lookback_years}Y Mean",
                    line=dict(color="#94a3b8", width=1.3, dash="dash"),
                ),
                row=next_row,
                col=1,
            )
            next_row += 1

        if show_rs_panel:
            fig.add_trace(
                go.Scatter(
                    x=df_plot["date"],
                    y=df_plot["rs_norm"],
                    mode="lines",
                    name=f"RS vs {benchmark}",
                    line=dict(color="#0891b2", width=2),
                ),
                row=next_row,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=df_plot["date"],
                    y=df_plot["rs_sma50"],
                    mode="lines",
                    name="RS 50-DMA",
                    line=dict(color="#10b981", width=1.2, dash="dash"),
                ),
                row=next_row,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=df_plot["date"],
                    y=df_plot["rs_sma200"],
                    mode="lines",
                    name="RS 200-DMA",
                    line=dict(color="#f59e0b", width=1.2, dash="dot"),
                ),
                row=next_row,
                col=1,
            )
            fig.add_hline(y=100, line_dash="dot", line_color="#475569", row=next_row, col=1)

        fig.update_layout(
            template="plotly_white",
            paper_bgcolor="rgba(255,255,255,0)",
            plot_bgcolor="rgba(250,248,255,0.85)",
            height=290 * n_rows,
            margin=dict(l=12, r=12, t=38, b=70),
            hovermode="x unified",
            xaxis_rangeslider_visible=False,
            legend=dict(orientation="h", yanchor="top", y=-0.03, xanchor="center", x=0.5),
        )
        fig.update_xaxes(showgrid=True, gridcolor="#e7e3f5", rangeslider_visible=False)
        fig.update_yaxes(showgrid=True, gridcolor="#e7e3f5")
        fig.update_yaxes(side="right", row=1, col=1)
        if span in ("1M", "3M", "6M", "1Y"):
            hide_non_trading_days(fig, df_plot["date"])
        fig = link_crosshair(fig, n_rows)
        st.plotly_chart(fig, width="stretch")
        st.markdown(f"<div style='margin-top:-6px'>{active_metric['short']} colours: "
                    f"{zone_legend_html(active_metric['lower_is_cheaper'])}</div>", unsafe_allow_html=True)

        if rs_backtest:
            st.markdown(f"**Historical Regime Validation for {selected_index} (Forward Excess Return vs {benchmark})**")
            bt_df = pd.DataFrame(rs_backtest)
            bt_df.columns = ["Regime", "Weekly Samples", "3M Avg Alpha %", "3M Win Rate %", "6M Avg Alpha %", "6M Win Rate %"]
            st.dataframe(bt_df, width="stretch", hide_index=True)

from core.scan import evaluate_latest as scan_evaluate
from core.precomputed import read_scan

SCAN_NOUN, SCAN_PEG_ZWIN = "Nifty index", 10


@st.cache_data(ttl=1800, show_spinner=False)
def load_scan_snapshot(cache_nonce: int):
    return read_scan()


# ==================== TAB: BACKTEST LAB (custom entry rules, forward returns) ====================
from core.backtest import (HORIZONS as BT_HORIZONS, LABEL_TO_KEY as BT_KEY, METRICS as BT_METRICS, OPS as BT_OPS,
                           PRESETS as BT_PRESETS, QUADRANTS as BT_QUADS, build_frame as bt_build_frame,
                           evaluate as bt_evaluate, fresh_entries as bt_fresh, stats as bt_stats)


@st.cache_data(ttl=1800, show_spinner=False)
def cached_bt_frame(name: str, benchmark: str, lookback_years: float, window_mode: str, peg_years: int,
                    peg_zwin: int, gsec_override: float | None, cache_nonce: int) -> pd.DataFrame:
    return bt_build_frame(series_list, rs_data["series"], idx_df, bmk_df, peg_years=peg_years, peg_zwin=peg_zwin)


with tab_peg:
    st.caption(
        "Build an entry rule from any valuation or momentum metric. The app finds every past day the rule was true "
        f"for **{selected_index}**, takes fresh entries (with a cool-down), and measures what happened 1M–5Y later, "
        f"in absolute terms and against **{benchmark}**. Valuation Z-scores use the sidebar lookback "
        f"({lookback_years:g}Y, {window_mode_label.lower()}). Returns are price returns (dividends excluded)."
    )
    lc1, lc2, lc3, lc4 = st.columns([2.2, 1, 1, 1.2])
    with lc1:
        preset = st.selectbox("Start from a preset (then edit the rules below)", list(BT_PRESETS), key="bt_preset")
    with lc2:
        bt_join = st.radio("Combine conditions", ["AND", "OR"], horizontal=True,
                           index=0 if BT_PRESETS[preset]["join"] == "AND" else 1, key=f"bt_join_{preset}")
    with lc3:
        bt_cool = st.slider("Gap between signals (months)", 1, 24, 6, key="bt_cool")
    with lc4:
        bt_quads = st.multiselect("RRG quadrant must be", BT_QUADS, default=BT_PRESETS[preset]["quads"],
                                  key=f"bt_quads_{preset}", help="Leave empty for any quadrant.")

    metric_labels = [v[0] for v in BT_METRICS.values()]
    rules_df = st.data_editor(
        pd.DataFrame([{"Use": True, "Metric": m, "Condition": op, "Value": float(v)}
                      for m, op, v in BT_PRESETS[preset]["rules"]]),
        key=f"bt_rules_{preset}", num_rows="dynamic", width="stretch", hide_index=True,
        column_config={
            "Use": st.column_config.CheckboxColumn(width="small", default=True),
            "Metric": st.column_config.SelectboxColumn(options=metric_labels, required=True, width="large"),
            "Condition": st.column_config.SelectboxColumn(options=BT_OPS, required=True, default="<"),
            "Value": st.column_config.NumberColumn(required=True, default=0.0, format="%.2f"),
        },
    )
    with st.expander("Metric glossary & PEG settings"):
        g1, g2 = st.columns(2)
        with g1:
            peg_years = st.radio("PEG (CAGR): EPS growth window", [3, 5], horizontal=True,
                                 format_func=lambda v: f"{v}-year", key="bt_peg_years")
            peg_zwin = st.slider("PEG (CAGR) Z: rolling window (years)", 3, 15, 10, key="bt_peg_zwin",
                                 help="Shorter windows give a Z-score sooner (stock fundamentals start ~2015).")
        with g2:
            st.markdown(
                "- **Z-scores**: negative = below own average. For P/E, P/B, PEG: negative = cheap. "
                "For yields and the bond-equity gap: positive = cheap.\n"
                "- **RS vs its 50/200-DMA %**: relative-strength line vs its own moving average (>0 = improving).\n"
                "- **RS-Ratio / RS-Momentum**: RRG axes, 100 = neutral.\n"
                "- **crosses below/above**: true only on the day the metric crosses the value."
            )

    rules = []
    for _, r in rules_df.iterrows():
        if bool(r.get("Use", True)) and r.get("Metric") in BT_KEY and r.get("Condition") in BT_OPS and pd.notna(r.get("Value")):
            rules.append((BT_KEY[r["Metric"]], r["Condition"], float(r["Value"])))

    bdf = cached_bt_frame(selected_index, benchmark, lookback_years, window_mode, int(peg_years), int(peg_zwin),
                          gsec_override, st.session_state.cache_nonce)
    if bdf.empty:
        st.info("Not enough history for this instrument.")
    elif not rules and not bt_quads:
        st.info("Add at least one condition (tick **Use**) or pick an RRG quadrant.")
    else:
        mask = bt_evaluate(bdf, rules, bt_join, bt_quads)
        entries = bt_fresh(mask, int(bt_cool))
        bt = bt_stats(bdf, entries, mask)
        rule_txt = f" {bt_join} ".join(f"{BT_METRICS[k][0]} {op} {v:g}" for k, op, v in rules)
        if bt_quads:
            rule_txt += (" AND " if rule_txt else "") + "quadrant ∈ {" + ", ".join(bt_quads) + "}"
        st.markdown(f"**Rule:** {rule_txt}")

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Fresh signals", len(entries))
        m2.metric("Days rule was true", f"{int(mask.sum())}", f"{100 * mask.mean():.1f}% of days", delta_color="off")
        m3.metric("Last signal", entries[-1].strftime("%d-%b-%y") if entries else "—")
        m4.metric("Rule true today?", "YES" if bool(mask.iloc[-1]) else "no")
        f1y = bt[(bt["Horizon"] == "1Y") & (bt["Entries"] == "Fresh signals")]
        m5.metric("Fresh signals: avg 1Y excess", f"{f1y['Avg excess vs bmk %'].iloc[0]:+.1f}%"
                  if len(f1y) and pd.notna(f1y["Avg excess vs bmk %"].iloc[0]) else "—", delta_color="off")

        # Chart: price with entries + a panel per metric used (max 3), linked crosshair
        used = list(dict.fromkeys(k for k, _, _ in rules))[:3]
        n_rows = 1 + len(used)
        bt_win = window_picker("bt_window", default="ALL", label="Chart window (statistics always use full history)")
        _bs = window_start(bdf.index.max(), bt_win)
        pv = bdf if _bs is None else bdf[bdf.index >= _bs]
        pmask = mask.loc[pv.index]
        pentries = [d for d in entries if d in pv.index]
        fa = make_subplots(rows=n_rows, cols=1, shared_xaxes=True, vertical_spacing=0.05,
                           row_heights=[0.5] + [0.5 / max(1, len(used))] * len(used),
                           subplot_titles=[f"{selected_index} (log) — ▲ fresh entry, shaded = rule true"]
                           + [BT_METRICS[k][0] for k in used])
        fa.add_trace(go.Scatter(x=pv.index, y=pv["close"], name="Close", line=dict(color="#475569", width=1.2),
                                hovertemplate="%{y:,.2f}"), 1, 1)
        on = pv["close"].where(pmask)
        fa.add_trace(go.Scatter(x=pv.index, y=on, name="Rule true", mode="lines",
                                line=dict(color="#22c55e", width=2.4), hoverinfo="skip"), 1, 1)
        if pentries:
            e = pv.loc[pentries]
            cd = e[[f"fwd_{h}" for h, _ in BT_HORIZONS[:4]]].round(1).values
            fa.add_trace(go.Scatter(x=e.index, y=e["close"], mode="markers", name="Entry",
                                    marker=dict(symbol="triangle-up", size=12, color="#22c55e",
                                                line=dict(color="white", width=1)),
                                    customdata=cd,
                                    hovertemplate="%{y:,.2f} · next 1M %{customdata[0]}% · 3M %{customdata[1]}% · "
                                                  "6M %{customdata[2]}% · 1Y %{customdata[3]}%"), 1, 1)
        palette = ["#a78bfa", "#38bdf8", "#f59e0b"]
        for i, k in enumerate(used):
            fa.add_trace(go.Scatter(x=pv.index, y=pv[k], name=BT_METRICS[k][0],
                                    line=dict(color=palette[i], width=1.4), hovertemplate="%{y:,.2f}"), i + 2, 1)
            for kk, op, v in rules:
                if kk == k:
                    fa.add_hline(y=v, line_dash="dash", line_color="#22c55e", row=i + 2, col=1)
        fa.update_yaxes(type="log", row=1, col=1)
        fa.update_layout(template="plotly_white", paper_bgcolor="rgba(255,255,255,0)", plot_bgcolor="rgba(250,248,255,0.85)",
                         height=380 + 200 * len(used), margin=dict(l=12, r=12, t=38, b=60),
                         legend=dict(orientation="h", yanchor="top", y=-0.04, xanchor="center", x=0.5))
        fa.update_xaxes(showgrid=True, gridcolor="#e7e3f5")
        fa.update_yaxes(showgrid=True, gridcolor="#e7e3f5")
        st.plotly_chart(link_crosshair(fa, n_rows), width="stretch")

        if not entries:
            st.info("The rule was never true in this instrument's history — loosen a threshold.")
        else:
            bb1, bb2 = st.columns(2)
            pal = {"Fresh signals": "#22c55e", "Every day rule is true": "#86efac", "All days (baseline)": "#64748b"}
            for col, field, title in ((bb1, "Avg return %", "Average return after entry"),
                                      (bb2, "Avg excess vs bmk %", f"Average excess return vs {benchmark}")):
                fb = go.Figure()
                for lab, clr in pal.items():
                    sub = bt[bt["Entries"] == lab]
                    fb.add_trace(go.Bar(x=sub["Horizon"], y=sub[field], name=lab, marker_color=clr,
                                        text=[f"{v:+.1f}%" if pd.notna(v) else "" for v in sub[field]],
                                        textposition="outside",
                                        customdata=sub[["N", "% positive", "% beat bmk"]].values,
                                        hovertemplate="%{x}: %{y:+.1f}%<br>N %{customdata[0]} · positive "
                                                      "%{customdata[1]:.0f}% · beat bmk %{customdata[2]:.0f}%<extra>"
                                                      + lab + "</extra>"))
                fb.add_hline(y=0, line_color="#94a3b8")
                fb.update_layout(template="plotly_white", paper_bgcolor="rgba(255,255,255,0)", plot_bgcolor="rgba(250,248,255,0.85)",
                                 barmode="group", height=400, title=title, yaxis_title="%",
                                 legend=dict(orientation="h", y=-0.15))
                col.plotly_chart(fb, width="stretch")

            st.markdown("**Return statistics** (1Y+ also shown as annualised CAGR)")
            st.dataframe(bt, width="stretch", hide_index=True)

            st.markdown("**Every fresh signal and what followed** (blank = horizon not reached yet)")
            sig = bdf.loc[entries, ["close"] + [k for k in used] + [f"fwd_{h}" for h, _ in BT_HORIZONS]
                          + [f"xs_{h}" for h, _ in BT_HORIZONS]].copy()
            sig.columns = (["Close"] + [BT_METRICS[k][0] for k in used] + [f"{h} return %" for h, _ in BT_HORIZONS]
                           + [f"{h} vs bmk %" for h, _ in BT_HORIZONS])
            sig.index = sig.index.strftime("%d %b %Y")
            st.dataframe(sig.round(2), width="stretch")
            st.download_button("Download signals CSV", sig.round(2).to_csv().encode("utf-8"),
                               file_name=f"backtest_{selected_index.replace(' ', '_')}.csv", mime="text/csv")
            st.caption("‘Every day’ rows count overlapping windows, so they look more certain than they are; "
                       "‘Fresh signals’ are closer to what an investor would act on. Past behaviour is no "
                       "guarantee of future returns.")

    # ---------------- Who meets this rule today? ----------------
    st.divider()
    st.markdown(f"#### 🔎 Who meets this rule today? — every {SCAN_NOUN} vs {benchmark}")
    _scan = load_scan_snapshot(st.session_state.cache_nonce)
    if _scan is None:
        st.info("Today's snapshot isn't available yet — it is built every evening by the update job.")
    elif not rules and not bt_quads:
        st.caption("Add a condition above to scan.")
    else:
        if (float(lookback_years) != 3.0 or window_mode != "calendar" or int(peg_years) != 3
                or int(peg_zwin) != SCAN_PEG_ZWIN):
            st.warning(f"The scan uses the nightly snapshot at default settings (3Y calendar Z lookback, PEG 3-year "
                       f"CAGR, PEG Z window {SCAN_PEG_ZWIN}Y). Your current settings differ, so Z-score conditions "
                       "may match slightly differently from the back-test above.")
        hits = scan_evaluate(_scan, benchmark, rules, bt_join, bt_quads)
        snap_date = _scan.loc[_scan["day"] == "t0", "date"].max()
        cmap_ = {m["index_name"]: m for m in catalog}
        n_all = _scan.loc[(_scan["day"] == "t0") & (_scan["benchmark"] == benchmark), "name"].nunique()
        st.markdown(f"**{len(hits)}** of {n_all} match today (snapshot {snap_date}).")
        if len(hits):
            used_keys = list(dict.fromkeys(k for k, _, _ in rules))
            show = pd.DataFrame({
                "Name": hits.index,
                "Company": [cmap_.get(n, {}).get("name", "") for n in hits.index],
                "Category": [cmap_.get(n, {}).get("category", "") for n in hits.index],
            })
            for k in used_keys:
                show[BT_METRICS[k][0]] = hits[k].to_numpy()
            for k in ("pe_z", "pb_z", "alpha_1m", "alpha_3m", "rs_ratio"):
                if k not in used_keys:
                    show[BT_METRICS[k][0]] = hits[k].to_numpy()
            show["RRG quadrant"] = hits["quadrant"].to_numpy()
            if not show["Company"].astype(bool).any():
                show = show.drop(columns=["Company"])
            k0, op0, _ = rules[0] if rules else (None, None, None)
            if k0:
                show = show.sort_values(BT_METRICS[k0][0], ascending=op0 in ("<", "≤", "crosses below"),
                                        na_position="last")
            st.dataframe(show.round(2), width="stretch", hide_index=True, height=min(560, 38 + 35 * len(show)))
            o1, o2, o3 = st.columns([2, 1, 1])
            with o1:
                pick_hit = st.selectbox("Open one in the app", list(show["Name"]), key="scan_pick")
            with o2:
                st.write("")
                if st.button("Open", key="scan_open", width="stretch"):
                    st.session_state.selected_index = pick_hit
                    st.rerun()
            with o3:
                st.write("")
                st.download_button("Download matches CSV", show.round(2).to_csv(index=False).encode("utf-8"),
                                   file_name="rule_matches_today.csv", mime="text/csv", width="stretch")


# ==================== TAB 2: RELATIVE STRENGTH & INSIGHTS ====================
with tab_rs:
    rs_col1, rs_col2 = st.columns([1.4, 1.4])
    with rs_col1:
        rs_cat = st.selectbox(
            "Rotation Universe",
            ["Sectoral Indices", "All"] + [c for c in all_categories if c != "Sectoral Indices"],
            index=0,
        )
    with rs_col2:
        rs_signal_choice = st.selectbox(
            "Signal Valuation Basis",
            ["Composite (P/E & P/B Z)"] + [m["z_label"] for m in METRIC_SPECS],
            index=0,
        )
    rs_metric_key = "composite" if rs_signal_choice.startswith("Composite") else METRIC_BY_LABEL[rs_signal_choice]["key"]
    if rs_metric_key != "composite":
        _, _, rs_universe, _ = cached_universe_analytics(
            lookback_years=lookback_years,
            window_mode=window_mode,
            benchmark=benchmark,
            rs_metric=rs_metric_key,
            gsec_override=gsec_override,
            cache_nonce=st.session_state.cache_nonce,
        )

    sec_sum = rs_universe.get("sectoral_summary") or {}
    if sec_sum:
        st.markdown(f"#### Today's Sectoral Strength Summary (vs {benchmark})")
        st.info(sec_sum.get("headline", ""))
        b = sec_sum.get("breadth") or {}
        if b:
            b1, b2, b3, b4, b5, b6 = st.columns(6)
            b1.metric("1M Outperformers", f"{b.get('outperforming_1m')}/{b.get('total_sectors')}", f"{b.get('pct_outperforming_1m')}%")
            b2.metric("Above RS 50-DMA", f"{b.get('above_50dma')}/{b.get('total_sectors')}", f"{b.get('pct_above_50dma')}%")
            b3.metric("Leading", b.get("leading_count", 0))
            b4.metric("Improving", b.get("improving_count", 0))
            b5.metric("Weakening", b.get("weakening_count", 0))
            b6.metric("Lagging", b.get("lagging_count", 0))

        for line in (sec_sum.get("paragraphs") or [])[1:]:
            st.markdown(f"- {line}")

    rs_items = [
        it
        for it in (rs_universe.get("items") or [])
        if rs_cat == "All" or it["category"] == rs_cat
    ]

    # 4 Actionable Signal Buckets
    st.markdown("#### Actionable Trading Signal Buckets")
    s1, s2, s3, s4 = st.columns(4)
    bucket_defs = [
        (s1, "Value Inflection", "Cheap + RS Turning Up", "#10b981", ["Value Inflection"]),
        (s2, "Momentum Leaders", "Fair Val + Strong RS", "#38bdf8", ["Momentum Leader", "Momentum Emerging"]),
        (s3, "Extended / Exhaustion", "Expensive Valuation", "#f43f5e", ["Exhaustion / Trim", "Extended Leader"]),
        (s4, "Value Traps", "Cheap + Lagging RS", "#f59e0b", ["Value Trap"]),
    ]
    from core.rs_analytics import LOWER_IS_CHEAPER

    _sign = 1.0 if LOWER_IS_CHEAPER.get(rs_metric_key, True) else -1.0

    def _cheap(it):  # signed valuation Z: negative = cheap, whatever the basis
        vz = it.get("val_z")
        return _sign * vz if vz is not None else 0.0

    # Strongest candidates first in each bucket
    bucket_sort = {
        "Value Inflection": lambda it: (_cheap(it), -(it.get("alpha_1m") or 0)),
        "Momentum Leaders": lambda it: (-(it.get("alpha_3m") or -999), _cheap(it)),
        "Extended / Exhaustion": lambda it: (-_cheap(it), it.get("alpha_1m") or 0),
        "Value Traps": lambda it: (_cheap(it), it.get("alpha_1m") or 0),
    }
    bucket_members: dict[str, list] = {}
    for col, title, sub, clr, sig_names in bucket_defs:
        matches = sorted([it for it in rs_items if it["signal"] in sig_names], key=bucket_sort[title])
        bucket_members[title] = matches
        with col:
            st.markdown(
                f"<div class='signal-card' style='border-color:{clr}55;'>"
                f"<div style='font-weight:700;color:{clr};'>{title} ({len(matches)})</div>"
                f"<div style='font-size:11px;color:#6b7280;margin-bottom:6px;'>{sub} · top 8 shown</div>"
                f"</div>",
                unsafe_allow_html=True,
            )
            if not matches:
                st.caption("None in current filter.")
            else:
                for it in matches[:8]:
                    a1 = it.get("alpha_1m")
                    vz = it.get("val_z")
                    lbl = f"{it['index_name']} ({f'{a1:+.1f}% 1M' if a1 is not None else '—'}, {f'{vz:+.1f}σ' if vz is not None else '—'})"
                    if st.button(lbl, key=f"sig_{title}_{it['index_name']}", width="stretch"):
                        st.session_state.selected_index = it["index_name"]
                        st.rerun()

    # Full lists: every member of each bucket, sortable, with CSV export
    with st.expander(f"📋 Full bucket lists — all {sum(len(v) for v in bucket_members.values())} names "
                     f"({rs_cat}, vs {benchmark})", expanded=False):
        st.caption("Click a column header to sort. Order shown: strongest candidates first "
                   "(Value Inflection / Value Traps: cheapest; Momentum: highest 3M alpha; Extended: most expensive).")
        def _bucket_frame(rows):
            return pd.DataFrame([{
                    "Name": it["index_name"],
                    "Company": (catalog_map.get(it["index_name"]) or {}).get("name", "") if "catalog_map" in globals() else "",
                    "Category": it.get("category"),
                    "Signal": it.get("signal"),
                    "Val Z": it.get("val_z"),
                    "1M Alpha %": it.get("alpha_1m"),
                    "3M Alpha %": it.get("alpha_3m"),
                    "6M Alpha %": it.get("alpha_6m"),
                    "RRG Quadrant": it.get("quadrant"),
                    "RS > 50-DMA": it.get("rs_above_50dma"),
                    "Reason": it.get("signal_reason"),
            } for it in rows])

        _all = [ _bucket_frame(bucket_members[t]).assign(Bucket=t)
                 for _, t, _, _, _ in bucket_defs if bucket_members[t] ]
        if _all:
            combined = pd.concat(_all, ignore_index=True)
            combined = combined[["Bucket"] + [c for c in combined.columns if c != "Bucket"]]
            if "Company" in combined and not combined["Company"].astype(bool).any():
                combined = combined.drop(columns=["Company"])
            st.download_button(f"⬇️ Download all 4 buckets in one CSV ({len(combined)} rows)",
                               combined.to_csv(index=False).encode("utf-8"),
                               file_name=f"all_buckets_{benchmark.replace(' ', '_').lower()}.csv",
                               mime="text/csv", key="dl_all_buckets", type="primary",
                               help="One file with a 'Bucket' column: filter by bucket, sector, quadrant or any column in Excel / Sheets.")
        btabs = st.tabs([f"{t} ({len(bucket_members[t])})" for _, t, _, _, _ in bucket_defs])
        for (_, title, _, _, _), bt_tab in zip(bucket_defs, btabs):
            with bt_tab:
                rows = bucket_members[title]
                if not rows:
                    st.caption("None in current filter.")
                    continue
                full = _bucket_frame(rows)
                if not full["Company"].astype(bool).any():
                    full = full.drop(columns=["Company"])
                st.dataframe(full, width="stretch", hide_index=True, height=min(600, 38 + 35 * len(full)),
                             column_config={"Val Z": st.column_config.NumberColumn(format="%+.2f"),
                                            "1M Alpha %": st.column_config.NumberColumn(format="%+.1f"),
                                            "3M Alpha %": st.column_config.NumberColumn(format="%+.1f"),
                                            "6M Alpha %": st.column_config.NumberColumn(format="%+.1f")})
                st.download_button(f"Download {title} CSV", full.to_csv(index=False).encode("utf-8"),
                                   file_name=f"bucket_{title.split(' ')[0].lower()}_{benchmark.replace(' ', '_').lower()}.csv",
                                   mime="text/csv", key=f"dl_{title}")

    # RRG Quadrant Chart
    rrg_df = pd.DataFrame([it for it in rs_items if it.get("rs_ratio") is not None and it.get("rs_momentum") is not None])
    if not rrg_df.empty:
        q_colors = {"Leading": "#10b981", "Improving": "#38bdf8", "Weakening": "#f59e0b", "Lagging": "#f43f5e"}
        rrg_fig = go.Figure()
        rrg_fig.add_shape(type="rect", x0=100, x1=135, y0=100, y1=135, fillcolor="#10b981", opacity=0.07, line_width=0)
        rrg_fig.add_shape(type="rect", x0=65, x1=100, y0=100, y1=135, fillcolor="#38bdf8", opacity=0.06, line_width=0)
        rrg_fig.add_shape(type="rect", x0=100, x1=135, y0=65, y1=100, fillcolor="#f59e0b", opacity=0.06, line_width=0)
        rrg_fig.add_shape(type="rect", x0=65, x1=100, y0=65, y1=100, fillcolor="#f43f5e", opacity=0.07, line_width=0)
        rrg_fig.add_vline(x=100, line_color="#64748b", line_width=1.2)
        rrg_fig.add_hline(y=100, line_color="#64748b", line_width=1.2)

        for q_name, clr in q_colors.items():
            sub = rrg_df[rrg_df["quadrant"] == q_name]
            if sub.empty:
                continue
            rrg_fig.add_trace(
                go.Scatter(
                    x=sub["rs_ratio"],
                    y=sub["rs_momentum"],
                    mode="markers+text",
                    name=q_name,
                    text=sub["index_name"].str.replace("NIFTY ", "", regex=False),
                    textposition="top center",
                    textfont=dict(size=9),
                    marker=dict(size=10, color=clr, line=dict(width=1, color="#ffffff")),
                    customdata=sub[["index_name", "alpha_1m", "alpha_3m", "val_z", "signal"]],
                    hovertemplate=(
                        "<b>%{customdata[0]}</b><br>"
                        "RS-Ratio: %{x:.1f} | RS-Mom: %{y:.1f}<br>"
                        "1M Alpha: %{customdata[1]:+.1f}% | 3M Alpha: %{customdata[2]:+.1f}%<br>"
                        "Val Z: %{customdata[3]:+.2f}σ | Signal: %{customdata[4]}<extra></extra>"
                    ),
                )
            )

        rrg_fig.update_layout(
            title=f"Relative Rotation Graph (RRG) vs {benchmark} — {rs_cat}",
            template="plotly_white",
            paper_bgcolor="rgba(255,255,255,0)",
            plot_bgcolor="rgba(250,248,255,0.85)",
            height=520,
            xaxis=dict(title=f"RS-Ratio vs {benchmark} (100 = Neutral)", range=[70, 130], gridcolor="#e7e3f5"),
            yaxis=dict(title="RS-Momentum (100 = Neutral)", range=[70, 130], gridcolor="#e7e3f5"),
        )
        st.plotly_chart(rrg_fig, width="stretch")

    # RS Leaderboard Table
    if rs_items:
        lb_df = pd.DataFrame(rs_items)[
            [
                "index_name",
                "category",
                "alpha_1w",
                "alpha_1m",
                "alpha_3m",
                "alpha_6m",
                "alpha_1y",
                "mansfield_rs",
                "quadrant",
                "val_z",
                "beta_1y",
                "is_52w_rs_high",
                "signal",
                "signal_reason",
            ]
        ].sort_values(by="alpha_3m", ascending=False, na_position="last")
        lb_df.columns = [
            "Index",
            "Category",
            "1W Alpha %",
            "1M Alpha %",
            "3M Alpha %",
            "6M Alpha %",
            "1Y Alpha %",
            "Mansfield RS %",
            "RRG Quadrant",
            "Val Z",
            "1Y Beta",
            "52W RS High",
            "Signal",
            "Reason",
        ]
        st.dataframe(lb_df, width="stretch", hide_index=True)
        st.download_button(
            "Download RS Leaderboard CSV",
            lb_df.to_csv(index=False).encode("utf-8"),
            file_name=f"nifty_rs_{benchmark.replace(' ', '_').lower()}.csv",
            mime="text/csv",
        )

# ==================== TAB 3: SCREENER ====================
with tab_screener:
    sc_cat = st.selectbox("Screener Category", ["All"] + all_categories, index=0, key="sc_cat")
    sc_q = st.text_input("Filter Screener", placeholder="Search index name...", key="sc_q")

    scr_rows = []
    for m in catalog:
        name = m["index_name"]
        if sc_cat != "All" and m["category"] != sc_cat:
            continue
        if sc_q.strip() and sc_q.strip().lower() not in name.lower():
            continue
        s = summaries.get(name) or {}
        scr_rows.append(
            {
                "Index": name,
                "Category": m["category"].replace(" Indices", ""),
                "Close": s.get("latest_close"),
                "1Y Ret %": s.get("return_1y_pct"),
                "PEG": s.get("latest_peg"),
                "PEG Z": s.get("peg_z"),
                "P/E": s.get("latest_pe"),
                "P/E Z": s.get("pe_z"),
                "P/B": s.get("latest_pb"),
                "P/B Z": s.get("pb_z"),
                "P/B-G": s.get("latest_pbg"),
                "P/B-G Z": s.get("pbg_z"),
                "Div Yld %": s.get("latest_div_yield"),
                "Div Yld Z": s.get("div_yield_z"),
                "EY %": s.get("latest_ey"),
                "EY Z": s.get("ey_z"),
                "Bond-Eq Gap": s.get("latest_bond_equity_gap"),
                "Bond-Eq Gap Z": s.get("bond_equity_gap_z"),
                "Regime": s.get("regime"),
            }
        )

    scr_df = pd.DataFrame(scr_rows)
    st.dataframe(scr_df, width="stretch", hide_index=True, height=560)
    if not scr_df.empty:
        st.download_button(
            "Download Full Valuation Screener CSV",
            scr_df.to_csv(index=False).encode("utf-8"),
            file_name="nifty_valuation_screener.csv",
            mime="text/csv",
        )

# ==================== TAB 4: VALUATION MATRIX ====================
with tab_matrix:
    mx1, mx2 = st.columns(2)
    with mx1:
        x_lbl = st.selectbox("X-Axis Metric", [m["z_label"] for m in METRIC_SPECS], index=1)
    with mx2:
        y_lbl = st.selectbox("Y-Axis Metric", [m["z_label"] for m in METRIC_SPECS], index=2)

    x_spec = METRIC_BY_LABEL[x_lbl]
    y_spec = METRIC_BY_LABEL[y_lbl]

    mx_rows = []
    for m in catalog:
        s = summaries.get(m["index_name"])
        if not s:
            continue
        xz = s.get(f"{x_spec['key']}_z")
        yz = s.get(f"{y_spec['key']}_z")
        if xz is None or yz is None:
            continue
        mx_rows.append(
            {
                "index_name": m["index_name"],
                "category": m["category"],
                "x_z": xz,
                "y_z": yz,
                "x_raw": s.get(f"latest_{x_spec['key']}"),
                "y_raw": s.get(f"latest_{y_spec['key']}"),
                "regime": s.get("regime", "Fair Value"),
            }
        )

    mx_df = pd.DataFrame(mx_rows)
    if not mx_df.empty:
        # Colour by "expensiveness": flip yield-type metrics (higher = cheaper) so red always = expensive
        x_sign = 1.0 if x_spec["lower_is_cheaper"] else -1.0
        y_sign = 1.0 if y_spec["lower_is_cheaper"] else -1.0
        mx_df["rich_z"] = x_sign * mx_df["x_z"] + y_sign * mx_df["y_z"]
    if mx_df.empty:
        st.info("No indices have both selected metrics available.")
    else:
        mx_fig = go.Figure()
        mx_fig.add_vline(x=0, line_color="#475569")
        mx_fig.add_hline(y=0, line_color="#475569")
        mx_fig.add_trace(
            go.Scatter(
                x=mx_df["x_z"],
                y=mx_df["y_z"],
                mode="markers+text",
                text=mx_df["index_name"].str.replace("NIFTY ", "", regex=False),
                textposition="top center",
                textfont=dict(size=8),
                marker=dict(
                    size=9,
                    color=mx_df["rich_z"],
                    colorscale="RdYlGn_r",
                    showscale=True,
                    colorbar=dict(title="Rich ↑ / Cheap ↓"),
                ),
                customdata=mx_df[["index_name", "category", "x_raw", "y_raw", "regime"]],
                hovertemplate=(
                    "<b>%{customdata[0]}</b> (%{customdata[1]})<br>"
                    f"{x_spec['short']}: %{{x:+.2f}}σ (Raw: %{{customdata[2]:.2f}})<br>"
                    f"{y_spec['short']}: %{{y:+.2f}}σ (Raw: %{{customdata[3]:.2f}})<br>"
                    "Regime: %{customdata[4]}<extra></extra>"
                ),
            )
        )
        mx_fig.update_layout(
            title=f"Valuation Matrix — {x_spec['short']} vs {y_spec['short']} ({lookback_years}Y)",
            template="plotly_white",
            paper_bgcolor="rgba(255,255,255,0)",
            plot_bgcolor="rgba(250,248,255,0.85)",
            height=560,
            xaxis=dict(title=x_spec["z_label"], gridcolor="#e7e3f5"),
            yaxis=dict(title=y_spec["z_label"], gridcolor="#e7e3f5"),
        )
        st.plotly_chart(mx_fig, width="stretch")

# ---------------- Footer ----------------
st.markdown(
    "<div class='app-footer'><div class='n'>Index (Market Cap & Sector Wise) Valuation and Relative Strength Dashboard</div>"
    "<div class='n' style='font-size:1rem;margin-top:2px;'>© Dr Shantanu Samanta</div>"
    "<div class='d'>Educational tool, not investment advice.</div></div>",
    unsafe_allow_html=True,
)
