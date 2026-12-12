# NIFTY 50 — PEG Z-Score (Streamlit)

Charts the PEG ratio of the NIFTY 50 and its Z-score over the whole P/E history published by
NSE Indices (Jan 1999 to today, ~28 years).

**Method**
1. P/E, P/B, dividend yield and closing values come from niftyindices.com (Historical Data reports).
2. Index EPS = Close ÷ P/E (optionally smoothed with a rolling median).
3. Rolling 3-year or 5-year EPS CAGR (%).
4. PEG = P/E ÷ CAGR in percentage points (undefined when growth is below a floor, default 2%; capped at 5 by default).
5. PEG Z-score = (PEG − mean) ÷ σ, over a rolling window (default 10 years) or the full history.

**What you get**
- PEG Z-score chart with NIFTY coloured by zone, drawdown peaks/troughs marked
- **Entry back-test**: buy when PEG Z < your threshold (default −1) → NIFTY return after 1, 3 and 5 years
  (CAGR and total return), compared with every day below the threshold and with all days; charts of
  signals on NIFTY, average returns by horizon, and each signal's outcome
- PEG with percentile bands (10/25/50/75/90) or mean ± σ bands; 3Y vs 5Y PEG
- Implied EPS and its CAGR; P/E, P/B, dividend yield
- NIFTY drawdowns (≥ 20% by default) with PEG Z at peak and trough
- Summary table, forward returns by zone, optional forward-EPS-growth estimate → forward PEG and its Z
- Export: computed table (CSV), raw data (CSV) and a colour PDF report

Zones: ≤ −2 Deep value · −2 to −1 Cheap · −1 to +1 Fair · +1 to +2 Expensive · ≥ +2 Very expensive.

## Data sources inside the app
- **Bundled file + live top-up** (default): loads `data/nifty50_valuation.csv` if present and fetches only the new days.
- **Live fetch**: pulls every year from NiftyIndices (about 1 minute on the first run, then cached for 6 hours).
- **Upload CSV(s)**: upload the "P/E, P/B & Div Yield" CSV and the "Price" CSV downloaded from
  https://www.niftyindices.com/reports/historical-data (or one merged file with Date, Close, P/E).

NiftyIndices sometimes blocks requests from overseas cloud servers. If live fetch fails on
Streamlit Cloud, run the app once on your own PC (or use the upload option), click
**Download raw data**, and put that file in `data/nifty50_valuation.csv` in the repo.
From then on the app only needs to top up a few days.

## Deploy
1. Create a new GitHub repo (e.g. `nifty-peg-z`), click "uploading an existing file", drag in
   `app.py`, `requirements.txt`, `README.md`, the `.streamlit` folder and the `data` folder, then Commit.
2. On share.streamlit.io: New app → pick the repo → Main file path `app.py` → Deploy.

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```

© Dr Shantanu Samanta · Educational tool, not investment advice.
