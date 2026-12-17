# Nifty Indices — Valuation, Z-Score & Relative Strength Terminal (Streamlit)

**by Dr Shantanu Samanta**

Streamlit app for all **148 Nifty equity indices** from `niftyindices.com`, plus the **India 10Y G-Sec yield** from FRED (`INDIRLTLT01STM`).

## Features
- **Price / OHLC candlestick and line charts** lined up with Z-score and relative-strength panels.
- **7 valuation Z-scores** (lookback 0.5–10Y, default 3Y, calendar or trading-day window):
  1. PEG (P/E ÷ EPS growth) Z
  2. P/E Z
  3. P/B Z
  4. P/B-to-growth (P/B ÷ book growth) Z
  5. Dividend yield % Z
  6. Earnings yield % (1/PE) Z
  7. Bond-equity gap (EY – 10Y G-Sec) Z
- **Relative strength vs NIFTY 500** (default) or **NIFTY 50**: plain-words sector breadth summary, 4 signal buckets (*Value Inflection*, *Momentum Leaders*, *Extended / Exhaustion*, *Value Traps*), Relative Rotation Graph (RRG), and historical forward-return check of each regime.
- **PEG (3Y/5Y EPS CAGR) & forward returns** tab: PEG = P/E ÷ rolling 3- or 5-year EPS CAGR with its Z-score, and NIFTY returns 1, 3 and 5 years after entering when PEG Z is below your threshold (default −1).
- **Linked crosshair**: hovering any panel draws one vertical line through every panel and one box with every value for that date.
- **148-index valuation screener** and **valuation matrix**, with CSV export.

## Data: fetched once, stored permanently, updated daily
| What | Where |
|---|---|
| Full history (from 1995; P/E·P/B from ~1999), one file per month | `data/history/daily/YYYY/YYYY-MM.csv.gz` |
| Index list (+ whether full history is stored) | `data/history/catalog.csv` |
| India 10Y G-Sec (monthly) | `data/history/gsec_10y.csv` |
| Local working database (rebuilt automatically, not committed) | `data/nifty_indices.db` |

- The full history of each index is downloaded **only once**. After that, only the days after the last stored date are fetched.
- A GitHub Action (`.github/workflows/update-valuation-data.yml`) runs every weekday at **19:17 IST**, fetches the new days and commits only the month files that changed. Streamlit Cloud picks up the push and the app imports the new rows on its next run.
- The **Refresh / Sync** buttons in the app also fetch only new days. On Streamlit Cloud those in-app updates last until the app reboots; the daily Action is what stores them permanently.

Update manually:
```bash
python update_data.py          # only new data
python update_data.py --full   # re-download everything
```

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
Repository `drshantanusamanta-cell/nifty-peg-z`, branch `main`, main file `app.py`. An existing deployment of this repo picks up the new app automatically.

*This app replaced the earlier NIFTY PEG Z-Score app (Dec 2026); that version remains in the git history (commit `0eaf9bd`).*

---
© Dr Shantanu Samanta · Educational tool, not investment advice.
