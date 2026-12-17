"""Client for fetching index metadata, historical OHLC prices, and PE/PB ratios from niftyindices.com.

(c) Dr Shantanu Samanta. For education only - not investment advice.
"""

from __future__ import annotations

import csv
import io
import json
import threading
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

try:
    from curl_cffi import requests as cffi_requests
except ImportError:
    cffi_requests = None

BASE_URL = "https://www.niftyindices.com"
MAPPING_URL = "https://liveindexsa.niftyindices.com/assets/json/IndexMapping.json"
FRED_GSEC_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=INDIRLTLT01STM"

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/javascript, */*; q=0.01",
    "Accept-Language": "en-US,en;q=0.9",
    "Origin": "https://www.niftyindices.com",
    "Referer": "https://www.niftyindices.com/reports/historical-data",
    "X-Requested-With": "XMLHttpRequest",
}


@dataclass(frozen=True)
class IndexInfo:
    """Metadata describing an index on niftyindices.com."""

    index_name: str
    trading_name: str
    category: str


def _parse_float(value: Any) -> float | None:
    """Safely convert an API string/number to float, returning None for missing or '-'."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace(",", "")
    if not text or text in {"-", "--", "NA", "N/A", "null", "None"}:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _parse_trade_date(value: Any) -> str | None:
    """Parse Nifty Indices date strings (e.g. '17 Dec 2026') into ISO 'YYYY-MM-DD'."""
    if not value:
        return None
    text = str(value).strip()
    for fmt in ("%d %b %Y", "%d-%b-%Y", "%d %B %Y", "%Y-%m-%d", "%d/%m/%Y"):
        try:
            return datetime.strptime(text, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


def _sanitize_ohlc(entry: dict[str, Any]) -> None:
    """Blank out open/high/low that are clearly wrong in the source (e.g. 10x the close in old data)."""
    close = entry.get("close")
    if close is None or close <= 0:
        return
    for k in ("open", "high", "low"):
        v = entry.get(k)
        if v is not None and (v <= 0 or v > close * 1.5 or v < close / 1.5):
            entry["open"] = entry["high"] = entry["low"] = None
            return


def _format_api_date(d: date) -> str:
    return d.strftime("%d-%b-%Y")


def _normalize_key(name: str) -> str:
    return "".join(name.upper().split())


class NiftyIndicesClient:
    """Thread-safe HTTP client for niftyindices.com BackPage APIs."""

    def __init__(self, timeout: int = 25) -> None:
        self.timeout = timeout
        self._local = threading.local()
        self._mapping_lock = threading.Lock()
        self._mapping_cache: dict[str, str] | None = None
        self._mapping_fetched_at: float = 0.0

    def _session(self) -> requests.Session:
        sess = getattr(self._local, "session", None)
        if sess is None:
            sess = requests.Session()
            sess.headers.update(DEFAULT_HEADERS)
            retry = Retry(
                total=3,
                backoff_factor=0.6,
                status_forcelist=[429, 500, 502, 503, 504],
                allowed_methods=["GET", "POST"],
            )
            adapter = HTTPAdapter(max_retries=retry, pool_connections=10, pool_maxsize=10)
            sess.mount("https://", adapter)
            sess.mount("http://", adapter)
            self._local.session = sess
        return sess

    def _decode_json(self, resp: requests.Response) -> Any:
        resp.raise_for_status()
        text = resp.content.decode("utf-8-sig").strip()
        if not text:
            return []
        parsed = json.loads(text)
        # Handle legacy ASP.NET {"d": "..."} wrapper if ever returned
        if isinstance(parsed, dict) and "d" in parsed and isinstance(parsed["d"], str):
            return json.loads(parsed["d"])
        return parsed

    def _post_json(self, path: str, payload: dict[str, Any] | None = None) -> Any:
        url = f"{BASE_URL}{path}"
        resp = self._session().post(
            url,
            json=payload if payload is not None else {},
            headers={"Content-Type": "application/json; charset=UTF-8"},
            timeout=self.timeout,
        )
        return self._decode_json(resp)

    def _post_form(self, path: str, form_data: dict[str, str]) -> Any:
        url = f"{BASE_URL}{path}"
        resp = self._session().post(
            url,
            data=form_data,
            headers={"Content-Type": "application/x-www-form-urlencoded; charset=UTF-8"},
            timeout=self.timeout,
        )
        return self._decode_json(resp)

    def get_index_mapping(self, force_refresh: bool = False) -> dict[str, str]:
        """Fetch IndexMapping.json mapping long index names to Trading_Index_Name."""
        with self._mapping_lock:
            now = time.time()
            if (
                not force_refresh
                and self._mapping_cache is not None
                and (now - self._mapping_fetched_at) < 3600
            ):
                return self._mapping_cache

            resp = self._session().get(MAPPING_URL, timeout=self.timeout)
            items = self._decode_json(resp)
            lookup: dict[str, str] = {}
            for item in items:
                long_name = str(item.get("Index_long_name") or "").strip()
                trading_name = str(item.get("Trading_Index_Name") or "").strip()
                if not trading_name:
                    continue
                if long_name:
                    lookup[_normalize_key(long_name)] = trading_name
                lookup[_normalize_key(trading_name)] = trading_name

            self._mapping_cache = lookup
            self._mapping_fetched_at = now
            return lookup

    def resolve_trading_name(self, index_name: str) -> str:
        """Resolve a UI index name to the API's uppercase Trading_Index_Name."""
        lookup = self.get_index_mapping()
        probe = index_name.strip()
        if probe.upper() == "NIFTY INDIA CORPORATE GROUP INDEX - TATA GROUP 25 CAP":
            probe = "NIFTY INDIA CORPORATE GROUP INDEX - TATA GROUP 25% CAP"
        mapped = lookup.get(_normalize_key(probe), index_name.strip())
        return mapped.upper().strip()

    def fetch_index_catalog(self) -> list[IndexInfo]:
        """Discover all available Equity indices across Broad, Sectoral, Strategy, and Thematic."""
        self.get_index_mapping()
        group = "P/E, P/B & Div.Yield values"
        sub_rows = self._post_json(
            "/BackPage/gethistoricaltypeSubindexdata",
            {"cinfo": {"indextype": "Equity", "indexgroup": group}},
        )
        categories = [str(row.get("indextype")).strip() for row in sub_rows if row.get("indextype")]

        seen: dict[str, IndexInfo] = {}
        for category in categories:
            rows = self._post_form(
                "/BackPage/gethistoricaltypeindexdata",
                {"cinfo[indextype]": category, "cinfo[indexgroup]": group},
            )
            for row in rows:
                name = str(row.get("indextype") or "").strip()
                if not name or name == "0":
                    continue
                if name not in seen:
                    seen[name] = IndexInfo(
                        index_name=name,
                        trading_name=self.resolve_trading_name(name),
                        category=category,
                    )

        return sorted(seen.values(), key=lambda x: (x.category, x.index_name))

    def _fetch_chunk_price(
        self, index_name: str, trading_name: str, start_d: date, end_d: date
    ) -> list[dict[str, Any]]:
        cinfo = json.dumps(
            {
                "name": trading_name,
                "startDate": _format_api_date(start_d),
                "endDate": _format_api_date(end_d),
                "indexName": index_name,
            }
        )
        data = self._post_json("/BackPage/getHistoricaldatatabletoString", {"cinfo": cinfo})
        return data if isinstance(data, list) else []

    def _fetch_chunk_pepb(
        self, index_name: str, trading_name: str, start_d: date, end_d: date
    ) -> list[dict[str, Any]]:
        cinfo = json.dumps(
            {
                "name": trading_name,
                "startDate": _format_api_date(start_d),
                "endDate": _format_api_date(end_d),
                "indexName": index_name,
            }
        )
        data = self._post_json("/BackPage/getpepbHistoricaldataDBtoString", {"cinfo": cinfo})
        return data if isinstance(data, list) else []

    def fetch_index_history(
        self,
        index_name: str,
        trading_name: str | None = None,
        start_date: date | None = None,
        end_date: date | None = None,
        chunk_days: int = 730,
    ) -> list[dict[str, Any]]:
        """Fetch and merge daily OHLC prices and PE/PB/DivYield for an index over a date range."""
        end_d = end_date or date.today()
        start_d = start_date or (end_d - timedelta(days=365 * 7))
        resolved_trading = trading_name or self.resolve_trading_name(index_name)

        merged: dict[str, dict[str, Any]] = {}

        cur_start = start_d
        while cur_start <= end_d:
            cur_end = min(end_d, cur_start + timedelta(days=chunk_days))
            price_rows = self._fetch_chunk_price(index_name, resolved_trading, cur_start, cur_end)
            pepb_rows = self._fetch_chunk_pepb(index_name, resolved_trading, cur_start, cur_end)

            for row in price_rows:
                iso_date = _parse_trade_date(row.get("HistoricalDate"))
                if not iso_date:
                    continue
                entry = merged.setdefault(
                    iso_date,
                    {
                        "trade_date": iso_date,
                        "open": None,
                        "high": None,
                        "low": None,
                        "close": None,
                        "pe": None,
                        "pb": None,
                        "div_yield": None,
                    },
                )
                entry["open"] = _parse_float(row.get("OPEN"))
                entry["high"] = _parse_float(row.get("HIGH"))
                entry["low"] = _parse_float(row.get("LOW"))
                entry["close"] = _parse_float(row.get("CLOSE"))

            for row in pepb_rows:
                iso_date = _parse_trade_date(row.get("DATE"))
                if not iso_date:
                    continue
                entry = merged.setdefault(
                    iso_date,
                    {
                        "trade_date": iso_date,
                        "open": None,
                        "high": None,
                        "low": None,
                        "close": None,
                        "pe": None,
                        "pb": None,
                        "div_yield": None,
                    },
                )
                entry["pe"] = _parse_float(row.get("pe"))
                entry["pb"] = _parse_float(row.get("pb"))
                entry["div_yield"] = _parse_float(row.get("divYield"))

            cur_start = cur_end + timedelta(days=1)

        out = [merged[k] for k in sorted(merged.keys())]
        for entry in out:
            _sanitize_ohlc(entry)
        return out

    def fetch_india_10y_gsec(self) -> list[dict[str, Any]]:
        """Fetch historical India 10Y Government Bond Yield (%) from FRED (INDIRLTLT01STM)."""
        text = ""
        if cffi_requests is not None:
            resp = cffi_requests.get(
                FRED_GSEC_CSV_URL, impersonate="chrome124", timeout=self.timeout
            )
            resp.raise_for_status()
            text = resp.text
        else:
            resp = self._session().get(FRED_GSEC_CSV_URL, timeout=self.timeout)
            resp.raise_for_status()
            text = resp.text

        rows: list[dict[str, Any]] = []
        reader = csv.DictReader(io.StringIO(text))
        for item in reader:
            obs_date = (item.get("observation_date") or item.get("DATE") or "").strip()
            val = _parse_float(item.get("INDIRLTLT01STM"))
            if obs_date and val is not None:
                rows.append({"obs_date": obs_date, "yield_pct": val})
        return rows
