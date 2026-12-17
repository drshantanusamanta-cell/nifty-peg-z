"""
Update the permanent NiftyIndices history stored in data/history/.

    python update_data.py              # fetch only new data (daily use)
    python update_data.py --full       # re-fetch full history for every index

Indices never fetched before get their full history automatically (one time only).
Only month files that actually changed are rewritten, so git commits stay small.
Run daily by .github/workflows/update-valuation-data.yml.

(c) Dr Shantanu Samanta. For education only - not investment advice.
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.nifty_client import NiftyIndicesClient  # noqa: E402
from core.storage import IndexStorage  # noqa: E402
from core.updater import update_gsec, update_index  # noqa: E402
from core.precomputed import write_scan  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full", action="store_true", help="re-fetch the full history of every index")
    ap.add_argument("--workers", type=int, default=4, help="parallel downloads (be polite: 2-4)")
    ap.add_argument("--only", nargs="*", help="limit to these index names")
    args = ap.parse_args()

    t0 = time.time()
    client = NiftyIndicesClient()
    storage = IndexStorage()

    # 1. Index list (picks up newly launched indices)
    try:
        storage.upsert_catalog(client.fetch_index_catalog())
    except Exception as exc:  # keep going with the stored catalog
        print(f"! catalog refresh failed, using stored list: {exc}")
    catalog = storage.get_catalog()
    if args.only:
        catalog = [m for m in catalog if m["index_name"] in set(args.only)]

    # 2. Index data: full history once, then only new days
    months: set[str] = set()
    ok = fail = 0
    full_cnt = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {pool.submit(update_index, client, storage, m, args.full): m["index_name"] for m in catalog}
        for i, fut in enumerate(as_completed(futs), 1):
            name = futs[fut]
            try:
                res = fut.result()
                months |= res["months"]
                ok += 1
                full_cnt += res["mode"] == "full"
                print(f"[{i}/{len(futs)}] {name}: {res['mode']} {res['rows']} rows")
            except Exception as exc:
                fail += 1
                print(f"[{i}/{len(futs)}] {name}: FAILED {exc}")

    # 3. 10Y G-Sec
    try:
        print(f"G-Sec rows: {update_gsec(client, storage)}")
    except Exception as exc:
        print(f"! G-Sec refresh failed: {exc}")

    # 4. Write changed month files + catalog + G-Sec
    changed = storage.export_history(months if not args.full else None)
    try:
        t1 = time.time()
        print(f"Scan snapshot: {write_scan(storage)} rows ({time.time() - t1:.0f}s)")
    except Exception as exc:
        print(f"! scan snapshot failed: {exc}")
    print(
        f"Done in {time.time() - t0:.0f}s: {ok} indices updated ({full_cnt} full backfills), "
        f"{fail} failed, {len(changed)} history files changed."
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
