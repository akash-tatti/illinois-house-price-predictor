"""Download real Cook County, IL single-family home sales and build the modeling dataset.

Sources (Cook County Assessor's Office open data, https://datacatalog.cookcountyil.gov):
  - Parcel Sales                                   (wvhk-k5uv)
  - Single and Multi-Family Improvement Characteristics (x54s-btds)
  - Parcel Universe                                (nj4t-kc8j)

Usage:
    python scripts/fetch_data.py --start 2025-01-01 --out data/cook_county_sales.csv
"""
import argparse
import json
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import clean_sales  # noqa: E402

BASE = "https://datacatalog.cookcountyil.gov/resource"
# Assessor classes for single-family homes (202-210 detached, 234 split level, 278 large)
SFR_CLASSES = ["202", "203", "204", "205", "206", "207", "208", "209", "210", "234", "278"]

CHAR_COLS = ["pin", "year", "char_yrblt", "char_bldg_sf", "char_land_sf", "char_beds", "char_rooms",
             "char_fbath", "char_hbath", "char_frpl", "char_type_resd", "char_bsmt", "char_bsmt_fin",
             "char_gar1_size", "char_air", "char_ext_wall", "char_cnst_qlty", "char_repair_cnd",
             "pin_is_multicard"]
UNIV_COLS = ["pin", "year", "lat", "lon", "township_name", "nbhd_code", "zip_code",
             "cook_municipality_name", "chicago_community_area_name", "access_cmap_walk_total_score",
             "env_flood_fema_sfha", "school_elementary_district_name"]


def get(dataset, params, retries=4):
    url = f"{BASE}/{dataset}.json?" + urllib.parse.urlencode(params)
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return json.load(r)
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)


def fetch_sales(start):
    where = (f"sale_date >= '{start}' AND class in({','.join(repr(c) for c in SFR_CLASSES)}) "
             "AND sale_filter_less_than_10k = false AND sale_filter_deed_type = false "
             "AND sale_filter_same_sale_within_365 = false AND is_multisale = false")
    rows, offset, page = [], 0, 50_000
    while True:
        batch = get("wvhk-k5uv", {"$select": "pin,year,class,sale_date,sale_price",
                                   "$where": where, "$order": "row_id", "$limit": page, "$offset": offset})
        rows += batch
        if len(batch) < page:
            break
        offset += page
    return pd.DataFrame(rows)


def fetch_by_pins(dataset, cols, pins_years, chunk=250):
    """Fetch rows for (pin, year) pairs, chunked by year so the IN clause stays short."""
    jobs = []
    for year, pins in pins_years.groupby("year")["pin"]:
        pins = sorted(set(pins))
        for i in range(0, len(pins), chunk):
            jobs.append((year, pins[i:i + chunk]))

    def run(job):
        year, pins = job
        where = f"year = '{year}' AND pin in({','.join(repr(p) for p in pins)})"
        return get(dataset, {"$select": ",".join(cols), "$where": where, "$limit": 50_000})

    with ThreadPoolExecutor(max_workers=8) as ex:
        out = [r for res in ex.map(run, jobs) for r in res]
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2025-01-01")
    ap.add_argument("--out", default="data/cook_county_sales.csv")
    args = ap.parse_args()

    sales = fetch_sales(args.start)
    print(f"sales: {len(sales):,}")
    sales["year"] = sales["year"].astype(str).str.replace(".0", "", regex=False)

    chars = fetch_by_pins("x54s-btds", CHAR_COLS, sales[["pin", "year"]])
    chars["year"] = chars["year"].astype(str).str.replace(".0", "", regex=False)
    # Skip parcels with more than one building card; their sqft/beds are ambiguous.
    chars = chars[chars["pin_is_multicard"] != True].drop(columns="pin_is_multicard")  # noqa: E712
    chars = chars.drop_duplicates(["pin", "year"])
    print(f"characteristics: {len(chars):,}")

    univ = fetch_by_pins("nj4t-kc8j", UNIV_COLS, sales[["pin", "year"]])
    univ["year"] = univ["year"].astype(str).str.replace(".0", "", regex=False)
    univ = univ.drop_duplicates(["pin", "year"])
    print(f"parcel locations: {len(univ):,}")

    raw = sales.merge(chars, on=["pin", "year"]).merge(univ, on=["pin", "year"])
    df = clean_sales(raw)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"joined {len(raw):,} sales; wrote {len(df):,} cleaned rows -> {args.out}")


if __name__ == "__main__":
    main()
