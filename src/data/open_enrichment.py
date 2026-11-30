"""Download the public enrichment tables used by the v2 model (Socrata open data, no account).

Run: python -m src.data.open_enrichment
"""
import io
import time
import urllib.parse
import urllib.request

import pandas as pd

from src.config import INTERIM, ROOT

OUT = ROOT / "data/raw/external"
COOK, CHICAGO = "datacatalog.cookcountyil.gov", "data.cityofchicago.org"
ASSESSMENT_YEARS = range(2012, 2027)


def pages(host, dataset, select, where, limit=200_000):
    offset = 0
    while True:
        url = f"https://{host}/resource/{dataset}.csv?" + urllib.parse.urlencode(
            {"$select": select, "$where": where, "$order": ":id", "$limit": limit, "$offset": offset})
        for attempt in range(6):
            try:
                request = urllib.request.Request(url, headers={"User-Agent": "course-project"})
                body = urllib.request.urlopen(request, timeout=600).read()
                break
            except Exception:
                if attempt == 5:
                    raise
                time.sleep(15 * (attempt + 1))
        chunk = pd.read_csv(io.BytesIO(body), dtype=str)
        if len(chunk):
            yield chunk
        if len(chunk) < limit:
            return
        offset += limit


def save(frame, name):
    frame.to_parquet(OUT / f"{name}.parquet", index=False)
    print(f"saved {name}: {len(frame):,} rows", flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pins = None
    for year in ASSESSMENT_YEARS:  # Cook County "Assessor - Assessed Values" (uzyt-m557)
        if (OUT / f"assessed_{year}.parquet").exists():
            continue
        if pins is None:
            pins = set(pd.read_parquet(INTERIM / "joined.parquet", columns=["pin"]).pin.astype(str))
        kept = []
        for chunk in pages(COOK, "uzyt-m557", "pin,year,mailed_tot,certified_tot,board_tot",
                           f"year={year} AND class>='200' AND class<'299'"):
            chunk["pin"] = chunk.pin.str.zfill(14)
            chunk = chunk[chunk.pin.isin(pins)].copy()
            for column in ("year", "mailed_tot", "certified_tot", "board_tot"):
                chunk[column] = pd.to_numeric(chunk[column], errors="coerce").astype("float32")
            kept.append(chunk)
        if not kept:
            raise RuntimeError(f"No assessed values returned for {year}")
        save(pd.concat(kept), f"assessed_{year}")
    if not (OUT / "chicago_permits.parquet").exists():  # City of Chicago "Building Permits" (ydr8-5enu)
        columns = "id,permit_type,issue_date,reported_cost,pin_list,latitude,longitude"
        save(pd.concat(pages(CHICAGO, "ydr8-5enu", columns, "issue_date>='2006-01-01'")), "chicago_permits")
    if not (OUT / "chicago_violations.parquet").exists():  # City of Chicago "Building Violations" (22u3-xenr)
        columns = "violation_date,inspection_category,latitude,longitude"
        where = "violation_date>='2010-01-01' AND latitude IS NOT NULL"
        save(pd.concat(pages(CHICAGO, "22u3-xenr", columns, where, 250_000)), "chicago_violations")

    if not (OUT / "county_permits.parquet").exists():  # Cook County "Assessor - Permits" (6yjf-dfxs)
        where = "date_issued>='2018-01-01' AND pin IS NOT NULL"
        save(pd.concat(pages(COOK, "6yjf-dfxs", "pin,date_issued,amount", where)), "county_permits")


if __name__ == "__main__":
    main()
