"""How late do recorded sales appear in the county's Parcel Sales table?

    python -m src.analysis.publication_lag

The table has no publication date. This uses the portal's row-creation stamp, which only
bounds first publication from above (a reloaded row gets a new stamp), and the portal's
oldest stamps are from 2025. Writes reports/metrics/sales_publication_lag.csv.
Run on 2026-11-30; a later run can differ as the county reloads rows.
"""
import pandas as pd
import requests

from src.config import METRICS

URL = "https://datacatalog.cookcountyil.gov/resource/wvhk-k5uv.json"


def table(rows):
    d = pd.DataFrame(rows)
    sale = pd.to_datetime(d["sale_date"])
    lag = (pd.to_datetime(d["added"]).dt.tz_localize(None) - sale).dt.days
    groups = lag.groupby(sale.dt.strftime("%Y-%m").rename("sale_month"))
    shares = {f"within_{k}d": groups.apply(lambda s, k=k: (s <= k).mean()).round(3) for k in (90, 180, 270)}
    return pd.DataFrame({"rows": groups.size(), "median_days": groups.median().round(),
                         "p90_days": groups.quantile(.9).round(), **shares})


if __name__ == "__main__":
    response = requests.get(URL, timeout=300, params={
        "$select": ":created_at as added, sale_date", "$where": "sale_date >= '2025-01-01'", "$limit": 500000})
    response.raise_for_status()
    table(response.json()).to_csv(METRICS / "sales_publication_lag.csv")
