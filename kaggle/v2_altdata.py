"""Is another catalog dataset easier? Same LightGBM, chronological split, on public alternatives.

Runs as a Kaggle CPU script with internet. Each source keeps the attributes it publishes plus
prior-sale area medians; train sales precede the test year. This is a screening comparison:
the markets, filters and attributes differ, so only relative error (MedAPE, MAE / median price)
is compared.
"""
import io
import time
import traceback
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor


def fetch(url):
    for attempt in range(5):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "course-project"})
            return urllib.request.urlopen(request, timeout=900).read()
        except Exception:
            if attempt == 4:
                raise
            time.sleep(20)


def socrata(host, dataset, select, where):
    parts, offset = [], 0
    while True:
        url = f"https://{host}/resource/{dataset}.csv?" + urllib.parse.urlencode(
            {"$select": select, "$where": where, "$order": ":id", "$limit": 200000, "$offset": offset})
        chunk = pd.read_csv(io.BytesIO(fetch(url)), dtype=str)
        parts.append(chunk)
        if len(chunk) < 200000:
            return pd.concat(parts, ignore_index=True)
        offset += 200000


def number(series):
    return pd.to_numeric(series.astype(str).str.replace(r"[$,\s]", "", regex=True), errors="coerce")


def area_history(d, key):
    """Median log price per area over the 12 months ending two months before the sale."""
    d["month"] = d.date.dt.year * 12 + d.date.dt.month - 1
    monthly = d.groupby([key, "month"]).logp.agg(["median", "count"]).reset_index()
    frames = []
    for shift in range(2, 14):
        frames.append(monthly.assign(month=monthly.month + shift))
    window = pd.concat(frames)
    window["weighted"] = window["median"] * window["count"]
    window = window.groupby([key, "month"])[["weighted", "count"]].sum().reset_index()
    window[f"{key}_hist"] = window.weighted / window["count"]
    window[f"{key}_n"] = window["count"]
    return d.merge(window[[key, "month", f"{key}_hist", f"{key}_n"]], on=[key, "month"], how="left")


def evaluate(name, d, numeric, categorical, areas, ident):
    d = d.dropna(subset=["price", "date"])
    d = d[d.price.between(20_000, 20_000_000)].sort_values("date").drop_duplicates([ident, "date"]).copy()
    d["logp"] = np.log(d.price)
    for key in areas:
        d = area_history(d, key)
        numeric = numeric + [f"{key}_hist", f"{key}_n"]
    previous = d.sort_values("date").groupby(ident)
    d["prev_logp"] = previous.logp.shift()
    d["prev_gap"] = (d.date - previous.date.shift()).dt.days
    d.loc[d.prev_gap < 30, ["prev_logp", "prev_gap"]] = np.nan
    numeric = numeric + ["prev_logp", "prev_gap", "month"]
    for c in categorical:
        d[c] = d[c].astype("category")
    last = d.date.max()
    test_year = last.year if last.month >= 10 else last.year - 1
    train = d[(d.date.dt.year >= test_year - 8) & (d.date < pd.Timestamp(test_year, 1, 1) - pd.Timedelta(days=90))]
    test = d[d.date.dt.year == test_year]
    model = LGBMRegressor(objective="regression_l1", n_estimators=1600, num_leaves=127, learning_rate=.05,
                          subsample=.8, subsample_freq=1, colsample_bytree=.7, verbose=-1, random_state=42)
    features = numeric + categorical
    model.fit(train[features], train.logp)
    smear = np.exp(train.logp - model.predict(train[features])).mean()
    p, y = np.exp(model.predict(test[features])) * smear, test.price.to_numpy()
    row = dict(dataset=name, rows=len(d), fit=len(train), test=len(test), test_year=test_year,
               raw_features=len(features), median_price=float(np.median(y)), MAE=float(np.abs(p - y).mean()),
               MAE_over_median=float(np.abs(p - y).mean() / np.median(y)),
               MedAPE=float(np.median(np.abs(p / y - 1))), R2=float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()))
    print(row, flush=True)
    return row


def connecticut():
    d = socrata("data.ct.gov", "5mzw-sjtu", "serialnumber,listyear,daterecorded,town,address,assessedvalue,"
                "saleamount,propertytype,residentialtype,nonusecode", "daterecorded>='2010-01-01'")
    d = d[d.residentialtype.notna() & d.nonusecode.isna()]
    d = d.assign(price=number(d.saleamount), date=pd.to_datetime(d.daterecorded, errors="coerce"),
                 assessed=number(d.assessedvalue), ident=d.town + "|" + d.address.fillna(d.serialnumber))
    plain = evaluate("Connecticut (no assessment)", d, [], ["town", "residentialtype"], ["town"], "ident")
    return [plain, evaluate("Connecticut (town assessment)", d, ["assessed"], ["town", "residentialtype"],
                            ["town"], "ident")]


def new_york():
    d = socrata("data.cityofnewyork.us", "w2pb-icbu", "borough,neighborhood,building_class_category,block,lot,"
                "zip_code,residential_units,commercial_units,total_units,land_square_feet,gross_square_feet,"
                "year_built,building_class_at_time_of,sale_price,sale_date,apartment_number", "sale_date>='2010-01-01'")
    d = d[d.building_class_category.fillna("").str.match(r"\s*(01|02|03|09|10|12|13) ")]
    d = d.assign(price=number(d.sale_price), date=pd.to_datetime(d.sale_date, errors="coerce"),
                 ident=d.borough + "|" + d.block + "|" + d.lot + "|" + d.apartment_number.fillna(""),
                 hood=d.borough + "|" + d.neighborhood.fillna(""))
    numeric = ["residential_units", "commercial_units", "total_units", "land_square_feet", "gross_square_feet",
               "year_built", "zip_code", "block"]
    for c in numeric:
        d[c] = number(d[c])
    return [evaluate("New York City", d, numeric, ["borough", "hood", "building_class_category",
                                                   "building_class_at_time_of"], ["hood"], "ident")]


def philadelphia():
    columns = ("parcel_number,sale_price,sale_date,zip_code,census_tract,category_code,building_code_description,"
               "total_livable_area,total_area,year_built,number_of_bedrooms,number_of_bathrooms,number_stories,"
               "number_of_rooms,exterior_condition,interior_condition,quality_grade,garage_spaces,central_air,"
               "fireplaces,depth,frontage,topography,view_type,basements,type_heater,zoning,geographic_ward")
    query = (f"SELECT {columns}, ST_Y(the_geom) AS lat, ST_X(the_geom) AS lon FROM opa_properties_public "
             "WHERE sale_date>='2010-01-01' AND category_code IN ('1','2') AND sale_price>20000")
    d = pd.read_csv(io.BytesIO(fetch("https://phl.carto.com/api/v2/sql?" + urllib.parse.urlencode(
        {"q": query, "format": "csv"}))), dtype=str)
    numeric = ["total_livable_area", "total_area", "year_built", "number_of_bedrooms", "number_of_bathrooms",
               "number_stories", "number_of_rooms", "garage_spaces", "fireplaces", "depth", "frontage", "lat", "lon"]
    for c in numeric:
        d[c] = number(d[c])
    categorical = [c for c in columns.split(",") if c not in numeric + ["parcel_number", "sale_price", "sale_date"]]
    d = d.assign(price=number(d.sale_price), date=pd.to_datetime(d.sale_date, errors="coerce", utc=True).dt.tz_localize(None))
    # caveat: this file keeps only the latest sale per parcel with present-day characteristics
    return [evaluate("Philadelphia (latest sale only)", d, numeric, categorical, ["zip_code", "census_tract"],
                     "parcel_number")]


rows = []
for source in (connecticut, new_york, philadelphia):
    try:
        rows += source()
    except Exception:
        print("FAILED", source.__name__, traceback.format_exc(), flush=True)
pd.DataFrame(rows).to_csv("alternative_datasets.csv", index=False)
print("all sources done", flush=True)
