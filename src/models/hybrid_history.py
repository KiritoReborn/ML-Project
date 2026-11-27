"""Shared as-of market history for training, replay and valuation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from src.features.engineer import _window_stats

LAG_DAYS = 90
HISTORY_COLUMNS = ["sale_date", "pin", "nbhd", "township_code", "sale_price",
                   "char_bldg_sf", "lat", "lon", "is_multifamily"]
COMP_COLUMNS = ["comp_n", "comp_med_logp", "comp_med_ppsf", "comp_med_dist_km"]
PARCEL_COLUMNS = ["prev_logp", "months_since_prev_sale", "has_prev_sale", "nbhd_rel_prev"]
AREA_KEYS = [("nbhd", "nbhd"), ("township_code", "town")]
GEO_SCALE = np.array([111.2, 83.0])


def month_number(dates):
    return dates.dt.year * 12 + dates.dt.month - 1


def keys(values):
    return values.astype("string").replace("missing", pd.NA).astype(object)


class MarketHistory:
    def __init__(self, history, snapshot, lag_days=LAG_DAYS):
        if lag_days < 1:
            raise ValueError("History lag must be positive")
        self.lag_days = lag_days
        self.base = history.copy()
        h = self.base.copy()
        h["sale_date"] = pd.to_datetime(h.sale_date).astype("datetime64[us]").dt.normalize()
        h["available"] = h.sale_date + pd.Timedelta(days=lag_days)
        h = h.loc[h.available.lt(pd.Timestamp(snapshot))].sort_values("available", kind="stable")
        if h.empty:
            raise ValueError("History predates all available transactions")
        h["mi"] = month_number(h.available)
        h["logp"] = np.log(h.sale_price)
        h["ppsf"] = h.sale_price / h.char_bldg_sf.where(h.char_bldg_sf.gt(0))
        for name in ("pin", "nbhd", "township_code"):
            h[name] = keys(h[name])
        self.rows = h
        self.snapshot = pd.Timestamp(snapshot)
        self.area_end = min(self.snapshot, h.available.max() + pd.offsets.MonthBegin(1))
        self.parcels = h.loc[h.pin.notna(), ["pin", "available", "sale_date", "logp"]]
        self.area = {key: _window_stats(h, key, prefix).rename(columns={"mi": "stat_mi"})
                     for key, prefix in AREA_KEYS}
        self.comp_cache = {}

    def features(self, query, freeze=None, comps=False):
        q = query.reset_index(drop=True)
        dates = pd.to_datetime(q.sale_date).astype("datetime64[us]").dt.normalize()
        cap = min(self.snapshot, pd.Timestamp(freeze)) if freeze else self.snapshot
        lookup = dates.clip(upper=cap)
        area_date = lookup.clip(upper=self.area_end)
        # The shared window helper expects a two-month shift. Availability is
        # already lagged, so shift the query month to end at its previous month.
        stat_mi = month_number(area_date) + 1
        data = {}
        for key, _ in AREA_KEYS:
            merged = pd.DataFrame({key: keys(q[key]), "stat_mi": stat_mi}).merge(
                self.area[key], how="left", validate="many_to_one")
            data.update({col: merged[col] for col in merged if col not in (key, "stat_mi")})
        pin = keys(q["pin"]) if "pin" in q else pd.Series(None, index=q.index, dtype=object)
        left = pd.DataFrame({"pin": pin, "lookup": lookup}).dropna(subset=["pin"]).sort_values("lookup")
        match = pd.merge_asof(left, self.parcels, by="pin", left_on="lookup", right_on="available",
                              allow_exact_matches=False)
        match.index = left.index
        previous = match.reindex(q.index)
        data["prev_logp"] = previous.logp
        data["months_since_prev_sale"] = (dates - previous.sale_date).dt.days / 30.44
        data["has_prev_sale"] = previous.logp.notna().astype(float)
        data["nbhd_rel_prev"] = previous.logp - data["nbhd_med_logp_12m"]
        result = pd.DataFrame(data)
        if comps:
            result[COMP_COLUMNS] = self.comparable_features(q, pin, stat_mi - 1)
        result.index = query.index
        return result

    def comparable_features(self, query, pins, query_months):
        result = np.full((len(query), len(COMP_COLUMNS)), np.nan)
        query = query.assign(pin=pins, month=query_months)
        for (month, family), rows in query.dropna(subset=["lat", "lon"]).groupby(["month", "is_multifamily"]):
            month, family = int(month), int(family)
            use_size = rows.char_bldg_sf.gt(0)
            for sized, group in rows.groupby(use_size):
                key = (month, family, bool(sized))
                if key not in self.comp_cache:
                    history = self.rows.loc[self.rows.mi.between(month - 12, month - 1)
                                            & self.rows.is_multifamily.eq(family)].dropna(subset=["lat", "lon"])
                    if sized:
                        history = history.loc[history.char_bldg_sf.gt(0)]
                    if len(self.comp_cache) >= 12:
                        self.comp_cache.pop(next(iter(self.comp_cache)))
                    self.comp_cache[key] = (
                        cKDTree(coordinates(history, sized)), history[["pin", "logp", "ppsf", "lat", "lon"]],
                    )
                tree, history = self.comp_cache[key]
                count = min(32, len(history))
                if count < 3:
                    continue
                _, candidates = tree.query(coordinates(group, sized), k=count)
                geo = group[["lat", "lon"]].to_numpy(dtype=float)
                distances = np.linalg.norm((history[["lat", "lon"]].to_numpy()[candidates] - geo[:, None])
                                           * GEO_SCALE, axis=2)
                compare_pins = history.pin.fillna("").to_numpy()[candidates]
                query_pins = group.pin.fillna("").to_numpy()[:, None]
                mask = (distances <= 3) & ((query_pins == "") | (compare_pins != query_pins))
                mask &= np.cumsum(mask, axis=1) <= 12
                enough = mask.sum(axis=1) >= 3
                use = candidates[enough]
                use_mask = mask[enough]
                if len(use):
                    selected = np.ma.array(history.logp.to_numpy()[use], mask=~use_mask)
                    ppsf = history.ppsf.to_numpy()[use]
                    result[group.index[enough]] = np.column_stack([
                        use_mask.sum(axis=1), np.ma.median(selected, axis=1).filled(np.nan),
                        np.ma.median(np.ma.array(ppsf, mask=~use_mask | ~np.isfinite(ppsf)), axis=1).filled(np.nan),
                        np.ma.median(np.ma.array(distances[enough], mask=~use_mask), axis=1).filled(np.nan),
                    ])
        return result


def coordinates(frame, sized):
    geo = frame[["lat", "lon"]].to_numpy(dtype=float) * GEO_SCALE
    return np.column_stack([geo, 2 * np.log(frame.char_bldg_sf)]) if sized else geo


def hpi_offset(dates, releases):
    """Use only original releases effective before the requested month."""
    dates = pd.to_datetime(dates)
    months = month_number(dates).to_numpy(dtype=int)
    effective = month_number(pd.Series(pd.to_datetime([day for day, _, _ in releases]))).to_numpy() + 1
    index = np.searchsorted(effective, months, side="right") - 1
    if (index < 0).any():
        raise ValueError("HPI offset requested before first eligible release")
    return np.log(np.array([value for _, value, _ in releases])[index] / 100.0)
