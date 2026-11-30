"""As-of enrichment features for the v2 model.

Every value for a query row uses only records that were available before the lookup date:
the sale date (rolling policy) or the earlier of the sale date and a freeze date (frozen
policy). Transactions, permits and violations become available LAG_DAYS after their date.
Assessed values are matched by tax year, never the tax year of the sale itself.
"""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from src.config import INTERIM, ROOT
from src.models.hybrid_history import GEO_SCALE, LAG_DAYS, MarketHistory

EXTERNAL = ROOT / "data/raw/external"
LAG = pd.Timedelta(days=LAG_DAYS)
DEED = ["prior_deed"]
GROUPS = {
    "history": ["prior_sales_4y", "prior_distressed", "nbhd_distress_share_12m", "prev_rel_then",
                "prev_adj_nbhd", "prev_adj_town"],
    "nearby": ["block_n_5y", "block_rel", "block_adj", "block_rel_ppsf", "knn_rel", "knn_rel_ppsf", "knn_km",
               "knn_adj"],
    # certified two tax years before the sale year: published before any sale in that year
    "av_strict": ["avs_log", "avs_rel", "avs_chg3y", "avs_est", "avs_prev_est", "avs_sales_ratio"],
    # mailed in the tax year before the sale year: usually, but not always, published before the sale
    "av_recent": ["avr_log", "avr_rel", "avr_est", "avr_chg1y"],
    "permits": ["perm_n_5y", "perm_major_5y", "perm_new_5y", "perm_cost_5y", "perm_years_since_major",
                "perm_n_since_prev", "perm_cost_since_prev"],
    "violations": ["viol_n_2y", "viol_n_5y", "viol_area_2y"],
    # assessments compared with recently sold neighbours on the same tax year, so rebasing cancels out
    "av2_strict": ["avs_peer_rel", "avs_peer_est"],
    "av2_recent": ["avr_peer_rel", "avr_peer_est"],
    # permits municipalities report to the Assessor; usable coverage starts in 2020
    "county_permits": ["cperm_n_3y", "cperm_amount_3y", "cperm_n_since_prev"],
}
COUNTY_COVERAGE = np.datetime64("2020-07-01")


def days(values):
    return np.asarray(values, dtype="datetime64[D]")


def grouped(frame, key, columns):
    """{key value: tuple of numpy columns}, preserving the frame's order."""
    arrays = [frame[c].to_numpy() for c in columns]
    return {k: tuple(a[i] for a in arrays) for k, i in frame.groupby(key, sort=False).indices.items()}


class Sources:
    """All enrichment inputs, loaded once and reused for every view."""

    def __init__(self, history, end):
        history = history.assign(sale_date=pd.to_datetime(history.sale_date).dt.normalize())
        self.market = MarketHistory(history, end, LAG_DAYS)
        self.av = self.assessments()
        self.rel = self.relative(history)
        self.raw = self.raw_sales(end)
        self.permits = self.load_permits()
        self.violations = self.load_violations()
        self.county = self.load_county_permits()

    @staticmethod
    def assessments():
        table = pd.concat([pd.read_parquet(p) for p in sorted(EXTERNAL.glob("assessed_*.parquet"))])
        table["year"] = table.year.astype(int)
        # class 2 residential property is assessed at 10% of market value
        for column, name in [("mailed_tot", "mailed"), ("board_tot", "board")]:
            table[name] = np.log(10 * table[column].where(table[column] > 0).astype(float))
        return table.set_index(["pin", "year"])[["mailed", "board"]].sort_index()

    def assessed(self, pins, years, column):
        keys = pd.MultiIndex.from_arrays([pins.astype(str), years.astype(int)])
        return self.av[column].reindex(keys).to_numpy()

    def relative(self, history):
        """Each past sale relative to its neighbourhood median, and to its own prior assessment."""
        stats = self.market.features(history)
        med = stats.nbhd_med_logp_12m.fillna(stats.town_med_logp_12m)
        ppsf = stats.nbhd_med_ppsf_12m.fillna(stats.town_med_ppsf_12m)
        size = history.char_bldg_sf.where(history.char_bldg_sf.gt(0))
        logp = np.log(history.sale_price)
        out = history.assign(rel=logp - med, rel_ppsf=np.log(history.sale_price / size) - np.log(ppsf),
                             ratio_s=logp - self.assessed(history.pin, history.sale_date.dt.year - 2, "board"),
                             ratio_r=logp - self.assessed(history.pin, history.sale_date.dt.year - 1, "mailed"))
        out["available"] = out.sale_date + LAG
        return out.sort_values("available", kind="stable")

    @staticmethod
    def raw_sales(end):
        raw = pd.read_parquet(INTERIM / "joined.parquet",
                              columns=["pin", "nbhd", "sale_date", "deed_type", "mydec_deed_type", "flag_distressed"],
                              filters=[("sale_date", "<", pd.Timestamp(end))])
        raw["deed"] = raw.mydec_deed_type.fillna(raw.deed_type).fillna("unknown")
        raw["available"] = raw.sale_date.dt.normalize() + LAG
        return raw.sort_values("available", kind="stable")

    @staticmethod
    def load_permits():
        p = pd.read_parquet(EXTERNAL / "chicago_permits.parquet")
        kind = p.permit_type.fillna("").str.upper()
        p = p.loc[~kind.str.contains("SIGN|SCAFFOLD|ELEVATOR")].copy()
        kind = p.permit_type.fillna("").str.upper()
        p["major"] = kind.str.contains("RENOVATION|NEW CONSTRUCTION|PORCH").astype(float)
        p["new"] = kind.str.contains("NEW CONSTRUCTION").astype(float)
        p["cost"] = pd.to_numeric(p.reported_cost, errors="coerce").clip(0, 5e6).fillna(0.0)
        p["available"] = pd.to_datetime(p.issue_date).dt.normalize() + LAG
        p["pin10"] = p.pin_list.fillna("").str.replace("-", "", regex=False).str.findall(r"\d{10}")
        p = p.explode("pin10").dropna(subset=["pin10"]).drop_duplicates(["id", "pin10"])
        return p.sort_values("available", kind="stable")[["pin10", "available", "major", "new", "cost"]]

    @staticmethod
    def load_violations():
        v = pd.read_parquet(EXTERNAL / "chicago_violations.parquet")
        v = v.assign(lat=pd.to_numeric(v.latitude, errors="coerce"), lon=pd.to_numeric(v.longitude, errors="coerce"),
                     available=pd.to_datetime(v.violation_date).dt.normalize() + LAG)
        v = v.dropna(subset=["lat", "lon", "available"])
        # one record per building per inspection day, not one per cited code line
        v = v.drop_duplicates(["lat", "lon", "available"])
        return v.sort_values("available", kind="stable")[["lat", "lon", "available"]]

    @staticmethod
    def load_county_permits():
        p = pd.read_parquet(EXTERNAL / "county_permits.parquet")
        p = p.assign(pin10=p.pin.astype(str).str.replace("-", "", regex=False).str.zfill(14).str[:10],
                     available=pd.to_datetime(p.date_issued, errors="coerce").dt.normalize() + LAG,
                     amount=pd.to_numeric(p.amount, errors="coerce").clip(0, 5e6).fillna(0.0))
        return p.dropna(subset=["available"]).sort_values("available", kind="stable")[["pin10", "available", "amount"]]

    def features(self, rows, freeze=None):
        """Attach market history plus every enrichment feature to prepared sale rows."""
        from src.models.hybrid import attach_history

        frame = attach_history(rows, self.market, freeze=freeze)
        f = frame.reset_index(drop=True)
        date = pd.to_datetime(f.sale_date).dt.normalize()
        look = date.clip(upper=pd.Timestamp(freeze)) if freeze else date
        new = {}
        now = f.nbhd_med_logp_12m.fillna(f.town_med_logp_12m).to_numpy()
        self.history_features(f, date, look, now, new)
        self.nearby_features(f, date, look, now, new)
        self.assessment_features(f, date, look, now, freeze, new)
        self.permit_features(f, date, look, new)
        self.violation_features(f, look, new)
        self.peer_features(f, date, look, now, freeze, new)
        self.county_features(f, date, look, new)
        extra = pd.DataFrame(new)
        extra.index = frame.index
        return pd.concat([frame, extra], axis=1)

    def history_features(self, f, date, look, now, new):
        n, look_d, date_d = len(f), days(look), days(date)
        count, distressed, deed = np.zeros(n), np.full(n, np.nan), np.full(n, "none", dtype=object)
        raw = self.raw.assign(sold=days(self.raw.sale_date), ready=days(self.raw.available))
        parcels = grouped(raw, "pin", ["ready", "sold", "flag_distressed", "deed"])
        for i, pin in enumerate(f.pin):
            if pin not in parcels:
                continue
            ready, sold, flag, kind = parcels[pin]
            end = np.searchsorted(ready, look_d[i])
            if end:
                count[i] = (sold[:end] >= date_d[i] - np.timedelta64(1461, "D")).sum()
                distressed[i], deed[i] = flag[end - 1], kind[end - 1]
        share = np.full(n, np.nan)
        areas = grouped(raw, "nbhd", ["ready", "flag_distressed"])
        for key, index in f.groupby("nbhd", sort=False).indices.items():
            if key not in areas:
                continue
            ready, flag = areas[key]
            total = np.r_[0, np.cumsum(flag.astype(float))]
            high = np.searchsorted(ready, look_d[index])
            low = np.searchsorted(ready, look_d[index] - np.timedelta64(365, "D"))
            share[index] = np.where(high - low >= 5, (total[high] - total[low]) / np.maximum(high - low, 1), np.nan)
        # previous price moved from the market at that sale to today's market
        then_date = date - pd.to_timedelta((f.months_since_prev_sale * 30.44).fillna(0).round(), unit="D")
        then = self.market.features(f[["nbhd", "township_code"]].assign(sale_date=then_date, pin=None))
        then_nbhd = then.nbhd_med_logp_12m.fillna(then.town_med_logp_12m)
        rel_then = (f.prev_logp - then_nbhd).to_numpy()
        new.update(prior_sales_4y=count, prior_distressed=distressed, prior_deed=deed, nbhd_distress_share_12m=share,
                   prev_rel_then=rel_then, prev_adj_nbhd=rel_then + now,
                   prev_adj_town=(f.prev_logp - then.town_med_logp_12m + f.town_med_logp_12m).to_numpy())

    def nearby_features(self, f, date, look, now, new):
        n, look_d, date_d = len(f), days(look), days(date)
        rel = self.rel.assign(ready=days(self.rel.available), sold=days(self.rel.sale_date),
                              block=self.rel.pin.astype(str).str[:7])
        blocks = grouped(rel, "block", ["ready", "sold", "pin", "rel", "rel_ppsf"])
        block = np.full((n, 3), np.nan)
        for i, pin in enumerate(f.pin):
            key = pin[:7] if isinstance(pin, str) else None
            if key not in blocks:
                continue
            ready, sold, other, value, per_sf = blocks[key]
            end = np.searchsorted(ready, look_d[i])
            keep = (sold[:end] >= date_d[i] - np.timedelta64(1827, "D")) & (other[:end] != pin)
            r, s = value[:end][keep], per_sf[:end][keep]
            r, s = r[np.isfinite(r)], s[np.isfinite(s)]
            block[i] = len(r), np.median(r) if len(r) else np.nan, np.median(s) if len(s) else np.nan
        knn = np.full((n, 3), np.nan)
        pool = self.rel.dropna(subset=["lat", "lon", "rel"])
        geo = f[["lat", "lon"]].to_numpy(float) * GEO_SCALE
        located = np.flatnonzero(np.isfinite(geo).all(axis=1))
        months = look.dt.to_period("M").dt.start_time.to_numpy()
        for start in np.unique(months[located]):
            index = located[months[located] == start]
            start = pd.Timestamp(start)
            h = pool[pool.available.lt(start) & pool.sale_date.ge(start - pd.DateOffset(years=3))]
            if len(h) < 20:
                continue
            distance, nearest = cKDTree(h[["lat", "lon"]].to_numpy(float) * GEO_SCALE).query(geo[index], k=15)
            mask = h.pin.to_numpy()[nearest] != f.pin.to_numpy()[index][:, None]
            mask &= np.cumsum(mask, axis=1) <= 10
            for j, values in enumerate((h.rel.to_numpy()[nearest], h.rel_ppsf.to_numpy()[nearest], distance)):
                knn[index, j] = np.nanmedian(np.where(mask & np.isfinite(values), values, np.nan), axis=1)
        new.update(block_n_5y=block[:, 0], block_rel=block[:, 1], block_adj=block[:, 1] + now,
                   block_rel_ppsf=block[:, 2], knn_rel=knn[:, 0], knn_rel_ppsf=knn[:, 1], knn_km=knn[:, 2],
                   knn_adj=knn[:, 0] + now)

    def area_median(self, f, look, column, history=None):
        """Median of a past-sale quantity over the previous 365 days, neighbourhood then township."""
        look_d = days(look.dt.to_period("M").dt.start_time)
        result = np.full(len(f), np.nan)
        for key, minimum in [("township_code", 20), ("nbhd", 5)]:
            usable = (self.rel if history is None else history).dropna(subset=[column])
            usable = usable.assign(ready=days(usable.available))
            areas = grouped(usable, key, ["ready", column])
            queries = pd.DataFrame({"key": f[key].to_numpy(), "month": look_d})
            for (area, month), index in queries.groupby(["key", "month"], sort=False).indices.items():
                if area not in areas:
                    continue
                ready, values = areas[area]
                month = np.datetime64(month, "D")
                low, high = np.searchsorted(ready, [month - np.timedelta64(365, "D"), month])
                if high - low >= minimum:
                    result[index] = np.median(values[low:high])
        return result

    def assessment_features(self, f, date, look, now, freeze, new):
        year = date.dt.year
        if freeze:  # a frozen valuation cannot see assessments published after the freeze
            year = year.clip(upper=pd.Timestamp(freeze).year)
        strict = self.assessed(f.pin, year - 2, "board")
        recent = self.assessed(f.pin, year - 1, "mailed")
        strict_ratio = self.area_median(f, look, "ratio_s")
        recent_ratio = self.area_median(f, look, "ratio_r")
        previous_year = (date - pd.to_timedelta((f.months_since_prev_sale * 30.44).fillna(0).round(), unit="D")).dt.year
        previous_ratio = f.prev_logp.to_numpy() - self.assessed(f.pin, previous_year - 2, "board")
        new.update(avs_log=strict, avs_rel=strict - now, avs_chg3y=strict - self.assessed(f.pin, year - 5, "board"),
                   avs_est=strict + strict_ratio, avs_prev_est=strict + previous_ratio, avs_sales_ratio=strict_ratio,
                   avr_log=recent, avr_rel=recent - now, avr_est=recent + recent_ratio, avr_chg1y=recent - strict)

    def permit_features(self, f, date, look, new):
        n, look_d, date_d = len(f), days(look), days(date)
        permits = self.permits.assign(ready=days(self.permits.available))
        parcels = grouped(permits, "pin10", ["ready", "major", "new", "cost"])
        out = np.full((n, 7), np.nan)
        chicago = f.in_chicago.astype(float).to_numpy() == 1
        out[chicago] = [0, 0, 0, 0, np.nan, 0, 0]
        since = (f.months_since_prev_sale * 30.44).to_numpy()
        lag = np.timedelta64(LAG_DAYS, "D")
        for i, pin in enumerate(f.pin):
            key = pin[:10] if isinstance(pin, str) else None
            if key not in parcels:
                continue
            ready, major, built, cost = parcels[key]
            end = np.searchsorted(ready, look_d[i])
            if not end:
                continue
            issued = ready[:end] - lag
            recent = issued >= date_d[i] - np.timedelta64(1827, "D")
            after = issued >= date_d[i] - np.timedelta64(int(since[i]), "D") if np.isfinite(since[i]) else recent
            big = np.flatnonzero(major[:end] == 1)
            out[i] = (recent.sum(), major[:end][recent].sum(), built[:end][recent].sum(),
                      np.log1p(cost[:end][recent].sum()),
                      (date_d[i] - issued[big[-1]]) / np.timedelta64(1, "D") / 365.25 if len(big) else np.nan,
                      after.sum(), np.log1p(cost[:end][after].sum()))
        new.update(zip(GROUPS["permits"], out.T))

    def violation_features(self, f, look, new):
        n, look_d = len(f), days(look)
        out = np.full((n, 3), np.nan)
        chicago = (f.in_chicago.astype(float).to_numpy() == 1) & f.lat.notna().to_numpy() & f.lon.notna().to_numpy()
        index = np.flatnonzero(chicago)
        v = self.violations
        points = v[["lat", "lon"]].to_numpy(float) * GEO_SCALE
        ready = days(v.available)
        geo = f[["lat", "lon"]].to_numpy(float)[index] * GEO_SCALE
        tree = cKDTree(points)
        two, five = np.timedelta64(731, "D"), np.timedelta64(1827, "D")
        for start in range(0, len(index), 20_000):
            near = tree.query_ball_point(geo[start:start + 20_000], r=0.025)  # kilometres: the building itself
            for offset, found in enumerate(near):
                i = index[start + offset]
                when = ready[found]
                past = when < look_d[i]
                out[i, 0] = (past & (when >= look_d[i] - two)).sum()
                out[i, 1] = (past & (when >= look_d[i] - five)).sum()
        months = look.dt.to_period("M").dt.start_time.to_numpy()
        for start in np.unique(months[index]):
            chosen = months[index] == start
            low, high = np.searchsorted(ready, days([pd.Timestamp(start) - pd.Timedelta(days=731), start]))
            if high > low:
                out[index[chosen], 2] = cKDTree(points[low:high]).query_ball_point(geo[chosen], r=0.25,
                                                                                   return_length=True)
        new.update(zip(GROUPS["violations"], out.T))

    def peer_features(self, f, date, look, now, freeze, new):
        year = date.dt.year
        if freeze:
            year = year.clip(upper=pd.Timestamp(freeze).year)
        for prefix, back, column in [("avs", 2, "board"), ("avr", 1, "mailed")]:
            relative, estimate = np.full(len(f), np.nan), np.full(len(f), np.nan)
            for tax_year in np.unique(year - back):
                index = np.flatnonzero((year - back).to_numpy() == tax_year)
                rows = f.iloc[index].reset_index(drop=True)
                own = self.assessed(rows.pin, pd.Series(tax_year, index=rows.index), column)
                # only sales that can fall inside any query window for this tax year
                near = self.rel[self.rel.sale_date.dt.year.between(tax_year - 2, tax_year + 2 + back)]
                peers = self.assessed(near.pin, pd.Series(tax_year, index=near.index), column)
                near = near.assign(peer_value=peers, peer_ratio=np.log(near.sale_price) - peers)
                dates = look.iloc[index].reset_index(drop=True)
                relative[index] = own - self.area_median(rows, dates, "peer_value", near)
                estimate[index] = own + self.area_median(rows, dates, "peer_ratio", near)
            new.update({f"{prefix}_peer_rel": relative, f"{prefix}_peer_est": estimate})

    def county_features(self, f, date, look, new):
        n, look_d, date_d = len(f), days(look), days(date)
        permits = self.county.assign(ready=days(self.county.available))
        parcels = grouped(permits, "pin10", ["ready", "amount"])
        out = np.full((n, 3), np.nan)
        suburb = (f.in_chicago.astype(float).to_numpy() != 1) & (look_d >= COUNTY_COVERAGE)
        out[suburb] = 0
        since = (f.months_since_prev_sale * 30.44).to_numpy()
        lag = np.timedelta64(LAG_DAYS, "D")
        for i in np.flatnonzero(suburb):
            pin = f.pin.iat[i]
            key = pin[:10] if isinstance(pin, str) else None
            if key not in parcels:
                continue
            ready, amount = parcels[key]
            end = np.searchsorted(ready, look_d[i])
            issued = ready[:end] - lag
            recent = issued >= date_d[i] - np.timedelta64(1096, "D")
            after = issued >= date_d[i] - np.timedelta64(int(since[i]), "D") if np.isfinite(since[i]) else recent
            out[i] = recent.sum(), np.log1p(amount[:end][recent].sum()), after.sum()
        new.update(zip(GROUPS["county_permits"], out.T))

