"""Primary comparison: v2 against hybrid-v1, both with sale history frozen at June 2023.

    python -m src.analysis.v2_frozen_pair

hybrid-v1 saves only its rolling predictions, so the frozen ones are replayed from the bundle.
Writes reports/metrics/v2_frozen_comparison.csv.
"""
import pandas as pd

from src.config import ARTIFACTS, METRICS
from src.models import hybrid

if __name__ == "__main__":
    model, history, _ = hybrid.load_bundle(ARTIFACTS / "hybrid-v1")
    later = hybrid.read_prepared(hybrid.FIT_END)
    new = pd.read_parquet(ARTIFACTS / "valuation-v2/predictions.parquet")
    rows = []
    for period in ("test", "drift_2026"):
        part = new.query("history == 'frozen' and period == @period")
        cohort = later.loc[later.sale_id.isin(part.sale_id)]
        old = hybrid.predict_valuation(dict(model, freeze=hybrid.FIT_END), history, cohort)
        match = part.merge(pd.DataFrame({"sale_id": cohort.sale_id.to_numpy(), "old": old}),
                           on="sale_id", validate="one_to_one")
        assert len(match) == len(part)
        error = (match.prediction - match.sale_price).abs()
        before = (match.old - match.sale_price).abs()
        rows.append(dict(period=period, history="frozen", hybrid_v1_MAE=before.mean(), v2_MAE=error.mean(),
                         hybrid_v1_MedAPE=(before / match.sale_price).median(),
                         v2_MedAPE=(error / match.sale_price).median(),
                         **hybrid.paired_difference(match.sale_date, error, before)))
    table = pd.DataFrame(rows)
    table.to_csv(METRICS / "v2_frozen_comparison.csv", index=False)
    print(table.to_string(index=False))
