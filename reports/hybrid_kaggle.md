# Private Kaggle hybrid experiment

The submitted run is private notebook `kiritoreborn/re-price-hybrid/1`, Kaggle notebook ID `147658262`. Kaggle accepted version 1 and reported `QUEUED` on the first status check. Before submission, Kaggle reported 23.96 of 30 free GPU hours available, with the quota refreshing on 28 November 2026 at 00:00 UTC. The launch configuration requests a T4 for the XGBoost and CatBoost fits. LightGBM uses the CPU. [Private notebook version 1](https://www.kaggle.com/code/kiritoreborn/re-price-hybrid/versions/1)

## Input provenance

| Kaggle source | File | SHA-256 |
|---|---|---|
| `re-price-hybrid-code/3` | `project.bundle` | `34bc53541d8d0049725359139b826bf86f06507822d1e2c62c27dcb13946d791` |
| `re-price-prepared-data/1` | `joined.parquet` | `9947c5a225e1bf6201221648c2ebe311cfeb368cea696ccb8f0c79bf36013e48` |
| `re-price-prepared-data/1` | `fred.parquet` | `263bc7067a7625a9c1018f58e93f3fc593610ee0cdf69695ffef11700c286b6f` |
| `re-price-train/3` | `artifacts/predictions/predictions_test.parquet` | `1a975d32eb76f72974de74b298bce1c13339e709474126a48858e60c3ccfb8bf` |

The runner verifies the mounted input hashes before extracting the code or fitting, then rebuilds the validation feature table in a temporary workspace and checks all 90,152 test and drift sale IDs and prices against v3. The v3 reference download matched its original benchmark manifest. The corrected code bundle contains 38 files. It excludes both foreclosure proximity counts, nearest new construction and nearest vacant land from every selectable candidate. Those four fields come from same-tax-year data without reliable availability dates. Thirteen candidates use 102 predictors each, and the comparables candidate uses 106. [Selection protocol](hybrid_protocol.md)

Kaggle dataset ID `13708783` is private. Version 1 staged the source before the vacant-land exclusion. Version 2 passed the local CPU smoke in 179.13 seconds and verified every official v3 sale ID and price. The timing audit subsequently called for adding eligible prior sales from July–December 2023 to the rolling predictor history and replaying the locked model at 180 and 270 days. Neither staged version was submitted for a notebook run.

## Verification

Version 1 completed. The full-run marker and exact code archive matched, all 46 runner
and 13 model file hashes passed, and the saved predictions reproduced the evaluation MAE.
On a CPU-only machine the pinned XGBoost version may reject the CUDA training snapshot.
The verification command below also exports a CPU-compatible copy after checking all
90,152 predictions with the matching local prepared table. The original Kaggle files are
preserved. The app uses the exported bundle together with the standard serving feature store.
[Final model and metrics](hybrid_results.md)

The exact final bundle passed the 237.63-second local CPU smoke. All 46 smoke output hashes matched and both lag replays were present. The downloaded code dataset version 3 matched the tested bundle. The downloaded version 1 notebook source matched the submitted runner byte-for-byte, with SHA-256 `1bd0e95d345b00a77f28f3788f7c18c55e5a4319bc0de0ee4874be254d2d5713`. Kaggle's pulled metadata reports input slugs without version suffixes. The submitted metadata requests the specific versions above, and the runner verifies the bytes it actually mounts. After the run, use the saved `hybrid_run.json` and the model manifest to verify the downloaded predictions, metrics and model files.

```powershell
$root = Join-Path $PWD 'artifacts/hybrid-download'
kaggle kernels output kiritoreborn/re-price-hybrid/1 -p (Join-Path $root 'run') --page-size 200
kaggle datasets download kiritoreborn/re-price-hybrid-code/3 -p (Join-Path $root 'code') --unzip
python -m kaggle.hybrid_verify (Join-Path $root 'run') (Join-Path $root 'code/project.bundle') --cpu-output artifacts/hybrid-v1
```

For a fresh checkout, first restore `data/processed/model_table_val.parquet` and
`artifacts/feature_store/` from [Kaggle benchmark v2](https://www.kaggle.com/code/kiritoreborn/re-price-train/versions/2).
Restore `joined.parquet` to `data/interim/` and `fred.parquet` to `data/raw/macro/`
from [prepared data version 1](https://www.kaggle.com/datasets/kiritoreborn/re-price-prepared-data/versions/1).
Keep the tracked feature registry alongside the prepared table. Once the verifier exports
the winning bundle, launch `streamlit run app/streamlit_app.py`.
