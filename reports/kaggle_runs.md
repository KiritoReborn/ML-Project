# Private Kaggle housing benchmarks

Both completed full runs selected **LightGBM with absolute log-price loss** on January–June 2023. Its MAE was **$94,842** on 73,756 sales in 2024–2025, with **16.57% median absolute percentage error (MdAPE)** and **31.55% within 10%**. Version 3 expanded the loss search. HistGradientBoosting recorded the lowest retrospective test MAE ($94,617). LightGBM retained the lowest validation MAE ($74,546). The version-specific validation, test and best-parameter downloads matched the SHA-256 hashes in the v3 benchmark manifest. [Kaggle v3](https://www.kaggle.com/code/kiritoreborn/re-price-train/versions/3)

## Run status and provenance

| Private Kaggle run | Verification | Recorded time |
|---|---|---:|
| `re-price-train/1` | Kaggle `COMPLETE`. Runner marker `complete`, quick mode, 16 completed stages, zero failed or skipped. | 23m 09s across stages |
| `re-price-train/2` | Kaggle `COMPLETE`. Runner marker `complete`, full mode, 16 completed stages, zero failed or skipped. | 2h 45m 21s across stages, 2h 46m 43s through notebook export |
| `re-price-train/3` | Kaggle `COMPLETE`. Runner marker records full mode, 16 completed stages, zero failed or skipped. Manifest records 119,110 fit and 19,078 calibration sales. | 2h 47m 42s across stages |
| `re-price-extra/1` | CPU development benchmark. Kaggle `COMPLETE`, `extra_done.json` says `complete`, script exit 0. | 47m 50s through script exit |
| `re-price-env-probe/3` | T4 environment check. Kaggle `COMPLETE`, log confirms XGBoost absolute error and CatBoost MAE fitted on GPU. | 14.4s through notebook export |

The API returned `is_private: true` for all three notebooks and for the two attached inputs, `kiritoreborn/re-price-code` and `kiritoreborn/re-price-prepared-data`. The quota endpoint reported 3h 17m of GPU time used out of 30h, zero reported reserved, and 0h of TPU time used out of 20h. Its refresh time was 28 November 2026 at 00:00 UTC. These figures are a snapshot during version 3, so the reported usage can change as the run continues.

Versions 1 and 2 recorded the same code hash, `a85bae18bed4220e987c7b3b9e5423ce993e2390d9bce6d7328f9b1958ef2565`, verified against Kaggle dataset `re-price-code/1`. Both prepared input hashes matched the local files:

| Prepared input | SHA-256 |
|---|---|
| `data/interim/joined.parquet` | `9947c5a225e1bf6201221648c2ebe311cfeb368cea696ccb8f0c79bf36013e48` |
| `data/raw/macro/fred.parquet` | `263bc7067a7625a9c1018f58e93f3fc593610ee0cdf69695ffef11700c286b6f` |

The latest code dataset downloaded during version 3 matched a fresh offline working-tree bundle (`0d30ebe4d62e3022c2b0fbab394035dd41ee2c08a0f15c2d87be570705dae9e8`). A member-by-member comparison with `re-price-code/1` found two changed files. `src/models/zoo.py` adds one absolute-loss candidate each for XGBoost, HistGradientBoosting and CatBoost, and `tests/test_components.py` verifies those candidates. The version 3 runner script matched `kaggle/train.py` byte-for-byte. The version 3 runner marker will establish the hashes actually mounted by that session.

## Completed full benchmark

The full run tuned on January–June 2023 with 100,000 sampled fitting rows from 2015–2022. Each final fit used 119,110 rows after adding the validation sales. The 2024–2025 test period uses the same 73,756 sales as the quick run. Dollar figures are rounded to the nearest dollar.

| Model | Full validation MAE | Full test MAE | Test MdAPE | Test within 10% | Full final fit |
|---|---:|---:|---:|---:|---:|
| LightGBM | $74,546 | $94,842 | 16.57% | 31.55% | 36.2s |
| XGBoost | $75,365 | $94,948 | 17.20% | 30.46% | 14.4s |
| HistGradientBoosting | $75,831 | $96,555 | 17.49% | 29.86% | 129.5s |
| CatBoost | $76,482 | $97,173 | 17.53% | 29.27% | 16.1s |
| Neighbourhood median | $126,386 | $152,993 | 25.00% | 20.18% | <0.1s |

The winning LightGBM candidate used 800 trees, learning rate 0.05, 127 leaves, and a minimum of 20 samples per leaf. Its test MAE was 38.0% below the neighbourhood baseline. The quick version's LightGBM used 39,110 final fitting rows and a smaller search grid. Moving to the full run reduced its MAE from $100,767 by $5,925 (5.9%) with both training size and search changing. LightGBM's MAE increased to $121,663 and MdAPE to 20.06% on the 16,396 partial-2026 drift sales. The production intervals calibrated on July–December 2023 covered 86.43% of test sales and 80.85% of drift sales against a 90% nominal level.

Version 2 spent 28m 53s tuning, 4m 16s on imputation, 11m 08s on PCA, 16m 52s refitting, 19m 23s on generalisation, 54m 29s on ablation and 20m 19s on explanation. These timings are a reference for the already-running version 3.

## Completed development benchmark

`re-price-extra/1` scored development sales only. The 2020 cutoff scored 96,960 sales in 2021–2022. The 2019 cutoff scored 98,259 sales in 2020–2021. Each fit used a 100,000-row training sample. The script filters the base table to sales through 2022 before constructing market histories or fitting. Its embedded source matched `research_notes/kaggle_extra/body.py`, and both downloaded CSVs matched the repository copies byte-for-byte. The reported times cover each fit and its predictions after shared preprocessing. The four pairs below use the same fold and preprocessing within each comparison.

| Learner | 2020 cutoff MAE, squared → absolute | Fit seconds | 2019 cutoff MAE, squared → absolute | Fit seconds |
|---|---:|---:|---:|---:|
| LightGBM | $85,276 → $81,032 | 39.1 → 42.5 | $78,464 → $73,043 | 38.4 → 41.7 |
| XGBoost | $91,057 → $83,825 | 78.8 → 78.9 | $80,084 → $75,316 | 79.5 → 78.7 |
| CatBoost | $84,629 → $82,764 | 101.4 → 112.7 | $76,132 → $73,651 | 99.2 → 110.1 |
| HistGradientBoosting | $82,739 → $81,652 | 58.4 → 70.7 | $77,335 → $73,282 | 57.0 → 63.7 |

Absolute log-price loss improved aggregate MAE and MdAPE for all four matched pairs in both windows. The leading 2020-cutoff MAE was $81,032 for the 800-tree LightGBM, with 16.46% MdAPE and 31.36% within 10%. A 2,500-tree LightGBM led the 2019 cutoff at $72,638, 15.96% MdAPE and 33.31% within 10%, taking 122.3s compared with 41.7s for the 800-tree variant. The interval results and the weaker ExtraTrees and blend comparisons are available in the downloaded CSVs and [development experiment notes](Development%20experiments.md).

The completed development trials already compare the three additional objectives under earlier cutoffs, and version 3 evaluates them on the official validation split. No additional competing notebook was submitted. The compact production model is being evaluated separately in the same project.

## Retrieved evidence

Read-only downloads are isolated under `$env:ORCA_CHAT_SCRATCH_DIR/kaggle-verification`. The version-specific folders contain the runner markers, metrics and logs. For version 2, all 112 outputs listed in the runner marker matched its recorded sizes (547,800,546 bytes). The tuning, benchmark, interval and serving manifests passed all 42 SHA-256 checks against the downloaded artifacts and matching local prepared inputs. The development and environment-probe folders contain their own remote source, metadata and logs, with the two CSVs and completion marker under `re-price-extra/output/`. Existing repository metrics and model artifacts were left in place.

| Download | SHA-256 |
|---|---|
| `re-price-train/v2-output/run_status.json` | `af9ee2c3b04b5051a6f4528cd0f6dceabe6ff02b9e9fd8dfa833000a27bd8c3` |
| `re-price-train/v2-output/reports/metrics/benchmark_val.csv` | `042c669cf57d3ca51f745b22bcf397c4ece62f588eb375834b9408ce24e6b0aa` |
| `re-price-train/v2-output/reports/metrics/benchmark_test.csv` | `0d7fce8e30894b2bbe829ede15c66cd162238c62596637bb7773b4996f66c4b3` |
| `re-price-extra/output/extra_results.csv` | `5ffb36009acdd0f73d7992c0fb7175d6372d9588869006a098ff2cac5612f359` |
| `re-price-extra/output/extra_intervals.csv` | `ab9e3fa3a50585f2c683ced1a01fe62f1de6e8c66c045bec043cc85b6c41c93d` |

The Kaggle runner checkpoint test passed locally (`python -m pytest -q kaggle/test_train.py`). The offline package build succeeded with 39 allowlisted files. Agent model was `codex/gpt-6.2-sol` according to Orca. The dispatch record did not expose reasoning effort.
