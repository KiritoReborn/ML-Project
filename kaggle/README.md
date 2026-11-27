# Private Kaggle training run

Build the two upload folders offline from the repository root using the project Python. Use a fresh output folder for each build.

```bash
python kaggle/package.py --output /path/to/re-price-full
python kaggle/package.py --quick --output /path/to/re-price-quick
```

The dataset folder contains dataset metadata and a deterministic ZIP named `project.bundle`. The file extension keeps the bundle intact on Kaggle. The allowlist includes tracked Python source and tests, app methodology, YAML configuration, requirements and the feature registry. Code bytes come from the current working tree. The kernel folder contains a Python script and metadata for a private T4 GPU kernel, with internet enabled for pip. Packaging makes no API calls.

After review, the coordinator can create the **private** `kiritoreborn/re-price-code` dataset using Kaggle's default private dataset creation, or upload a new version of the existing private dataset. Verify visibility before updating an existing dataset. The private `kiritoreborn/re-price-train` kernel attaches this code and `kiritoreborn/re-price-prepared-data`. The latter must expose one `joined.parquet` and one `fred.parquet` under its mount, including nested version directories.

The script uses plain pip in the system Python to install the project pins and upgrade numba, then a fresh interpreter fits LightGBM and computes finite TreeExplainer contributions. Tests run before feature engineering. It copies the two prepared inputs, uses the project stage definitions, splits the benchmark into tuning, imputation, PCA and refit checkpoints, and prioritizes the assessed analyses and app outputs ahead of supplementary ablation and explainability.

## Completion and recovery

Read `/kaggle/working/run_status.json`. Only `status: complete` indicates all stages passed. Each completed stage records elapsed seconds. After a failure, independent stages continue by default. The script preserves partial results for download and records failed and skipped stages. It stops long jobs at about 11.5 hours to leave time for Kaggle to save the output. Kaggle's own hard termination can still prevent an output version from being saved.

Rerunning in the same working directory resumes matching completed stages. For a new session, retain the entire earlier working folder as a private input dataset and regenerate the package with `--resume-dataset OWNER/PREVIOUS-OUTPUT`. Use the same quick/full flag. The runner checks the SHA-256 fingerprints of the code bundle and prepared files and restores reports, docs, artifacts and processed inputs before continuing. A changed bundle or input requires a fresh run. A stage interrupted within a fit restarts that stage. Interactive invocations also accept `python train.py --quick --keep-going --resume-from /path/to/previous/output`.

Download `reports/`, `artifacts/`, `data/processed/` and the generated `docs/data_dictionary.csv`. Keep `run_status.json`. For local serving, use the same revision and the identical prepared files at `data/interim/joined.parquet` and `data/raw/macro/fred.parquet`. Copy the complete output groups into a clean project copy, then launch Streamlit. New artifact manifests use content fingerprints portable across operating systems.

Preserve filenames, directory structure and file bytes when creating a private recovery dataset. The runner checks the sizes of files written by completed stages on restore. The model, tuning, interval and serving manifests additionally check content hashes. To exercise interrupted-stage recovery offline, run `python -m pytest -q kaggle/test_train.py` from the project root.

Budget roughly 6–20 hours across one or more Kaggle sessions for a full run. This planning estimate extrapolates from local timings and the full search, PCA, ablation and explanation workloads. Only XGBoost and CatBoost use CUDA. Use the recorded stage times from the first Kaggle session to revise the estimate.

The default dataset creation command is `kaggle datasets create -p <package>/dataset`. For an existing private dataset use `kaggle datasets version -p <package>/dataset -m "Reviewed training code"`. Once the dataset is ready, `kaggle kernels push -p <package>/kernel` launches the kernel. Download its saved output with `kaggle kernels output kiritoreborn/re-price-train -p <local-output>`. [Dataset commands](https://github.com/Kaggle/kaggle-cli/blob/main/docs/datasets.md), [kernel metadata](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels_metadata.md).
