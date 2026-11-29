"""Price adjustment for complete basic forms without a parcel PIN."""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from src.config import read_manifest

MEASUREMENTS = ("char_bldg_sf", "char_land_sf", "char_yrblt", "char_beds", "char_rooms", "char_fbath", "char_hbath")
NUMERIC = (*MEASUREMENTS, "nbhd_med_logp_12m", "nbhd_mean_logp_12m", "nbhd_n_12m", "nbhd_med_ppsf_12m",
           "town_med_logp_12m", "town_mean_logp_12m", "town_n_12m", "town_med_ppsf_12m",
           "time_index_months", "sale_month")
CATEGORICAL = ("class", "nbhd", "township_code")


def features(frame, domains):
    values = frame[list(NUMERIC)].apply(pd.to_numeric, errors="coerce")
    for column in CATEGORICAL:
        labels = frame[column].astype("string").fillna("missing")
        values[column] = pd.Categorical(labels, categories=domains[column])
    return values


def combine(base, form, cutoff, weight):
    """Keep the base prediction below the dollar threshold selected on development sales."""
    base = np.asarray(base)
    return base + weight * np.where(base >= cutoff, form - base, 0.)


def estimate(artifact, frame, base):
    inputs = features(frame, artifact["domains"])
    form = np.maximum(np.exp(artifact["estimator"].predict(inputs)), 10_000)
    return combine(base, form, artifact["cutoff"], artifact["weight"])


def load(folder, base_id):
    """Verify the optional estimator and its range belong to the active three-model bundle."""
    model_path, band_path = (folder / name for name in ("model.joblib", "interval.json"))
    run = read_manifest(folder / "manifest.json", [model_path, band_path])
    if run["base_id"] != base_id:
        raise ValueError("The form adjustment belongs to a different hybrid run.")
    return joblib.load(model_path), json.loads(band_path.read_text(encoding="utf-8")), run["test"]
