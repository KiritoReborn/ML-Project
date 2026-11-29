"""Reference models every learned model has to beat."""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.models.data import CORE

RIDGE_ALPHAS = (1, 10, 100)


class MedianBaseline(BaseEstimator, RegressorMixin):
    """Predicts the training-period median log price for every property."""

    def fit(self, X, y):
        self.m_ = float(np.median(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.m_)


class NeighbourhoodMedianBaseline(BaseEstimator, RegressorMixin):
    """Median log price of prior sales in the same neighbourhood (months m-13..m-2),
    backing off to township, then to the global training median."""

    def fit(self, X, y):
        self.m_ = float(np.median(y))
        return self

    def predict(self, X):
        p = X["nbhd_med_logp_12m"].to_numpy(dtype=float)
        p = np.where(np.isnan(p), X["town_med_logp_12m"].to_numpy(dtype=float), p)
        return np.where(np.isnan(p), self.m_, p)


MEDIAN_BASELINES = (MedianBaseline, NeighbourhoodMedianBaseline)


def core_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([("num", Pipeline([("i", SimpleImputer(strategy="median")),
                                                ("s", StandardScaler())]), CORE)])
