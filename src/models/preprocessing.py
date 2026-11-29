"""Column preprocessing shared by all models (fit on training rows only)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import SEED


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Encode high-cardinality categories by their training-set frequency."""

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.maps_ = [X[c].value_counts(normalize=True).to_dict() for c in X.columns]
        self.cols_ = list(X.columns)
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        return np.column_stack([X[c].map(m).fillna(0).to_numpy(dtype=float)
                                for c, m in zip(X.columns, self.maps_)])

    def get_feature_names_out(self, input_features=None):
        return np.array([f"{c}_freq" for c in self.cols_])


def one_hot() -> OneHotEncoder:
    return OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=100, sparse_output=False)


def preprocessor(num, cat_low, cat_high, imputer: str = "median", scale: bool = True,
                 indicators: bool = False) -> ColumnTransformer:
    """imputer: 'median' | 'iterative' | 'none' (leave NaN for models that handle it).

    Key missingness flags (miss_char_*, has_prev_sale) are already engineered features,
    so automatic indicators are off by default.
    """
    if imputer == "median":
        imp = SimpleImputer(strategy="median", add_indicator=indicators)
    elif imputer == "iterative":
        imp = IterativeImputer(max_iter=5, random_state=SEED, n_nearest_features=15,
                               add_indicator=indicators)
    elif imputer == "none":
        imp = "passthrough"
    else:
        raise ValueError(imputer)
    num_steps = [("impute", imp)] + ([("scale", StandardScaler())] if scale else [])
    return ColumnTransformer([
        ("num", Pipeline(num_steps), num),
        ("cat", one_hot(), cat_low),
        ("freq", FrequencyEncoder(), cat_high),
    ], verbose_feature_names_out=False)
