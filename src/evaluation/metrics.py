"""Regression and classification metrics on the dollar and log scales."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score, recall_score)


def smearing(resid_log: np.ndarray) -> float:
    """Duan (1983) smearing factor for back-transforming log predictions."""
    return float(np.mean(np.exp(resid_log)))


def ratio_metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    """IAAO 2013 ratio diagnostics for positive observed and predicted dollar prices."""
    ratio = pred / y
    median = float(np.median(ratio))
    relative_deviation = (ratio - median) / median
    log_value = np.log2(0.5 * (y + pred / median))
    centered = log_value - log_value.mean()
    # An intercept is implicit in the centering. PRB is undefined at a constant value proxy.
    prb = np.nan
    if np.ptp(log_value) > 4 * np.finfo(float).eps * np.max(np.abs(log_value)):
        prb = float(np.sum(centered * (relative_deviation - relative_deviation.mean()))
                    / np.sum(centered ** 2))
    return {"median_ratio": median,
            "COD": float(100 * np.mean(np.abs(relative_deviation))),
            "PRD": float(ratio.mean() / (pred.sum() / y.sum())),
            "PRB": prb}


def regression_metrics(y_log: np.ndarray, pred_log: np.ndarray, smear: float = 1.0) -> dict:
    y, p = np.exp(y_log), np.exp(pred_log) * smear
    ape = np.abs(p - y) / y
    q = np.quantile(y, [0.10, 0.95, 0.99])
    lo, top5, top1 = y <= q[0], y >= q[1], y >= q[2]
    return {
        "MAE": mean_absolute_error(y, p),
        "RMSE": float(np.sqrt(mean_squared_error(y, p))),
        "R2": r2_score(y, p),
        "MedAPE": float(np.median(ape)),
        "MAPE": float(np.mean(ape)),
        "within_10pct": float(np.mean(ape <= 0.10)),
        **ratio_metrics(y, p),
        "log_RMSE": float(np.sqrt(mean_squared_error(y_log, pred_log))),
        "log_MAE": mean_absolute_error(y_log, pred_log),
        "log_R2": r2_score(y_log, pred_log),
        "bottom10_MAE": mean_absolute_error(y[lo], p[lo]),
        "bottom10_MedAPE": float(np.median(ape[lo])),
        "top5_MAE": mean_absolute_error(y[top5], p[top5]),
        "top5_MedAPE": float(np.median(ape[top5])),
        "top1_MAE": mean_absolute_error(y[top1], p[top1]),
        "top1_MedAPE": float(np.median(ape[top1])),
        "n": int(len(y)),
    }


def classification_metrics(y_true: np.ndarray, score: np.ndarray, label: np.ndarray) -> dict:
    return {"precision": precision_score(y_true, label, zero_division=0),
            "recall": recall_score(y_true, label, zero_division=0),
            "F1": f1_score(y_true, label, zero_division=0),
            "PR_AUC": average_precision_score(y_true, score)}
