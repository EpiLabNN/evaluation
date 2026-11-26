"""Metrics in beta per day and warmed batch inference timing."""

from time import perf_counter
from typing import Protocol

import numpy as np


class Estimator(Protocol):
    def predict(self, counts: np.ndarray) -> np.ndarray: ...


def _paired_values(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    truth = np.asarray(y_true, dtype=float)
    prediction = np.asarray(y_pred, dtype=float)
    if truth.ndim != 1 or truth.size == 0 or prediction.shape != truth.shape:
        raise ValueError("Targets and predictions must be matching nonempty 1D arrays.")
    if not np.isfinite(truth).all() or not np.isfinite(prediction).all():
        raise ValueError("Targets and predictions must contain only finite values.")
    return truth, prediction


def mean_absolute_error(y_true, y_pred) -> float:
    """Return mean absolute error in beta per day."""
    truth, prediction = _paired_values(y_true, y_pred)
    return float(np.mean(np.abs(truth - prediction)))


def root_mean_squared_error(y_true, y_pred) -> float:
    """Return root mean squared error in beta per day."""
    truth, prediction = _paired_values(y_true, y_pred)
    return float(np.sqrt(np.mean((truth - prediction) ** 2)))


def evaluate_estimator(estimator: Estimator, X, y) -> dict:
    """Evaluate held-out rows; timing is a warmed batch mean, not single-call latency.

    The first row warms imports/caches. One subsequent predict call on the full
    batch is timed, excluding metric calculation and model loading/training.
    """
    counts = np.asarray(X, dtype=float)
    truth = np.asarray(y, dtype=float)
    if counts.ndim != 2 or counts.shape[0] == 0 or counts.shape[1] == 0:
        raise ValueError("X must be a nonempty 2D array of daily case counts.")
    if not np.isfinite(counts).all() or np.any(counts < 0):
        raise ValueError("Daily case counts must be finite and nonnegative.")
    if truth.shape != (counts.shape[0],) or not np.isfinite(truth).all():
        raise ValueError("y must contain one finite beta target per outbreak.")
    _paired_values(truth[:1], estimator.predict(counts[:1]))
    started = perf_counter()
    predictions = estimator.predict(counts)
    elapsed = perf_counter() - started
    return {
        "mae": mean_absolute_error(truth, predictions),
        "rmse": root_mean_squared_error(truth, predictions),
        "inference_ms_per_outbreak": float(elapsed * 1000.0 / len(truth)),
        "n_outbreaks": int(len(truth)),
        "timing_method": "warmed_batch_mean",
    }


def subgroup_metrics(y_true, y_pred, counts, low_case_threshold=20) -> dict:
    """Compare outbreaks with <= threshold total reported cases to all others."""
    truth, predictions = _paired_values(y_true, y_pred)
    daily_counts = np.asarray(counts, dtype=float)
    if daily_counts.ndim != 2 or daily_counts.shape[0] != len(truth):
        raise ValueError("counts must contain one row of daily counts per target.")
    if daily_counts.shape[1] == 0 or not np.isfinite(daily_counts).all() or np.any(daily_counts < 0):
        raise ValueError("Daily case counts must be finite and nonnegative.")
    if not np.isfinite(low_case_threshold) or low_case_threshold < 0:
        raise ValueError("low_case_threshold must be finite and nonnegative.")
    low_cases = daily_counts.sum(axis=1) <= low_case_threshold
    result = {"low_case_threshold": float(low_case_threshold)}
    for name, mask in (("low_cases", low_cases), ("other_cases", ~low_cases)):
        size = int(mask.sum())
        result[name] = {
            "n_outbreaks": size,
            "mae": mean_absolute_error(truth[mask], predictions[mask]) if size else None,
        }
    return result
