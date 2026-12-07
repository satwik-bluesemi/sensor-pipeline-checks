"""Repeatability checks: is a feature stable enough to train on?

Uses the intraclass correlation ICC(2,1) (Shrout & Fleiss 1979): two-way
random effects, absolute agreement, single measure. Input is two readings
per subject, or an (n_subjects, k) matrix.
"""

from __future__ import annotations

import math

import numpy as np

MAX_NAN_DRAW_FRACTION = 0.05


def _as_matrix(r1, r2=None):
    """Return a float (n_subjects, k) matrix from one matrix or two vectors."""
    if r2 is None:
        matrix = np.asarray(r1, dtype=float)
    else:
        matrix = np.column_stack([np.asarray(r1, float), np.asarray(r2, float)])
    if matrix.ndim != 2 or matrix.shape[1] < 2 or matrix.shape[0] < 2:
        raise ValueError("need at least 2 subjects and 2 readings per subject")
    return matrix


def _mean_squares(matrix):
    """Return (MSR, MSC, MSE) from a two-way ANOVA without replication."""
    n, k = matrix.shape
    grand = matrix.mean()
    row_dev = matrix.mean(axis=1) - grand
    col_dev = matrix.mean(axis=0) - grand
    ss_rows = k * np.sum(row_dev**2)
    ss_cols = n * np.sum(col_dev**2)
    ss_total = np.sum((matrix - grand) ** 2)
    ss_error = ss_total - ss_rows - ss_cols
    msr = ss_rows / (n - 1)
    msc = ss_cols / (k - 1)
    mse = ss_error / ((n - 1) * (k - 1))
    return msr, msc, mse


def icc_2_1(r1, r2=None):
    """Return ICC(2,1), absolute agreement, single measure.

    Pass two equal-length vectors, or one (n_subjects, k) matrix.
    """
    matrix = _as_matrix(r1, r2)
    n, k = matrix.shape
    msr, msc, mse = _mean_squares(matrix)
    numerator = msr - mse
    denominator = msr + (k - 1) * mse + k * (msc - mse) / n
    if denominator == 0.0:
        return float("nan")
    return float(numerator / denominator)


def icc_ci(r1, r2=None, n_boot=2000, seed=0, level=0.95):
    """Return a bootstrap percentile CI (low, high) for ICC(2,1).

    Subjects (rows) are resampled with replacement. Fully reproducible with
    ``seed``. Draws where the ICC is undefined (NaN) are excluded from the
    percentiles; if more than 5% of draws are NaN, ``ValueError`` is raised.
    """
    matrix = _as_matrix(r1, r2)
    rng = np.random.default_rng(seed)
    n = matrix.shape[0]
    draws = np.array(
        [icc_2_1(matrix[rng.integers(0, n, n)]) for _ in range(n_boot)], dtype=float
    )
    nan_fraction = float(np.mean(np.isnan(draws)))
    if nan_fraction > MAX_NAN_DRAW_FRACTION:
        raise ValueError(
            f"{nan_fraction:.1%} of bootstrap draws have an undefined ICC "
            f"(limit {MAX_NAN_DRAW_FRACTION:.0%}); the interval is not reliable"
        )
    tail = (1.0 - level) / 2.0 * 100.0
    low, high = np.nanpercentile(draws, [tail, 100.0 - tail])
    return float(low), float(high)


def spearman_brown(icc, k):
    """Return the reliability of the mean of ``k`` readings."""
    return k * icc / (1.0 + (k - 1) * icc)


def readings_needed(icc, target=0.75):
    """Return how many readings per subject reach ``target`` reliability."""
    if not 0.0 < icc < 1.0:
        raise ValueError(f"icc must be in (0, 1), got {icc}")
    exact = target * (1.0 - icc) / (icc * (1.0 - target))
    return int(math.ceil(round(exact, 9)))


def check_feature(icc, train=0.75, fix=0.5):
    """Return 'train' if reliable, 'fix' if not, else 'average'."""
    if icc >= train:
        return "train"
    if icc < fix:
        return "fix"
    return "average"


def gain_vs_constant(y_true, y_pred, train_mean):
    """Return 1 - RMSE(model) / RMSE(predicting ``train_mean``).

    Zero means no better than the constant; positive means better.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rmse_model = np.sqrt(np.mean((y_true - y_pred) ** 2))
    rmse_constant = np.sqrt(np.mean((y_true - train_mean) ** 2))
    if rmse_constant == 0.0:
        return float("nan")
    return float(1.0 - rmse_model / rmse_constant)


def ideal_gain(icc):
    """Return the RMSE reduction of a linear model vs a constant guess.

    Models predict a person's true value from one reading. With reliability
    ``icc`` the best linear model cuts RMSE by ``1 - sqrt(1 - icc)``, so 0 means
    no gain and 1 means perfect prediction. Valid for 0 <= icc <= 1.
    """
    if not 0.0 <= icc <= 1.0:
        raise ValueError(f"icc must be in [0, 1], got {icc}")
    return 1.0 - math.sqrt(1.0 - icc)


def retest_diff_sd(sd, icc):
    """Return the SD of the difference between two readings of one person.

    ``sd`` is the total SD of one reading across people. The formula needs
    the total SD, not the between-person SD of true values. Two strangers, with
    no reliability, would differ by ``sqrt(2) * sd``; the retest SD is smaller
    by the factor ``sqrt(1 - icc)``.
    """
    return math.sqrt(2.0) * sd * math.sqrt(1.0 - icc)
