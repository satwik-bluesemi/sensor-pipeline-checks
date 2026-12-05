"""Repeatability checks: is a feature stable enough to train on?"""

import numpy as np
import pytest

from pipecheck.repeat import (
    check_feature,
    gain_vs_constant,
    icc_2_1,
    icc_ci,
    readings_needed,
    spearman_brown,
)


def _simulate_pair(rho, n=400, seed=0):
    rng = np.random.default_rng(seed)
    subject = rng.normal(0.0, np.sqrt(rho), n)
    r1 = subject + rng.normal(0.0, np.sqrt(1 - rho), n)
    r2 = subject + rng.normal(0.0, np.sqrt(1 - rho), n)
    return r1, r2


def test_identical_readings_give_icc_one():
    r1 = np.random.default_rng(1).normal(size=50)
    assert icc_2_1(r1, r1.copy()) == pytest.approx(1.0)


def test_shuffled_second_reading_gives_near_zero_icc():
    rng = np.random.default_rng(2)
    r1 = rng.normal(size=200)
    r2 = rng.permutation(r1)
    assert abs(icc_2_1(r1, r2)) < 0.15


@pytest.mark.parametrize("rho", [0.9, 0.3])
def test_simulated_icc_is_recovered(rho):
    r1, r2 = _simulate_pair(rho, n=400, seed=4)
    assert abs(icc_2_1(r1, r2) - rho) <= 0.05


def test_matrix_input_matches_pair_input():
    r1, r2 = _simulate_pair(0.7, n=100, seed=5)
    matrix = np.column_stack([r1, r2])
    assert icc_2_1(matrix) == pytest.approx(icc_2_1(r1, r2))


# Shrout & Fleiss (1979) Table 2: 6 targets rated by 4 judges. ICC(2,1) = 0.29.
SHROUT_FLEISS_1979 = np.array(
    [
        [9, 2, 5, 8],
        [6, 1, 3, 2],
        [8, 4, 6, 8],
        [7, 1, 2, 6],
        [10, 5, 6, 9],
        [6, 2, 4, 7],
    ],
    dtype=float,
)


def test_shrout_fleiss_1979_table_2_icc():
    assert icc_2_1(SHROUT_FLEISS_1979) == pytest.approx(0.29, abs=0.005)


def test_constant_shift_of_half_sd_lowers_icc():
    rng = np.random.default_rng(6)
    r1 = rng.normal(size=200)
    r2 = r1 + 0.5 * np.std(r1, ddof=1)
    # Measured 0.889 with this seed; a shift of 0.5 SD is a real bias.
    assert icc_2_1(r1, r2) == pytest.approx(0.889, abs=0.01)


def test_icc_ci_brackets_point_estimate():
    r1, r2 = _simulate_pair(0.8, n=200, seed=8)
    low, high = icc_ci(r1, r2, n_boot=500, seed=0)
    assert low < icc_2_1(r1, r2) < high


def test_icc_ci_runs_on_five_subjects():
    r1, r2 = _simulate_pair(0.8, n=5, seed=12)
    low, high = icc_ci(r1, r2, n_boot=500, seed=0)
    assert np.isfinite(low) and np.isfinite(high)
    assert low <= high


def test_icc_ci_raises_when_too_many_draws_are_degenerate():
    # Four identical subjects: most bootstrap draws hold only that row, so the
    # ICC is 0/0 and the interval is not trustworthy.
    matrix = np.array([[1.0, 1.0]] * 4 + [[2.0, 2.0]])
    with pytest.raises(ValueError, match="undefined ICC"):
        icc_ci(matrix, n_boot=500, seed=0)


def test_spearman_brown_doubles_reliability():
    assert spearman_brown(0.5, 2) == pytest.approx(2 / 3)


def test_readings_needed_matches_spec_examples():
    assert readings_needed(0.5) == 3
    assert readings_needed(0.3) == 7


def test_check_feature_thresholds():
    assert check_feature(0.8) == "train"
    assert check_feature(0.75) == "train"
    assert check_feature(0.6) == "average"
    assert check_feature(0.3) == "fix"


def test_gain_vs_constant_is_zero_for_constant_prediction():
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = np.full(4, 2.5)
    assert gain_vs_constant(y_true, y_pred, train_mean=2.5) == pytest.approx(0.0)


def test_gain_vs_constant_is_positive_for_better_model():
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    assert gain_vs_constant(y_true, y_true, train_mean=2.5) == pytest.approx(1.0)
