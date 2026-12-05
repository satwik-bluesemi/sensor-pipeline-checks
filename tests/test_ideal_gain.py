"""Ideal gain and retest-difference helpers, plus a simulation check."""

import math

import numpy as np
import pytest

from pipecheck.repeat import gain_vs_constant, ideal_gain, retest_diff_sd


def test_ideal_gain_known_values():
    assert ideal_gain(0.9) == pytest.approx(0.684, abs=5e-4)
    assert ideal_gain(0.3) == pytest.approx(0.163, abs=5e-4)


def test_ideal_gain_endpoints():
    assert ideal_gain(0.0) == 0.0
    assert ideal_gain(1.0) == 1.0


@pytest.mark.parametrize("bad", [-0.1, 1.01])
def test_ideal_gain_rejects_out_of_range(bad):
    with pytest.raises(ValueError):
        ideal_gain(bad)


def test_retest_diff_sd_known_value():
    assert retest_diff_sd(10, 0.3) == pytest.approx(11.83, abs=5e-3)


def test_retest_diff_sd_strangers_is_root2_sd():
    assert retest_diff_sd(10, 0.0) == pytest.approx(math.sqrt(2) * 10, abs=1e-9)


@pytest.mark.parametrize("icc", [0.9, 0.3])
def test_simulated_gain_matches_ideal(icc):
    rng = np.random.default_rng(20261205)
    true = rng.normal(0.0, 10.0, 400)
    noise_sd = 10.0 * math.sqrt((1.0 - icc) / icc)  # gives ICC = icc
    reading = true + rng.normal(0.0, noise_sd, 400)
    slope, intercept = np.polyfit(reading, true, 1)
    pred = slope * reading + intercept
    gain = gain_vs_constant(true, pred, train_mean=float(np.mean(true)))
    assert abs(gain - ideal_gain(icc)) <= 0.05
