"""Beat-period estimator: edge peaks, sub-harmonics, and the NaN -> flag path."""

import numpy as np
import pytest

from pipecheck.polarity import (
    beat_slope_ratios,
    check_polarity,
    estimate_period,
    polarity_ratio,
)
from pipecheck.synthetic import _beat_shape, synthetic_pulse

FS = 100.0
FS_COARSE = 30.0
SECONDS_COARSE = 10.0
PERIOD_TOL = 0.03
MIN_PERIOD_S = 60.0 / 200.0
MAX_PERIOD_S = 60.0 / 40.0


def _alternating_pulse(bpm, fs, seconds, depth=0.15):
    """Pulse train whose beats alternate between (1 + depth) and (1 - depth)."""
    period = 60.0 / bpm
    t = np.arange(int(round(fs * seconds))) / fs
    out = np.zeros_like(t)
    for k in range(-2, int(np.ceil(seconds / period)) + 4):
        gain = 1.0 + depth if k % 2 == 0 else 1.0 - depth
        out = out + gain * _beat_shape(t - k * period, period)
    return out


def _noise(seed, seconds=SECONDS_COARSE, fs=FS_COARSE):
    return np.random.default_rng(seed).normal(size=int(round(fs * seconds)))


# ------------------------------------------------------------ edge peaks
def test_white_noise_gives_nan_period_not_an_edge_value():
    assert np.isnan(estimate_period(_noise(seed=1), FS_COARSE))


def test_short_signal_gives_nan_period():
    assert np.isnan(estimate_period(_noise(seed=2, seconds=0.2), FS_COARSE))


@pytest.mark.parametrize("seed", range(20))
def test_random_rate_pulses_are_nan_or_accurate_never_absurd(seed):
    rng = np.random.default_rng(seed)
    bpm = float(rng.uniform(45.0, 195.0))
    x = synthetic_pulse(fs=FS_COARSE, bpm=bpm, seconds=SECONDS_COARSE, seed=seed)
    period = estimate_period(x, FS_COARSE)
    assert np.isnan(period) or period == pytest.approx(60.0 / bpm, rel=PERIOD_TOL)
    assert np.isnan(period) or MIN_PERIOD_S <= period <= MAX_PERIOD_S


# Near 200 bpm the true ACF peak can sit on the 200 bpm edge lag. The estimator
# must then say NaN, never return the half-rate sub-harmonic.
@pytest.mark.parametrize(
    ("fs", "bpm"), [(30.0, 185.0), (30.0, 190.0), (30.0, 195.0), (62.0, 195.0)]
)
def test_near_200_bpm_is_never_halved(fs, bpm):
    x = synthetic_pulse(fs=fs, bpm=bpm, seconds=SECONDS_COARSE)
    period = estimate_period(x, fs)
    assert np.isnan(period) or period == pytest.approx(60.0 / bpm, rel=PERIOD_TOL)


# ---------------------------------------------------------- sub-harmonics
@pytest.mark.parametrize("bpm", [75.0, 150.0])
def test_alternating_beat_amplitudes_still_give_true_period(bpm):
    x = _alternating_pulse(bpm, FS, seconds=30.0)
    period = estimate_period(x, FS)
    assert period == pytest.approx(60.0 / bpm, rel=PERIOD_TOL)


# ------------------------------------------------- 30 Hz, 10 s, several HR
@pytest.mark.parametrize("bpm", [60.0, 90.0, 150.0])
def test_coarse_30hz_pulse_period_within_three_percent(bpm):
    x = synthetic_pulse(fs=FS_COARSE, bpm=bpm, seconds=SECONDS_COARSE)
    period = estimate_period(x, FS_COARSE)
    assert period == pytest.approx(60.0 / bpm, rel=PERIOD_TOL)


# -------------------------------------------------------- NaN -> flag path
def test_nan_period_gives_empty_slope_ratios_and_nan_ratio():
    x = _noise(seed=3)
    assert beat_slope_ratios(x, FS_COARSE).size == 0
    assert np.isnan(polarity_ratio(x, FS_COARSE))


def test_nan_period_gives_flag_verdict():
    result = check_polarity(_noise(seed=4), FS_COARSE)
    assert np.isnan(result.ratio)
    assert result.verdict == "flag"
