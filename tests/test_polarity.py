"""Polarity checks: prove the rise/fall ratio tells upright from flipped."""

import time

import numpy as np
import pytest

from pipecheck import polarity as polarity_module
from pipecheck.polarity import (
    DEFAULT_HIGH_HZ,
    PolarityResult,
    beat_slope_ratios,
    check_polarity,
    estimate_period,
    polarity_ratio,
)
from pipecheck.synthetic import flip, synthetic_pulse

FS = 100.0


def _pulse(bpm=75.0, seconds=30.0, seed=None, fs=FS):
    return synthetic_pulse(fs=fs, bpm=bpm, seconds=seconds, seed=seed)


def test_estimate_period_matches_bpm():
    period = estimate_period(_pulse(bpm=75.0), FS)
    assert abs(period - 60.0 / 75.0) < 0.01


# Measured with the default high_hz (8 Hz), fs 100, 75 bpm, 30 s. The values
# are deterministic, so the tolerance only guards against accidental drift.
# Upright ratio 1.578 (threshold 1.3); flipped 0.634 (threshold 0.77).
UPRIGHT_75_BPM = 1.578
FLIPPED_75_BPM = 0.634
PINNED_REL_TOL = 0.01


def test_upright_pulse_is_upright_with_pinned_ratio():
    result = check_polarity(_pulse(), FS)
    assert isinstance(result, PolarityResult)
    assert result.verdict == "upright"
    assert result.ratio == pytest.approx(UPRIGHT_75_BPM, rel=PINNED_REL_TOL)


def test_flipped_pulse_is_flipped_with_pinned_ratio():
    result = check_polarity(flip(_pulse()), FS)
    assert result.verdict == "flipped"
    assert result.ratio == pytest.approx(FLIPPED_75_BPM, rel=PINNED_REL_TOL)


@pytest.mark.parametrize("fs", [100.0, 125.0])
@pytest.mark.parametrize("bpm", [45.0, 75.0, 180.0])
def test_works_at_low_and_high_heart_rate_and_sample_rate(bpm, fs):
    upright = check_polarity(_pulse(bpm=bpm, fs=fs), fs)
    flipped = check_polarity(flip(_pulse(bpm=bpm, fs=fs)), fs)
    assert upright.verdict == "upright"
    assert upright.ratio > 1.3
    assert flipped.verdict == "flipped"
    assert flipped.ratio < 0.77


def _noisy_pulse(bpm, seed):
    """A pulse with additive noise, so the window ratios are not all equal."""
    x = _pulse(bpm=bpm)
    rng = np.random.default_rng(seed)
    return x + rng.normal(0.0, 0.05 * np.ptp(x), size=x.shape)


@pytest.mark.parametrize("bpm", [45.0, 75.0, 180.0])
def test_flip_gives_exact_reciprocal_ratio(bpm):
    x = _noisy_pulse(bpm, seed=int(bpm))
    assert polarity_ratio(flip(x), FS) == pytest.approx(
        1 / polarity_ratio(x, FS), rel=1e-9
    )


def _start_phase_results(x, fs):
    """Return a PolarityResult for each start crop of 0..T samples, step 5."""
    period_samples = int(round(estimate_period(x, fs) * fs))
    return [check_polarity(x[start:], fs) for start in range(0, period_samples + 1, 5)]


def _assert_phase_stable(results, verdict):
    ratios = np.array([r.ratio for r in results])
    median = np.median(ratios)
    assert np.all(np.abs(ratios / median - 1.0) <= 0.10)
    assert all(r.verdict == verdict for r in results)


def test_start_phase_does_not_move_upright_ratio():
    _assert_phase_stable(_start_phase_results(_pulse(), FS), "upright")


def test_start_phase_does_not_move_flipped_ratio():
    _assert_phase_stable(_start_phase_results(flip(_pulse()), FS), "flipped")


def test_white_noise_at_20db_does_not_cause_false_flip():
    x = _pulse(seed=7)
    rng = np.random.default_rng(7)
    signal_power = np.mean((x - np.mean(x)) ** 2)
    noise_std = np.sqrt(signal_power / 10 ** (20 / 10))
    noisy = x + rng.normal(0.0, noise_std, size=x.shape)
    result = check_polarity(noisy, FS)
    assert result.verdict != "flipped"
    assert result.verdict == "upright"


def test_20_minutes_at_125hz_runs_under_one_second():
    x = _pulse(bpm=75.0, seconds=1200.0, fs=125.0)
    start = time.perf_counter()
    result = check_polarity(x, 125.0)
    elapsed = time.perf_counter() - start
    assert result.verdict == "upright"
    assert elapsed < 1.0


def test_beat_slope_ratios_returns_one_value_per_window():
    ratios = beat_slope_ratios(_pulse(seconds=30.0), FS)
    assert ratios.ndim == 1
    assert len(ratios) >= 30


def test_polarity_ratio_is_median_of_window_ratios():
    x = _pulse()
    assert polarity_ratio(x, FS) == pytest.approx(np.median(beat_slope_ratios(x, FS)))


def test_high_hz_is_clamped_to_nyquist_fraction():
    x = _pulse()
    clamped = polarity_ratio(x, FS, high_hz=500.0)
    assert clamped == pytest.approx(polarity_ratio(x, FS, high_hz=0.45 * FS))


def test_default_high_hz_is_used_when_not_given():
    x = _pulse()
    assert polarity_ratio(x, FS) == polarity_ratio(x, FS, high_hz=DEFAULT_HIGH_HZ)


def test_high_hz_below_low_edge_is_rejected():
    with pytest.raises(ValueError, match="high_hz"):
        polarity_ratio(_pulse(), FS, high_hz=0.4)


def test_too_low_sample_rate_is_rejected():
    with pytest.raises(ValueError, match="fs must be"):
        polarity_ratio(np.zeros(100), 1.0)


def test_signal_shorter_than_one_window_yields_no_ratios():
    ratios = beat_slope_ratios(_pulse(seconds=0.5), FS)
    assert ratios.size == 0
    assert np.isnan(polarity_ratio(_pulse(seconds=0.5), FS))


def test_inputs_are_not_mutated():
    x = _pulse(seed=3)
    before = x.copy()
    check_polarity(x, FS)
    beat_slope_ratios(x, FS)
    estimate_period(x, FS)
    np.testing.assert_array_equal(x, before)


def test_flat_signal_yields_flag_not_crash():
    result = check_polarity(np.zeros(3000), FS)
    assert result.verdict == "flag"


@pytest.mark.parametrize(
    ("ratio", "verdict"),
    [(1.3001, "upright"), (1.3, "flag"), (0.7695, "flag"), (0.7691, "flipped")],
)
def test_default_thresholds_are_one_over_1p3(monkeypatch, ratio, verdict):
    monkeypatch.setattr(polarity_module, "polarity_ratio", lambda *a, **k: ratio)
    assert check_polarity(None, FS).verdict == verdict


@pytest.mark.parametrize("ratio", [1.31, 1.5, 2.0, 3.0])
def test_default_flip_symmetry_is_exact(monkeypatch, ratio):
    monkeypatch.setattr(polarity_module, "polarity_ratio", lambda *a, **k: ratio)
    upright = check_polarity(None, FS).verdict
    monkeypatch.setattr(polarity_module, "polarity_ratio", lambda *a, **k: 1 / ratio)
    flipped = check_polarity(None, FS).verdict
    assert (upright, flipped) == ("upright", "flipped")
