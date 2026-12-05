"""Tests for the synthetic pulse generator and fault injectors."""

import numpy as np

from pipecheck.synthetic import (
    counted_timestamps,
    drop_packets,
    duplicate_samples,
    flip,
    measured_timestamps,
    synthetic_pulse,
)


def test_pulse_has_expected_length():
    x = synthetic_pulse(fs=100.0, bpm=75.0, seconds=30.0)
    assert x.shape == (3000,)


def test_pulse_is_deterministic_without_seed():
    a = synthetic_pulse(seed=None)
    b = synthetic_pulse(seed=None)
    np.testing.assert_array_equal(a, b)


def test_pulse_rises_fast_and_falls_slow():
    fs, bpm = 100.0, 75.0
    x = synthetic_pulse(fs=fs, bpm=bpm, seconds=4.0)
    period = 60.0 / bpm
    beat = x[int(2 * period * fs) : int(3 * period * fs)]
    peak = int(np.argmax(beat))
    # Systolic peak sits near 0.15 T, so the rise is short and the fall long.
    assert abs(peak / fs - 0.15 * period) < 0.03
    assert peak < len(beat) - peak


def test_flip_negates_and_does_not_mutate():
    x = np.array([1.0, -2.0, 3.0])
    original = x.copy()
    y = flip(x)
    np.testing.assert_array_equal(y, -original)
    np.testing.assert_array_equal(x, original)


def test_counted_timestamps_are_exact_spacing():
    ts = counted_timestamps(5, 100.0, t0=1.0)
    np.testing.assert_allclose(np.diff(ts), 0.01)
    assert ts[0] == 1.0


def test_measured_timestamps_are_floored_to_resolution():
    ts = measured_timestamps(1000, 96.0, resolution_s=0.001)
    ticks = ts / 0.001
    np.testing.assert_allclose(ticks, np.round(ticks), atol=1e-6)


def test_drop_packets_removes_whole_packets():
    n = 1000
    ts = counted_timestamps(n, 100.0)
    x = np.arange(n, dtype=float)
    ts2, x2 = drop_packets(ts, x, fraction=0.02, packet_size=10, seed=1)
    assert len(ts2) == len(x2)
    assert len(ts2) == n - 2 * 10  # 2% of 100 packets = 2 packets
    assert len(ts2) % 10 == 0


def test_drop_packets_does_not_mutate():
    ts = counted_timestamps(100, 100.0)
    x = np.arange(100, dtype=float)
    ts_before, x_before = ts.copy(), x.copy()
    drop_packets(ts, x, fraction=0.1, seed=2)
    np.testing.assert_array_equal(ts, ts_before)
    np.testing.assert_array_equal(x, x_before)


def test_duplicate_samples_adds_repeated_timestamps():
    ts = counted_timestamps(1000, 100.0)
    x = np.arange(1000, dtype=float)
    ts2, x2 = duplicate_samples(ts, x, fraction=0.05, seed=3)
    assert len(ts2) == 1050
    assert np.sum(np.diff(ts2) == 0) == 50
    assert len(x2) == len(ts2)
