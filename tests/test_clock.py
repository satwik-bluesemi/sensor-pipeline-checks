"""Clock checks: prove the sample rate matches the spec, or say what it really is."""

import numpy as np
import pytest

from pipecheck.clock import (
    ClockResult,
    block_rates,
    check_clock,
    clean_segments,
    is_drifting,
    pooled_rate,
    second_clock_rate,
)
from pipecheck.synthetic import (
    counted_timestamps,
    drop_packets,
    duplicate_samples,
    measured_timestamps,
)

# A real clock is never exactly on its label. An exact clock stamped at 1 ms
# repeats the same interval, so the rate is unmeasurable ("unproven").
PPM_FAST_100HZ = 100.0 * (1 + 20e-6)


def test_exact_125hz_clock_at_1ms_is_unproven():
    ts = measured_timestamps(60000, 125.0, resolution_s=0.001)
    assert np.unique(np.round(np.diff(ts), 9)).size == 1
    assert check_clock(ts, nominal_hz=125.0).verdict == "unproven"


def test_125hz_clock_20ppm_fast_at_1ms_passes():
    ts = measured_timestamps(60000, 125.0 * (1 + 20e-6), resolution_s=0.001)
    result = check_clock(ts, nominal_hz=125.0)
    assert result.verdict == "pass"
    assert abs(result.rate_hz / 125.0 - 1.0 - 20e-6) < 1e-4


def test_96hz_measured_labelled_100hz_uses_measured_rate():
    ts = measured_timestamps(30 * 96, 96.0, resolution_s=0.001)
    result = check_clock(ts, nominal_hz=100.0)
    assert isinstance(result, ClockResult)
    assert result.verdict == "use_measured"
    assert abs(result.rate_hz - 96.0) <= 0.05


def test_true_100hz_with_2pct_packets_dropped_passes():
    n = 30 * 100
    ts = measured_timestamps(n, PPM_FAST_100HZ, resolution_s=0.001)
    x = np.arange(n, dtype=float)
    ts2, _ = drop_packets(ts, x, fraction=0.02, packet_size=10, seed=11)
    result = check_clock(ts2, nominal_hz=100.0)
    assert result.verdict == "pass"
    assert abs(pooled_rate(ts2) - 100.0) / 100.0 < 0.0005


@pytest.mark.parametrize("jitter_ms", [1.0, 2.0, 3.0])
def test_gaussian_jitter_does_not_bias_rate_at_100hz(jitter_ms):
    n = 30 * 100
    rng = np.random.default_rng(int(jitter_ms * 10))
    true_times = np.arange(n, dtype=float) / 100.0
    # Arrival-ordered timestamps: jitter moves samples but never reorders them.
    ts = np.sort(true_times + rng.normal(0.0, jitter_ms / 1000.0, n))
    result = check_clock(ts, nominal_hz=100.0)
    assert result.verdict == "pass"
    assert abs(result.rate_hz / 100.0 - 1.0) < 0.001


def test_duplicates_are_dropped_and_still_pass():
    n = 30 * 100
    ts = measured_timestamps(n, PPM_FAST_100HZ, resolution_s=0.001)
    x = np.arange(n, dtype=float)
    ts2, _ = duplicate_samples(ts, x, fraction=0.05, seed=5)
    result = check_clock(ts2, nominal_hz=100.0)
    assert result.duplicates == int(0.05 * n)
    assert result.verdict == "pass"


def test_counted_timestamps_are_unproven():
    ts = counted_timestamps(3000, 100.0)
    assert check_clock(ts, nominal_hz=100.0).verdict == "unproven"


def test_negative_delta_is_split_and_counted():
    first = counted_timestamps(100, 100.0)
    second = counted_timestamps(100, 100.0, t0=0.2)
    ts = np.concatenate([first, second])
    segments, duplicates, negatives, gaps = clean_segments(ts)
    assert negatives == 1
    assert duplicates == 0
    assert len(segments) == 2


def test_clean_segments_does_not_mutate_input():
    ts = counted_timestamps(50, 100.0)
    before = ts.copy()
    clean_segments(ts)
    np.testing.assert_array_equal(ts, before)


def test_block_drift_detected_for_ramp_100_to_101hz():
    duration = 1200.0
    k = np.arange(int(100 * duration + duration / 2), dtype=float)
    tau = -100.0 * duration + np.sqrt(10000.0 * duration**2 + 2.0 * duration * k)
    rates = block_rates(tau, block_s=300.0)
    assert len(rates) == 4
    assert is_drifting(rates, tol=0.005)


def test_stable_clock_is_not_drifting():
    ts = measured_timestamps(30 * 100 * 3, 100.0, resolution_s=0.001)
    rates = block_rates(ts, block_s=30.0)
    assert not is_drifting(rates, tol=0.005)


def test_second_clock_rate_uses_counter_over_host_time():
    counter = np.array([0, 1000, 2000])
    host = np.array([0.0, 5.0, 10.0])
    assert second_clock_rate(counter, host) == 200.0
