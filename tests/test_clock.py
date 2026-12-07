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
    seg = clean_segments(ts)
    assert seg.negatives == 1
    assert seg.duplicates == 0
    assert len(seg.segments) == 2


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


# --- v0.2.1: single-sample loss fills, identical deltas vs the label ----------

FS125_TRUE = 125.0 * (1 + 20e-6)


def test_125hz_with_2pct_single_sample_loss_passes_and_fills():
    n = 30 * 125
    ts = measured_timestamps(n, FS125_TRUE, resolution_s=0.001)
    x = np.arange(n, dtype=float)
    ts2, _ = drop_packets(ts, x, fraction=0.02, packet_size=1, seed=3)
    dropped = n - len(ts2)
    result = check_clock(ts2, nominal_hz=125.0)
    assert result.verdict == "pass"
    assert abs(result.rate_hz / FS125_TRUE - 1.0) < 0.001
    assert result.filled >= 0.95 * dropped


def test_125hz_with_10_sample_packet_loss_still_passes():
    n = 30 * 125
    ts = measured_timestamps(n, FS125_TRUE, resolution_s=0.001)
    x = np.arange(n, dtype=float)
    ts2, _ = drop_packets(ts, x, fraction=0.02, packet_size=10, seed=4)
    result = check_clock(ts2, nominal_hz=125.0)
    assert result.verdict == "pass"
    assert abs(result.rate_hz / FS125_TRUE - 1.0) < 0.001


def test_125hz_with_half_ms_uniform_jitter_passes_within_0p1pct():
    n = 30 * 125
    ts = measured_timestamps(n, FS125_TRUE, resolution_s=0.001, jitter_s=0.0005, seed=9)
    result = check_clock(ts, nominal_hz=125.0)
    assert result.verdict == "pass"
    assert abs(result.rate_hz / FS125_TRUE - 1.0) < 0.001


def test_single_lost_sample_adds_one_filled_and_keeps_segment():
    ts = np.delete(np.arange(100, dtype=float) / 100.0, 50)
    seg = clean_segments(ts)
    assert seg.filled == 1
    assert seg.gaps == 0
    assert len(seg.segments) == 1


def test_gap_above_gap_factor_still_splits_and_fills_nothing():
    ts = np.delete(np.arange(200, dtype=float) / 100.0, np.arange(100, 104))
    seg = clean_segments(ts)
    assert seg.gaps == 1
    assert seg.filled == 0
    assert len(seg.segments) == 2


def test_identical_deltas_that_contradict_label_are_use_measured():
    ts = np.arange(3000, dtype=float) * 0.008  # identical 8 ms = 125 Hz
    result = check_clock(ts, nominal_hz=100.0)
    assert result.verdict == "use_measured"
    assert abs(result.rate_hz - 125.0) < 1e-6


def test_identical_deltas_that_agree_with_label_stay_unproven():
    ts = counted_timestamps(3000, 125.0)
    assert check_clock(ts, nominal_hz=125.0).verdict == "unproven"


# --- v0.2.1 (revised): jitter-gated fill -------------------------------------


def test_96hz_with_2pct_single_loss_reads_96_not_100():
    n = 30 * 96
    ts = measured_timestamps(n, 96.0, resolution_s=0.001)
    x = np.arange(n, dtype=float)
    ts2, _ = drop_packets(ts, x, fraction=0.02, packet_size=1, seed=6)
    result = check_clock(ts2, nominal_hz=100.0)
    assert result.verdict == "use_measured"
    assert abs(result.rate_hz - 96.0) <= 0.05


def test_clean_stamps_report_zero_jitter_and_no_skip_flag():
    ts = measured_timestamps(30 * 125, FS125_TRUE, resolution_s=0.001)
    x = np.arange(len(ts), dtype=float)
    ts2, _ = drop_packets(ts, x, fraction=0.02, packet_size=1, seed=3)
    result = check_clock(ts2, nominal_hz=125.0)
    assert result.jitter < 0.1
    assert result.filled > 0
    assert result.fill_skipped is False


def test_noisy_stamps_skip_fill_and_flag_it():
    n = 30 * 100
    rng = np.random.default_rng(20)
    ts = np.sort(np.arange(n) / 100.0 + rng.normal(0.0, 0.002, n))
    x = np.arange(n, dtype=float)
    ts2, _ = drop_packets(ts, x, fraction=0.02, packet_size=1, seed=8)
    result = check_clock(ts2, nominal_hz=100.0)
    assert result.jitter >= 0.1
    assert result.fill_skipped is True
    assert result.fill_skip_reason == "high_jitter"
    assert result.filled == 0


def test_delta_not_near_integer_multiple_is_kept_without_fill():
    ts = np.concatenate([np.arange(50) * 0.01, 0.49 + 0.025 + np.arange(49) * 0.01])
    seg = clean_segments(ts)
    assert seg.filled == 0
    assert seg.gaps == 0
    assert len(seg.segments) == 1


# --- v0.2.1 (review fixes): no fill for short-neighbour or rare-share cases --


def test_800hz_clean_1ms_stamps_pass_near_800():
    ts = measured_timestamps(30 * 800, 800.0, resolution_s=0.001)
    result = check_clock(ts, nominal_hz=800.0)
    assert result.verdict == "pass"
    assert abs(result.rate_hz / 800.0 - 1.0) < 0.001


def test_90hz_with_10ms_stamps_labelled_90_passes():
    ts = measured_timestamps(30 * 90, 90.0, resolution_s=0.010)
    result = check_clock(ts, nominal_hz=90.0)
    assert result.verdict == "pass"
    assert abs(result.rate_hz / 90.0 - 1.0) < 0.001


def test_too_many_candidates_skip_fill_and_say_why():
    ts = measured_timestamps(30 * 90, 90.0, resolution_s=0.010)
    result = check_clock(ts, nominal_hz=90.0)
    assert result.filled == 0
    assert result.fill_skipped is True
    assert result.fill_skip_reason == "too_many_candidates"


def test_1pct_samples_9ms_late_at_100hz_passes_within_0p1pct():
    n = 30 * 100
    ts = measured_timestamps(n, PPM_FAST_100HZ, resolution_s=0.001)
    rng = np.random.default_rng(12)
    late = rng.choice(np.arange(1, n - 1), size=n // 100, replace=False)
    ts = ts.copy()
    ts[late] += 0.009
    result = check_clock(ts, nominal_hz=100.0)
    assert result.verdict == "pass"
    assert abs(result.rate_hz / PPM_FAST_100HZ - 1.0) < 0.001


def test_late_sample_is_not_counted_as_lost():
    ts = np.arange(200, dtype=float) / 100.0
    ts[100] += 0.009
    seg = clean_segments(ts)
    assert seg.filled == 0
    assert seg.fill_skip_reason == ""


def _short_blocks_with_single_losses(n_blocks=200, block=17, gap=4, p=0.3, seed=21):
    """Return (timestamps, n_dropped): 17-sample blocks split by 4-sample gaps.

    Each block loses at most one interior sample, with probability ``p``. The
    overall loss is about 2%, but many segments are short.
    """
    rng = np.random.default_rng(seed)
    keep_index = []
    dropped = 0
    for b in range(n_blocks):
        start = b * (block + gap)
        drop = rng.integers(1, block - 1) if rng.random() < p else -1
        for j in range(block):
            if j == drop:
                dropped += 1
                continue
            keep_index.append(start + j)
    return np.asarray(keep_index, dtype=float) / 100.0, dropped


def test_many_short_segments_with_2pct_single_loss_fill_every_segment():
    ts, dropped = _short_blocks_with_single_losses()
    seg = clean_segments(ts)
    assert len(seg.segments) >= 150
    assert seg.filled == dropped
    assert seg.fill_skip_reason == ""
