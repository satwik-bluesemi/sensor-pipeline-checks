"""Synthetic pulse signals and fault injectors for testing the checks.

Every function returns new arrays and never modifies its inputs.
"""

from __future__ import annotations

import numpy as np

# Two split-Gaussian components per beat, in units of the beat period T.
SYSTOLIC = {"amp": 1.0, "mu": 0.15, "sig_left": 0.045, "sig_right": 0.095}
DICROTIC = {"amp": 0.34, "mu": 0.42, "sig_left": 0.055, "sig_right": 0.150}
JITTER_FRACTION = 0.02


def _split_gaussian(t, amp, mu, sig_left, sig_right):
    """Return a Gaussian with a different width on each side of ``mu``."""
    sigma = np.where(t < mu, sig_left, sig_right)
    return amp * np.exp(-((t - mu) ** 2) / (2.0 * sigma**2))


def _beat_shape(phase, period):
    """Return one beat evaluated at ``phase`` seconds after the beat onset."""
    u = phase / period
    return _split_gaussian(u, **SYSTOLIC) + _split_gaussian(u, **DICROTIC)


def _beat_amplitudes(n_beats, seed):
    """Return per-beat gains. Exactly 1.0 unless a seed asks for jitter."""
    if seed is None:
        return np.ones(n_beats)
    rng = np.random.default_rng(seed)
    return 1.0 + JITTER_FRACTION * rng.uniform(-1.0, 1.0, n_beats)


def synthetic_pulse(fs=100.0, bpm=75.0, seconds=30.0, seed=None):
    """Return a PPG-like "blood volume up" pulse train.

    Each beat is a systolic and a dicrotic split Gaussian. The waveform rises
    fast and falls slowly. Pass ``seed`` to add a small (+/-2%) per-beat gain
    jitter; with ``seed=None`` the output is fully deterministic.
    """
    period = 60.0 / bpm
    n = int(round(fs * seconds))
    t = np.arange(n) / fs
    n_beats = int(np.ceil(seconds / period)) + 4
    gains = _beat_amplitudes(n_beats, seed)
    out = np.zeros(n)
    for k in range(-2, n_beats - 2):
        out = out + gains[k + 2] * _beat_shape(t - k * period, period)
    return out


def flip(x):
    """Return ``x`` with its polarity inverted (a new array)."""
    return -np.asarray(x, dtype=float)


def counted_timestamps(n, nominal_hz, t0=0.0):
    """Return ``n`` timestamps spaced exactly ``1 / nominal_hz`` apart."""
    return t0 + np.arange(n, dtype=float) / nominal_hz


def measured_timestamps(
    n, true_hz, resolution_s=0.001, t0=0.0, jitter_s=0.0, seed=None
):
    """Return ``n`` timestamps at ``true_hz``, floored to ``resolution_s``.

    With ``jitter_s`` > 0, each true time first gets uniform noise in
    ``[-jitter_s, +jitter_s]`` (drawn with ``seed``), then the floor is applied.
    """
    true_times = t0 + np.arange(n, dtype=float) / true_hz
    if jitter_s > 0.0:
        rng = np.random.default_rng(seed)
        true_times = true_times + rng.uniform(-jitter_s, jitter_s, n)
    return np.floor(np.round(true_times / resolution_s, 9)) * resolution_s


def _packet_keep_mask(n, fraction, packet_size, rng):
    """Return a boolean mask that drops ``fraction`` of packets at random."""
    n_packets = int(np.ceil(n / packet_size))
    n_drop = int(round(fraction * n_packets))
    dropped = rng.choice(n_packets, size=n_drop, replace=False)
    packet_keep = np.ones(n_packets, dtype=bool)
    packet_keep[dropped] = False
    return np.repeat(packet_keep, packet_size)[:n]


def drop_packets(ts, x, fraction, packet_size=10, seed=None):
    """Drop a random fraction of consecutive-sample packets.

    Returns new ``(timestamps, values)`` arrays with the dropped samples
    removed.
    """
    ts = np.asarray(ts, dtype=float)
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    keep = _packet_keep_mask(len(ts), fraction, packet_size, rng)
    return ts[keep].copy(), x[keep].copy()


def duplicate_samples(ts, x, fraction, seed=None):
    """Repeat a random fraction of samples, as a stuck clock or retry would.

    Returns new ``(timestamps, values)`` arrays. Each repeated sample has the
    same timestamp as the original.
    """
    ts = np.asarray(ts, dtype=float)
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(ts)
    n_dup = int(round(fraction * n))
    counts = np.ones(n, dtype=int)
    counts[rng.choice(n, size=n_dup, replace=False)] += 1
    index = np.repeat(np.arange(n), counts)
    return ts[index].copy(), x[index].copy()
