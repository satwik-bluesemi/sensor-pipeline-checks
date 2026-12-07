"""Polarity check: is a pulse signal upright (blood volume up) or flipped?

An upright pulse rises fast and falls slowly, so its steepest rise is steeper
than its steepest fall. The ratio of the two slopes becomes its reciprocal when
the signal is inverted.

The ratio is measured in windows of two beat periods that overlap by one
period. Every beat then lies fully inside at least one window, so the result
does not depend on where the recording starts.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, correlate, sosfiltfilt

BAND_LOW_HZ = 0.5
DEFAULT_HIGH_HZ = 8.0
MAX_NYQUIST_FRACTION = 0.45
HR_BPM_RANGE = (40.0, 200.0)
SLOPE_SMOOTH_S = 0.02
MIN_SLOPE_SMOOTH_SAMPLES = 3
MIN_PTP = 1e-9
MIN_FS = BAND_LOW_HZ / MAX_NYQUIST_FRACTION
MIN_ACF_PEAK = 0.3
MIN_PERIOD_S = 60.0 / HR_BPM_RANGE[1]
MAX_PERIOD_S = 60.0 / HR_BPM_RANGE[0]
SUBHARMONIC_FRACTION = 0.8
REFINE_CLAMP_SAMPLES = 0.5
FILTER_PAD_SAMPLES = 15  # sosfiltfilt default padding for the 2-section band-pass


@dataclass(frozen=True)
class PolarityResult:
    """Outcome of :func:`check_polarity`."""

    ratio: float
    verdict: str


def _effective_high_hz(fs, high_hz):
    """Clamp the upper band edge to 0.45 x fs and check the band is valid."""
    if fs < MIN_FS:
        raise ValueError(f"fs must be at least {MIN_FS:.3f} Hz, got {fs}")
    high = min(float(high_hz), MAX_NYQUIST_FRACTION * fs)
    if high <= BAND_LOW_HZ:
        raise ValueError(f"high_hz must exceed {BAND_LOW_HZ} Hz, got {high_hz}")
    return high


def _bandpass(x, fs, high_hz=DEFAULT_HIGH_HZ):
    """Zero-phase Butterworth band-pass (order 2). Returns a new array."""
    high = _effective_high_hz(fs, high_hz)
    sos = butter(2, [BAND_LOW_HZ, high], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, np.asarray(x, dtype=float))


def _too_short(n, fs):
    """True when ``n`` samples cannot hold a 200 bpm lag range or filter padding."""
    return n < max(_lag_range(fs)[1] + 2, FILTER_PAD_SAMPLES + 1)


def _lag_range(fs):
    """Return the (min, max) autocorrelation lags, in samples, for the bpm range.

    The bpm edges are fractional lags, so they are widened by one sample on each
    side. That keeps a peak that rounds onto an edge interior, where it is
    detected. The bpm range is enforced after refinement.
    """
    lag_min = max(1, int(np.floor(fs * 60.0 / HR_BPM_RANGE[1])) - 1)
    lag_max = int(np.ceil(fs * 60.0 / HR_BPM_RANGE[0])) + 1
    return lag_min, lag_max


def _interior_maxima(acf, lag_min, lag_max):
    """Lags strictly inside (lag_min, lag_max) that are local maxima of ``acf``."""
    lags = np.arange(lag_min + 1, lag_max)
    mask = (acf[lags] > acf[lags - 1]) & (acf[lags] >= acf[lags + 1])
    return lags[mask]


def _autocorr_period(y, fs):
    """Return the beat period in seconds, or NaN if no usable peak exists.

    Only interior peaks are used (the search edges are never returned). If an
    edge is the strongest periodicity, the result is NaN. Among the interior
    peaks whose normalised value reaches 0.8 x the highest one, the earliest is
    taken, which avoids locking onto a 2x sub-harmonic.
    """
    lag_min, lag_max = _lag_range(fs)
    if len(y) < lag_max + 2:
        return float("nan")
    full = correlate(y, y, mode="full", method="fft")
    acf = full[len(y) - 1 : len(y) - 1 + lag_max + 2]  # lags 0..lag_max+1
    if not acf[0] > 0.0:
        return float("nan")
    norm = acf / acf[0]
    peaks = _interior_maxima(norm, lag_min, lag_max)
    if peaks.size == 0:
        return float("nan")
    values = norm[peaks]
    best = float(values.max())
    if best < MIN_ACF_PEAK:
        return float("nan")
    if float(norm[[lag_min, lag_max]].max()) >= best:
        # The strongest periodicity sits on a search edge, so no interior peak
        # is trustworthy. Returning one would give a sub-harmonic.
        return float("nan")
    earliest = int(peaks[values >= SUBHARMONIC_FRACTION * best].min())
    period = _refine_peak(norm, earliest) / fs
    if not MIN_PERIOD_S <= period <= MAX_PERIOD_S:
        return float("nan")
    return period


def _refine_peak(acf, lag):
    """Parabolic interpolation around an integer peak, offset clamped to +/-0.5.

    Refinement needs both neighbours; without them the integer lag is returned.
    """
    if lag < 1 or lag + 1 >= len(acf):
        return float(lag)
    left, mid, right = acf[lag - 1], acf[lag], acf[lag + 1]
    denom = left - 2.0 * mid + right
    if denom == 0.0:
        return float(lag)
    offset = 0.5 * (left - right) / denom
    return lag + float(np.clip(offset, -REFINE_CLAMP_SAMPLES, REFINE_CLAMP_SAMPLES))


def estimate_period(x, fs, high_hz=DEFAULT_HIGH_HZ):
    """Estimate the beat period in seconds (40-200 bpm search range).

    Returns NaN when the signal is too short or has no usable periodicity.
    """
    if _too_short(len(x), fs):
        return float("nan")
    return _autocorr_period(_bandpass(x, fs, high_hz), fs)


def _smoothed_slope(y, fs):
    """First difference of ``y``, aligned to ``y``, with a ~20 ms moving average."""
    n_smooth = max(MIN_SLOPE_SMOOTH_SAMPLES, int(round(SLOPE_SMOOTH_S * fs)))
    if n_smooth % 2 == 0:
        n_smooth += 1
    d = np.diff(y, prepend=y[0])
    return np.convolve(d, np.ones(n_smooth) / n_smooth, mode="same")


def _window_ratio(d_win, y_win):
    """Return max(d) / |min(d)| for one window, or NaN if it is unusable."""
    if np.ptp(y_win) < MIN_PTP:
        return np.nan
    rise = d_win.max()
    fall = d_win.min()
    if rise <= 0.0 or fall >= 0.0:
        return np.nan
    return rise / abs(fall)


def beat_slope_ratios(x, fs, high_hz=DEFAULT_HIGH_HZ):
    """Return one rise/fall slope ratio per overlapping two-beat window.

    Windows are 2T long and start every T samples, where T is the estimated
    beat period. Unusable windows are dropped.
    """
    if _too_short(len(x), fs):
        return np.empty(0)
    y = _bandpass(x, fs, high_hz)
    period = _autocorr_period(y, fs)
    if not np.isfinite(period):
        return np.empty(0)
    window_len = max(4, int(round(2.0 * period * fs)))
    hop = max(1, int(round(period * fs)))
    if window_len > len(y):
        return np.empty(0)
    d = _smoothed_slope(y, fs)
    ratios = [
        _window_ratio(d[s : s + window_len], y[s : s + window_len])
        for s in range(0, len(y) - window_len + 1, hop)
    ]
    values = np.asarray(ratios, dtype=float)
    return values[np.isfinite(values)]


def polarity_ratio(x, fs, high_hz=DEFAULT_HIGH_HZ):
    """Return the median rise/fall ratio over all beat windows (NaN if none).

    The median is taken in log space, so inverting the signal gives exactly the
    reciprocal of the ratio.
    """
    ratios = beat_slope_ratios(x, fs, high_hz)
    if ratios.size == 0:
        return float("nan")
    if np.any(ratios <= 0.0):
        raise ValueError("window ratios must be positive to take a log median")
    return float(np.exp(np.median(np.log(ratios))))


def _verdict(ratio, up, down):
    """Map a ratio to 'upright', 'flipped' or 'flag'. NaN is always 'flag'."""
    if ratio > up:
        return "upright"
    if ratio < down:
        return "flipped"
    return "flag"


def check_polarity(x, fs, up=1.3, down=None, high_hz=DEFAULT_HIGH_HZ):
    """Return a :class:`PolarityResult` for the signal ``x`` sampled at ``fs``.

    ``down`` defaults to ``1 / up`` (1/1.3, about 0.77), so a flipped signal
    gives exactly the mirror-image verdict of an upright one.
    """
    if down is None:
        down = 1.0 / up
    ratio = polarity_ratio(x, fs, high_hz)
    return PolarityResult(ratio=ratio, verdict=_verdict(ratio, up, down))
