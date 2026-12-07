"""Clock check: does the sample clock run at the rate its label claims?

Timestamps are cleaned first. Duplicate timestamps are dropped, negative
steps (wrap or reorder) split the record, and large steps (gaps) split it
too. Each remaining segment contributes its own intervals, so packet loss
does not bias the rate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

GAP_FACTOR = 3.0
FILL_FACTOR = 1.5
FILL_NEAR_INTEGER = 0.25
FILL_MAX_JITTER = 0.1
IDENTICAL_REL_TOL = 1e-9


class Segmentation(NamedTuple):
    """Cleaned index segments plus what was removed, split or filled.

    Filling is gated on timestamp jitter (see :func:`clean_segments`).

    - ``filled``: lost samples inferred inside kept segments (0 if gated off).
    - ``jitter``: median over segments of the jitter, as a fraction of the
      segment's median interval (NaN if no segment has two samples).
    - ``fill_skipped``: True when jitter blocked a fill that candidates asked for.
    """

    segments: list
    duplicates: int
    negatives: int
    gaps: int
    filled: int
    jitter: float
    fill_skipped: bool


@dataclass(frozen=True)
class ClockResult:
    """Outcome of :func:`check_clock`.

    ``fill_skipped_high_jitter`` is True when jitter (``jitter`` >= 0.1 of the
    interval) blocked filling lost samples. Then the rate is not corrected for
    single-sample loss and reads low by about the loss fraction.
    """

    rate_hz: float
    rel_error: float
    verdict: str
    duplicates: int
    negatives: int
    gaps: int
    filled: int
    jitter: float
    fill_skipped_high_jitter: bool


def _drop_duplicates(ts):
    """Return (kept indices, number of zero deltas removed)."""
    deltas = np.diff(ts)
    keep = np.concatenate(([True], deltas != 0.0))
    return np.flatnonzero(keep), int(np.sum(deltas == 0.0))


def _median_interval(positive_deltas):
    """Return the median positive delta (NaN if there are none)."""
    if positive_deltas.size == 0:
        return float("nan")
    return float(np.median(positive_deltas))


def _segment_fill(deltas):
    """Return (jitter, n_candidates, lost) for one segment's positive deltas.

    ``P`` is the segment median delta. Jitter is the median absolute deviation
    of the deltas below FILL_FACTOR x P, divided by P. A candidate is a delta at
    least FILL_FACTOR x P whose ratio to P is within FILL_NEAR_INTEGER of an
    integer m; it implies m - 1 lost samples.
    """
    period = float(np.median(deltas))
    below = deltas[deltas < FILL_FACTOR * period]
    jitter = float(np.median(np.abs(below - np.median(below))) / period)
    ratio = deltas / period
    multiple = np.round(ratio)
    near = (ratio >= FILL_FACTOR) & (np.abs(ratio - multiple) < FILL_NEAR_INTEGER)
    return jitter, int(np.sum(near)), int(np.sum(multiple[near] - 1))


def _fill_summary(ts, segments):
    """Return (median jitter, candidates, lost) summed over segments of 2+ samples."""
    jitters, candidates, lost = [], 0, 0
    for s in segments:
        if len(s) < 2:
            continue
        j, n_cand, n_lost = _segment_fill(np.diff(ts[s]))
        jitters.append(j)
        candidates += n_cand
        lost += n_lost
    jitter = float(np.median(jitters)) if jitters else float("nan")
    return jitter, candidates, lost


def clean_segments(ts):
    """Split timestamps into clean index segments.

    Duplicates are dropped. Negative deltas split the record, and deltas above
    GAP_FACTOR x the median interval split it too. Deltas between FILL_FACTOR and
    GAP_FACTOR x the median stay in the segment. If they sit near an integer
    multiple of the segment median, they count as lost samples. Filling runs
    only when jitter is below FILL_MAX_JITTER. Otherwise nothing is filled, and
    ``fill_skipped`` is set when candidates were present.
    """
    ts = np.asarray(ts, dtype=float)
    if ts.size == 0:
        return Segmentation([], 0, 0, 0, 0, float("nan"), False)
    idx, duplicates = _drop_duplicates(ts)
    deltas = np.diff(ts[idx])
    median = _median_interval(deltas[deltas > 0])
    threshold = GAP_FACTOR * median if np.isfinite(median) else np.inf
    negatives = int(np.sum(deltas < 0))
    gaps = int(np.sum(deltas > threshold))
    breaks = np.flatnonzero((deltas < 0) | (deltas > threshold)) + 1
    segments = np.split(idx, breaks)
    jitter, candidates, lost = _fill_summary(ts, segments)
    fill_ok = bool(np.isfinite(jitter) and jitter < FILL_MAX_JITTER)
    return Segmentation(
        segments,
        duplicates,
        negatives,
        gaps,
        lost if fill_ok else 0,
        jitter,
        bool(candidates > 0 and not fill_ok),
    )


def pooled_rate(ts):
    """Return (sum(n_i - 1) + filled) / sum(span_i) over segments with n_i >= 2.

    Filled samples are the lost samples inferred inside kept segments, so each
    one adds an interval. Spans are measured from timestamps, so no loss is
    assumed to be time-shifted.
    """
    ts = np.asarray(ts, dtype=float)
    seg = clean_segments(ts)
    usable = [s for s in seg.segments if len(s) >= 2]
    intervals = sum(len(s) - 1 for s in usable) + seg.filled
    span = sum(ts[s[-1]] - ts[s[0]] for s in usable)
    if span <= 0.0:
        return float("nan")
    return float(intervals / span)


def _positive_deltas(ts, segments):
    """Return all within-segment deltas (gaps and negatives already removed)."""
    parts = [np.diff(ts[s]) for s in segments if len(s) >= 2]
    return np.concatenate(parts) if parts else np.empty(0)


def _all_identical(deltas):
    """True when every delta is the same (a counted, unmeasured clock)."""
    if deltas.size == 0:
        return False
    return bool(np.std(deltas) <= IDENTICAL_REL_TOL * abs(np.mean(deltas)))


def _verdict(rate, rel_error, identical, tol):
    """Return 'unproven', 'pass' or 'use_measured'.

    Identical intervals cannot show the rate, so they are 'unproven' when they
    agree with the label. Identical intervals that contradict the label prove a
    mismatch, so they are 'use_measured'.
    """
    if not np.isfinite(rate):
        return "unproven"
    if abs(rel_error) <= tol:
        return "unproven" if identical else "pass"
    return "use_measured"


def check_clock(ts, nominal_hz, tol=0.005):
    """Return a :class:`ClockResult` comparing the measured rate to ``nominal_hz``."""
    ts = np.asarray(ts, dtype=float)
    seg = clean_segments(ts)
    rate = pooled_rate(ts)
    rel_error = rate / nominal_hz - 1.0
    identical = _all_identical(_positive_deltas(ts, seg.segments))
    return ClockResult(
        rate_hz=rate,
        rel_error=rel_error,
        verdict=_verdict(rate, rel_error, identical, tol),
        duplicates=seg.duplicates,
        negatives=seg.negatives,
        gaps=seg.gaps,
        filled=seg.filled,
        jitter=seg.jitter,
        fill_skipped_high_jitter=seg.fill_skipped,
    )


def second_clock_rate(sample_counter, host_monotonic_s):
    """Return the sample-counter rate measured against the host's monotonic clock."""
    counter = np.asarray(sample_counter, dtype=float)
    host = np.asarray(host_monotonic_s, dtype=float)
    return float((counter[-1] - counter[0]) / (host[-1] - host[0]))


def block_rates(ts, block_s=300.0):
    """Return the pooled rate of each fixed-length time block (NaN blocks dropped)."""
    ts = np.asarray(ts, dtype=float)
    block_ids = np.floor((ts - ts[0]) / block_s).astype(int)
    rates = [pooled_rate(ts[block_ids == b]) for b in np.unique(block_ids)]
    values = np.asarray(rates, dtype=float)
    return values[np.isfinite(values)]


def is_drifting(rates, tol=0.005):
    """True when the spread of block rates exceeds ``tol`` of their median."""
    values = np.asarray(rates, dtype=float)
    values = values[np.isfinite(values)]
    if values.size < 2:
        return False
    spread = float(np.max(values) - np.min(values))
    return spread / float(np.median(values)) > tol
