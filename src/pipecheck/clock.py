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
IDENTICAL_REL_TOL = 1e-9


class Segmentation(NamedTuple):
    """Cleaned index segments plus the counts of what was removed or split."""

    segments: list
    duplicates: int
    negatives: int
    gaps: int


@dataclass(frozen=True)
class ClockResult:
    """Outcome of :func:`check_clock`."""

    rate_hz: float
    rel_error: float
    verdict: str
    duplicates: int
    negatives: int
    gaps: int


def _drop_duplicates(ts):
    """Return (kept indices, number of zero deltas removed)."""
    deltas = np.diff(ts)
    keep = np.concatenate(([True], deltas != 0.0))
    return np.flatnonzero(keep), int(np.sum(deltas == 0.0))


def _gap_threshold(positive_deltas):
    """Return GAP_FACTOR times the median positive delta (inf if none)."""
    if positive_deltas.size == 0:
        return np.inf
    return GAP_FACTOR * float(np.median(positive_deltas))


def clean_segments(ts):
    """Split timestamps into clean index segments.

    Returns a :class:`Segmentation` of ``(segments, duplicates, negatives,
    gaps)``. Each segment is an array of indices into the original ``ts``.
    """
    ts = np.asarray(ts, dtype=float)
    if ts.size == 0:
        return Segmentation([], 0, 0, 0)
    idx, duplicates = _drop_duplicates(ts)
    deltas = np.diff(ts[idx])
    threshold = _gap_threshold(deltas[deltas > 0])
    negatives = int(np.sum(deltas < 0))
    gaps = int(np.sum(deltas > threshold))
    breaks = np.flatnonzero((deltas < 0) | (deltas > threshold)) + 1
    return Segmentation(np.split(idx, breaks), duplicates, negatives, gaps)


def pooled_rate(ts):
    """Return sum(n_i - 1) / sum(last_i - first_i) over segments with n_i >= 2."""
    ts = np.asarray(ts, dtype=float)
    usable = [s for s in clean_segments(ts).segments if len(s) >= 2]
    intervals = sum(len(s) - 1 for s in usable)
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
    """Pick the verdict in priority order: unproven, pass, use_measured."""
    if identical or not np.isfinite(rate):
        return "unproven"
    if abs(rel_error) <= tol:
        return "pass"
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
