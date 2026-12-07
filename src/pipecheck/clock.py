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
FILL_NEIGHBOUR_SHORT = 0.75
FILL_MAX_CANDIDATE_SHARE = 0.05
FILL_SKIP_HIGH_JITTER = "high_jitter"
FILL_SKIP_TOO_MANY = "too_many_candidates"
IDENTICAL_REL_TOL = 1e-9


class Segmentation(NamedTuple):
    """Cleaned index segments plus what was removed, split or filled.

    - ``filled``: lost samples inferred inside kept segments (0 if gated off).
    - ``jitter``: median over segments of the jitter, as a fraction of the
      segment's median interval (NaN if no segment has two samples).
    - ``fill_skip_reason``: "" when no fill was skipped, else
      ``FILL_SKIP_HIGH_JITTER`` or ``FILL_SKIP_TOO_MANY`` (see
      :func:`clean_segments`).
    """

    segments: list
    duplicates: int
    negatives: int
    gaps: int
    filled: int
    jitter: float
    fill_skip_reason: str


class _FillStats(NamedTuple):
    """Fill evidence for one segment."""

    jitter: float
    candidates: int
    lost: int
    too_many: bool


@dataclass(frozen=True)
class ClockResult:
    """Outcome of :func:`check_clock`.

    When ``fill_skipped`` is True, lost samples were not filled and the rate
    reads low by about the share of lost samples. ``fill_skip_reason`` says why:
    ``"high_jitter"`` (jitter >= 0.1 of the interval) or
    ``"too_many_candidates"`` (more than 5% of a segment's deltas looked lost).
    """

    rate_hz: float
    rel_error: float
    verdict: str
    duplicates: int
    negatives: int
    gaps: int
    filled: int
    jitter: float
    fill_skipped: bool
    fill_skip_reason: str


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


def _candidate_mask(deltas, period):
    """Return (mask, multiple) for deltas that look like lost samples.

    A candidate is at least FILL_FACTOR x period, within FILL_NEAR_INTEGER of an
    integer multiple m, and not next to a short delta (below
    FILL_NEIGHBOUR_SHORT x period). A late sample makes a long delta followed by
    a short one, so it is not a candidate. A real loss has normal neighbours.
    """
    ratio = deltas / period
    multiple = np.round(ratio)
    near = (ratio >= FILL_FACTOR) & (np.abs(ratio - multiple) < FILL_NEAR_INTEGER)
    short = deltas < FILL_NEIGHBOUR_SHORT * period
    before = np.concatenate(([False], short[:-1]))
    after = np.concatenate((short[1:], [False]))
    return near & ~(before | after), multiple


def _segment_fill(deltas):
    """Return the :class:`_FillStats` for one segment's positive deltas.

    ``period`` is the segment median delta. Jitter is the median absolute
    deviation of the deltas below FILL_FACTOR x period, divided by the period.
    If candidates are more than FILL_MAX_CANDIDATE_SHARE of the deltas, the
    segment is too noisy to fill, so its candidates are skipped.
    """
    period = float(np.median(deltas))
    below = deltas[deltas < FILL_FACTOR * period]
    jitter = float(np.median(np.abs(below - np.median(below))) / period)
    candidate, multiple = _candidate_mask(deltas, period)
    count = int(np.sum(candidate))
    too_many = count > FILL_MAX_CANDIDATE_SHARE * deltas.size
    lost = int(np.sum(multiple[candidate] - 1))
    return _FillStats(jitter, count, lost, too_many)


def _fill_summary(ts, segments):
    """Combine per-segment fill evidence over segments of 2+ samples.

    Returns (median jitter, total candidates, lost from segments that may fill,
    whether any segment was too busy to fill).
    """
    rows = [_segment_fill(np.diff(ts[s])) for s in segments if len(s) >= 2]
    if not rows:
        return float("nan"), 0, 0, False
    jitter = float(np.median([r.jitter for r in rows]))
    candidates = sum(r.candidates for r in rows)
    lost = sum(r.lost for r in rows if not r.too_many)
    too_many = any(r.too_many for r in rows)
    return jitter, candidates, lost, too_many


def _skip_reason(candidates, fill_ok, too_many):
    """Return the reason fills were skipped, or "" if none were."""
    if candidates == 0:
        return ""
    if not fill_ok:
        return FILL_SKIP_HIGH_JITTER
    return FILL_SKIP_TOO_MANY if too_many else ""


def clean_segments(ts):
    """Split timestamps into clean index segments.

    Duplicates are dropped. Negative deltas split the record, and deltas above
    GAP_FACTOR x the median interval split it too. Deltas between FILL_FACTOR
    and GAP_FACTOR x the median stay in the segment. A delta at least
    FILL_FACTOR x the segment median, within FILL_NEAR_INTEGER of an integer m,
    counts as m - 1 lost samples. Such a delta is not counted if a neighbour
    is short (see :func:`_candidate_mask`).

    Filling is gated twice:

    - Global: only when jitter is below FILL_MAX_JITTER (clean stamps).
    - Per segment: a segment whose candidates exceed FILL_MAX_CANDIDATE_SHARE
      of its deltas is not filled. Losses are assumed to be rare.

    ``fill_skip_reason`` is "high_jitter" if the global gate blocked a candidate,
    else "too_many_candidates" if a segment was too busy, else "".
    """
    ts = np.asarray(ts, dtype=float)
    if ts.size == 0:
        return Segmentation([], 0, 0, 0, 0, float("nan"), "")
    idx, duplicates = _drop_duplicates(ts)
    deltas = np.diff(ts[idx])
    median = _median_interval(deltas[deltas > 0])
    threshold = GAP_FACTOR * median if np.isfinite(median) else np.inf
    negatives = int(np.sum(deltas < 0))
    gaps = int(np.sum(deltas > threshold))
    breaks = np.flatnonzero((deltas < 0) | (deltas > threshold)) + 1
    segments = np.split(idx, breaks)
    jitter, candidates, lost, too_many = _fill_summary(ts, segments)
    fill_ok = bool(np.isfinite(jitter) and jitter < FILL_MAX_JITTER)
    return Segmentation(
        segments,
        duplicates,
        negatives,
        gaps,
        lost if fill_ok else 0,
        jitter,
        _skip_reason(candidates, fill_ok, too_many),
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
        fill_skipped=bool(seg.fill_skip_reason),
        fill_skip_reason=seg.fill_skip_reason,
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
