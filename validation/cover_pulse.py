"""Reproduce the Part 1 cover values from the synthetic pulse.

Builds one synthetic pulse at 1000 Hz and 75 bpm, then prints its heart rate
and the polarity ratio of the pulse and of its flipped copy (1 - v).
No drawing code. Needs numpy, scipy and pipecheck.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

from pipecheck.polarity import check_polarity

T_PERIOD = 0.8
FS = 1000
T_MAX = 4.0
K_RANGE = range(-4, 9)
SYS = dict(A=1.00, mu=0.15, sl=0.045, sr=0.095)
DIC = dict(A=0.34, mu=0.42, sl=0.055, sr=0.150)
WINDOW = (0.55, 3.05)


def split_gauss(t, mu, sl, sr, amp):
    """Gaussian with width ``sl`` before ``mu`` and ``sr`` after it."""
    d = t - mu
    sigma = np.where(d < 0, sl, sr)
    return amp * np.exp(-0.5 * (d / sigma) ** 2)


def make_waveform():
    """Return (t, v): time in s and the pulse scaled to 0..1."""
    t = np.arange(0.0, T_MAX, 1.0 / FS)
    x = np.zeros_like(t)
    for k in K_RANGE:
        tk = t - k * T_PERIOD
        x += split_gauss(tk, SYS["mu"], SYS["sl"], SYS["sr"], SYS["A"])
        x += split_gauss(tk, DIC["mu"], DIC["sl"], DIC["sr"], DIC["A"])
    v = (x - x.min()) / (x.max() - x.min())
    return t, v


def heart_rate(t, v):
    """Beats per minute from peak spacing inside WINDOW."""
    peaks, _ = find_peaks(v, prominence=0.5, distance=int(0.4 * FS))
    in_win = [p for p in peaks if WINDOW[0] <= t[p] <= WINDOW[1]]
    return 60.0 / np.diff(t[in_win]).mean()


def cover_values():
    """Return heart rate and the two polarity ratios as a dict."""
    t, v = make_waveform()
    return {
        "bpm": float(heart_rate(t, v)),
        "ratio_upright": float(check_polarity(v, FS).ratio),
        "ratio_flipped": float(check_polarity(1.0 - v, FS).ratio),
    }


def main():
    vals = cover_values()
    print(f"heart rate: {vals['bpm']:.2f} bpm")
    print(f"check_polarity(v, 1000).ratio: {vals['ratio_upright']:.3f}")
    print(f"check_polarity(1 - v, 1000).ratio: {vals['ratio_flipped']:.3f}")


if __name__ == "__main__":
    main()
