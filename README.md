# pipecheck

pipecheck is a small Python library with three checks for quiet errors in
sensor pipelines. Each check answers one question about data you already
have: is the signal the right way up, does the clock run at the rate its
label claims, and is a feature repeatable enough to train on? Each check
returns a number and a plain verdict, and each has tests that prove it on
synthetic signals with known answers.

| Check | Rule | Verdict |
|---|---|---|
| Polarity | rise ÷ fall > 1.3 | upright |
| Polarity | rise ÷ fall < 1/1.3 ≈ 0.77 | flipped |
| Polarity | otherwise | flag |
| Clock | pooled (Σ(nᵢ−1) + filled) ÷ Σspanᵢ over gap-split segments within 0.5% of spec | pass |
| Clock | otherwise | use_measured |
| Clock | every interval identical and matches the label | unproven |
| Clock | every interval identical and contradicts the label | use_measured |
| Repeat | ICC(2,1) ≥ 0.75 | train |
| Repeat | ICC(2,1) < 0.5 | fix |
| Repeat | otherwise | average |

Thresholds are starting points; tune on your own data.

## Install

```bash
pip install git+https://github.com/satwik-bluesemi/sensor-pipeline-checks@v0.2.1
```

For development:

```bash
pip install -e ".[dev]"
pytest --cov=pipecheck
```

## Reproduce the numbers

The validation numbers come from public PhysioNet data. The scripts in
`validation/` fetch it, prepare it and rerun the checks. See
[validation/README.md](validation/README.md) for the steps, seed, dataset
credits and expected results.

## Polarity

```python
from pipecheck.polarity import check_polarity
from pipecheck.synthetic import flip, synthetic_pulse

fs = 100.0
x = synthetic_pulse(fs=fs, bpm=75.0, seconds=30.0)  # stand-in for your PPG

result = check_polarity(x, fs)
print(result.ratio, result.verdict)  # about 1.58, upright
flipped = check_polarity(flip(x), fs)
print(flipped.ratio, flipped.verdict)  # about 0.63, flipped
```

## Clock

```python
from pipecheck.clock import check_clock
from pipecheck.synthetic import measured_timestamps

# Stand-in for your timestamps: a device labelled 100 Hz that runs at 96 Hz.
ts = measured_timestamps(30 * 96, true_hz=96.0, resolution_s=0.001)
result = check_clock(ts, nominal_hz=100.0)

print(result.verdict)  # use_measured
print(result.rate_hz)  # about 96.0
print(result.duplicates, result.negatives, result.gaps)
```

## Repeat

```python
import numpy as np
from pipecheck.repeat import check_feature, icc_2_1, readings_needed

rng = np.random.default_rng(0)
subject = rng.normal(size=100)  # stand-in for true values
readings = np.column_stack(
    [subject + rng.normal(0, 0.5, 100), subject + rng.normal(0, 0.5, 100)]
)

icc = icc_2_1(readings)  # one row per subject
print(icc, check_feature(icc))  # about 0.8, train
print(readings_needed(icc))  # readings per subject for 0.75
```

`ideal_gain(icc)` is the best RMSE cut a linear model can give from one
reading, versus a constant guess. `retest_diff_sd(sd, icc)` is the SD of
the difference between two readings of one person.

## Notes

- Polarity uses a zero-phase 0.5 Hz to `high_hz` (default 8 Hz) band-pass
  and measures slopes in windows two beats long, starting every beat. The
  result does not depend on where the recording starts, and a flipped
  signal gives exactly the reciprocal ratio. At 75 bpm a clean upright
  pulse gives about 1.58 and a clean flipped pulse about 0.63, so the
  flipped pulse sits about 0.14 below the 1/1.3 ≈ 0.77 line. Check it on your own
  data.
- Clock results depend on timestamp resolution. A counted clock (identical
  intervals) cannot be checked for rate, so it returns `unproven`. Identical
  intervals that contradict the label return `use_measured`.
- Clock fills single-sample loss only when the stamps are clean (jitter under
  10% of the period, checked per segment) and losses are rare (at most 5% of
  all deltas in the record). Jitter is the median absolute deviation of the short deltas,
  divided by the median interval. A late sample (a long delta next to a short
  one) is not counted as a loss. Otherwise the rate reads low by about the
  loss share, and the result says so: `fill_skipped` is True and
  `fill_skip_reason` is `high_jitter` or `too_many_candidates`.
- Repeatability uses ICC(2,1) with absolute agreement. Use `icc_ci` for a
  bootstrap confidence interval.

Author: Satwik Bheemavarapu. MIT licence, see LICENSE.
