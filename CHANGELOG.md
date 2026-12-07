# Changelog

## 0.2.1 - 2026-12-07

### Changed

- Polarity: the default `down` is now `1 / up` (1/1.3, about 0.77), so a flipped
  signal gives the exact mirror of an upright one. Ratios in (0.7692, 0.77) now
  read `flag` instead of `flipped`. On the 3 Hz low-pass validation set, flipped
  flags went from 15 to 16; all other validation counts are unchanged.
- Clock: a delta between 1.5x and 3x the segment median that sits within 0.25
  of an integer multiple m counts as `m - 1` lost samples. Such a delta is not
  counted if a neighbour is shorter than 0.75x the median (a late sample, not a
  loss). Fills run per segment only when that segment's jitter is below 0.1,
  and only when at most 5% of all deltas in the record are candidates. Other deltas in the 1.5x to 3x band stay in
  the segment without fill. Deltas above 3x the median still split the segment.
  `ClockResult` reports `filled`, `jitter`, `fill_skipped` and
  `fill_skip_reason`. When fills are skipped, the rate reads low by about the
  loss share.
- Clock: identical deltas that contradict the label now return `use_measured`
  (were `unproven`). Identical deltas that agree with the label stay `unproven`.
- `retest_diff_sd` docstring: `sd` is the total SD of one reading across people.

### Added

- Validation case 4b: 2% single-sample loss.

### Fixed

- Clock: 2% single-sample loss read about 2% low and returned `use_measured`.

## 0.2.0 - 2026-12-06

### Added

- `ideal_gain(icc)` and `retest_diff_sd(sd, icc)` in `pipecheck.repeat`, with
  tests and a simulation check against `gain_vs_constant`.
- Exact-clock tests: an exact 125 Hz clock at 1 ms reads `unproven`; the same
  clock 20 ppm fast reads `pass`.
- Validation scripts in `validation/` (not part of the package): `fetch_data.sh`
  downloads BIDMC and BUT PPG from PhysioNet, `prepare_data.py` builds the
  `.npz` inputs, and `run_checks.py` writes `results.json` and `results.md`
  with a fixed seed. Clock case 1 now uses a clock 20 ppm fast, so it reads
  as measurable rather than counted.

### Fixed

- `measured_timestamps` floored values just under an integer tick, so an
  exact 125 Hz clock gave 7/8/9 ms deltas. It now gives identical deltas.

## 0.1.0 - 2026-12-05 (initial)

- Polarity check: rise/fall ratio over overlapping two-beat windows, with
  `check_polarity` returning `upright`, `flipped` or `flag`.
- Clock check: sample-rate verdicts (`pass`, `use_measured`, `unproven`) for
  timestamp streams, including duplicate, gap and negative-step detection.
- Repeatability check: ICC(2,1) with a confidence interval and a feature verdict.
- Beat-period estimator: interior autocorrelation peaks only (40 and 200 bpm
  edges excluded), normalised peak >= 0.3, earliest peak within 0.8 of the best
  (sub-harmonic guard), and parabolic refinement clamped to +/-0.5 samples.
  Unusable input (short, flat or noisy) returns NaN; downstream ratios are then
  empty or NaN and `check_polarity` returns `flag`.
- Clock gap threshold raised from 1.5 to 3 times the median interval, so
  timestamp jitter no longer biases the rate (true 100 Hz with 1-3 ms jitter
  now passes within 0.1%).
- Polarity median taken in log space, so a flipped signal gives exactly the
  reciprocal ratio. Autocorrelation uses FFT and runs 20 minutes at 125 Hz in
  under a second.
- `icc_ci` uses `nanpercentile` and raises `ValueError` when more than 5% of
  bootstrap draws are undefined.
- Tests: Shrout & Fleiss (1979) Table 2 ICC pinned to 0.29; half-SD shift pinned
  to 0.889. CI runs on 5 subjects.
- Distribution renamed to `sensor-pipecheck` (import name stays `pipecheck`);
  ruff pinned to 0.17.6 in dev extras; CI adds Python 3.10.
