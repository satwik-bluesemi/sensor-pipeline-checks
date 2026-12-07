# Validation: reproduce the numbers

These scripts rebuild the validation numbers for pipecheck from public
PhysioNet data. They are not part of the package.

Steps, run from the repo root:

1. Fetch the raw data (about 1 GB, needs `curl` and `awk`):

   ```bash
   sh validation/fetch_data.sh
   ```

2. Prepare two `.npz` files (needs `wfdb`):

   ```bash
   pip install wfdb
   python validation/prepare_data.py
   ```

3. Run the checks:

   ```bash
   python validation/run_checks.py
   ```

   This writes `validation/results.json` and `validation/results.md`.
   Use `--data-dir` and `--out-dir` to put files somewhere else.

Python 3.10 or newer. The published runs used Python 3.12. Install the
package first with `pip install -e ".[dev]"`.

Seed: `20261205`, fixed in `run_checks.py`. `run_checks.py` takes about 10 s
once the `.npz` files exist.

## Datasets and licences

The raw data is not redistributed. `fetch_data.sh` downloads it from PhysioNet.

- **BIDMC PPG and Respiration Dataset**, PhysioNet bidmc 1.0.0. Cite
  Pimentel et al. (2016). Licence: ODC-By.
- **BUT PPG**, PhysioNet butppg 2.0.0. Cite Nemcova et al. Licence: CC BY 4.0.
- **PhysioNet**. Cite Goldberger et al. (2000), *Circulation* 101(23).

## Expected headline numbers

From the published run (seed 20261205). Check your run against these. If a
number differs, look at `results.md` first.

### A. Polarity, BIDMC (53 records, 125 Hz)

| Set | Copy | upright | flipped | flag |
|---|---|---|---|---|
| default | original | 52 | 0 | 1 |
| default | flipped | 0 | 52 | 1 |
| LP 3 Hz order 4 | original | 37 | 0 | 16 |
| LP 3 Hz order 4 | flipped | 0 | 37 | 16 |

Stress 2 (60 s windows, HR > 100 bpm): 61 windows from 10 records. Original
61 upright. Flipped 61 flipped.

### B. Clock, BIDMC timestamps (53 records)

Each case should put all 53 records in one verdict column. The rate
numbers are below, from the seed 20261205 run. Case 1 uses a clock 20 ppm fast.
Case 4b: 3 records have a segment of 17 to 117 samples with more than 5% candidates,
so the rarity guard skips fill there (filled 61175, skipped 3 records).

| Case | Expected verdict column | Rates |
|---|---|---|
| 1. label 125, true clock 20 ppm fast | pass | 125.0026 |
| 1b. label 125, exact 125 Hz | unproven | 125.0000 |
| 2. label 130, true ~125 | use_measured | 125.0026 |
| 3. counted at 125 | unproven | 125.0000 |
| 4. 2% packets dropped | pass | 125.0024 to 125.0027 |
| 4b. 2% single samples dropped | pass | 124.9838 to 125.0026 (3 records skip fill, see note) |
| 5. 1% duplicates | pass | 125.0026 |

### C. Repeatability, BUT PPG

3 flat recordings are dropped (115086, 115087, 115090). That leaves 790
recordings from 36 subjects.

Placement (ear or finger) is loaded but not split: with 26–35 people, splitting leaves too few per group.

All kept recordings:

| Feature | Subjects | Recordings | Median ICC | Verdict |
|---|---|---|---|---|
| hr_bpm | 27 | 385 | 0.2858 | fix |
| polarity_ratio | 27 | 385 | 0.6022 | average |
| norm_rise_time | 27 | 385 | 0.3192 | fix |
| ac_dc | 36 | 790 | 0.0617 | fix |

Rest only (Motion code 0):

| Feature | Subjects | Recordings | Median ICC | Verdict |
|---|---|---|---|---|
| hr_bpm | 26 | 308 | 0.4823 | fix |
| polarity_ratio | 26 | 308 | 0.7092 | average |
| norm_rise_time | 26 | 308 | 0.4078 | fix |
| ac_dc | 35 | 629 | 0.2480 | fix |
