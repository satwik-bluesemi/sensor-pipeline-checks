"""Signal-quality validation: polarity and clock (BIDMC), repeatability (BUT PPG).

Run fetch_data.sh and prepare_data.py first. Writes results.json and results.md
into --out-dir (default: this folder). The seed is fixed at SEED. Nothing is
written into the pipecheck package.

Usage: python validation/run_checks.py [--data-dir DIR] [--out-dir DIR]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt

from pipecheck.clock import check_clock
from pipecheck.polarity import (
    DEFAULT_HIGH_HZ,
    _bandpass,
    check_polarity,
    estimate_period,
    polarity_ratio,
)
from pipecheck.repeat import check_feature, icc_2_1, icc_ci
from pipecheck.synthetic import (
    counted_timestamps,
    drop_packets,
    duplicate_samples,
    flip,
    measured_timestamps,
)

HERE = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = HERE / "data"
DEFAULT_OUT_DIR = HERE
RESULTS_JSON = "results.json"
RESULTS_MD = "results.md"

SEED = 20261205
VERDICTS = ("upright", "flipped", "flag")
N_DRAWS = 200
FLAT_STD = 1e-3
WINDOW_S = 60.0
HR_HIGH = 100.0
CLOCK_NOMINAL = 125.0
CLOCK_MISLABEL = 130.0
CLOCK_TRUE_PPM = 20.0  # the true clock runs 20 ppm fast against its label
PACKET_DROP = 0.02
DUP_FRACTION = 0.01
REST_CODE = "0"  # BUT PPG Motion field: "0" is the only no-motion code


def counts(values):
    c = Counter(values)
    return {v: int(c.get(v, 0)) for v in VERDICTS}


def ratio_stats(ratios):
    r = np.asarray(ratios, dtype=float)
    r = r[np.isfinite(r)]
    return {
        "min": float(r.min()),
        "median": float(np.median(r)),
        "max": float(r.max()),
        "n_finite": int(r.size),
    }


def rng_range(values):
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    return {"min": float(v.min()), "median": float(np.median(v)), "max": float(v.max())}


# ---------------------------------------------------------------- A: polarity
def _check_set(recs, fs):
    """Polarity verdicts and ratios for each record as-is and flipped."""
    orig = [check_polarity(x, fs) for x in recs]
    flp = [check_polarity(flip(x), fs) for x in recs]
    return {
        "original": {
            "counts": counts(r.verdict for r in orig),
            "ratio": ratio_stats([r.ratio for r in orig]),
        },
        "flipped": {
            "counts": counts(r.verdict for r in flp),
            "ratio": ratio_stats([r.ratio for r in flp]),
        },
    }


def run_polarity(recs, fs):
    out = {"default": _check_set(recs, fs)}

    # Stress 1: extra zero-phase Butterworth order 4 low-pass at 3 Hz.
    sos = butter(4, 3.0, btype="low", fs=fs, output="sos")
    lp = [sosfiltfilt(sos, x) for x in recs]
    out["stress1_lowpass3hz"] = _check_set(lp, fs)

    # Stress 2: non-overlapping 60 s windows, split by HR estimate.
    win = int(round(WINDOW_S * fs))
    rows = []
    n_windows = 0
    for ri, x in enumerate(recs):
        for w in range(len(x) // win):
            seg = x[w * win : (w + 1) * win]
            n_windows += 1
            period = estimate_period(seg, fs)
            hr = 60.0 / period
            rows.append(
                (
                    ri,
                    hr,
                    check_polarity(seg, fs).verdict,
                    check_polarity(flip(seg), fs).verdict,
                )
            )
    hi = [r for r in rows if np.isfinite(r[1]) and r[1] > HR_HIGH]
    out["stress2_windows"] = {
        "window_s": WINDOW_S,
        "n_windows_total": n_windows,
        "n_windows_nan_period": int(sum(not np.isfinite(r[1]) for r in rows)),
        "hr_all_windows_bpm": rng_range([r[1] for r in rows]),
        "n_hr_gt_100": len(hi),
        "n_records_with_hr_gt_100": len({r[0] for r in hi}),
        "original_counts_hr_gt_100": counts(r[2] for r in hi),
        "flipped_counts_hr_gt_100": counts(r[3] for r in hi),
    }
    return out


def nan_period_bidmc(recs, fs):
    """Share of full records and 60 s windows where the period estimate is NaN."""
    full_nan = [
        i for i, x in enumerate(recs) if not np.isfinite(estimate_period(x, fs))
    ]
    win = int(round(WINDOW_S * fs))
    n_win = 0
    n_nan = 0
    for x in recs:
        for w in range(len(x) // win):
            n_win += 1
            seg = x[w * win : (w + 1) * win]
            if not np.isfinite(estimate_period(seg, fs)):
                n_nan += 1
    return {
        "full_record_nan_idx": full_nan,
        "n_windows_total": n_win,
        "n_windows_nan": n_nan,
    }


# ----------------------------------------------------------------- B: clock
def clock_rate_block(results):
    rates = [r.rate_hz for r in results]
    tally = Counter(r.verdict for r in results)
    return {
        "counts": {
            k: int(tally.get(k, 0)) for k in ("pass", "use_measured", "unproven")
        },
        "rate_hz": rng_range(rates),
        "duplicates_detected_sum": int(sum(r.duplicates for r in results)),
        "gaps_detected_sum": int(sum(r.gaps for r in results)),
        "negatives_detected_sum": int(sum(r.negatives for r in results)),
        "filled_sum": int(sum(r.filled for r in results)),
        "fill_skipped_records": int(sum(r.fill_skipped_high_jitter for r in results)),
        "jitter": rng_range([r.jitter for r in results]),
    }


def _drop_block(base, recs, packet_size):
    """Clock verdicts after dropping PACKET_DROP of packets of ``packet_size``."""
    results, realized = [], []
    for i, x in enumerate(recs):
        ts = base[i]
        kept, _ = drop_packets(
            ts, x, PACKET_DROP, packet_size=packet_size, seed=SEED + i
        )
        realized.append(1.0 - len(kept) / len(ts))
        results.append(check_clock(kept, CLOCK_NOMINAL))
    return {
        **clock_rate_block(results),
        "realized_drop_fraction": rng_range(realized),
    }


def run_clock(recs, fs):
    out = {}
    # Base stamps come from a clock 20 ppm fast against its 125 Hz label.
    # An exact 125 Hz clock at 1 ms stamps gives identical deltas, which reads
    # "unproven"; the offset makes the rate measurable.
    true_hz = CLOCK_NOMINAL * (1 + CLOCK_TRUE_PPM * 1e-6)
    base = [measured_timestamps(len(x), true_hz, 0.001) for x in recs]
    out["case1_label125_true20ppm"] = clock_rate_block(
        [check_clock(ts, CLOCK_NOMINAL) for ts in base]
    )

    # Case 1b: exact 125 Hz clock, 1 ms stamps (no offset). Every interval is
    # identical, so the expected verdict is "unproven", not "pass".
    exact = [measured_timestamps(len(x), CLOCK_NOMINAL, 0.001) for x in recs]
    out["case1b_exact125"] = clock_rate_block(
        [check_clock(ts, CLOCK_NOMINAL) for ts in exact]
    )

    # Case 2: label 130, truth ~125.
    res2 = [check_clock(ts, CLOCK_MISLABEL) for ts in base]
    hr_a, hr_b = [], []
    for x in recs:
        hr_a.append(60.0 / estimate_period(x, CLOCK_MISLABEL))
        hr_b.append(60.0 / estimate_period(x, CLOCK_NOMINAL))
    hr_a = np.asarray(hr_a)
    hr_b = np.asarray(hr_b)
    err = 100.0 * (hr_a - hr_b) / hr_b
    err = err[np.isfinite(err)]
    out["case2_assumed_130"] = {
        **clock_rate_block(res2),
        "hr_err_pct_a130_vs_b125": {
            "n": int(err.size),
            "median": float(np.median(err)),
            "min": float(err.min()),
            "max": float(err.max()),
        },
        "hr_a130_bpm": rng_range(hr_a),
        "hr_b125_bpm": rng_range(hr_b),
    }

    # Case 3: counted timestamps at 125.
    counted = [counted_timestamps(len(x), CLOCK_NOMINAL) for x in recs]
    out["case3_counted_125"] = clock_rate_block(
        [check_clock(ts, CLOCK_NOMINAL) for ts in counted]
    )

    # Case 4: 2% of 10-sample packets dropped, seeded per record.
    out["case4_drop2pct"] = _drop_block(base, recs, packet_size=10)

    # Case 4b: 2% single samples dropped, seeded per record.
    out["case4b_drop2pct_single"] = _drop_block(base, recs, packet_size=1)

    # Case 5: 1% duplicated samples, seeded per record.
    res5 = []
    for i, x in enumerate(recs):
        ts5, _ = duplicate_samples(base[i], x, DUP_FRACTION, seed=SEED + i)
        res5.append(check_clock(ts5, CLOCK_NOMINAL))
    out["case5_dup1pct"] = clock_rate_block(res5)
    return out


# ------------------------------------------------------- C: repeatability
def normalized_rise(y, fs, period_s):
    """Median over beats of (foot-to-peak time / beat period).

    Peaks are maxima of y, at least half a period apart. Each peak's foot is
    the minimum of y over the one-period window ending at that peak.
    """
    if not (np.isfinite(period_s) and period_s > 0.0):
        return float("nan")
    n_t = period_s * fs
    peaks, _ = find_peaks(y, distance=max(1, int(round(0.5 * n_t))))
    vals = []
    for p in peaks:
        s = p - int(round(n_t))
        if s < 0:
            continue
        foot = s + int(np.argmin(y[s : p + 1]))
        if foot < p:
            vals.append((p - foot) / n_t)
    return float(np.median(vals)) if vals else float("nan")


def repeat_features(x, fs):
    y = _bandpass(x, fs, DEFAULT_HIGH_HZ)
    period = estimate_period(x, fs, DEFAULT_HIGH_HZ)
    med_raw = float(np.median(x))
    return {
        "hr_bpm": 60.0 / period,
        "polarity_ratio": polarity_ratio(x, fs, DEFAULT_HIGH_HZ),
        "norm_rise_time": normalized_rise(y, fs, period),
        "ac_dc": (float(np.percentile(y, 95)) - float(np.percentile(y, 5))) / med_raw
        if med_raw != 0.0
        else float("nan"),
        "nan_period": float(not np.isfinite(period)),
    }


def within_between(values, subjects, mask):
    """Pooled within-person SD and between-person SD of subject means."""
    means, ss, df = [], 0.0, 0
    for s in np.unique(subjects):
        v = values[(subjects == s) & mask]
        v = v[np.isfinite(v)]
        if v.size == 0:
            continue
        means.append(v.mean())
        if v.size >= 2:
            ss += float(np.sum((v - v.mean()) ** 2))
            df += v.size - 1
    within = math.sqrt(ss / df) if df > 0 else float("nan")
    between = float(np.std(means, ddof=1)) if len(means) >= 2 else float("nan")
    return within, between


def icc_block(vals, sk, mask):
    """ICC(2,1), k=2, over N_DRAWS random pair draws, one fixed generator."""
    finite = np.isfinite(vals) & mask
    rng = np.random.default_rng(SEED)
    eligible = [s for s in np.unique(sk) if np.sum(finite & (sk == s)) >= 2]
    iccs, matrix0 = [], None
    for d in range(N_DRAWS):
        rows = []
        for s in eligible:
            idx = np.flatnonzero(finite & (sk == s))
            rows.append(vals[rng.choice(idx, size=2, replace=False)])
        m = np.asarray(rows)
        if d == 0:
            matrix0 = m
        iccs.append(icc_2_1(m))
    iccs = np.asarray(iccs)
    lo, hi = np.nanpercentile(iccs, [2.5, 97.5])
    boot_lo, boot_hi = icc_ci(matrix0, n_boot=2000, seed=SEED)
    median_icc = float(np.nanmedian(iccs))
    within, between = within_between(vals, sk, mask)
    return {
        "n_recordings_finite": int(finite.sum()),
        "n_subjects_icc": len(eligible),
        "n_nan_iccs": int(np.sum(~np.isfinite(iccs))),
        "icc_median_200_draws": median_icc,
        "icc_2_5_97_5": [float(lo), float(hi)],
        "icc_draw0": float(icc_2_1(matrix0)),
        "icc_draw0_boot95_ci": [boot_lo, boot_hi],
        "verdict_on_median": check_feature(median_icc),
        "within_sd": within,
        "between_sd": between,
    }


def load_motion(meta_path, rid):
    """Map each record id to its BUT PPG Motion code (read with csv)."""
    with meta_path.open(encoding="utf-8-sig", newline="") as fh:
        motion = {row["ID"]: row["Motion"].strip() for row in csv.DictReader(fh)}
    missing = [r for r in rid if str(r) not in motion]
    if missing:
        raise SystemExit(f"{len(missing)} record ids missing from {meta_path}")
    return np.array([motion[str(r)] for r in rid])


def run_repeat(X, subj, rid, placement, fs, meta_path):
    out = {}
    t = np.arange(X.shape[1], dtype=float)
    detr_std = np.array([np.std(x - np.polyval(np.polyfit(t, x, 1), t)) for x in X])
    flat = detr_std < FLAT_STD
    out["flat_dropped"] = {
        "n_dropped": int(flat.sum()),
        "record_ids": [str(r) for r in rid[flat]],
        "detrended_std": [float(s) for s in detr_std[flat]],
        "min_detrended_std_kept": float(detr_std[~flat].min()),
    }
    keep = ~flat
    Xk, sk, rk, pk = X[keep], subj[keep], rid[keep], placement[keep]
    motion = load_motion(meta_path, rk)
    out["n_recordings_kept"] = int(keep.sum())
    out["n_subjects_kept"] = int(np.unique(sk).size)
    out["placement_kept"] = _tally(pk)
    out["motion_kept"] = _tally(motion)

    feats = [repeat_features(x, fs) for x in Xk]
    nan_period = np.array([f["nan_period"] for f in feats], dtype=bool)
    rest = motion == REST_CODE
    out["nan_period_share"] = {
        "all_kept": {"n": int(nan_period.sum()), "share": float(nan_period.mean())},
        "rest_only": {
            "n_rest": int(rest.sum()),
            "n": int((nan_period & rest).sum()),
            "share": float((nan_period & rest).sum() / rest.sum()),
        },
    }
    names = ["hr_bpm", "polarity_ratio", "norm_rise_time", "ac_dc"]
    all_mask = np.ones(len(Xk), dtype=bool)
    out["all_kept"] = {}
    out["rest_only"] = {}
    for name in names:
        vals = np.array([f[name] for f in feats], dtype=float)
        out["all_kept"][name] = icc_block(vals, sk, all_mask)
        out["rest_only"][name] = icc_block(vals, sk, rest)
    return out


def _tally(values):
    keys, nums = np.unique(values, return_counts=True)
    return {str(k): int(v) for k, v in zip(keys, nums, strict=True)}


# ------------------------------------------------------------ markdown output
def fmt(v, nd=4):
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def icc_rows(block, label):
    rows = [
        f"| {label} | feature | n subj | n rec | median ICC | 2.5-97.5% "
        "| boot CI (draw 0) | verdict | within SD | between SD |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, f in block.items():
        lo, hi = f["icc_2_5_97_5"]
        blo, bhi = f["icc_draw0_boot95_ci"]
        rows.append(
            f"| | {name} | {f['n_subjects_icc']} | {f['n_recordings_finite']} | "
            f"{fmt(f['icc_median_200_draws'])} | {fmt(lo)} to {fmt(hi)} | "
            f"{fmt(blo)} to {fmt(bhi)} | {f['verdict_on_median']} | "
            f"{fmt(f['within_sd'])} | {fmt(f['between_sd'])} |"
        )
    return rows


def _polarity_md(a):
    d, s1, s2 = a["default"], a["stress1_lowpass3hz"], a["stress2_windows"]
    lines = [
        "## A. Polarity, BIDMC (53 records, 125 Hz, 8 min)",
        "",
        "| Set | Copy | upright | flipped | flag | ratio min | median | max |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for label, block in (("default", d), ("LP 3 Hz order 4", s1)):
        for copy in ("original", "flipped"):
            cc, rs = block[copy]["counts"], block[copy]["ratio"]
            lines.append(
                f"| {label} | {copy} | {cc['upright']} | {cc['flipped']} "
                f"| {cc['flag']} | "
                f"{fmt(rs['min'])} | {fmt(rs['median'])} | {fmt(rs['max'])} |"
            )
    hr = s2["hr_all_windows_bpm"]
    lines += [
        "",
        f"Stress 2: {s2['n_windows_total']} windows of 60 s; "
        f"{s2['n_windows_nan_period']} with NaN period; {s2['n_hr_gt_100']} windows "
        f"with HR > 100 bpm from {s2['n_records_with_hr_gt_100']} records. "
        f"HR over all finite windows {fmt(hr['min'], 1)} to {fmt(hr['max'], 1)} bpm.",
        "",
        "| HR > 100 windows | upright | flipped | flag |",
        "|---|---|---|---|",
    ]
    for copy, key in (
        ("original", "original_counts_hr_gt_100"),
        ("flipped", "flipped_counts_hr_gt_100"),
    ):
        cc = s2[key]
        lines.append(f"| {copy} | {cc['upright']} | {cc['flipped']} | {cc['flag']} |")
    e = a["nan_period_bidmc"]
    lines += [
        "",
        f"NaN period (BIDMC): full records {e['full_record_nan_idx']}; "
        f"60 s windows {e['n_windows_nan']} of {e['n_windows_total']}.",
        "",
    ]
    return lines


CLOCK_LABELS = {
    "case1_label125_true20ppm": "1. label 125, true clock 20 ppm fast, 1 ms stamps",
    "case1b_exact125": "1b. label 125, exact 125 Hz, 1 ms stamps (expect unproven)",
    "case2_assumed_130": "2. label 130, true ~125",
    "case3_counted_125": "3. counted at 125",
    "case4_drop2pct": "4. 2% packets dropped (label 125)",
    "case4b_drop2pct_single": "4b. 2% single samples dropped (label 125)",
    "case5_dup1pct": "5. 1% duplicates (label 125)",
}


def _clock_md(b):
    lines = [
        "## B. Clock, BIDMC timestamps (53 records, 60000 samples each)",
        "",
        "| Case | pass / use_measured / unproven | rate Hz min-max | notes |",
        "|---|---|---|---|",
    ]
    for key, label in CLOCK_LABELS.items():
        blk = b[key]
        cc, rr = blk["counts"], blk["rate_hz"]
        note = (
            f"dups {blk['duplicates_detected_sum']}, gaps {blk['gaps_detected_sum']}, "
            f"filled {blk['filled_sum']}, skipped {blk['fill_skipped_records']}, "
            f"jitter {fmt(blk['jitter']['min'], 4)}-{fmt(blk['jitter']['max'], 4)}"
        )
        if key in ("case4_drop2pct", "case4b_drop2pct_single"):
            rd = blk["realized_drop_fraction"]
            note += f"; realized drop {fmt(rd['min'])}-{fmt(rd['max'])}"
        lines.append(
            f"| {label} | {cc['pass']} / {cc['use_measured']} / {cc['unproven']} | "
            f"{fmt(rr['min'])}-{fmt(rr['max'])} | {note} |"
        )
    h = b["case2_assumed_130"]["hr_err_pct_a130_vs_b125"]
    lines += [
        "",
        f"Case 2 HR error, fs=130 vs fs=125 (n={h['n']} finite): median "
        f"{fmt(h['median'], 3)} %, range {fmt(h['min'], 3)} to {fmt(h['max'], 3)} %.",
        "",
    ]
    return lines


def _repeat_md(c):
    fd = c["flat_dropped"]
    ns = c["nan_period_share"]
    lines = [
        "## C. Repeatability, BUT PPG (repeat.npz)",
        "",
        f"Flat recordings dropped (detrended std < 1e-3): {fd['n_dropped']} "
        f"({', '.join(fd['record_ids'])}). Kept {c['n_recordings_kept']} recordings, "
        f"{c['n_subjects_kept']} subjects.",
        f"Recordings with NaN period (30 Hz coarse HR): all kept {ns['all_kept']['n']} "
        f"of {c['n_recordings_kept']} ({fmt(ns['all_kept']['share'], 3)}); rest-only "
        f"{ns['rest_only']['n']} of {ns['rest_only']['n_rest']} "
        f"({fmt(ns['rest_only']['share'], 3)}).",
        "",
        "All kept recordings:",
        "",
    ]
    lines += icc_rows(c["all_kept"], "all kept")
    lines += ["", "Rest only (BUT PPG Motion code 0):", ""]
    lines += icc_rows(c["rest_only"], "rest")
    lines.append("")
    return lines


def write_md(res):
    lines = ["# Validation results (seed 20261205)", ""]
    lines += _polarity_md(res["A_polarity"])
    lines += _clock_md(res["B_clock"])
    lines += _repeat_md(res["C_repeat"])
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------- main
def _require(path: Path) -> Path:
    if not path.exists():
        raise SystemExit(f"missing {path}; run fetch_data.sh and prepare_data.py first")
    return path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproduce the published polarity, clock and repeatability numbers."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="folder with bidmc.npz, repeat.npz and raw/ (default: validation/data)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="where results.json and results.md are written (default: validation/)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    data_dir = args.data_dir
    out_dir = args.out_dir

    np.random.seed(SEED)
    bid = np.load(_require(data_dir / "bidmc.npz"), allow_pickle=False)
    fs_a = int(bid["fs"])
    ids = sorted(int(n.split("_")[1]) for n in bid.files if n.startswith("pleth_"))
    recs = [bid[f"pleth_{i:02d}"].astype(float) for i in ids]

    rep = np.load(_require(data_dir / "repeat.npz"), allow_pickle=False)
    X = rep["signals"].astype(float)
    subj, rid, placement = rep["subject"], rep["record_id"], rep["placement"]
    fs_r = float(rep["fs"])
    meta = _require(data_dir / "raw" / "butppg" / "subject-info.csv")

    a = run_polarity(recs, fs_a)
    a["nan_period_bidmc"] = nan_period_bidmc(recs, fs_a)
    res = {
        "seed": SEED,
        "n_bidmc_records": len(recs),
        "bidmc_fs": fs_a,
        "A_polarity": a,
        "B_clock": run_clock(recs, fs_a),
        "C_repeat": run_repeat(X, subj, rid, placement, fs_r, meta),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / RESULTS_JSON
    md_path = out_dir / RESULTS_MD
    json_path.write_text(json.dumps(res, indent=2))
    md_path.write_text(write_md(res))
    print("written", json_path, md_path)


if __name__ == "__main__":
    main()
