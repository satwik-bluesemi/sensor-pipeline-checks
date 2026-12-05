"""Turn the raw downloads into the two .npz files that run_checks.py reads.

- BIDMC PLETH column (125 Hz)                 -> data/bidmc.npz
- BUT PPG good-quality red PPG, subjects with
  two or more recordings                       -> data/repeat.npz

Usage: python validation/prepare_data.py [--data-dir DIR]
Needs wfdb for the BUT PPG step (pip install wfdb).
"""

from __future__ import annotations

import argparse
import collections
import csv
import glob
import os
from pathlib import Path

import numpy as np

BIDMC_FS = 125
HERE = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = HERE / "data"


def prepare_bidmc(raw_dir: Path, out_path: Path) -> None:
    """Save each record's PLETH column as pleth_00..pleth_52 (record 01 = pleth_00)."""
    files = sorted(glob.glob(str(raw_dir / "bidmc_*_Signals.csv")))
    if not files:
        raise SystemExit(f"no BIDMC CSV files in {raw_dir}; run fetch_data.sh first")
    arrays: dict[str, np.ndarray] = {}
    ids: list[int] = []
    for path in files:
        rec = Path(path).name.split("_")[1]  # bidmc_01_Signals.csv -> "01"
        with open(path, encoding="utf-8") as fh:
            header = [h.strip() for h in fh.readline().split(",")]
        col = header.index("PLETH")
        data = np.loadtxt(
            path, delimiter=",", skiprows=1, usecols=col, dtype=np.float64
        )
        arrays[f"pleth_{int(rec) - 1:02d}"] = data.astype(np.float32)
        ids.append(int(rec))
        nan_count = int(np.isnan(data).sum())
        print(f"{rec}: n={data.size} dur={data.size / BIDMC_FS:.1f}s nan={nan_count}")

    np.savez(
        out_path,
        fs=np.int64(BIDMC_FS),
        record_ids=np.array(ids, dtype=np.int64),
        **arrays,
    )
    print("records:", len(ids), "saved:", out_path)


def _read_keyed_csv(raw_dir: Path, name: str) -> dict[str, dict[str, str]]:
    with open(raw_dir / name, encoding="utf-8-sig", newline="") as fh:
        return {row["ID"].strip(): row for row in csv.DictReader(fh)}


def prepare_repeat(raw_dir: Path, out_path: Path) -> None:
    """Keep quality-1 red-channel PPG for subjects with >= 2 recordings."""
    import wfdb  # imported here so --help works without wfdb installed

    info = _read_keyed_csv(raw_dir, "subject-info.csv")
    quality = _read_keyed_csv(raw_dir, "quality-hr-ann.csv")

    kept = []  # (record_id, subject, placement, signal, sig_name, fs)
    for rid in sorted(quality):
        if quality[rid]["Quality"].strip() != "1":
            continue  # drop poor-quality (0) recordings
        base = os.path.join(raw_dir, f"{rid}_PPG")
        if not (os.path.exists(base + ".dat") and os.path.exists(base + ".hea")):
            continue
        rec = wfdb.rdrecord(base)
        sig = rec.p_signal[:, 0].astype(np.float32)
        if not np.all(np.isfinite(sig)) or sig.size < 10:
            continue
        placement = "ear" if info[rid]["Ear/finger"].strip() == "0" else "finger"
        kept.append((rid, int(rid[:3]), placement, sig, rec.sig_name[0], rec.fs))

    counts = collections.Counter(k[1] for k in kept)
    final = [k for k in kept if counts[k[1]] >= 2]
    if not final:
        raise SystemExit(f"no usable BUT PPG recordings in {raw_dir}")
    lengths = [k[3].size for k in final]
    n = min(lengths)
    signals = np.stack([k[3][:n] for k in final]).astype(np.float32)
    subject = np.array([k[1] for k in final], dtype=np.int64)
    record_id = np.array([k[0] for k in final], dtype="U8")
    placement = np.array([k[2] for k in final], dtype="U8")
    fs = np.float64(final[0][5])

    print("sig_names", collections.Counter(k[4] for k in final))
    print("fs values", collections.Counter(k[5] for k in final))
    print("length range", min(lengths), max(lengths), "cropped to", n)
    np.savez(
        out_path,
        signals=signals,
        subject=subject,
        fs=fs,
        source=(
            "BUT PPG v2.0.0 (PhysioNet, butppg/2.0.0), "
            "red-channel smartphone PPG, quality=1 only"
        ),
        record_id=record_id,
        placement=placement,
    )
    per = sorted(collections.Counter(subject.tolist()).values())
    print("subjects", len(per), "recordings", len(subject))
    print("recs/subject min/median/max", per[0], float(np.median(per)), per[-1])
    print("placements", collections.Counter(placement.tolist()))
    print("shape", signals.shape, "fs", fs, "duration_s", n / fs)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="folder with raw/ (input) and the two .npz files (output)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    data_dir = args.data_dir
    raw = data_dir / "raw"
    data_dir.mkdir(parents=True, exist_ok=True)
    prepare_bidmc(raw / "bidmc", data_dir / "bidmc.npz")
    prepare_repeat(raw / "butppg", data_dir / "repeat.npz")


if __name__ == "__main__":
    main()
