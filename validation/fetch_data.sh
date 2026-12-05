#!/bin/sh
# Download the public datasets used by run_checks.py into validation/data/raw/.
# BIDMC (PhysioNet bidmc 1.0.0) is required in full. BUT PPG (PhysioNet butppg
# 2.0.0) records that return 404 are skipped and listed in butppg/missing.txt.
set -eu

HERE=$(cd "$(dirname "$0")" && pwd)
RAW="$HERE/data/raw"
BIDMC_URL="https://physionet.org/files/bidmc/1.0.0/bidmc_csv"
BUTPPG_URL="https://physionet.org/protected/published-projects/butppg/2.0.0"

mkdir -p "$RAW/bidmc" "$RAW/butppg"

fetch() {
  # fetch URL DEST: one file, three tries, fails on HTTP errors.
  curl -sSfL --retry 3 --max-time 300 -o "$2" "$1"
}

echo "BIDMC: 53 CSV files"
n=1
while [ "$n" -le 53 ]; do
  f=$(printf "bidmc_%02d_Signals.csv" "$n")
  fetch "$BIDMC_URL/$f" "$RAW/bidmc/$f"
  n=$((n + 1))
done

echo "BUT PPG: metadata"
fetch "$BUTPPG_URL/subject-info.csv" "$RAW/butppg/subject-info.csv"
fetch "$BUTPPG_URL/quality-hr-ann.csv" "$RAW/butppg/quality-hr-ann.csv"

echo "BUT PPG: records"
: > "$RAW/butppg/missing.txt"
ids=$(awk -F, 'NR > 1 { gsub(/\r/, ""); print $1 }' "$RAW/butppg/quality-hr-ann.csv")
for id in $ids; do
  for ext in hea dat; do
    if ! fetch "$BUTPPG_URL/$id/${id}_PPG.$ext" "$RAW/butppg/${id}_PPG.$ext"; then
      echo "$id" >> "$RAW/butppg/missing.txt"
      rm -f "$RAW/butppg/${id}_PPG.$ext"
      break
    fi
  done
done
echo "BUT PPG records missing (404 or error): $(wc -l < "$RAW/butppg/missing.txt" | tr -d ' ')"
echo "DONE: next run validation/prepare_data.py"
