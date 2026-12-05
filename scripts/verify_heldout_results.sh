#!/usr/bin/env bash
# Recompute the published comparison from the archived manifests and scores.
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
report="$root/results/2026-12-03-matched-8ms"
audit_dir="$(mktemp -d)"
trap 'rm -rf -- "$audit_dir"' EXIT
run_dir="$audit_dir/outputs/heldout_full_matched_8ms"

mkdir -p "$run_dir"
tar -xzf "$report/input_manifests.tar.gz" -C "$audit_dir"
tar -xzf "$report/final_results.tar.gz" -C "$run_dir"
cp "$report/summarize_matched.py" "$report/final_results.tar.gz" "$run_dir/"

# The archived verifier uses assertions. Ignore PYTHONOPTIMIZE from the caller.
python3 -E "$run_dir/summarize_matched.py" > /dev/null
cmp "$report/paired_comparison.json" "$run_dir/paired_comparison.json"
printf '%s\n' 'Verified the published REAL-T EVAL1/EVAL2 and Libri2Mix TEST comparison.'
