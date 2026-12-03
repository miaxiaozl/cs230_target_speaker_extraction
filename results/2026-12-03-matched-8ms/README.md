# Matched 8 ms held-out evaluation — December 3, 2026

Both trained checkpoints completed all three held-out datasets on an EC2 Tesla
T4. `short16` uses symmetric 16 ms analysis and synthesis windows. `asym16`
uses a 32 ms asymmetric analysis window and a 16 ms synthesis window. Both
have an 8 ms hop and nominal design delay. The matched training recipe used
512 updates with one seed. [Mia Lapiere's training and DEV report](https://github.com/miaxiaozl/cs230_target_speaker_extraction/tree/67a3d05af24169d9f530fee118412859d1041624/results/2026-12-02-asymmetric-pilot).

| Held-out test | Matched trials or targets | Symmetric | Asymmetric | Asymmetric change |
|---|---:|---:|---:|---:|
| REAL-T EVAL1 mean trial TER ↓ | 1,930 | 70.80% | 70.67% | −0.13 percentage points |
| REAL-T EVAL2 mean trial TER ↓ | 3,000 | 74.90% | 74.50% | −0.40 percentage points |
| Libri2Mix TEST mean SI-SDR ↑ | 1,000 | 4.07 dB | 5.41 dB | +1.33 dB |

The official REAL-T metric averages English word error and Mandarin character
error across trials. English error fell by 1.23 points on EVAL1 and 1.12 on
EVAL2. Mandarin error rose by 5.89 and 0.34 points, respectively. The larger
separation gain was measured on synthetic Libri2Mix, with two targets per
mixture. The REAL-T results used the published 70-pair EVAL1 correction and
the official evaluator. [Exact scores and language/corpus breakdowns](paired_comparison.json).

## Evidence

- [Full result archive](final_results.tar.gz) contains all six runs, including
  per-trial REAL-T references, predictions, scores and official evaluator CSVs,
  per-target Libri2Mix scores, settings and EC2 logs. The audio and trained
  checkpoints are stored separately on the project volume.
- [Input manifests](input_manifests.tar.gz) contain the exact dataset manifests
  used to verify the scoring inputs. [Run plan](plan.json) pins the data,
  checkpoints, settings and scorer source hashes. [Completion status](status.json)
  and [run summary](summary.json) record all six jobs.
- [DEV preflight](dev_preflight/) records the input audit and the small Real-T
  and Libri2Mix checks with the trained `asym16` checkpoint. The readiness file
  is a pre-run snapshot. Its held-out status predates the completed runs above.
- [Audio-release comparison](release_schedule_check/results.json) uses the trained
  symmetric model and asymmetric frontend with released weights. Both emitted
  on the same tested schedule. Mia also ran a separate
  [future-input perturbation check on trained `asym16`](https://github.com/miaxiaozl/cs230_target_speaker_extraction/blob/67a3d05af24169d9f530fee118412859d1041624/results/2026-12-02-asymmetric-pilot/trained_asym16_delay.json).
- [Quiet laptop timing](laptop_timing_quiet/summary.json) and
  [initial laptop timing](laptop_timing_initial/) record earlier symmetric-streamer
  checks on DEV. The initial checks overlapped setup work. These measurements
  concern recorded blocks and exclude live audio I/O.

## Verify the comparison from a fresh checkout

Run from the repository root with Python 3. The verification uses the downloaded
records and pinned manifests, so there is no GPU or dataset download dependency.

```bash
report="$PWD/results/2026-12-03-matched-8ms"
audit_dir=$(mktemp -d)
run_dir="$audit_dir/outputs/heldout_full_matched_8ms"
mkdir -p "$run_dir"
tar -xzf "$report/input_manifests.tar.gz" -C "$audit_dir"
tar -xzf "$report/final_results.tar.gz" -C "$run_dir"
cp "$report/summarize_matched.py" "$report/final_results.tar.gz" "$run_dir/"
python3 "$run_dir/summarize_matched.py"
cmp "$report/paired_comparison.json" "$run_dir/paired_comparison.json"
```

For a new scoring run, follow the [preparation and scoring guide](../../docs/HELDOUT_EVALUATION.md).
The archived [EC2 runner](run.py) expects to find its [plan](plan.json) alongside
it in `outputs/heldout_full_matched_8ms/`. Prepare the pinned datasets and model
assets before using `--verify-only` or starting a run. The evaluation establishes
offline quality at the matched design setting. End-to-end live latency and a
complete 4/8/16/24 ms quality curve are outside this evaluation.
