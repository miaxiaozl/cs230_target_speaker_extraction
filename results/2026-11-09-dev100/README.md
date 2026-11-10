# Expanded unchanged-baseline evaluation — November 9, 2026

The original `spk_emb_causal_100` checkpoint was evaluated on 100 distinct
English REAL-T DEV/AMI mixtures: the original 20 pairings plus 80 fixed before
new scoring. All original 20 ASR transcripts and error counts matched exactly
on EC2. No training or latency change was made.

| Evaluation | Mixture WER | Extracted WER | Improved / tied / worse |
|---|---:|---:|---:|
| Original 20, retained | 58.19% (490/842) | 56.29% (474/842) | 12 / 2 / 6 |
| Additional 80 | 65.10% (2449/3762) | 62.76% (2361/3762) | 41 / 9 / 30 |
| All 100 | **63.84% (2939/4604)** | **61.58% (2835/4604)** | **53 / 11 / 36** |

The table above uses word-weighted corpus WER. The official summary script
instead averages individual trial error rates equally; on these same 100 trials,
that is **72.65% mixture → 65.81% extracted**, a 6.84-point reduction. Both
summaries are preserved in `results.json`; neither changes any prediction or
per-trial score. Compare the same aggregation and dataset when using published
reference numbers. The official report's 0.705 DEV TER is for the broader,
multilingual benchmark, not this 100-mixture English AMI slice.

The net improvement is **2.26 percentage points**, or 104 fewer errors.
Insertions fall 1342 → 498 and substitutions 1008 → 934, while deletions rise
589 → 1403. This repeats the earlier pattern: less unwanted recognized content
but more missing target words. ASR errors do not independently establish the
acoustic cause of every failure. No new human listening was performed.

| Meeting family | Mixtures | Mixture WER | Extracted WER |
|---|---:|---:|---:|
| EN2002 | 49 | 60.13% | 60.87% |
| ES2004 | 30 | 73.67% | 67.26% |
| IS1009 | 9 | 38.36% | 32.42% |
| TS3003 | 12 | 82.87% | 80.39% |

Performance varies across meetings; EN2002 becomes slightly worse in aggregate.
There are only four meeting families and shared speakers, not 100 independent
meetings. This is expanded short-clip AMI DEV coverage, not the entire English
benchmark. The original 20 had already been inspected; the new 80 are separated
above. Final test splits were not used.

## Evidence

- `results.json`: all settings, model/ASR hashes, references, hypotheses and scores.
- `selection.json`: frozen pairings; SHA256
  `b14cf7fa597e685cd98c4e113598b38c495f5f9f56b3e418faef4689a5d2ed4a`.
- `data_manifest.json`: original input audio hashes and dataset revision.
- `summary.csv`, `recordings.csv`, `meeting_families.csv`: per-trial/group summaries.
- `analysis.json`: independent verification of all 100 saved audio hashes and
  edit counts, aggregate/group counts, and retained-pilot equivalence checks.
- `mixture/`, `extracted/`: official evaluator TER tables and raw ASR predictions.
- `ground_truth/`: unchanged trial references.
- `examples/largest_improvement.wav`: trial 045, 34 fewer errors.
- `examples/largest_regression.wav`: trial 082, 82 additional errors.

All 100 inputs, extraction/config and ASR files passed hash checks. Every score
and reference length was checked against the unchanged official evaluator.
The local summary recomputed edit totals independently and verified output WAV
hashes. No difficult trials were removed or reference transcripts repaired.

The run used an EC2 T4, FP32 CUDA separation, and the official FP32 Zipformer
English ASR on CPU. Enrollment was computed on CPU with seed 42 per trial to
preserve the pilot's dither draw; TF32 and cuDNN benchmarking were disabled.
Whole-file output normalization remains enabled, VAD off. The two-trial local
runner check also reproduced the old CPU audio hashes exactly.

Recorded evaluation time was 326.73 seconds after imports, concurrent with
training-source download/preparation. This is not a hardware or streaming-delay
benchmark. Full extracted WAVs and trial caches remain in
`outputs/real_t_dev100_cuda` locally and on EC2. No larger training was started.
The remote Git base and exact transferred script hashes are recorded in the
report; it ran over an older remote checkout with the current task files staged.

See [protocol and commands](../../docs/DEV100_EVALUATION.md). After evaluation,
generate/check the descriptive breakdowns with:

```bash
python scripts/summarize_real_t_evaluation.py
```

Code and checkpoint attribution: [REAL-TSE/wesep-real-tse](https://github.com/REAL-TSE/wesep-real-tse),
pinned in `upstream.json`. Evaluator: `configs/evaluation_source.json`.
Data: REAL-T by Li et al., from the AMI corpus; REAL-T CC BY-SA 4.0 and underlying
AMI CC BY 4.0. The example outputs are adaptations of those recordings and retain
their attribution. Citations are in [references.bib](../../references.bib).

## Direct official-inference control

A subsequent local control reran the three largest error-count regressions via
the unchanged official `tse_baseline/tse_inference.py::process_tse_row` and its
normal upstream `Extractor`, on CPU with the same per-trial seed. It bypassed
our CUDA runner and its cached-embedding injection; no streaming, training or
BatchNorm policy was used. All three ASR hypotheses and error totals matched
exactly. The PCM16 waveform differences were at most two quantization units,
with numerical SNR 82.65–90.33 dB relative to the CUDA outputs. This supports
that the observed failures are reproduced by the inherited inference path.

| Trial | Mixture errors | Our extracted errors | Direct official extracted errors | Reference words |
|---|---:|---:|---:|---:|
| 082 | 16 | 98 | 98 | 103 |
| 093 | 30 | 93 | 93 | 94 |
| 051 | 23 | 72 | 72 | 77 |

All three target transcripts also matched the pinned speaker-activity annotation
JSON. Evidence is in `upstream_parity.json`; the harness, logs and original
control WAVs remain locally in `outputs/dev100_upstream_parity`. This is a
three-case implementation control, not a reproduction of the full published
benchmark or independent human verification of the dataset labels.

Official sources: [baseline report, section IV](https://arxiv.org/html/2607.15198v1#S4)
and the pinned [aggregation code](../../vendor/real-tse-evaluation/utils/aggregate_eval_summary.py).
