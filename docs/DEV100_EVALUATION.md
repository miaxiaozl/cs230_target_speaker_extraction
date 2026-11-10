# Expanded English REAL-T DEV evaluation

This evaluation retains the original 20 mixture/target/enrollment pairings
exactly and adds 80 different mixtures. The frozen selection is
[configs/real_t_dev100_selection.json](../configs/real_t_dev100_selection.json),
SHA256 `b14cf7fa597e685cd98c4e113598b38c495f5f9f56b3e418faef4689a5d2ed4a`.
It was written before scoring the additional trials; no quality score is used
to select or replace a trial. `pilot_trial_id` maps the first 20 back to DEV20.

## Selection and scope

Selection uses the original pinned English AMI metadata and REAL-T revision
`39ca3b88ffd4ce6078c1d045a3e8711fa2bd2f17`. It keeps the original duration
filters (mixture and enrollment 5–30 s), at least five reference whitespace
words, and exclusion of the first functional smoke mixture. There are 121
eligible distinct mixtures. Every new mixture has one enrollment chosen by
fixed SHA256 ranking. New mixtures are appended from the least represented
available recording, with deterministic ranks for ties.

The final set has 100 distinct mixtures, 15 recording IDs, and 2,062.93 seconds
of mixture audio. The limited eligible recording inventory means balance is
imperfect. Multiple recordings belong to the same meeting families and share
speakers: this is expanded AMI coverage, not 100 independent meetings or the
complete English REAL-T benchmark. Enrollment clips can be reused.

The first 20 were already inspected; the additional 80 are reported separately
as well as in the combined total. All remain development data. No training on
REAL-T DEV/EVAL is performed. Test splits remain separate.

## Reproduce

```bash
python scripts/download_real_t_selection.py
python scripts/evaluate_real_t.py --device cuda \
  --output-dir outputs/real_t_dev100_cuda
```

Use `--device cpu` for local execution. The downloader reuses the original
pilot's audio only after checking its saved hashes. All audio/model/ASR hashes
are verified before evaluation. The original checkpoint, model configuration,
whole-file output normalization, VAD-off setting, and official FP32 English
Zipformer greedy recognition and text normalization are retained.

The GPU runner computes the enrollment embedding on CPU with Torch seed 42
reset for every trial. It injects that fixed embedding into the unchanged
model's normal forward path, allowing CUDA separation without changing the
pilot's CPU enrollment dither draw. TF32 and cuDNN benchmarking are off. ASR
remains on CPU. A local two-trial check matched the original pilot's audio
hashes and transcripts exactly before the CUDA run. The retained 20 are
compared again after the full run rather than assuming hardware equivalence.

Each trial is saved immediately. A cache is accepted only when its run
signature and output hash match. Changed settings require a separate output
directory. `--limit N` is for debugging: its report explicitly marks a partial
run as incomplete. The final report must have 100/100 trials and
`complete: true`.

The official evaluator and independent edit-distance calculation cross-check
every per-trial WER and reference length. Corpus WER is total errors divided
by total target reference words. Report insertions/deletions/substitutions,
improved/tied/worsened counts, and recording/family breakdowns alongside it.

## Interpretation

This is a broader characterization of the unchanged pretrained baseline,
not a new model or a latency–quality comparison. WER measures the combined
effect of extraction and recognition. Six original regressions are preserved,
not repaired by selecting different recordings or references. The earlier
failure audit is retained in `outputs/dev20_regression_audit` locally.

No new human listening, speaker similarity, DNSMOS or clean-target metric is
implied. REAL-T has no isolated clean target waveform. The runtime was measured
while EC2 also downloaded/prepared training data, so it is not a hardware or
streaming-latency benchmark. Offline output gain still uses the whole recording.

## Comparing aggregation conventions

Our primary corpus WER is word-weighted: 63.84% → 61.58%. The official
`aggregate_eval_summary.py` uses an unweighted mean of trial TER; applying that
convention to our same 100 trials gives 72.65% → 65.81%. The per-trial scoring
functions are identical. Report both summaries, and use the same aggregation
and evaluation population for published-result comparisons. The paper's full
multilingual DEV TER does not establish an expected score for this filtered
English AMI slice. See the [direct official-inference control](../results/2026-11-09-dev100/README.md#direct-official-inference-control)
for additional checks on our three largest regressions.
