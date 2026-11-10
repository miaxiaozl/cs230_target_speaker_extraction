# Four-checkpoint REAL-T comparison

This experiment checks whether the synthetic-validation changes from the three
512-update adaptation pilots transfer to real conversational speech. The
prespecified conditions are the released 32 ms checkpoint, original-window
adaptation, 16 ms-window adaptation, and lower-learning-rate original-window
adaptation. The exact final checkpoint hashes, windows and training budgets are
frozen in [the protocol](../configs/real_t_checkpoint_comparison.json).

## Fixed evaluation controls

- Reuse exactly the frozen 100 distinct English REAL-T DEV/AMI mixtures and
  enrollments. No replacement or exclusion based on model scores. This panel
  contains four related meeting families, shared speakers and the previously
  inspected original 20 trials; it is not all English DEV or the final test set.
- Every input WAV, model config/weight file and ASR weight file is SHA256 checked.
  The original released checkpoint is checked against its download provenance.
  Every adapted weight file must match its prespecified final-checkpoint hash.
- Use native WeSep whole-file inference for the released checkpoint and the
  project frontend-aware loader for adapted checkpoints. Assert the actual
  analysis and synthesis window, not just the config label. FFT512/hop128 and
  all model tensor shapes remain unchanged.
- Use FP32 CUDA separation, TF32 off, cuDNN benchmarking off, VAD off, and the
  native output normalization to a peak magnitude of 0.9. Write PCM16 at 16 kHz,
  then score that saved audio. Native output may omit the final partial hop;
  require equal output lengths across all four conditions.
- Compute enrollment on CPU with seed 42 independently for each trial, matching
  the earlier DEV100 protocol. Check that every encoder parameter and buffer
  equals the released state; check that all four actual embedding hashes match.
  Training did update the separator and fusion layers; freezing the encoder
  does not freeze the whole model.
- Use the same pinned FP32 English Zipformer, greedy decoding and four CPU ASR
  threads. Reuse only the unchanged mixture transcripts from the earlier
  complete, checksum-validated DEV100 report. Regenerate all 400 extracted
  recordings and rescore all 400 extracted transcripts. The released condition
  is a new inference/ASR run, with audio/transcript/error parity reported against
  the earlier run rather than assumed.
- Use the unchanged official text normalization and TER evaluator. Every trial
  score and reference length is checked against its official table. A separate
  edit-distance implementation recomputes every mixture/extracted error count;
  the final audit also checks every saved audio checksum and matched settings.

## Run and retrieve

On the prepared AWS checkout, with the pinned models and inputs present:

```bash
OMP_NUM_THREADS=4 MPLBACKEND=Agg .venv/bin/python \
  scripts/compare_real_t_checkpoints.py --run
```

The driver runs four evaluations sequentially, so it does not compete with
itself for CPU ASR threads or GPU memory. Logs and raw audio/trial caches are
under `outputs/real_t_checkpoint_comparison_20261109`. Cache records include a
settings signature with checkpoint/config, source and protocol hashes; changed
settings require a new output directory. Checkpoints and inputs are read-only.
No training is performed and no model files are overwritten.

A two-trial preflight uses separate directories and is explicitly incomplete:

```bash
.venv/bin/python scripts/compare_real_t_checkpoints.py --run --limit 2 \
  --run-dir outputs/real_t_checkpoint_probe_20261109 \
  --output outputs/real_t_checkpoint_probe_20261109/audit
```

The full result destination is `results/2026-11-09-real-t-checkpoints`. It
contains a compact complete report for each condition, official predictions
and TER tables, cross-model analysis, per-trial counts, protocol and executed
source snapshots. Copy the full raw output directory locally as well to retain
the WAVs needed for the independent hash audit. Then rerun the audit locally:

```bash
.venv/bin/python scripts/compare_real_t_checkpoints.py
```

No GPU is required for this final audit. It reads saved predictions/audio and
does not rerun extraction or ASR. A different local executable-source snapshot
must not be represented as the code used on AWS; the executed hashes remain
in each run report and saved source directory.

## Interpretation

Report word-weighted corpus WER (`total word errors / total reference words`)
and unweighted mean trial WER separately. Lower is better; both may exceed
100% when insertions are numerous. The full multilingual official DEV TER is
a different population/aggregation and must not be substituted for this panel.
Preserve substitution/deletion/insertion totals and paired improved/tied/worse
counts relative to both the released model and the unprocessed mixture.

Only original32 versus short16 holds the initial learning-rate schedule fixed.
Only original32 versus original32_lower_lr holds the window fixed while
changing that schedule. The short-window lower-LR cell has not been trained.
These are single-seed bounded adaptations and this panel has been inspected;
do not claim convergence, independent model selection, statistical significance
or generalization across all real conversations from this experiment.

The existing streaming audits establish window-dependent sample availability.
This evaluation uses offline normalization for comparability, so it does not
establish the ASR quality or total device latency of a deployable streaming
gain policy.

Original model and evaluator attribution is in [references.bib](../references.bib),
[upstream.json](../upstream.json) and
[evaluation provenance](../configs/evaluation_source.json). Data are REAL-T by
Li et al., from AMI; REAL-T CC BY-SA 4.0 and underlying AMI CC BY 4.0.
