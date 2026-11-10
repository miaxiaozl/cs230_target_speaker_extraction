# Matched 8 ms student distillation pilot

This is a bounded comparison of **512 additional student updates with versus
without teacher supervision**, starting from the same existing short16 final
checkpoint. It is not a fresh 32/16 ms window ablation or converged training.
No code/results are committed or pushed as part of this experiment.
The clean arm does not fill the earlier missing short-window/lower-LR cell:
that cell would start from the released checkpoint, whereas this experiment
starts from the already adapted short16 student.

## Protocol fixed before full scoring

- Both arms warm-start exactly from the prior 512-update short16 final weights
  (`50edbfe0…bdf27a`) with **fresh Adam**. The original student is a separate
  zero-additional-update reference. Its nominal window-minus-hop delay is 8 ms;
  this is not total system latency.
- Same 512 updates: two epochs of 256 mixture batches, two target-speaker
  examples per batch, 3 s random training crops, existing prepared
  5,000-mixture Libri2Mix training pool and enrollment pools. Seeds, actual
  crops, enrollments, speaker features and learning rates must match.
- Same Adam weight decay 1e-4, gradient clipping 5, FP32, deterministic kernels,
  TF32 off and LR schedule 1e-5 → 5e-6. This gentle schedule is an engineering
  choice motivated by the previous original-window pilot, not an established
  optimal short-window setting.
- The budget matches **student optimizer updates**, not total compute. Generating
  teacher targets has an additional offline cost, recorded separately. The
  declared seeds replay the earlier pilot's exact training crops, so this is
  continued training on the same bounded examples rather than a full pass
  through all 5,000 training mixtures.
- Same student architecture: causal separator, FFT512, 16 ms active symmetric
  Hann windows, 8 ms hop. Speaker-encoder parameters and BatchNorm state remain
  frozen in both arms.
- Same full 500-mixture / 1,000-target synthetic validation sequence at updates
  0, 256 and 512. Validation always uses clean-target SI-SDR alone. Final
  evaluation uses the same frozen 100 English REAL-T DEV/AMI trials and ASR
  settings. No reserved test data or REAL-T audio is used in training.
- Use the fixed final update-512 checkpoints, not the best checkpoint selected
  on validation or REAL-T. No coefficient or LR search during this pilot.

For each training example, let `s` be the student's waveform, `y` the clean
target and `t` the frozen teacher prediction for that same mixture/enrollment.
The objectives are:

```text
clean arm:      L = -SI-SDR(s, y)
distilled arm:  L = -SI-SDR(s, y) + 0.25 × [-SI-SDR(s, stop_gradient(t))]
```

Both terms use the same available waveform prefix and per-target SI-SDR
implementation, averaged across the two target examples. Raw outputs are used
without peak normalization. The clean-target term keeps weight one. The
coefficient 0.25 is fixed before scoring; it adds a gradient term and does not
hold total gradient magnitude constant. This is a first test of the declared
combined objective, not evidence that every distillation formulation helps.
The control computes a detached teacher-loss diagnostic but its backward graph
contains only the clean-target loss. Log clean, teacher and combined losses
separately; the combined training loss is not directly comparable with the
control's clean-only loss. The native trainer's automatic train/validation plot
also mixes the combined training objective with clean-only validation; use the
separate clean-loss traces and audited validation plot for comparisons.

## Teacher cache and future context

The frozen teacher is the public VoxCeleb1 BSRNN qualified in the
[matched evaluation](../results/2026-11-09-voxceleb-teacher/README.md), with
weights `3d050217…8f90e5`. It uses its matching pinned legacy source and its own
speaker-encoder weights. Current and legacy WeSep packages run in separate OS
processes to avoid incompatible imports.

First export the actual 512 training crops and enrollment feature tensors
from the seeded native data pipeline. Every audio/target/enrollment and feature
hash must also match the same batch in the earlier short16 pilot. Verify
training source hashes and disjoint train/dev/test mixture membership. Then
run the teacher on those cached actual inputs, with its saved training-aligned
filterbank contract. Save the raw predictions, fingerprints and teacher quality
against clean training targets. Teacher weights/buffers must remain unchanged,
with no gradients and zero optimizer updates.

The teacher sees the **entire exact three-second training crop**, including
future samples within that crop. It does not see the rest of the original
uncropped utterance. This is a bounded context teacher pilot. It uses the same
enrollment features as the student, while retaining its own encoder. Each
student training step verifies its actual input and feature hashes against
the cached teacher example. No validation cache becomes training data.

Only the student runs during validation and deployment. The checkpoint saves
the normal student state and frontend, plus distillation metadata identifying
the coefficient, teacher and target-cache fingerprint. Resume refuses a changed
objective or teacher cache. Raw whole-file/streaming parity and a perturbation
of future input are checked again after training. No teacher is added to the
student inference graph or buffer schedule.

## Execute

Use the prepared AWS training/scoring environment. From the project root:

```bash
OMP_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  .venv/bin/python scripts/cache_distillation_training.py --task inputs
OMP_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  .venv/bin/python scripts/run_distillation_pilot.py
```

The driver creates teacher targets, runs excluded four-update GPU probes for
both arms, checks actual matching and fresh-process resume, then restarts both
full arms from the original student with fresh Adam. It runs the arms
sequentially, including the fixed REAL-T evaluation and final inference checks.
Existing output directories are preserved; the driver refuses to overwrite a
previous full run. Do not rerun blindly after failure; inspect the status/logs
and resume the missing stage explicitly.

The native upstream trainer/executor still performs updates. The project
`distillation_training_worker.py` derives from the existing matched-training
instrumentation and adds the cached teacher loss, per-term traces, final raw
validation predictions and guarded distillation metadata. Existing vendored
code and previous experiment scripts remain unchanged.

Before training, strict checks caught two setup inconsistencies. The first
exporter omitted `dataset.set_epoch(epoch)`, so epoch two did not match the
native trainer's shuffle; it was corrected and all 512 batches were regenerated
and verified. All 256 first-epoch cache fingerprints reproduced exactly. The
source guard also found EC2's older tiny-training entry point. Its imported
`same()`/`steps()` helpers were identical, but the published entry point had
later encoder-policy checks; the current published version was synchronized.
Failed logs/source snapshots are retained under `failed_attempts/`. Neither
failure performed student updates or produced a scored pilot result.

The first full control reproduced the complete starting validation but later
exhausted GPU memory when another checkout's full-DEV evaluation held about
9.4 GiB. One optimizer update completed before the failed second backward pass;
that partial run is archived separately in
`runs/distillation_failed_20261109/clean_after_one_update` and is not used in
either final arm. It is not a poor-quality checkpoint selected against.
Both arms restart from the original student. Excluded four-update probes then
validated `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` for both objectives
and exact resume. All four probe checkpoint files are byte-identical to the
original allocator's corresponding checkpoints, including model, Adam and
scheduler state (`allocator_probe_comparison.json`). This allocator policy changes memory management without
changing the network, numerical precision, losses, data or update budget.
The continuation and allocator policy are recorded as a runtime supplement
to the frozen protocol, with failed-stage history retained. Other GPU jobs
remain untouched. Use `scripts/continue_distillation_pilot.py` for this recorded
continuation; a fresh run can set the allocator variable before the original
driver. `launch_record.json` identifies the active controller; early bootstrap
logs are historical setup attempts.

## Evidence and interpretation

Configs and frozen source/config hashes are in `configs/distillation_pilot/`.
Logs, cache, stage status and new REAL-T WAVs/transcripts are in
`outputs/distillation_pilot_20261109/`. Resumable midpoint/final checkpoints and
raw final validation predictions are in
`runs/distillation_pilot_20261109/{clean,distilled}/`. These large assets stay
outside Git and are archived locally and on persistent EC2 storage. Compact
audited evidence goes to `results/2026-11-09-distillation-pilot/`.

Audit actual training/validation tensors and speaker features, teacher-target
hashes, learning-rate traces, gradient finiteness, all 512 optimizer steps,
fixed encoder state and exact model/Adam/scheduler/scaler/frontend/objective
restoration. Recompute final validation SI-SDR from raw predictions using the
original matched targets and independent NumPy float64 arithmetic. Recompute
all REAL-T edit counts and verify WAV hashes, identical references, ASR/gain
settings, target pairings and output lengths. Report per-trial and meeting
breakdowns as well as corpus WER and mean trial WER.

Compare distilled against **the equally updated clean-only arm** to measure
this pilot's incremental teacher effect; compare both with the unchanged
starting student to separate it from ordinary continued training. A better
teacher is necessary motivation, not proof that its imperfect predictions add
value beyond the clean targets. Harmful or negligible changes are informative.
One seed, 512 updates and four related AMI meeting families do not establish a
robust optimum or final-test generalization. SI-SDR and ASR WER can disagree.

Code/model/data attribution remains in [references.bib](../references.bib) and
the [teacher provenance report](../results/2026-11-09-voxceleb-teacher/README.md).
