# Original-window lower-learning-rate pilot

This experiment tests whether gentler adaptation reduces the original-window
validation regression. It is a **fresh warm-start from the released checkpoint**,
not a continuation from the already fine-tuned original-window model.

Completed result: **8.7033 dB SI-SDR** after 512 updates, compared with 8.0684 dB
for the prior schedule and 8.6515 dB for the unchanged reference. All actual
batch/feature comparisons and restoration/LR assertions pass.
[Scores, curves and limitations](../results/2026-11-09-lower-lr/README.md).

The prior matched pilot used LR **1e-4 → 5e-5** and scored **8.6515 → 8.0684 dB**
on our fixed 500-mixture validation subset. The new schedule is exactly ten
times smaller: **1e-5 → 5e-6**. Its exponential schedule has the same shape and
512-update horizon. The declared optimizer LR is also reduced, although the
upstream trainer takes its effective initial LR from the scheduler settings.
All other training settings and executable training sources are unchanged.

## Matched protocol

- Same original 32 ms analysis/synthesis window, FFT512 and 8 ms hop.
- Same released weights, fresh Adam, batch size one mixture/two targets,
  weight decay 1e-4, clipping 5 and FP32 on the shared AWS T4.
- Same prepared 5,000-mixture pool, random three-second training crops,
  enrollment pools, loader settings and seeds. Two chunks of 256 updates
  give the same 512-update budget.
- Same frozen speaker-encoder weights and BatchNorm running statistics.
- All 500 validation mixtures/1,000 targets at zero, 256 and 512 updates,
  using full input utterances, fixed enrollment and fixed validation RNG.
- Same available-output-prefix SI-SDR convention: only the native final
  partial hop is omitted from the target, with 0–127 samples allowed.
- Same fresh-process resume between update 256 and 257, with exact model,
  Adam, scheduler, disabled-scaler and frontend restoration assertions.

The audit compares all 2,012 actually consumed mixture batches against the
prior original-window pilot: keys, mixture/target/enrollment hashes, speaker
encoder input-feature hashes, shapes and scoring lengths must agree. Initial
per-target SI-SDR must reproduce within 1e-5. Actual learning rates in both
saved optimizer states must be one tenth of their prior counterparts.

Configs are in `configs/lower_lr_original32/{first.yaml,resume.yaml,protocol.json}`.
The protocol records the canonical config comparison and exact config hashes.
Neither the reserved test split nor REAL-T data is used for these updates.

## Launch and checkpoint retention

From the prepared EC2 project checkout:

```bash
OMP_NUM_THREADS=4 MPLBACKEND=Agg CUBLAS_WORKSPACE_CONFIG=:4096:8 \
python -m torch.distributed.run --standalone --nproc_per_node=1 \
  scripts/matched_training_worker.py \
  --config configs/lower_lr_original32/first.yaml --stage first

OMP_NUM_THREADS=4 MPLBACKEND=Agg CUBLAS_WORKSPACE_CONFIG=:4096:8 \
python -m torch.distributed.run --standalone --nproc_per_node=1 \
  scripts/matched_training_worker.py \
  --config configs/lower_lr_original32/resume.yaml --stage resume
```

Use a new experiment directory for a new trial; preserve earlier runs. Logs,
batch traces, metrics and checkpoints are under
`runs/lower_lr_original32_20261109`.

The existing disk has room for the new midpoint or final checkpoint, but not
both while respecting the worker's reserve. After the midpoint is copied
locally and SHA256-verified, start the fresh-process resume. At least one
recorded resumed training batch proves execution passed the worker's complete
restoration guard: any failed model/optimizer/scheduler/scaler/frontend check
raises before training starts. Only then remove this new remote midpoint,
retaining its verified local archive, so the final save has its 1 GiB reserve.
The final report independently confirms all restoration checks. No historical
checkpoints, pretrained weights or prepared data are removed.

## Audit and interpretation

On the local archive, which retains all midpoint and final checkpoint files:

```bash
.venv/bin/python scripts/summarize_lower_lr.py
```

The comparison checks source/data/initialization consistency, actual optimizer
LR values, fixed validation inputs, finite completed GPU training, frozen
encoder state, exact resume and checkpoint/trace hashes. It saves per-target
validation scores, a machine-readable comparison, and training/validation
curves. Plotting uses the existing pinned Matplotlib training dependency.

Compare the final score both with the prior **8.0684 dB** adapted control and
with the **8.6515 dB** unchanged checkpoint. A score nearer the unchanged
reference can show reduced damage without establishing improved extraction.
A gain over the reference is still conditional on this one training seed,
bounded budget and custom validation protocol. Mixture-bootstrap intervals
do not include all dependence from repeated speakers or training-seed effects.

This tests an adaptation choice; it does not change latency, constitute full
5,000-mixture training, reproduce an official published Libri2Mix score, or
measure adapted REAL-T WER. The underlying code remains the cited WeSep/REAL-TSE
baseline with project training/instrumentation wrappers. See
[the original matched protocol](MATCHED_WINDOW_PILOTS.md) and
[data provenance](LIBRIMIX_DATA.md).

Only the original-window learning rate is tested here. Do not replace one arm
of the earlier matched-window comparison with this result and call it a
window-only ablation: that would change both window and optimization schedule.
A lower-rate short-window experiment would need its own matched test.
