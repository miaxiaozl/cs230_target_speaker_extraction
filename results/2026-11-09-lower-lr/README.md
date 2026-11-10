# Original-window lower-learning-rate pilot — November 9, 2026

**The lower learning rate avoids the earlier validation regression in this
controlled pilot.** After 512 updates, the 32 ms-window model scores
**8.7033 dB SI-SDR**, compared with **8.0684 dB** for the prior fine-tune and
**8.6515 dB** for the unchanged released checkpoint. Higher SI-SDR is better.

| Original-window condition | Initial LR → final LR target | Zero updates | 256 updates | 512 updates |
|---|---|---:|---:|---:|
| Prior fine-tune | 1e-4 → 5e-5 | 8.6515 | 8.3362 | 8.0684 |
| Lower-rate fine-tune | 1e-5 → 5e-6 | 8.6515 | 8.6816 | **8.7033** |

Every score uses the same **500-mixture / 1,000-target Libri2Mix validation
subset** and fixed enrollments. Starting scores were measured on AWS before
any updates; they are not numbers copied from a paper. Each fine-tune starts
fresh from the same released checkpoint with fresh Adam state.

The lower-rate result is **0.6349 dB above** the prior fine-tune and only
**0.0518 dB above** the unchanged reference. This supports the learning-rate
schedule as a material factor in the prior regression under these conditions.
The gain over the unchanged model is small; it does not establish a substantial
quality advance, an optimal learning rate, or improved REAL-T word accuracy.

![Matched original-window learning-rate comparison](learning_curves.png)

## What was held fixed and verified

Both pilots use the same 32 ms active window, FFT512, 8 ms hop, original weights,
FP32 T4, Adam settings other than LR, batch size one mixture/two targets,
three-second training crops, clipping, frozen encoder policy, dataset, seeds,
validation and 512-update budget. The exact canonical config comparison passes:
only the two schedule endpoints, optimizer's declared LR, output directory and
descriptive experiment metadata differ.

The 512 training updates consume **497 distinct mixtures** from the prepared
5,000-mixture pool, exactly as before. All **2,012 paired mixture batches** match
between runs: 500 initial validation, 512 training and 1,000 later validation
batches. Keys, mixture/target/enrollment tensor hashes, speaker encoder input
feature hashes, shapes and scored/omitted sample lengths agree. Initial
per-target scores are **identical** in the saved numeric traces (maximum
absolute difference 0.0). Validation inputs/features remain fixed across the
three measurements within each run.

Training sources and policies are unchanged, as checked against the recorded
source hashes. All gradients/losses/checkpoints are finite, encoder parameters
and BatchNorm statistics remain unchanged, and the new checkpoint resumes
exactly in a fresh process after update 256. Model, Adam, scheduler, disabled
scaler and frontend settings restore exactly; Adam step counters reach 512.

The actual saved optimizer LRs are checked, rather than trusting config labels:
both midpoint and final LR values are **0.1 times** the corresponding prior
values. The last update uses approximately 5.0068e-6, the native exponential
scheduler's step just before its 5e-6 endpoint. No window or latency setting
changed. Full validation uses the same available-output-prefix convention as
the earlier run; there is no new target cropping policy or changed ASR.

## Uncertainty and scope

Paired mixture-bootstrap 95% intervals for the final SI-SDR differences are:

- Lower rate minus prior fine-tune: **+0.4253 to +0.8396 dB**.
- Lower rate minus unchanged reference: **+0.0010 to +0.1017 dB**.

These are conditional diagnostics for these fixed checkpoints and validation
mixtures. They do not include training-seed uncertainty, all dependence from
repeated speakers, or selection effects from using validation feedback to pick
this follow-up experiment. The near-zero lower bound for the second comparison
is not a basis for claiming a broadly better model.

This is one original-window LR comparison, not full-pool training, convergence,
an official published Libri2Mix score, reserved-test performance or REAL-T WER.
The custom subset/enrollment protocol and possible upstream pretraining/dev
overlap are documented in [data provenance](../../docs/LIBRIMIX_DATA.md).
The 16 ms-window model was not retrained at this lower rate. Do not combine this
new original-window score with the old short-window result and call that a
window-only ablation; the schedules would differ too.

## Evidence and reproduction

- [Machine-readable audit](analysis.json): all assertions, checkpoint hashes,
  actual saved LRs, scores, resource observations and conditional intervals.
- [Per-target validation scores](validation_scores.csv), [learning curves](learning_curves.png).
- `run/`: original first/resume logs, batch traces, metrics, saved configuration
  and checkpoint-retention record. `configs/` contains prescribed launch
  configs and their hashes. `source/` preserves the project scripts for review.
- [Prior original-window comparison](../2026-11-09-matched-windows/README.md).
- [Protocol and launch commands](../../docs/LOWER_LR_PILOT.md).

The final full checkpoint is retained locally and on the shared EC2 at:

```text
runs/lower_lr_original32_20261109/models/checkpoint_2.pt
```

`avg_model.pt` in the run directory is an inference-compatible symlink to it;
no checkpoint averaging was performed. File inference uses
`frontend_policy.load_project_extractor`, as documented in the prior matched
pilot. The complete new midpoint remains locally at `models/checkpoint_1.pt`.
Only its remote copy was removed after SHA256 verification and 64 resumed
updates proved the immutable worker's restore guard had passed. The final
resume report independently confirms every restoration assertion. No older
checkpoints, released weights or prepared data were removed.

To audit again, run locally with both new checkpoints and the archived prior
original-window checkpoints present:

```bash
.venv/bin/python scripts/summarize_lower_lr.py
```

GPU training/validation are finished. The shared instance remains running,
with approximately **1.2 GiB** free, below the worker's pre-save threshold.
Resolve storage before launching another checkpoint-producing run; otherwise
it would fail at the save step. All experiment files and compact results are local and in the shared
EC2 checkout. **No commit, push or merge was performed.**
