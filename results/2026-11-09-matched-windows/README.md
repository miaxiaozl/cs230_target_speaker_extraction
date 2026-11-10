# Matched window adaptation pilots — November 9, 2026

**Both AWS pilots completed 512 optimizer updates.** The shorter-window model
recovers substantially with training but retains a quality deficit at this
budget. The original-window adaptation control also regresses slightly, which
limits claims that this is an effective final training recipe.

All scores below use our **500-mixture Libri2Mix validation subset**, expanded
to 1,000 target examples. SI-SDR is in dB; higher is better. These are synthetic
clean-target validation scores, not REAL-T WER or full official Libri2Mix results.

| Active window / nominal algorithmic delay | Before training | After 256 updates | After 512 updates |
|---|---:|---:|---:|
| Original 32 ms / 24 ms | 8.6515 | 8.3362 | **8.0684** |
| Shorter 16 ms / 8 ms | -1.9908 | 4.6148 | **4.9939** |

- Short-window adaptation improves validation SI-SDR by **6.9847 dB** from its
  unadapted state, leaving a **3.0745 dB** deficit relative to the equally
  trained original-window control.
- The original-window control falls **0.5832 dB** below the released checkpoint
  on this validation protocol. Both trained models remain below that unchanged
  8.6515 dB reference. More training is not automatically a remedy; the LR,
  enrollment/crop recipe and adaptation duration merit checking before scaling.
- These are prescribed last-update checkpoints, not cherry-picked best
  validation points. The initial short-window gap was 10.6423 dB. The reduced
  final gap reflects both short-window recovery and the control's regression.
- A paired mixture-bootstrap interval for final short-minus-original is
  [-3.4635, -2.6862] dB. This conditions on the two checkpoints and current dev
  pool; it does not capture training-seed uncertainty, corpus shift or all
  dependence from repeated speakers. No broad significance claim follows.

![Training and validation curves](learning_curves.png)

## What was trained and controlled

Both arms start from the same released `spk_emb_causal_100` state. Strict
initial equality is checked for every saved tensor. FFT size remains **512**,
with the same 257 frequency bins, 32 bands and parameter shapes. Only the
active symmetric analysis/synthesis window differs: 512 versus 256 samples.
There is no layer reinitialization, distillation, asymmetric window or teacher.

Training draws from the prepared 5,000-mixture pool. The 512 updates consume
**497 distinct mixtures**, with matched random three-second crops and enrollment
choices; one mixture expands to two target examples per update. This is 1,024
target presentations per arm, not a full pass through the pool or convergence.
Both arms use fresh Adam, the same 1e-4→5e-5 LR schedule, FP32, clipping 5, and
the same single-seed policy. Speaker encoder parameters and BatchNorm running
state remain unchanged through both GPU epochs. Other trainable components,
including the conditioning projection, may adapt.

All **2,012 paired mixture batches per arm** match exactly across windows:
500 initial validation batches, 512 training batches, and 1,000 subsequent
validation batches. Mixture/target/enrollment tensor hashes, actual speaker
encoder input-feature hashes, shapes, keys and scoring lengths all agree.
Validation inputs/features also agree across all three checkpoints within an
arm. Thus score changes are not explained by resampling the validation set,
different crops/enrollments or drifting frozen-encoder statistics.

Both runs deliberately stop after update 256, save, and resume in a fresh OS
process. Model, Adam, scheduler, disabled-scaler state and frontend metadata
restore exactly; Adam step counters advance **256→512**. Finite gradients,
finite saved weights and trainable-parameter updates are checked. Peak training
allocation was **4,202 MiB** for each arm. Training took 357.4 seconds for the
original and 354.2 seconds for the short window; three validation passes took
about 584 seconds per arm. These are training throughput observations, not
streaming response times.

## Integration and a validation fix

The project entry point accepts `model_args.tse_model.frontend` independently
of `separator.win`. It changes parameter-free STFT/iSTFT modules and preserves
strict state compatibility. New checkpoints include `project_frontend`
metadata; cross-window resume is rejected even when tensor shapes match.
File inference must use `frontend_policy.load_project_extractor`, because the
native loader alone ignores the new frontend field. The original checkpoint,
vendored source and original production streamer remain unchanged.

Full-utterance validation exposed a previously unexercised interface: native
iSTFT omits the final partial hop. The loss wrapper scores the available
prediction/target prefix, rejecting mismatches of a full hop or greater.
424 of 500 validation mixtures omit a tail, with a maximum **112 samples
(7 ms)**; both windows omit exactly the same samples. Training crops are
hop-aligned. No prediction zero-padding is used to hide a mismatch.

Local checks passed: 14 unit/regression tests and 16 real-model CPU integration
assertions covering warm-start, updates, fixed encoder, serialization and the
wrong-window guard. AWS passed its 12 available unit tests and the full GPU
training/resume assertions. The CPU serialization check uses fresh objects;
the GPU pilots separately verify fresh-process resume.

## Trained-checkpoint inference and delay

Both final checkpoints were restored with the project inference loader and
tested on the original REAL-T smoke example, with raw output and one cached
enrollment embedding. Streaming versus whole-file maximum differences were
2.33e-8 (original) and 2.24e-8 (short), well below the 3e-6 tolerance. Future
perturbations left already-released prefixes bit-identical. No ASR score was
computed for these adapted checkpoints.

With 8 ms input pushes, measured sample waiting was **24–31.9375 ms** for the
original and **8–15.9375 ms** for the short window. These exclude computation,
physical audio I/O, startup and end-only flush; an 8 ms nominal algorithmic
delay is not sub-10 ms total system delay. This uses the separately validated
prototype scheduler, not a claim that the original `StreamingTSE` now accepts
short windows or that CPU processing meets real-time deadlines.

## Files, checkpoint locations and reproduction

- [Audited comparison](analysis.json), [inference checks](inference_checks.json),
  [validation scores](validation_scores.csv), [training curve](training_curve.csv).
- `original32/` and `short16/`: raw traces, per-stage metrics, logs, saved config
  and checkpoint-retention records. `configs/` contains all four prescribed
  launch configs plus the protocol and config hashes.
- `source/`: exact project scripts used for inspection. Reproduce with the
  scripts in the project root; archived copies are not standalone entry points.
- [Local CPU integration](local_integration_check.json),
  [local unit tests](local_unit_tests.log), AWS unit-test log and environment.
  Source/checkpoint/trace hashes are verified by the audit; `artifact_sha256.json`
  inventories the saved evidence.
- [Protocol and all launch commands](../../docs/MATCHED_WINDOW_PILOTS.md).

Final full checkpoints are retained **locally and on EC2** at:

```text
runs/matched_windows_20261109/original32/models/checkpoint_2.pt
runs/matched_windows_20261109/short16/models/checkpoint_2.pt
```

Each arm's `avg_model.pt` is an inference-compatible symlink to that checkpoint;
no checkpoint averaging was performed. Midpoint checkpoints remain in the
same local directories. Only their new remote copies were removed after local
SHA256 verification and successful fresh-process resume. Prepared datasets,
released weights and historical files were preserved. Approximately **1.5 GiB**
of EC2 root storage remains; review storage before retaining more checkpoints.
The GPU jobs finished and the shared instance remains running.

To audit the archived run again, run locally where both midpoint and final
checkpoints are archived. EC2 retains only the finals after cleanup:

```bash
.venv/bin/python scripts/summarize_matched_pilots.py
.venv/bin/python scripts/check_trained_window_inference.py
```

The summary plot requires the already-pinned `matplotlib==3.8.4` from
`requirements-training-smoke.txt`; only that optional plot dependency was added
to the lightweight local environment. Package checks pass. Checkpoints/audio
remain ignored by Git. **No commit, push or merge was performed.**

## Limits and next experiment

This is a single-seed, bounded adaptation experiment using a custom enrollment
protocol. Sources may overlap upstream pretraining/checkpoint selection, as
documented in [data provenance](../../docs/LIBRIMIX_DATA.md). No reserved test or
REAL-T audio was used for gradient updates. SI-SDR here does not establish
improved word accuracy in real conversations or hearing-aid suitability.

The next quality check should score both exported models on the same fixed
English REAL-T trials with the same ASR/gain/RNG policy. Review why the original
control regresses before starting a substantially longer adaptation run. A
teacher/distillation experiment remains a later intervention, whose teacher
quality must first be verified. Source model/toolkit and dataset citations are
in the project `references.bib`.
