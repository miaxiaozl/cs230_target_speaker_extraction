# Experiment index — December 3, 2026

Compact reports, scores, transcripts, curves and provenance are versioned here.
Large audio/data archives and checkpoint files remain outside Git, locally and
on persistent EC2 storage. Each report records the required paths and hashes.

## Final 8 ms comparison

- [REAL-T EVAL1 and EVAL2, Libri2Mix TEST, and per-trial evidence](2026-12-03-matched-8ms/README.md)
- [Mia Lapiere's matched asymmetric training and DEV evaluation](https://github.com/miaxiaozl/cs230_target_speaker_extraction/tree/67a3d05af24169d9f530fee118412859d1041624/results/2026-12-02-asymmetric-pilot)

## Distillation follow-up

- [Symmetric 8 ms control, training stages and next window comparison](../docs/SYMMETRIC_8MS_HANDOFF.md)
- [Full-DEV per-corpus waveform comparison](full_dev_heads_3072/comparison.json)
- [Teacher-correct AMI word recovery](ami_word_recovery_3072/summary.json)
- [Frozen-ASR objective and evaluation](recognition_distillation/README.md)

## November 10 comparison

All rows use the same 500 synthetic validation mixtures / 1,000 targets and
frozen 100-mixture English REAL-T/AMI panel. Higher SI-SDR and lower WER are
better. These are our measured development scores, not published test results.

| Model | Synthetic SI-SDR | REAL-T WER |
|---|---:|---:|
| Released causal 32 ms | 8.6515 dB | 61.58% |
| Adapted original 32 ms | 8.0684 dB | 63.64% |
| Adapted short 16 ms — current student reference | 4.9939 dB | **57.23%** |
| Lower-LR adapted original 32 ms | 8.7033 dB | 60.75% |
| Short16 +512 clean-only updates | 5.0765 dB | 62.62% |
| Short16 +512 teacher-assisted updates | 5.1082 dB | 62.05% |
| Unchanged noncausal VoxCeleb teacher | **16.8362 dB** | **44.53%** |

The first three adaptations each start from released weights with fresh Adam
and 512 updates / 497 distinct mixtures. Original32 and short16 use
LR 1e-4→5e-5; lower-LR original32 uses 1e-5→5e-6. The two latest continuations
instead start from the **already adapted short16**, replay the same 512 batches
with fresh Adam and 1e-5→5e-6, and differ only in teacher loss. They do not fill
the missing short16/lower-LR **warm-start-from-released** control.

Distillation saves 26 errors versus its clean-only control, but both worsen
recognition versus the starting student. One meeting family supplies 25 of the
26 net fewer errors. Retain the unchanged starting student as the reference.
All matched-data, save/resume, frozen-encoder, waveform, ASR and streaming checks
pass. See the new teacher and distillation reports below for exact evidence.

## Baseline and latency context

The unchanged released model scores **0.69984 mean TER** on all 1,991 official
DEV pairs, versus published 0.705: a close approximate reproduction with an
unresolved discrepancy. This multilingual mean trial score differs from the
word-weighted English AMI WER table above.

With FFT512 retained, active 32/16 ms windows and an 8 ms hop give nominal 24/8 ms
window-minus-hop delay. Under 8 ms input pushes, measured sample waiting is
24–31.94 / 8–15.94 ms, excluding compute, audio I/O, startup and end-only flush.
Raw trained streaming/whole-file parity and released-prefix tests pass. These
are not measurements of physical end-to-end latency or a completed quality curve.

The results are single-seed, bounded fine-tuning experiments. The real panel
covers four related AMI meeting families; development sets have been inspected.
Synthetic SI-SDR and REAL-T WER rankings differ, so neither longer training nor
a stronger teacher alone establishes a deployable improvement. Full-pool
training, broader real-speech validation, asymmetric windows and extra delay
points remain pending. See the [handoff](../docs/HANDOFF.md) for proposed controls.

## Report directory

| Report | Purpose |
|---|---|
| [Initial local baseline](2026-11-07/README.md) | One-trial extraction/scoring and future-dependency audit |
| [Original streaming wrapper](2026-11-07-streaming/README.md) | Stateful scheduling of unchanged model computation |
| [Streaming validation fixes](2026-11-08-streaming-validation/README.md) | Numerical, future-prefix and lifecycle checks |
| [AWS GPU setup](2026-11-08-aws-gpu/README.md) | Environment and GPU inference |
| [Tiny training smoke check](2026-11-08-tiny-training/README.md) | Historical update/save/resume infrastructure test |
| [Fixed encoder policy](2026-11-09-training-policy/README.md) | Freeze parameters and BatchNorm state |
| [20-trial English DEV](2026-11-09-dev20/README.md) | Prespecified small WER pilot |
| [100-mixture English DEV](2026-11-09-dev100/README.md) | Expanded WER evaluation; AMI only, four meeting families |
| [Prepared training data](2026-11-09-librimix-data/README.md) | Source/enrollment separation and loader validation |
| [Full official DEV TER](2026-11-09-full-dev/README.md) | All 1,991 multilingual official pairs |
| [Fixed-FFT investigation](2026-11-09-fixed-fft/README.md) | Weight compatibility, reconstruction and timing |
| [Matched window pilots](2026-11-09-matched-windows/README.md) | Equal-budget 32/16 ms adaptation and trained streaming checks |
| [Original-window lower LR](2026-11-09-lower-lr/README.md) | Equal-data, equal-budget optimization control |
| [Four checkpoints on REAL-T](2026-11-09-real-t-checkpoints/README.md) | Matched 100-mixture WER; short-window aggregate gain with meeting dependence |
| [VoxCeleb teacher qualification](2026-11-09-voxceleb-teacher/README.md) | Unchanged noncausal teacher versus short16 on matched 500-mixture SI-SDR and 100-trial WER |
| [Matched distillation pilot](2026-11-09-distillation-pilot/README.md) | Same student/batches/512-update budget; small teacher-loss gain over control, both worse than starting REAL-T WER |

## Preserving the record

Detailed per-run evidence is retained even when a later experiment changes the
recommendation. Publication flags in provenance JSON describe the run's original
completion state; subsequent publication is recorded in Git history. Runtime
failures and source snapshots remain historical evidence. Current overviews
are the root [README](../README.md) and [handoff](../docs/HANDOFF.md); exact
commands are indexed in the [reproduction guide](../docs/REPRODUCE.md).
