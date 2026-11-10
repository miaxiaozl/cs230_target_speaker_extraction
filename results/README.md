# Experiment index — November 9, 2026

Detailed reports, configurations, transcripts, scores, curves and provenance
are saved in the linked result directories. Project scripts, configurations
and compact reports are versioned here. Large audio/data archives and model
checkpoints remain outside Git, locally and in the shared EC2 checkout.

## Main findings

**Baseline reproduction.** The released causal checkpoint scores **0.69984 TER**
on all 1,991 official REAL-T DEV pairs, versus the published 0.705. This is a
close approximate reproduction, not an exact published-precision match.
[Full-DEV report](2026-11-09-full-dev/README.md).

**Lower-delay model.** Keeping FFT512 while shortening the active Hann window
from 32 to 16 ms preserves all pretrained tensor shapes. Raw streaming output
matches whole-file output for the trained models. Under 8 ms input pushes,
sample waiting falls from **24–31.94 to 8–15.94 ms**, excluding computation,
audio I/O, startup and end-only flush. This is not sub-10 ms total system delay.
[Frontend feasibility](2026-11-09-fixed-fft/README.md),
[trained window comparison](2026-11-09-matched-windows/README.md).

**Training matters.** The shorter window initially scores -1.99 dB SI-SDR;
512 adaptation updates recover it to 4.99 dB. The equally trained original
window scores 8.07 dB. A separate original-window learning-rate test largely
avoids the original control's regression, reaching 8.70 dB, only 0.05 dB above
the unchanged checkpoint. The lower rate is not yet tested for the short window.
[Learning-rate comparison](2026-11-09-lower-lr/README.md).

**Real-speech comparison.** On the same frozen 100-mixture English AMI panel,
word-weighted WER is **61.58% released, 63.64% adapted32, 57.23% adapted16,
and 60.75% lower-LR adapted32**. The shorter-window gain is concentrated in
EN2002; the other three meeting families get worse. All 400 output hashes,
edit counts and matched embeddings pass independent auditing, and the released
control reproduces the earlier run exactly. The synthetic SI-SDR and real
WER rankings differ. [Four-checkpoint comparison](2026-11-09-real-t-checkpoints/README.md).

## Synthetic validation experiments

All figures below were measured by this project on the **same custom
500-mixture / 1,000-target Libri2Mix validation subset** with fixed enrollments.
They are not published benchmark numbers, REAL-T WER, or reserved-test scores.
Every adaptation starts from the same released weights with fresh Adam.
Each 512-update pilot consumes 497 distinct training mixtures from the same
prepared 5,000-mixture pool. Higher SI-SDR is better.

| Configuration | Active window | LR schedule | Updates | Validation SI-SDR |
|---|---:|---|---:|---:|
| Released checkpoint reference | 32 ms | — | 0 | 8.6515 dB |
| Original-window adaptation | 32 ms | 1e-4 → 5e-5 | 512 | 8.0684 dB |
| Short-window adaptation | 16 ms | 1e-4 → 5e-5 | 512 | 4.9939 dB |
| Lower-LR original-window adaptation | 32 ms | 1e-5 → 5e-6 | 512 | 8.7033 dB |

The missing experimental cell is **16 ms at 1e-5 → 5e-6**. The first two
adaptations form a matched window comparison; the two original-window
adaptations form a matched LR comparison. Comparing the low-LR original with
the high-LR short model changes two variables and is not a window-only ablation.
All completed matched runs verify identical actual audio/enrollment/encoder
input features, frozen encoder state and exact fresh-process save/resume.
These are single-seed bounded pilots, not convergence or robust best-model claims.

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

## Current status and next work

1. Storage is resolved: the root EBS disk and ext4 filesystem were expanded
   from 75 to 150 GiB, leaving 74 GiB free immediately afterward. The separate
   temporary NVMe disk has 109 GiB free; it is erased when EC2 stops.
   [Current storage record](../docs/AWS_GPU_SETUP.md#november-9-storage-expansion).
2. The four-checkpoint comparison is complete locally and on AWS, using
   identical ASR, output-gain and enrollment RNG settings. The 100-mixture
   panel is AMI-only; distinguish its word-weighted WER from mean trial WER
   and full DEV TER. Extend real-speech coverage across more English corpora
   and evaluate the causal gain path before broad deployment claims.
   [Protocol and commands](../docs/REAL_T_CHECKPOINT_COMPARISON.md).
3. Complete the missing short-window/lower-LR pilot under the same budget and
   validation protocol. Then decide on longer training and teacher/distillation
   experiments using the measured recovery and real-conversation results.

The [challenge report](https://arxiv.org/html/2607.15198v1) distinguishes the
real-conversation evaluation metrics from synthetic reconstruction objectives.
No distillation or asymmetric-window recovery has been completed. Adapted
REAL-T scoring is complete on the frozen AMI panel; a wider multi-corpus
English evaluation is needed before broad generalization claims.

## What belongs in version control

Version project code, tests, configs, data-selection/provenance records,
compact scores, transcripts, plots and these reports, preserving source
attribution. Large datasets, environments and checkpoint files remain ignored
by Git. Checkpoint locations and SHA256 hashes are in each run report; current
final models are archived locally and on EC2, with verified local midpoint
archives. Committing/pushing this work remains on hold under the user's latest
instruction; no Git publication was performed while creating this index.
