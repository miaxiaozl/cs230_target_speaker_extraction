# Four-checkpoint REAL-T comparison — November 9, 2026

The trained **16 ms window model has the lowest word-weighted WER on the fixed
100-mixture English AMI panel: 57.23%, versus 61.58% for the released model**.
It makes 200 fewer word errors over 4,604 reference words. Its gain is
concentrated in EN2002; the other three meeting families get worse. This is a
useful preliminary result, not evidence that shorter windows generally improve
real-world extraction. All four conditions, their saved audio and matched
settings passed both the AWS audit and the subsequent local audit.

## Main comparison

All adaptations start from the same released weights and receive 512 updates
on the same synthetic training data, with the speaker encoder and its
BatchNorm statistics frozen. No REAL-T DEV audio is used for training. Lower
WER and higher SI-SDR are better; these metrics come from different datasets.

| Condition | Active window | Synthetic validation SI-SDR | REAL-T corpus WER | REAL-T mean trial WER |
|---|---:|---:|---:|---:|
| Unprocessed mixture | — | — | 63.84% | 72.65% |
| Released checkpoint | 32 ms | 8.6515 dB | 61.58% | 65.81% |
| Original-window adaptation, LR 1e-4 → 5e-5 | 32 ms | 8.0684 dB | 63.64% | 68.06% |
| Short-window adaptation, LR 1e-4 → 5e-5 | 16 ms | 4.9939 dB | **57.23%** | **64.11%** |
| Original-window adaptation, LR 1e-5 → 5e-6 | 32 ms | **8.7033 dB** | 60.75% | 65.75% |

Corpus WER sums errors and reference words before dividing. Mean trial WER
weights every trial equally, matching the official aggregation convention for
this English slice. The short-window gain versus the released checkpoint is
**4.3440 percentage points** in corpus WER but **1.7017 points** in mean trial
WER. The lower-LR gain is **0.8254 points / 38 errors**, while its mean trial
gain is only **0.0585 points**. None of these panel scores is the full
multilingual DEV TER of 0.69984 reproduced in the earlier experiment.

The initial-LR original32 and short16 pair holds data, update budget and LR
schedule fixed while changing the active window. Short16 beats that equally
trained 32 ms control by **6.4075 corpus-WER points / 295 errors**. The two
adapted 32 ms models isolate learning rate: the smaller schedule avoids the
observed regression and makes 133 fewer errors. Comparing short16 with the
lower-LR original32 changes two variables; the missing short16/lower-LR cell
is still required for that factorial comparison.

![WER and error composition](wer_comparison.png)

## What changed in the recognized words

| Condition | Substitutions | Deletions | Insertions | Total errors |
|---|---:|---:|---:|---:|
| Mixture | 1,008 | 589 | 1,342 | 2,939 |
| Released 32 ms | 934 | 1,403 | 498 | 2,835 |
| Adapted 32 ms | 974 | 1,368 | 588 | 2,930 |
| Adapted 16 ms | 872 | 1,028 | 735 | 2,635 |
| Lower-LR 32 ms | 913 | 1,297 | 587 | 2,797 |

Relative to the released checkpoint, short16 has 375 fewer deletions and 62
fewer substitutions, alongside 237 more insertions. It recognizes more
reference words but also more extra words. The larger-window high-LR
regression instead includes 90 additional insertions and 40 substitutions,
partly offset by 35 fewer deletions. These are ASR error categories; they do
not independently prove whether the acoustic cause is target suppression,
interfering-speaker leakage, distortion or recognizer behavior. No new human
listening or annotation was performed for this comparison.

| Adapted model versus released | Improved trials | Tied | Worse | Net additional errors |
|---|---:|---:|---:|---:|
| Original 32 ms | 43 | 11 | 46 | +95 |
| Short 16 ms | 48 | 12 | 40 | −200 |
| Lower-LR 32 ms | 42 | 30 | 28 | −38 |

## Meeting dependence

| Meeting family | Mixtures | Reference words | Released 32 ms | Adapted 32 ms | Adapted 16 ms | Lower-LR 32 ms |
|---|---:|---:|---:|---:|---:|---:|
| EN2002 | 49 | 2,448 | 60.87% | 63.11% | **50.45%** | 59.07% |
| ES2004 | 30 | 1,356 | 67.26% | 67.33% | 69.40% | 67.55% |
| IS1009 | 9 | 438 | 32.42% | 31.96% | 36.99% | **31.05%** |
| TS3003 | 12 | 362 | **80.39%** | 91.71% | 82.04% | 82.60% |

EN2002 contributes 255 fewer errors for short16, offset by 55 extra errors
across the other families. This family supplies over half the reference
words. The panel contains related recordings and shared speakers; 100
mixtures are not 100 independent meetings. No significance or broad
generalization claim is made.

The original 20 trials were already inspected before this experiment. On the
additional 80 trials, corpus WER is 62.76% released, 65.92% original32,
58.77% short16 and 62.15% lower-LR original32. Thus the short-window aggregate
gain is also present outside the original 20; it remains meeting-dependent.

## What this teaches us about latency and quality

The earlier raw streaming audit measured sample waiting of 24–31.94 ms for
the 32 ms window and 8–15.94 ms for the 16 ms window with 8 ms input pushes,
excluding processing, audio I/O and startup. This experiment adds real-speech
ASR scores for those trained windows. It uses whole-file peak normalization
to match the baseline, so it does not establish deployable streaming ASR
quality or total system latency.

Short16 remains substantially worse on synthetic clean-reference SI-SDR while
scoring better on this real-conversation WER panel. The results show that
synthetic waveform fidelity and real-speech recognizer accuracy should both
be measured. They do not establish a universal quality ranking or isolate the
reason for the disagreement.

The next training cell is short16 with the lower LR, under the same budget.
Before choosing a final system, expand the prespecified real-speech evaluation
across more English corpora and assess the causal output-gain path. Preserve
the final test split for evaluation after model selection. No new training,
distillation or larger evaluation was started by this comparison.

## Reproducibility and controls

- All four final checkpoints match their frozen SHA256 hashes. Correct active
  analysis/synthesis windows are asserted by the frontend-aware loader.
- The released condition is newly extracted and ASR-scored. All 100 PCM16
  WAV hashes, raw transcripts and word-error counts match the earlier DEV100
  run exactly. The earlier baseline result was not simply copied into the
  four-model table.
- The same 100 pairings, references, audio hashes, CPU seed-42 enrollment
  draws, FP32 CUDA settings, native output gain, PCM16 format and CPU greedy
  Zipformer settings apply to every model. Every actual embedding hash and
  output length matches across the four conditions. Encoder parameters and
  running statistics equal the released checkpoint.
- Only the mixture ASR is reused from the verified earlier report, because
  that input is unchanged. All 400 extracted conditions were generated and
  recognized afresh. Each official TER table agrees with the saved per-trial
  counts; the independent audits recompute edit distances and all 400 output
  audio checksums.
- The runs use the shared T4; each condition records about 140 seconds after
  imports. This is an evaluation runtime with cached mixture ASR, not a
  streaming latency or hardware benchmark. GPU jobs finished and the GPU was
  verified idle. The instance remains running for the team.
- Remote Git base `cd895ef` plus transferred project files identifies the
  checkout; exact executed source hashes/snapshots are saved. No Git commit,
  push or merge was performed. Models and datasets remain unchanged.

[Protocol and reproduction commands](../../docs/REAL_T_CHECKPOINT_COMPARISON.md).
The compact evidence is [analysis.json](analysis.json),
[per_trial.csv](per_trial.csv), [protocol.json](protocol.json), the four model
subdirectories, and `source/`. Raw WAVs, trial JSON, logs and environment are
archived locally and on EC2 under
`outputs/real_t_checkpoint_comparison_20261109`. All required final checkpoints
remain in their original `pretrained/` and `runs/` locations.

Model: [REAL-TSE/wesep-real-tse](https://github.com/REAL-TSE/wesep-real-tse).
Evaluator: [REAL-TSE Challenge](https://github.com/REAL-TSE/REAL-TSE-Challenge).
Data: REAL-T by Li et al., from AMI; REAL-T CC BY-SA 4.0 and underlying AMI
CC BY 4.0. Full citations and pinned source revisions are in
[references.bib](../../references.bib), [upstream.json](../../upstream.json) and
[evaluation provenance](../../configs/evaluation_source.json).
