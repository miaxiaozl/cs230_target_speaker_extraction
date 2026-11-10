# Matched distillation pilot — November 9–10, 2026

**This recipe gives a small improvement over equally trained clean-only
adaptation, while both new models worsen REAL-T recognition compared with the
unchanged starting student. Keep the starting short16 checkpoint as our current
REAL-T reference.** The stronger teacher has not produced a practical student
upgrade in this pilot.

| Student condition | Additional updates | Synthetic mean SI-SDR ↑ | REAL-T word-weighted WER ↓ | Mean trial WER ↓ |
|---|---:|---:|---:|---:|
| Starting short16 student | 0 | 4.9939 dB | **57.2328%** | **64.1086%** |
| Clean-target-only continuation | 512 | 5.0765 dB | 62.6195% | 67.7578% |
| Clean target + frozen teacher loss | 512 | **5.1082 dB** | 62.0547% | 67.5041% |

Distillation adds **0.0317 dB SI-SDR** and reduces WER by **0.5647 percentage
points** relative to the matched clean-only control: 26 fewer edits over the
same 4,604 reference words. It improves 22 trials, ties 64 and worsens 14. Both
continued-training arms have higher WER than the starting student, by 5.3866
and 4.8219 percentage points respectively. These are project development-set
results, not published benchmark scores or final-test estimates.
The unprocessed mixture scores 63.84% WER; both continuations retain a small
gain over it, while the starting student remains better.

![Matched distillation comparison](comparison.png)

## What was tested

Both arms start from exactly the same existing short16 final weights
(`50edbfe0…bdf27a`) with **fresh Adam**. Each receives 512 additional updates on
the same 512 batches: 497 distinct mixtures from the prepared 5,000-mixture
training pool, with two target-speaker examples per batch. These replay the
earlier pilot's actual three-second crops and enrollments. No full-pool epoch,
teacher training, reserved-test evaluation or REAL-T training is performed.

The student remains causal, with 16 ms active Hann windows, FFT512, hop128 at
16 kHz and nominal window-minus-hop delay **8 ms**. Both arms use LR
1e-5 → 5e-6, weight decay 1e-4, clipping 5, FP32 and the same seeds. Speaker
encoder parameters and BatchNorm statistics remain frozen. At update 256,
both save and resume in a fresh process. Final comparison uses the fixed
update-512 checkpoints, not whichever checkpoint scores best on DEV.

The only training-objective difference is:

```text
clean:      L = -SI-SDR(student, clean)
distilled:  L = -SI-SDR(student, clean)
               + 0.25 × [-SI-SDR(student, frozen teacher output)]
```

The coefficient was fixed before scoring. The clean term retains weight one;
adding the teacher term changes the total gradient magnitude/direction. This
tests the declared combined objective; no gradient-normalized or coefficient
search ablation was run. Validation always uses clean-target SI-SDR alone.
The native automatic train/validation plot mixes objectives; use the separate
clean/teacher loss traces and audited validation curve here.

The teacher is public `bsrnn_ecapa_vox1`, using its pinned official legacy
implementation and unchanged weights. It sees the **entire exact three-second
training crop**, including future samples within that crop, and the same
actual enrollment filterbank tensor as the student. It retains its own encoder.
It does not see the rest of the original utterance. Teacher predictions are
cached in a separate process; the student trainer never loads the teacher.

On these actual training crops, teacher SI-SDR is 16.4714 dB versus 8.7608 dB
for the initial student. These are training diagnostics. The previous
[teacher qualification](../2026-11-09-voxceleb-teacher/README.md) separately
measured 16.8362 dB on the full synthetic validation subset and 44.5265% WER
on the same REAL-T panel.

## Learning curve and error breakdown

| Additional updates | Clean-only validation SI-SDR | Distilled validation SI-SDR |
|---|---:|---:|
| 0 | 4.9939 dB | 4.9939 dB |
| 256 | 5.1089 dB | 5.1213 dB |
| 512 | 5.0765 dB | 5.1082 dB |

The final teacher-assisted model improves 679/1,000 synthetic target scores
relative to the control and worsens 321; the mean advantage remains small.
The earlier, slightly better midpoint scores were not substituted into the
final REAL-T comparison.

| REAL-T condition | Substitutions | Deletions | Insertions | Total edits |
|---|---:|---:|---:|---:|
| Starting student | 872 | 1,028 | 735 | 2,635 |
| Clean-only continuation | 939 | 1,363 | 581 | 2,883 |
| Teacher-assisted continuation | 945 | 1,316 | 596 | 2,857 |

The continued-training regression is associated mainly with more deletions.
Teacher supervision reduces 47 deletions versus the control but adds 6
substitutions and 15 insertions, giving 26 fewer total edits. This suggests
reduced target-word recognizability after continued adaptation; it does not
alone diagnose overfitting, audible speech removal or a specific model defect.

| AMI meeting family | Trials | Starting WER | Clean-only WER | Distilled WER |
|---|---:|---:|---:|---:|
| EN2002 | 49 | 50.45% | 59.15% | 58.13% |
| ES2004 | 30 | 69.40% | 70.94% | 70.65% |
| IS1009 | 9 | 36.99% | 41.78% | 42.01% |
| TS3003 | 12 | 82.04% | 80.11% | 80.66% |

Distillation improves two families relative to the control and worsens two.
EN2002 supplies 25 of the 26 net fewer word errors. The 100 trials cover only
four related AMI meeting families with shared speakers; broad improvement is
not established. Mean trial WER tells the same overall story as word-weighted
WER, with a smaller teacher-assisted advantage.

## Verification and latency

All actual training/validation audio, targets, enrollments and encoder feature
hashes match across arms. Training features also match the cached teacher
examples. All 512 learning-rate values match. Both arms start with identical
model state and first-step clean losses, keep encoder state fixed, have finite
gradients and reach exactly 512 Adam steps. Fresh-process restoration verifies
model, Adam, scheduler, scaler, frontend and distillation/cache metadata.

AWS and local audits independently recompute all 1,000 final validation scores
per model from raw predictions using NumPy float64. Maximum disagreement with
the primary FP32 scores is 0.0000191 dB for clean-only and 0.0000167 dB for
distilled, below the fixed 0.001 dB threshold. All 512 teacher-target archives
are also verified against the raw training targets.

All 200 new REAL-T WAV hashes and the initial 100 reference WAV hashes pass.
Pairings, transcripts, available output prefixes, enrollment embedding hashes,
ASR weights/versions, CPU seed-42 enrollment, FP32 four-thread greedy decoding,
VAD-off policy and peak-0.9 PCM16 normalization match the reference. The
official TER tables and independent edit counts agree for all trials. The
regression is not explained by a changed scoring configuration.

Both models pass raw CPU whole-file/streaming parity and a perturbation of
future mixture audio leaves already-released output unchanged. Maximum parity
differences are 1.12e-8 and 1.49e-8. Measured sample waiting remains
**8–15.9375 ms** under 8 ms input pushes, excluding processing, audio I/O,
startup and end-only flush. This is not an 8 ms total system-delay claim.
REAL-T scoring still uses offline whole-file peak normalization.

## Setup issues preserved in the record

Before training, checks caught and corrected an omitted epoch shuffle setting
in the cache exporter and an older EC2 helper file. The first full control then
ran out of GPU memory while another checkout's evaluation held about 9.4 GiB.
One update completed before failure. That attempt was archived and its partial
weights discarded; both retained arms restart from the original checkpoint.

The continuation uses `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` for
both arms. Excluded four-update probes verified both objectives and exact
resume under that policy. All four probe checkpoint files are byte-identical
to their original-allocator counterparts, including model/Adam/scheduler state.
No model, loss, data, precision or training-budget change was made to fit GPU
memory. Other jobs were left untouched. The runtime supplement and failed
stage history remain in the status/provenance files.

For local audit portability, the checker resolves audio beside each archived
report, while validating its recorded directory suffix. The reports retain
their original EC2 absolute output paths; their content/hashes are unchanged.

## Evidence, artifacts and reproduction

- [Full protocol and commands](../../docs/DISTILLATION_PILOT.md),
  [frozen protocol/config hashes](protocol.json), [stage status](run_status.json).
- [Local audit/aggregates](analysis.json), [AWS audit](analysis_aws.json),
  [cross-machine audit agreement](audit_agreement.json),
  [synthetic scores](synthetic_scores.csv), [REAL-T paired counts](real_t_scores.csv).
- Complete per-arm metrics, batch traces and REAL-T transcripts/official
  tables are under `clean/` and `distilled/`. Input/teacher-target fingerprints,
  [inference checks](inference_checks.json), source snapshots, environment
  records and the preserved failure evidence are retained alongside them.

Large raw evidence stays outside Git, locally and on persistent EC2 storage:

```text
runs/distillation_pilot_20261109/{clean,distilled}/
  models/checkpoint_1.pt     # resumable midpoint, Adam step256
  models/checkpoint_2.pt     # fixed final, Adam step512
  avg_model.pt              # points to the final checkpoint
  validation_outputs/*.npz  # 500 raw final prediction batches per arm
outputs/distillation_pilot_20261109/
  inputs/*.npz              # 512 matched training batches/features
  targets/*.npz             # 512 frozen teacher prediction batches
  real_t/{clean,distilled}/  # all200 newly scored WAVs and transcripts
```

The validation cache is evaluation evidence and must not become training data.
On the prepared project checkout, use the protocol's launch instructions and:

```bash
.venv/bin/python scripts/summarize_distillation_pilot.py
MPLCONFIGDIR=/tmp/cs230-mpl-cache .venv/bin/python scripts/plot_distillation_pilot.py
```

Publication flags in the preserved provenance describe experiment completion;
see Git history and the [current handoff](../../docs/HANDOFF.md) for subsequent publication.
The completed run does not establish the shared instance's current running state;
coordinate with the teammate before stopping it.

## Interpretation and next decision

Retain the unchanged starting student for current REAL-T comparisons. This
controlled pilot adds evidence that slightly improving synthetic waveform
reconstruction can worsen recognition on real conversations. The fixed
teacher-assisted objective only partially mitigates that degradation here.

The evidence is limited to this waveform loss, weight 0.25, one seed, 512
additional updates and the same bounded training examples. A stronger teacher
can supply imperfect targets, and clean waveforms already provide strong
supervision. The student's restricted future context and the synthetic-to-real
domain gap may also matter; this run does not isolate these causes. Review the
adaptation recipe and broader real-speech validation before committing to a
longer run. The earlier missing low-LR short-window warm-start-from-released
cell and asymmetric-window experiments remain separate, uncompleted tests.

Code/model/data attribution remains in [references.bib](../../references.bib)
and the [official WeSep legacy source](https://github.com/wenet-e2e/wesep/tree/4c899c49c300a83f9cfd0d06a4acde7894abae0c).
