# Project handoff — November 19, 2026

This handoff preserves the November project snapshot. The matched asymmetric
comparison, held-out scoring and symmetric laptop timing were completed in
December. [Final review and archived scores](../results/2026-12-03-matched-8ms/README.md).

The November 19 checkpoint selection and distillation follow-up are summarized
in the [symmetric 8 ms control notes](SYMMETRIC_8MS_HANDOFF.md).

## November 10 decision

Keep the existing short-window student as the REAL-T reference. The stronger
VoxCeleb teacher qualified successfully, but waveform distillation only slightly
outperformed continued clean-only training; both continuations worsened REAL-T
recognition versus the starting student.

| Condition | Synthetic SI-SDR ↑ | 100-mixture REAL-T WER ↓ |
|---|---:|---:|
| Starting short16 student | 4.99 dB | **57.23%** |
| +512 clean-only updates | 5.08 dB | 62.62% |
| +512 teacher-assisted updates | 5.11 dB | 62.05% |
| Frozen noncausal teacher | **16.84 dB** | **44.53%** |

The student arms start from identical weights with fresh Adam, replay the same
512 batches / 497 distinct training mixtures, and use LR 1e-5→5e-6. Distillation
adds 0.25 times the frozen teacher-waveform negative SI-SDR loss to the clean
loss. It saves 26 word errors relative to the control; one meeting family
accounts for 25 of them. Increased deletions dominate the regression from the
starting student. These are limited single-seed results, not a practical upgrade.

[Distillation report](../results/2026-11-09-distillation-pilot/README.md) and
[protocol](DISTILLATION_PILOT.md) retain the exact objectives, state restoration,
failed attempts and independent audits. The initial shared-GPU memory failure
was discarded; both retained arms restarted from the original student. The
allocator workaround passed byte-identical probe-checkpoint comparisons.

## What is established

- The unchanged released causal model approximately reproduces full-DEV TER:
  **0.69984 versus 0.705**, all 1,991 official pairs. The discrepancy remains
  unresolved; this is evaluation reproduction, not reproduced pretraining.
  [Report](../results/2026-11-09-full-dev/README.md).
- The teammate's stateful streamer schedules the original computation and
  carries recurrent state. It enables incremental output and removes global
  output-peak dependence; it does not itself shorten the model's window.
  [Validation](../results/2026-11-08-streaming-validation/README.md).
- Our frontend separates active window length from FFT size. With FFT512 and
  hop 8 ms, active windows of 32/16 ms retain all pretrained tensor shapes and have
  nominal delays of 24/8 ms. Raw trained streaming matches whole-file output and
  passes released-prefix perturbation checks. Measured waiting is 24–31.94 /
  8–15.94 ms under 8 ms pushes, excluding compute/I/O/startup/end flush.
  [Window pilots](../results/2026-11-09-matched-windows/README.md).
- Three original 512-update pilots fine-tuned the released model: original32,
  short16 and lower-LR original32. Synthetic SI-SDR is 8.07/4.99/8.70 dB versus
  the released 8.65 dB. Their matched REAL-T WER is 63.64/57.23/60.75% versus
  released 61.58%. Different metric/dataset rankings require care.
  [Comparison](../results/2026-11-09-real-t-checkpoints/README.md).
- Encoder parameters **and BatchNorm state stay frozen** during training.
  Data/features, optimizer steps, exact fresh-process resume, waveform hashes,
  ASR edit counts and frontend restoration were checked.
  [Policy](TRAINING_POLICY.md).
- The noncausal teacher sees future context and has different weights/training
  history. Qualification uses full utterances; cached training targets use the
  exact three-second crops. Only the causal student runs at inference.
  [Teacher protocol and preprocessing](VOXCELEB_TEACHER_COMPARISON.md).

## Data and interpretation limits

The prepared pool has **5,000 train / 500 dev / 500 reserved test** clean
Libri2Mix mixtures with custom independent enrollments and no cross-split
speaker/source overlap. The actual pilots sample 497 distinct train mixtures
in 512 updates; the continuation replays those same batches. We have not trained
on the full 5,000-mixture pool. All model updates so far are **fine-tuning**.

Our fixed mixtures use official 16 kHz clean two-speaker metadata and gains,
with three-second training crops and full-utterance validation. The proposal's
WHAM! noise, broader interferer counts, designed partial overlap/target silence
and optional reverberation are not implemented in these pilots.
[Preparation and provenance](LIBRIMIX_DATA.md).

Synthetic validation is 500 mixtures / 1,000 targets. The real-speech panel is
100 distinct AMI mixtures from four meeting families, with 4,604 target words.
Word-weighted WER differs from mean trial WER and multilingual full-DEV TER.
The development sets have been inspected repeatedly; do not treat them as
untouched tests or train on them. Upstream model selection may also have used
Libri2Mix dev. Offline ASR scoring uses whole-file output normalization; it does
not establish quality under a live gain controller.

Synthetic SI-SDR gains alongside worse REAL-T WER do **not** isolate objective
mismatch: both the metric and dataset change. They also do not show that the
original authors' much larger pretraining was harmful. Our synthetic waveform
objective follows the inherited recipe; the new experiments are short adaptation.

## Assets and reproduction

The root README and [experiment index](../results/README.md) summarize current
results. [REPRODUCE.md](REPRODUCE.md) links exact setup/run instructions.
Code, configs and compact reports are versioned. Large assets remain ignored,
archived locally and in `/home/ubuntu/cs230_target_speaker_extraction` on EC2:

| Asset | Path relative to the project root |
|---|---|
| Current student | `runs/matched_windows_20261109/short16/models/checkpoint_2.pt` |
| Clean / distilled midpoint and final | `runs/distillation_pilot_20261109/{clean,distilled}/models/checkpoint_{1,2}.pt` |
| Public teacher and pinned legacy source | `pretrained/bsrnn_ecapa_vox1/` |
| Prepared synthetic data | `data/librimix_subset5000/` |
| Teacher raw evaluation | `outputs/voxceleb_teacher_20261109/` |
| Matched pilot raw evidence | `outputs/distillation_pilot_20261109/` |

The starting student's SHA256 is
`50edbfe0113e85764912fecadb2769ef2d3497bc68c7539383002b64d2bdf27a`.
Per-report manifests record all other hashes. Use `load_project_extractor` in
`scripts/frontend_policy.py` to restore short-window checkpoints correctly;
loading weights alone can silently retain the wrong window. Do not overwrite
old run directories. Publication flags inside preserved provenance JSON describe
state **at experiment completion**; Git history records subsequent publication.

## Decisions open in November

1. Diagnose the adaptation regression before longer training. Score SI-SDR and
   ASR WER on the **same synthetic clips**, with aligned target transcripts and
   clean-reference ASR as a control, then compare with the frozen REAL-T panel.
   This helps distinguish within-domain distortion from synthetic-to-real transfer.
2. If testing training coverage, match the optimizer budget: for example,
   5,000 updates on repeated 497 versus 5,000 distinct mixtures, with identical
   starting weights, LR-by-update and validation. This is proposed, not run.
3. The missing short16/lower-LR **warm-start from released weights** remains a
   separate window/LR control. The latest low-LR continuation starts from an
   already adapted short16 model and does not fill that cell.
4. Asymmetric windows, additional 4/16 ms delay settings, broader real-speech
   validation and a full latency–quality curve remain pending. Physical latency
   and laptop deadline compliance need measurement beyond sample availability.

## Shared compute

Use the project's EC2 `.venv/bin/python`; the macOS lockfiles are not CUDA
lockfiles. Public DNS and client-IP SSH rules can change after restart/network
changes. Coordinate GPU jobs before launching or stopping the shared instance;
a prior concurrent job caused memory pressure. We have not checked its current
running state for this publication. Root EBS/filesystem was expanded to 150 GiB;
check current space before runs. Instance-store NVMe is temporary and erased
on stop; keep retained data/checkpoints on persistent EBS.
[AWS setup and storage record](AWS_GPU_SETUP.md).
