# VoxCeleb BSRNN teacher qualification

This experiment compares the public WeSep VoxCeleb1 BSRNN checkpoint with the
existing 512-update short16 student. The student has a 16 ms active window,
FFT512/hop128 and an 8 ms nominal window-minus-hop delay. The teacher is
noncausal with a 32 ms window and 8 ms hop. No distillation, optimization,
checkpoint selection, new training or reserved-test evaluation is performed.

The teacher is a different pretrained model and training-data recipe, not the
unmodified challenge `spk_emb_100` checkpoint. This qualifies a possible teacher;
it does not isolate the effect of window length or prove distillation helps.
Exact model, data and executed-worker hashes are frozen in
[the protocol](../configs/voxceleb_teacher_comparison.json).

## Download and compatibility

Use the existing project environment and prepared inputs/checkpoint archives:

```bash
.venv/bin/python scripts/download_voxceleb_checkpoint.py
.venv/bin/python scripts/download_voxceleb_source.py
```

The public archive is linked by the official legacy WeSep model hub. The
download verifies its 261,570,027-byte length, gzip CRC, member lengths and
recorded SHA256 fingerprints. The initial fingerprints come from the HTTPS
download; no independent author-published SHA256 was available. Subsequent
evaluation additionally requires the frozen model/config hashes. The files
remain in ignored `pretrained/bsrnn_ecapa_vox1/`, with their original config.

The checkpoint requires the legacy `BSRNN` model class. The currently vendored
challenge model has a different class/interface and state layout. A separate,
unmodified WeSep `wesep_2024` source snapshot at commit
`4c899c49c300a83f9cfd0d06a4acde7894abae0c` is stored beside the teacher, with
all source hashes and original license. Teacher workers import this package in
separate OS processes. The student continues using the project's existing
vendored implementation. No existing vendor files are changed.

All 751 teacher state entries load strictly; the 27,617,800-parameter network
uses bidirectional temporal recurrent layers. Embedded encoder weights load
from the complete checkpoint; the obsolete external encoder-initialization
path is disabled at construction, as in upstream local-model inference.

## Enrollment preprocessing decision

The legacy training processor scales enrollment samples by 32768, computes
80-bin Kaldi filterbanks with 25 ms frames, 10 ms shifts and dither=1, then
subtracts each feature's temporal mean. Its saved config records these
parameters. The legacy CLI omits the scaling and dither, so simply calling that
CLI does not exactly reproduce the saved training preprocessing.

The primary comparison deliberately uses the training-aligned preprocessing,
chosen before full teacher scoring. This matches the current student's
filterbank contract. For synthetic validation, the teacher receives the exact
feature tensors captured at the student's encoder input, not a recomputation.
For REAL-T, use the same project filterbank implementation on CPU with seed 42
per trial. Each model retains its own encoder weights; the embeddings need not
be equal. The teacher's CPU-computed embedding is injected into its unchanged
separator forward call, matching the student's existing CPU-enrollment policy.

On the old 6.44 s smoke example, excluded from the 100-trial panel, a separate
CPU diagnostic compared the official legacy CLI and training-aligned outputs.
It found maximum normalized waveform difference 0.004365 and numerical SNR
47.59 dB. This is a measured preprocessing difference, not ASR scoring or proof
of equivalence over the full panel. Evidence is saved as
`legacy_preprocessing_control.json`. The main result is not presented as an
exact reproduction of legacy CLI output or the older paper's error rates.

## Synthetic validation

Re-evaluate the exact final short16 student on all 500 prepared Libri2Mix dev
mixtures / 1,000 targets. The same upstream dataset, two-worker loader,
full-utterance mode and seed 1701 are used. Before accepting each batch,
compare mixture/target/enrollment hashes and encoder feature hashes with its
original final validation trace, and reproduce its two SI-SDR scores within
1e-4 dB. Save those actual tensors, features and student predictions in an
ignored cache for the legacy teacher process.

Use FP32 CUDA evaluation, deterministic kernels, TF32 off and cuDNN
benchmarking off. Both models are in eval mode with gradients disabled.
Primary SI-SDR uses raw outputs and exactly the same target prefix: the
student's native inverse transform can omit 0–127 final samples. The teacher
returns a full-length waveform, which is cropped only for the common primary
score; its full-length score is also retained separately. No waveform peak
normalization is applied to synthetic scoring.

Every teacher and student SI-SDR is independently recomputed from the saved
waveform arrays using NumPy float64, with maximum allowed difference 1e-3 dB.
The full input and output archives are checksum-verified. The validation pool
has been inspected and may have been used by upstream checkpoint selection;
it is not an independent final test.

## Real-speech evaluation

Use the same frozen 100 English REAL-T DEV/AMI trials, without replacement.
The actual inputs, source hashes, pairings, transcripts, ASR checkpoint and
package versions match the earlier four-checkpoint comparison. Reuse the
student's archived results only after verifying its checkpoint fingerprint and
all 100 saved output WAV hashes. No student WER is estimated from the paper.

Generate and recognize every teacher output afresh. Match the student's
available waveform prefix, peak normalization to 0.9, PCM16 format, VAD-off
setting, CPU seed-42 enrollment policy and FP32 English Zipformer greedy
recognizer with four CPU threads. Report corpus WER and mean trial WER
separately, alongside edit totals, paired wins/ties/losses and meeting-family
breakdowns. The unmodified official TER evaluator checks both conditions, and
an independent edit-distance implementation verifies every saved count.

The panel covers four related AMI meeting families with shared speakers. It
does not establish performance across all English REAL-T corpora, target-absent
behavior, perceived hearing-loss intelligibility or a deployable streaming
gain policy. Teacher inference latency does not become student inference
latency, but this experiment does not yet perform distillation.

## Execute and audit

On the prepared EC2 checkout, sequentially run the student validation/export,
teacher validation and teacher REAL-T evaluation:

```bash
OMP_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  .venv/bin/python scripts/run_voxceleb_comparison.py
.venv/bin/python scripts/summarize_voxceleb_teacher.py
```

The driver requires the original short16 final run (including its config,
checkpoint and `resume_batches.jsonl`), prepared validation audio, and archived
student REAL-T WAVs/report. These large working assets are on EC2 and excluded
from Git; a fresh clone needs the earlier reproduction/setup steps first.

Raw logs, stage status, predictions and cached inputs are under
`outputs/voxceleb_teacher_20261109`. Compact scores, official tables,
provenance and executed source snapshots go to
`results/2026-11-09-voxceleb-teacher`. The synthetic cache is validation data
and must not be reused as distillation training data.

## Attribution

Teacher model and legacy code: [WeSep](https://github.com/wenet-e2e/wesep/tree/wesep_2024).
Teacher download is specified by its [official hub](https://github.com/wenet-e2e/wesep/blob/wesep_2024/wesep/cli/hub.py).
The baseline/evaluator, REAL-T/AMI and LibriMix/LibriSpeech sources remain
cited in [references.bib](../references.bib). Preserve original code licenses
and upstream speaker-encoder/checkpoint terms. Published model rankings are
motivation for this matched comparison, not substitutes for measured scores.
