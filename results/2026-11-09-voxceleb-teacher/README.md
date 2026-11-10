# VoxCeleb BSRNN versus the 8 ms student — November 9, 2026

The unchanged public **VoxCeleb1 BSRNN is substantially stronger than our current
short-window student on both matched evaluations**. This supports trying it
as a distillation teacher. It does not yet show that distillation improves the
student or that the student can attain the teacher's scores.

| Matched evaluation | Current short16 student | VoxCeleb teacher | Teacher advantage |
|---|---:|---:|---:|
| 500 synthetic dev mixtures / 1,000 targets, mean SI-SDR ↑ | 4.9939 dB | 16.8362 dB | +11.8423 dB |
| 100 English REAL-T DEV/AMI trials, word-weighted WER ↓ | 57.2328% | 44.5265% | −12.7063 percentage points |
| Same REAL-T trials, mean trial WER ↓ | 64.1086% | 52.3155% | −11.7931 percentage points |

The unprocessed mixture scores 63.8358% word-weighted WER. The teacher makes
2,050 edits versus the student's 2,635, over the same 4,604 reference words:
585 fewer edits, or 22.20% relative WER reduction. It improves 71 trials, ties
8 and worsens 21. Its synthetic SI-SDR is higher for 977/1,000 targets and
488/500 mixture-level means. These are measured project results, not the older
paper's published metrics or full-DEV TER.

![Matched teacher/student comparison](comparison.png)

## Real-conversation breakdown

| AMI meeting family | Trials | Student WER | Teacher WER |
|---|---:|---:|---:|
| EN2002 | 49 | 50.45% | 38.15% |
| ES2004 | 30 | 69.40% | 53.83% |
| IS1009 | 9 | 36.99% | 27.40% |
| TS3003 | 12 | 82.04% | 73.48% |

The aggregate advantage occurs in every family, unlike the earlier short-window
versus released-baseline comparison, whose gain was concentrated in EN2002.
Nevertheless, teacher WER remains high, TS3003 remains difficult, and 21
individual trials regress. The 100 mixtures share speakers and meeting
conditions across only four families; they are not 100 independent meetings.

## Which models and what changed

- **Student:** the existing 512-update short16 final checkpoint. Active Hann
  window 16 ms, FFT512, hop128 at 16 kHz; nominal window-minus-hop delay 8 ms.
  This is not the released 32 ms checkpoint or a newly distilled model.
- **Teacher:** public `bsrnn_ecapa_vox1`, an older noncausal six-block BSRNN with
  ECAPA speaker encoder, 32 ms Hann window and 8 ms hop. All 751 saved state
  entries load strictly using the matching official legacy source. Its temporal
  layers and normalization can access future audio, so it is an offline teacher.
- **Updates in this experiment:** zero. No fine-tuning, distillation, validation
  model selection, reserved-test evaluation or student latency change.

The teacher needs a separate pinned legacy implementation rather than the
current challenge model loader. Its embedded speaker-encoder weights are
included in the checkpoint. We preserve the original configuration and disable
only its obsolete external encoder-initialization path before strict loading.

The legacy CLI's enrollment filterbanks differ from its saved training recipe.
We chose **training-aligned preprocessing before full scoring**: scale waveform
by 32768; 80 mel bins, 25 ms frame, 10 ms shift, dither 1, temporal mean
normalization. Synthetic teacher inputs use the student's exact cached
filterbank tensors. REAL-T uses the same filterbank implementation and seeded
CPU enrollment policy, with each checkpoint's own encoder. An excluded smoke
diagnostic found a 0.004365 maximum normalized waveform difference and 47.59 dB
numerical SNR between native-CLI and training-aligned teacher outputs. This
comparison is explicitly not an exact legacy-CLI or published-score reproduction.

## Matching and independent verification

The student was freshly re-evaluated on the original final validation sequence.
All 500 actual mixture, target, enrollment and encoder-input feature hashes
match the original run. **Every prior per-target score reproduced exactly**
in the AWS run, retaining mean SI-SDR 4.9938902927 dB. The teacher then receives
those same actual inputs/features, including identical enrollments.

Primary SI-SDR uses raw outputs and the same student-available waveform prefix;
the native student can omit 0–127 ending samples. The teacher's full-length
secondary score is 16.8349589006 dB, so tail matching does not explain the gap.

For REAL-T, all 100 teacher WAVs and transcripts are new. The student's existing
100 WAV hashes, matching checkpoint, pairings, transcripts and settings were
verified before its archived scores were reused. Both use the same waveform
prefix, peak normalization to 0.9, PCM16 output, VAD-off setting, pinned FP32
English Zipformer and four-thread CPU greedy decoding. The original official
TER evaluator verifies both scored conditions.

All raw synthetic inputs/predictions and teacher WAVs are archived **locally and
on persistent EC2 storage**, outside Git. AWS and local audits independently
recomputed all 1,000 scores per model from waveform arrays using NumPy float64,
verified all teacher WAV hashes and recomputed every REAL-T edit count. Maximum
SI-SDR disagreement with the primary FP32 metric is 0.0000091 dB for the student
and 0.0002134 dB for the teacher, below the prespecified 0.001 dB threshold.

## Evidence and reproduction

- [Full protocol and commands](../../docs/VOXCELEB_TEACHER_COMPARISON.md),
  [frozen protocol](protocol.json), [stage completion](run_status.json).
- [Local audit and aggregates](analysis.json), [AWS audit](analysis_aws.json),
  [synthetic per-mixture scores](synthetic_scores.csv),
  [REAL-T per-trial scores](real_t_scores.csv).
- [Fresh student synthetic report](student_synthetic.json),
  [teacher synthetic report](teacher_synthetic.json),
  [teacher REAL-T report, including references and transcripts](teacher_real_t.json).
- Official [teacher TER](teacher/TER.csv), [student TER](student/TER.csv),
  predictions and ground truth are retained alongside the reports.
- [Checkpoint provenance](checkpoint_provenance.json),
  [original teacher configuration](teacher_config.yaml),
  [legacy source provenance](legacy_source_provenance.json), executed wrappers
  in `source/`, environment snapshots and file checksums record the exact run.

On the prepared project environment:

```bash
.venv/bin/python scripts/download_voxceleb_checkpoint.py
.venv/bin/python scripts/download_voxceleb_source.py
OMP_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  .venv/bin/python scripts/run_voxceleb_comparison.py
.venv/bin/python scripts/summarize_voxceleb_teacher.py
.venv/bin/python scripts/plot_voxceleb_comparison.py
```

Ignored raw evidence is in `outputs/voxceleb_teacher_20261109/`: the 500
`validation_inputs/*.npz`, 500 `teacher_validation_outputs/*.npz`, 100
`real_t/audio/*.wav`, per-trial cache, logs and environment snapshot. These
assets total about 1.3 GB and must not be repurposed as training data. The
student's older REAL-T audio/report remain in
`outputs/real_t_checkpoint_comparison_20261109/short16/`.

AWS execution completed in about 22 minutes including startup/scoring, without
changing the teammate's process. The shared instance remains running; this
evaluation needs no further GPU time. Coordinate with the teammate before
stopping it.

## Interpretation and next experiment

This is a more credible teacher candidate than the weakly separated causal
and noncausal challenge pair: it demonstrates a large measured advantage on
the actual student validation tasks. The cause is not isolated—training data,
architecture, full-recording context and optimization history all differ.
These development sets have already been inspected; upstream checkpoint
selection may also have used Libri2Mix dev. A wider held-out evaluation remains
necessary before broad generalization claims.

The follow-up [matched distillation pilot](../2026-11-09-distillation-pilot/README.md)
compares clean-only and clean-plus-teacher training on identical batches, budget
and student initialization. It keeps the teacher frozen and out of deployment,
uses training data separate from validation, and checks both students under
the same quality and future-dependency protocol. Its small gain over the control
does not recover the starting student's REAL-T WER. The missing short-window
lower-learning-rate warm-start control remains separate. A large teacher gap
does not guarantee a distillation benefit or eliminate the student's information limit.

Model/code attribution: [official WeSep legacy repository](https://github.com/wenet-e2e/wesep/tree/4c899c49c300a83f9cfd0d06a4acde7894abae0c)
and [official model hub](https://github.com/wenet-e2e/wesep/blob/4c899c49c300a83f9cfd0d06a4acde7894abae0c/wesep/cli/hub.py).
Dataset, toolkit and evaluator citations are in [references.bib](../../references.bib).
Publication flags in the preserved provenance describe experiment completion;
see Git history and the [current handoff](../../docs/HANDOFF.md) for subsequent publication.
