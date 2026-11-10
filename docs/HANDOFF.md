# Project handoff — updated November 9, 2026

## Current outcome

The released causal baseline approximately reproduces full-DEV TER
(0.69984 versus published 0.705). Three 512-update adaptation pilots and
their validation/save/resume checks are complete. A shorter-window prototype
reduces measured sample waiting, and the four-checkpoint real-speech comparison
below now adds preliminary quality evidence. Current reports and final models
are local and on the shared EC2. Code, configurations and compact reports are
published in this repository; large data and checkpoints remain outside Git.
Publication notes inside earlier experiment sections describe their original
completion state.

## Four-checkpoint REAL-T comparison — latest outcome

On the same frozen 100 English AMI mixtures, word-weighted WER is **61.58%
released32, 63.64% adapted32, 57.23% adapted16 and 60.75% lower-LR adapted32**.
Every extracted condition was newly generated and scored; all 400 output
hashes, edit counts and matched enrollment embeddings pass AWS and local
auditing. The released control matches the earlier 100 audio files and
transcripts exactly. Short-window restoration uses the frontend-aware loader.

The short window has lower aggregate WER despite lower synthetic SI-SDR, but
its gain is concentrated in EN2002: all three other meeting families get worse.
Mean trial WER gains are smaller than word-weighted gains. This is a bounded,
single-seed AMI pilot using offline output normalization, not proof of improved
quality across real conversations or total streaming latency.
[Report, tables and plot](../results/2026-11-09-real-t-checkpoints/README.md),
[protocol and commands](REAL_T_CHECKPOINT_COMPARISON.md).

The root disk and filesystem are now expanded to **150 GiB**, with about
**74 GiB free** after evaluation. The separate 109 GiB instance-store space
is temporary and erased on stop. No data, models or CUDA installations were
removed. All GPU jobs are finished; the shared instance remains running and
idle. Next training experiment: the missing short-window/lower-LR cell.
Broader prespecified English-corpus and causal-gain evaluations are still needed.

## Lower-LR original-window follow-up — previous synthetic validation test

The original-window model was warm-started again from the released checkpoint
with the same 512 updates, actual training batches, seeds and all 500 validation
mixtures, reducing LR from **1e-4→5e-5** to **1e-5→5e-6**. Validation SI-SDR is
**8.6515→8.6816→8.7033 dB** at updates 0/256/512. The previous fine-tune ended
at 8.0684 dB. This is +0.6349 dB over the earlier adaptation, but only +0.0518 dB
over the unchanged checkpoint; treat the latter as a small conditional gain.

All 2,012 paired batches and encoder inputs match; initial scores are identical.
Source hashes, fixed encoder state, exact fresh-process resume, Adam steps and
actual tenfold saved-LR ratios pass. This supports using gentler adaptation for
the original control on this protocol, not an optimal LR or improved real-world
WER. The short-window lower-LR comparison remains untested.
[Results/curves](../results/2026-11-09-lower-lr/README.md),
[protocol and reproduction](LOWER_LR_PILOT.md).

Final checkpoint: `runs/lower_lr_original32_20261109/models/checkpoint_2.pt`,
local and on EC2. Midpoint archived locally; only the new remote copy was
removed after verification/guarded resume. At that stage about **1.2 GiB**
was free; the later storage expansion above resolves that constraint.
No commits or pushes were made.

## Matched window training — prior pilot

The 16 ms active window is integrated into the project training entry point,
with FFT512, all pretrained tensor shapes retained, explicit checkpoint frontend
metadata and a guard against wrong-window resume. Both AWS pilots completed
**512 updates** on identical batches from 497 distinct training mixtures.
On all 500 prepared validation mixtures, SI-SDR is **8.65→8.07 dB** for the
original 32 ms window and **-1.99→4.99 dB** for the 16 ms window. Short-window
adaptation recovers 6.98 dB but remains 3.07 dB below the equally trained control.
The original control regresses 0.58 dB; review the recipe before longer training.

All actual batch and encoder-input-feature hashes match across windows. Both
GPU runs keep encoder parameters/statistics fixed and restore model, Adam,
scheduler, scaler and frontend exactly in fresh processes. Trained checkpoints
also pass CPU raw streaming/whole-file parity and future-prefix checks. Sample
waiting is 24–31.94 versus 8–15.94 ms, excluding compute/audio I/O. This is a
single-seed synthetic-data pilot, not adapted REAL-T WER or convergence.
[Full evidence and curves](../results/2026-11-09-matched-windows/README.md),
[integration and reproduction](MATCHED_WINDOW_PILOTS.md).

Code, documentation and compact results are local and on the shared EC2,
**not committed or pushed**. Both final full checkpoints are retained at
`runs/matched_windows_20261109/{original32,short16}/models/checkpoint_2.pt`.
Midpoints are archived locally; only their verified remote copies were removed
for space. Prepared data and historical files remain intact. The subsequent
REAL-T comparison and resolved storage state are documented above. The
production original-window streamer remains unchanged;
the fixed-FFT prototype provides the validated short-window scheduler.

## Full-DEV TER — unchanged checkpoint

All **1,991 official DEV pairs** have now been evaluated with the unchanged
causal checkpoint and native official extraction function. Mean trial TER is
**0.69984**, versus the paper's **0.705**: close, but not an exact match at the
reported precision. Both the full official evaluator and independent checks of
all edit counts/audio hashes pass. The 0.516-percentage-point gap remains
unexplained; no model improvement is claimed. CHiME6 is the weakest corpus at
0.8483; full English mean trial WER is 0.7342 and Mandarin CER is 0.6394.
[Results and evidence](../results/2026-11-09-full-dev/README.md),
[reproduction protocol](FULL_DEV_REPRODUCTION.md).

The full run uses native GPU enrollment and continuous corpus-wise RNG, unlike
the fixed per-trial CPU-enrollment pilot. Its predictions can differ; on the
same prior 100 pairs, token-weighted WER is 62.45% versus 61.58%. Multiple
runtime choices differ, so the cause is not isolated. Historical pilot scores
remain preserved. Later shorter-window adaptation is described above.

Current additions and results are available locally and in the shared EC2
checkout, **not yet committed or pushed**. The full job has finished and the
GPU is idle. EC2 remains running, with approximately **1.2 GiB** root space
free; review storage before larger training. The training audio remains intact.

## Fixed-FFT frontend investigation — local only

Keeping the FFT at 512 while shortening the active Hann window preserves all
257 frequency bins, 32 bands and 948 full-checkpoint state entries. This avoids
weight resizing/reinitialization; shrinking the FFT itself would change 160
separator tensor shapes. A separate local prototype tests the framing and
reuses the original streamer state machine without editing that streamer or
the vendored model. [Investigation and timing details](FIXED_FFT_FEASIBILITY.md).

For the 16 ms active window with 8 ms input pushes, measured sample waiting is
8–15.9375 ms, versus 24–31.9375 ms for the original 32 ms window, excluding
compute and audio I/O. The intermediate 24 ms window has an additional 4 ms
input-push alignment penalty. These are frontend/streaming feasibility results;
the subsequent adaptation results are described above. The probe, integration
and documentation are available locally and on EC2, not committed/pushed.

A prespecified 20-trial English DEV/AMI evaluation is now complete: corpus WER
58.19% mixture → 56.29% extracted (490 → 474 errors / 842 reference words).
Twelve trials improved, two tied and six worsened. This broader pilot shows a
much more modest gain than the original single successful example; no trials
were replaced after scoring. [Protocol](DEV20_EVALUATION.md) and
[full results](../results/2026-11-09-dev20/README.md) are versioned.

The original model code, checkpoint weights and supplied checkpoint
configuration are unchanged. Our additions are environment specifications,
download/run/scoring/audit scripts, a stateful streaming wrapper, provenance
records and documentation.

## Expanded evaluation and prepared training data — November 9

The unchanged baseline has now been evaluated on 100 distinct English AMI DEV
mixtures, retaining the original 20 pairings. Corpus WER was **63.84% → 61.58%**
(2,939 → 2,835 errors / 4,604 words): 53 improved, 11 tied, 36 worsened.
All original 20 transcripts and scores matched exactly on the T4. The additional
80 alone scored 65.10% → 62.76%. This confirms an uneven, modest average benefit;
it does not fix the failures or establish a latency–quality result. Only four
meeting families are represented; EN2002 worsens slightly in aggregate.
[Protocol](DEV100_EVALUATION.md), [scores and breakdowns](../results/2026-11-09-dev100/README.md).

A larger clean Libri2Mix subset is prepared and checked on the shared EC2:
**5,000 train / 500 dev / 500 reserved test mixtures**, 251/40/40 speakers,
zero cross-split speaker/source overlap, and enrollment utterances excluded
from all selected mixture sources. Nine actual loader/collate batches passed
shape, finiteness and target-sum checks. Training uses random enrollment pools
and three-second crops; opt-in dev validation uses full utterances and fixed
enrollment. The new cue files explicitly declare guaranteed audio, as required
by the upstream collator. All 11 local regression/unit tests pass.
[Preparation and training instructions](LIBRIMIX_DATA.md),
[evidence](../results/2026-11-09-librimix-data/README.md).

After preparation, the bounded matched pilots above were completed. These sources may have appeared in
baseline pretraining/checkpoint selection; the split separation applies to our
future updates. This is a deterministic subset with a custom enrollment protocol,
not full published-training reproduction. The dataset audio is on EC2 under
`/home/ubuntu/cs230_target_speaker_extraction/data/librimix_subset5000`.
The instance was restarted for this task. After the subsequent full-DEV run,
about 1.5 GiB of root disk remains after retaining both final pilot checkpoints.
Review storage before longer training.

## Measured results

| Check | Result | Interpretation |
| --- | --- | --- |
| Pretrained extraction | 6.44 seconds of audio processed in 2.54 seconds, four CPU threads | Whole-file throughput; not streaming delay |
| English WER | Mixture 54.17% (13/24 errors); extracted 4.17% (1/24) | Strong improvement on this single trial |
| Remaining extracted-transcript error | Omitted standalone `w` in supplied reference | Reference unchanged; no manual correction of scores |
| Raw model future dependence | REAL-T: 23.25–25.56 ms; synthetic including hop sweep: 23.50–27.44 ms, threshold 1e-5 | Window-sized future access remains |
| Whole-file peak normalization | Changing later input also changes output at sample 0 | Must be removed from the online path or replaced with past-only gain control |
| Repeatability | Enrollment dither changes repeated predictions; fixed RNG gives identical repeats | Cache one enrollment embedding / control randomness in comparisons |
| GPU inference | 6.44-second example in 0.2145 seconds warm; first call 24.57 seconds | Whole-file throughput, not streaming latency |
| Training/save/resume smoke | 32 updates, checkpoint, fresh-process restoration, 32 more updates; all 12 assertions passed | Model/Adam/scheduler/disabled-scaler restoration verified |
| Twenty-trial English DEV/AMI pilot | Corpus WER 58.19% → 56.29%; 12 improve / 2 tie / 6 worsen | Untouched official checkpoint; limited AMI slice, not the whole benchmark |
| New fixed-encoder policy | All 221 encoder state entries unchanged while separator updates on CPU | Future training policy; does not change baseline eval-mode inference |

See the [checked-in evidence](../results/2026-11-07/README.md) for exact inputs,
source versions, hypotheses, error counts, hashes, thresholds and control checks.
The [reproduction guide](REPRODUCE.md) contains complete setup/run commands.

## Important decisions and limitations

- The model is `spk_emb_causal_100`, with a 512-sample analysis window and
  128-sample hop at 16 kHz (32/8 ms). The nominal challenge convention is
  24 ms algorithmic delay plus 8 ms buffering; our audit estimates future
  dependence, not physical or streaming latency.
- The test trial is `EN2002d_mixture_590.94_597.38`, paired with enrollment
  `EN2002a_FEO072_816.53_822.42`, target `FEO072`. It has three speakers and
  5.2 seconds of overlap. It was selected as a short functional check, not a
  representative benchmark sample.
- Both audio conditions use the same official English Zipformer, FP32 weights,
  greedy decoding and transcript normalization. ASR errors reflect both the
  extraction and the recognizer. Speaker similarity, activity F1 and DNSMOS
  were not run.
- Resetting RNG and temporarily disabling dither were audit controls. They did
  not change the existing extraction result or saved model configuration.
- All 17 perturbations had identical raw-output prefixes more than 32 ms
  before the input change. Threshold sensitivity remains: smaller thresholds
  detect earlier changes, so these are not exact delay bounds.
- Shortening `win` changes FFT bins and band dimensions. Directly setting it
  to 128 samples creates zero-width low-frequency bands in this code. An 8 ms
  hop is also not an 8 ms algorithmic delay. A shorter-delay frontend requires
  design/validation and likely retraining or fine-tuning.

## Streaming update — November 7, 2026 (added by Mia Lapiere)

Original-window stateful streaming is implemented in `scripts/streaming_tse.py`
and checked by `scripts/validate_streaming.py`. It reuses the unchanged vendored
modules and weights, carries the time-direction LSTM state, emits raw output
(no whole-file normalization) and computes the enrollment embedding once.

- Matches whole-file inference to float32 rounding for every push size tested
  (SNR ≥ 123 dB, including start and end of signal).
- Output samples are released 24.0–31.9 ms after arriving: 24 ms window
  lookahead plus up to 8 ms block buffering, confirming the nominal convention.
- The original run reported median 8.9 ms per 8 ms block (1.11× real time)
  and 0.66× real time for 32 ms pushes. A November 8 local rerun was slower:
  17.7 ms per 8 ms block and 1.38× real time for 32 ms pushes. These are
  observations under each run's conditions, not a real-time guarantee.
- Validation now fails on wrong lengths, non-finite output, numerical error
  above 3e-6, non-repeatable enrollment, or a changed already-released prefix.
  It includes future-audio perturbations, irregular chunks, reset, and flush.
- Output remains raw; past-only gain is optional if volume adjustment is needed.
  The class currently uses CPU tensors. It does not provide microphone playback
  or measure physical audio-device latency.
- The old `run_local_example.py` still performs offline whole-file peak
  normalization. Latency experiments must use `StreamingTSE` and must not
  reintroduce whole-file normalization downstream. The original 32 ms window
  still requires finite lookahead; the 4/8/16 ms delay candidates are not built.

Details: [original streaming results](../results/2026-11-07-streaming/README.md)
and [local review and hardened validation](../results/2026-11-08-streaming-validation/README.md).

## Training smoke update — November 8, 2026

See [tiny training instructions](TINY_TRAINING.md) and
[evidence](../results/2026-11-08-tiny-training/README.md). The original upstream
trainer ran on one T4 with the released causal checkpoint, original 32/8 ms
frontend, batch size 1 (collated into two target examples), two workers,
prefetch 2, FP32, and a debug 1e-4 initial LR. Encoder parameters were frozen;
their values came from the complete checkpoint, avoiding an external encoder
initialization dependency for this warm-started check.

All 64 gradient/loss checks were finite, optimizer steps continued 32 → 64,
and all checkpoint states matched exactly on restoration. Peak PyTorch
allocated GPU memory was 4.06 GiB; train-loop averages were 0.714 and 0.606
seconds/update. Training loss improved (-14.591 → -16.779), while the tiny
validation loss worsened (-0.269 → +0.155). No quality improvement is claimed.

The custom fixture has 16 unique three-second LibriSpeech train.100 mixtures,
repeated twice per epoch, and four validation mixtures using two other speakers.
It is not official LibriMix and uses no REAL-T training audio. The complete
checkpoint may already have seen all these speakers in pretraining.
Frozen encoder parameters still permit upstream train-mode BatchNorm buffer
updates in that historical run. New project training now enforces a fixed
encoder in eval mode; [policy and CPU verification](TRAINING_POLICY.md) are
documented separately. Epoch-boundary
state restoration is verified, but exact RNG/data-loader replay is not.

## Not completed

- Reliable real-time execution on the tested laptop, physical audio-device
  latency measurement, and optional past-only gain control.
- An 8 ms frontend or a trained low-delay student.
- Full Libri2Mix corpus preparation and a benchmark training run; the verified 5,000/500/500 subset is ready.
- Distillation, asymmetric-window ablations, or a latency–quality curve.

## Next work, in order

1. Use the validated original-window streaming path for latency comparisons.
   Keep sample availability, processing time, and device buffering separate;
   check deadlines on the intended deployment hardware. The implementation
   and initial state/boundary/future-audio checks are complete.
2. Reuse the frozen 100-mixture English DEV/AMI evaluation for controlled comparisons. Keep DEV out of training and reserve final
   test splits. Measure the raw/causal-gain streaming path before assuming its
   ASR score matches the offline-normalized baseline.
3. Prepare valid short-delay frontend candidates. Check reconstruction and
   future dependence before committing GPU time.
4. Use the prepared Libri2Mix subset for a controlled fine-tuning run after
   reviewing disk capacity. Apply the fixed-encoder and validation policies consistently.
5. Train the low-delay control first; then compare distillation, asymmetric
   windows, and both with matched data/training budgets.

## Compute and deadline

The milestone is Tuesday night, November 10, 2026. AWS credits were redeemed;
the user reported the Oregon EC2 G/VT quota increase approved on November 8.
Verify the applied quota has at least four available vCPUs in `us-west-2`.
The user launched the shared instance; its PyTorch environment and tiny
training run are now verified. The instructors recommend one
On-Demand `g4dn.xlarge` (T4 16 GB) in `us-west-2`; four G/VT vCPUs are required.
The current upstream trainer explicitly uses CUDA/NCCL and has not been adapted
for CPU or Apple MPS training.

The earlier policy and DEV20 checks ran locally while EC2 was stopped.
EC2 was subsequently restarted on November 9 for DEV100 and data preparation.
The current task scripts/policies are staged there; see the update above.
The remote Git base remains the older checkout plus these transferred files;
run artifacts record exact script hashes. No Git push/merge was performed.

The causal, one-GPU, batch-size-1, two-worker, prefetch-2 configuration is now
implemented for the two-epoch smoke check, retaining original window/hop/loss.
Its debug warm-start LR is 1e-4; the untouched full recipe starts at 1e-3.
The example recipe still defaults to noncausal and an external pretrained
speaker encoder path; do not launch it unchanged. The smoke check instead
loads all weights from the complete released model with encoder parameters frozen.

The course-guide launch settings are: Amazon-published Deep Learning Base
OSS Nvidia Driver GPU AMI (Ubuntu 24.04), x86_64, one On-Demand `g4dn.xlarge`,
an RSA `.pem` key, public subnet/public IP, SSH from My IP only, and the AMI's
default root EBS size or larger (`gp3` where offered). Keep port 8888 closed.
After SSH as `ubuntu`, check `nvidia-smi` and disk space. The course guide's
Python 3.12/TensorFlow neural-style example is not our project's environment;
the separately verified Python 3.10/PyTorch CUDA environment is documented in
[AWS setup](AWS_GPU_SETUP.md). GPU inference and the tiny training/save/resume
job passed. The existing macOS lockfiles are not AWS GPU lockfiles; the tested
Linux snapshots are `requirements-aws-inference.lock.txt` and
`requirements-aws-training.lock.txt`. Stop EC2 when idle; EBS storage
continues to incur charges. The milestone rubric has not been reviewed here.

## Repository layout

- `vendor/wesep-real-tse/`: pinned original model code.
- `vendor/real-tse-evaluation/`: pinned official evaluator; MIT license retained.
- `configs/`, `upstream.json`: source revisions, official URLs and expected hashes.
- `scripts/`: project wrappers, data download, scoring and audit entry points.
- `requirements-*.txt`, `constraints-build.txt`: local environment records.
- `results/2026-11-07/`: compact saved evidence available directly from GitHub.
  It includes the three short audio clips for listening without setup.
- `pretrained/`, `data/`, `outputs/`, `.venv/`: local assets/generated files,
  excluded from Git and reproducible with the guide's commands.

Original source and dataset citations, including the underlying AMI corpus,
are in [references.bib](../references.bib). No scientific novelty is claimed
for using these pretrained models or evaluation tools.
