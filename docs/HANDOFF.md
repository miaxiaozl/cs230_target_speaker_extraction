# Project handoff — updated November 9, 2026

## Current outcome

The official pretrained causal baseline runs locally on an M2 MacBook Air
(16 GB RAM). One English REAL-T DEV/AMI trial has been extracted, scored with
the official English ASR/WER functions, and used in a future-dependency audit.
Original-window stateful streaming and its validation are now implemented on
this branch. The AWS T4 environment, GPU inference, and a 64-update
training/save/resume smoke check also passed. This verifies implementation and
basic training infrastructure. It is preliminary
engineering progress, not a new research result or reproduction of the full
published benchmark.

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
- Full Libri2Mix training-data preparation and a benchmark training run.
- Distillation, asymmetric-window ablations, or a latency–quality curve.

## Next work, in order

1. Use the validated original-window streaming path for latency comparisons.
   Keep sample availability, processing time, and device buffering separate;
   check deadlines on the intended deployment hardware. The implementation
   and initial state/boundary/future-audio checks are complete.
2. Reuse the fixed 20-trial English DEV/AMI pilot for controlled comparisons;
   broaden coverage as appropriate. Keep DEV out of training and reserve final
   test splits. Measure the raw/causal-gain streaming path before assuming its
   ASR score matches the offline-normalized baseline.
3. Prepare valid short-delay frontend candidates. Check reconstruction and
   future dependence before committing GPU time.
4. Expand training data/storage beyond the verified smoke fixture. Apply the
   fixed-encoder policy consistently in longer controlled training runs.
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

The user reported stopping EC2 on November 9. The current policy and DEV20
checks ran locally; the instance was not restarted. Its saved checkout must
be synced after restart to use the latest project training policy.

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
