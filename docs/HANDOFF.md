# Project handoff — November 7, 2026

## Current outcome

The official pretrained causal baseline runs locally on an M2 MacBook Air
(16 GB RAM). One English REAL-T DEV/AMI trial has been extracted, scored with
the official English ASR/WER functions, and used in a future-dependency audit.
This verifies the implementation and evaluation pipeline. It is preliminary
engineering progress, not a new research result or reproduction of the full
published benchmark.

The original model code, checkpoint weights and supplied checkpoint
configuration are unchanged. Our additions are environment specifications,
download/run/scoring/audit scripts, provenance records and documentation.

## Measured results

| Check | Result | Interpretation |
| --- | --- | --- |
| Pretrained extraction | 6.44 seconds of audio processed in 2.54 seconds, four CPU threads | Whole-file throughput; not streaming delay |
| English WER | Mixture 54.17% (13/24 errors); extracted 4.17% (1/24) | Strong improvement on this single trial |
| Remaining extracted-transcript error | Omitted standalone `w` in supplied reference | Reference unchanged; no manual correction of scores |
| Raw model future dependence | REAL-T: 23.25–25.56 ms; synthetic including hop sweep: 23.50–27.44 ms, threshold 1e-5 | Window-sized future access remains |
| Whole-file peak normalization | Changing later input also changes output at sample 0 | Must be removed from the online path or replaced with past-only gain control |
| Repeatability | Enrollment dither changes repeated predictions; fixed RNG gives identical repeats | Cache one enrollment embedding / control randomness in comparisons |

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

This section is an addition; the rest of this handoff is unchanged. It covers
the first part of "Next work" item 1 below.

Original-window stateful streaming is implemented in `scripts/streaming_tse.py`
and checked by `scripts/validate_streaming.py`. It reuses the unchanged vendored
modules and weights, carries the time-direction LSTM state, emits raw output
(no whole-file normalization) and computes the enrollment embedding once.

- Matches whole-file inference to float32 rounding for every push size tested
  (SNR ≥ 123 dB, including start and end of signal).
- Output samples are released 24.0–31.9 ms after arriving: 24 ms window
  lookahead plus up to 8 ms block buffering, confirming the nominal convention.
- Compute on an M2 Air CPU: median 8.9 ms per 8 ms block (1.11× real time);
  512-sample (32 ms) pushes run at 0.66× real time. Most time is the across-band
  `band_comm` LSTM and the 32 mask heads; threads do not help.
- Still open from item 1: past-only gain control (output is raw). Optional:
  speed up the per-frame path if real-time 8 ms blocks on a laptop matter.

Details: [streaming results](../results/2026-11-07-streaming/README.md).

## Not completed

- Stateful streaming inference and measurement of per-block deadlines.
- A fixed multi-example English development evaluation set.
- An 8 ms frontend or a trained low-delay student.
- Libri2Mix training-data preparation or a verified GPU training run.
- Distillation, asymmetric-window ablations, or a latency–quality curve.

## Next work, in order

1. Implement original-window streaming: preserve RNN state and analysis /
   synthesis buffers, compute enrollment features once, and use raw output or
   past-only gain. Validate steady-state agreement with whole-file inference,
   documenting startup/end boundaries and actual output availability.
2. Select a fixed English DEV subset and score every model on the same trials.
   Keep final evaluation splits for later evaluation and keep DEV out of training.
3. Prepare valid short-delay frontend candidates. Check reconstruction and
   future dependence before committing GPU time.
4. Verify the training data path and a tiny training/save/resume run on a GPU.
5. Train the low-delay control first; then compare distillation, asymmetric
   windows, and both with matched data/training budgets.

## Compute and deadline

The milestone is Tuesday night, November 10, 2026. AWS credits were redeemed;
the Oregon EC2 G/VT quota request was last reported as case opened / pending.
No AWS instance was launched through this work. The instructors recommend one
On-Demand `g4dn.xlarge` (T4 16 GB) in `us-west-2`; four G/VT vCPUs are required.
The current upstream trainer explicitly uses CUDA/NCCL and has not been adapted
for CPU or Apple MPS training.

The discussed initial GPU configuration is **proposed, not implemented**:
causal model, one GPU, batch size 1, two workers, prefetch factor 2; retain the
original window/hop, loss and learning-rate recipe initially. Use a separate
tiny debug run (two epochs, save every epoch, one checkpoint to average).
The example training recipe defaults to noncausal and requires a separate
pretrained speaker encoder when initializing training; do not launch it unchanged.

Do local streaming/evaluation work while waiting. If GPU access is delayed,
ask course staff about available course compute; a full trained sweep by the
milestone cannot be assumed. The milestone rubric has not been reviewed here.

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
