# Target speaker extraction at low latency

CS230 project by Mia Xiao and Mia Lapiere. We study quality versus latency
for target speaker extraction, with knowledge distillation and asymmetric
analysis/synthesis windows as proposed interventions.

## Start here

- [Teammate handoff](docs/HANDOFF.md): completed work, findings, limitations and next tasks.
- [Reproduction guide](docs/REPRODUCE.md): fresh-machine setup and commands for each experiment.
- [Experiment index](results/README.md): main findings, comparisons, report links and next experiments.

Latest result: [all four checkpoints on the same 100 English REAL-T/AMI mixtures](results/2026-11-09-real-t-checkpoints/README.md)
score **61.58% WER released32, 63.64% adapted32, 57.23% adapted16, and 60.75%
lower-LR adapted32**. Lower is better. The shorter window has the lowest
aggregate WER despite lower synthetic SI-SDR, but its gain is concentrated in
one meeting family; the other three get worse. All 400 output audio hashes,
edit counts and matched enrollment embeddings pass independent audits. The
released control reproduces the earlier evaluation exactly.
[Protocol and reproduction](docs/REAL_T_CHECKPOINT_COMPARISON.md).

Training follow-up: a [10× lower-LR original-window pilot](docs/LOWER_LR_PILOT.md)
scores **8.70 dB SI-SDR** after the same 512 updates, versus **8.07 dB** with the
previous schedule and **8.65 dB** for the unchanged checkpoint. All actual data
and conditioning traces match. The lower rate largely avoids the earlier
regression; its gain over the unchanged model is small.
[Comparison, curves and evidence](results/2026-11-09-lower-lr/README.md).
This follow-up changes no window/latency setting and does not retrain the short-window arm.

Full-DEV update: the unchanged causal checkpoint scores **TER 0.69984** on all
**1,991 official pairs**, compared with the published **0.705**. This is a close
approximate reproduction, not an exact match or a model improvement.
[Protocol](docs/FULL_DEV_REPRODUCTION.md) and
[complete results, checks and limitations](results/2026-11-09-full-dev/README.md)
are included here; raw audio and checkpoints are archived locally and on EC2.

Matched-window training update: [512-update AWS pilots](docs/MATCHED_WINDOW_PILOTS.md)
are complete for 32 ms and 16 ms active windows, retaining FFT512 and all
pretrained tensor shapes. On 500 validation mixtures, SI-SDR changes
**8.65→8.07 dB** for the original and **-1.99→4.99 dB** for the short window.
The short model recovers substantially but remains 3.07 dB below the equally
trained control. Both pass exact GPU save/resume and trained streaming parity.
[Results and curves](results/2026-11-09-matched-windows/README.md).

Current status: the unchanged pretrained baseline has been evaluated on
[100 distinct English DEV/AMI mixtures](docs/DEV100_EVALUATION.md), with corpus
WER **63.84% → 61.58%** (53 improved / 11 tied / 36 worse). A verified
[5,000/500/500 Libri2Mix training/dev/test subset](docs/LIBRIMIX_DATA.md) is ready
on EC2. Bounded matched adaptation pilots are complete; full-pool/converged
training, broader adapted REAL-T scoring, distillation and a multi-point latency–quality
curve remain pending. The unchanged-checkpoint benchmark scores above remain
separate from these newly adapted models.

November 9: [20 prespecified English DEV/AMI trials](docs/DEV20_EVALUATION.md)
gave corpus WER **58.19% → 56.29%**, with 12 improved, 2 tied and 6 worse trials.
The [fixed speaker-encoder training policy](docs/TRAINING_POLICY.md) now freezes
BatchNorm statistics as well as parameters; CPU integration checks passed.

Update (Mia Lapiere, November 7, 2026): original-window stateful streaming is
now implemented and reproduces whole-file inference; see the
[streaming results](results/2026-11-07-streaming/README.md).

November 8 follow-up: validation now fails on incorrect output and checks that
future input cannot change already-released samples. See the
[validation results](results/2026-11-08-streaming-validation/README.md).
The EC2 GPU quota increase is approved and the shared GPU environment is ready.

AWS update: the [GPU environment and first inference check](docs/AWS_GPU_SETUP.md)
are complete; [results and output audio](results/2026-11-08-aws-gpu/README.md)
are available directly in the repository. The
[tiny training/save/resume check](docs/TINY_TRAINING.md) also passed, with
[logs, configurations and results](results/2026-11-08-tiny-training/README.md).

## Baseline copy

`vendor/wesep-real-tse/` is a complete source snapshot of the official
[WeSep REAL-TSE baseline](https://github.com/REAL-TSE/wesep-real-tse), excluding
its Git metadata. Its files and copyright notices are unchanged. The exact
source revision is recorded in `upstream.json`. Preserve this reference until
baseline inference and training are verified; keep experiment configurations
and wrappers outside it initially. Later model changes should be explicit Git
diffs against this revision, with provenance updated accordingly.

This project repository is `origin`; the official source is `upstream` in the
initial local workspace. Git remotes are local settings, so teammates may add
`upstream` themselves. This is a source copy, not a GitHub fork or a submodule;
ordinary clones of our repository include the baseline files.

## Source attribution and citation

The baseline implementation in `vendor/wesep-real-tse/` was written by the
upstream WeSep / REAL-TSE contributors. It is reused code, not an original
implementation by this project's authors. Our initial additions are the
project documentation, source-version record, repository settings and inference
wrapper. Research modifications will be identified separately as they are made.

- **Code source:** [REAL-TSE/wesep-real-tse](https://github.com/REAL-TSE/wesep-real-tse).
- **Copied revision:** [`d9ed77d788e9bc8ca08d15854defe404e4593773`](https://github.com/REAL-TSE/wesep-real-tse/tree/d9ed77d788e9bc8ca08d15854defe404e4593773).
- **Toolkit paper:** Shuai Wang, Ke Zhang, Shaoxiong Lin, Junjie Li, Xuefei Wang,
  Meng Ge, Jianwei Yu, Yanmin Qian, and Haizhou Li. "WeSep: A Scalable and
  Flexible Toolkit Towards Generalizable Target Speaker Extraction."
  *Interspeech 2024*, pp. 4273–4277.
  [doi:10.21437/Interspeech.2024-1840](https://doi.org/10.21437/Interspeech.2024-1840).

The paper's upstream-provided BibTeX and a separate citation for the exact code
snapshot are in [references.bib](references.bib). Cite both when describing
this baseline in project reports. Dataset and other method citations should
also accompany their use in those reports.

Original copyright and license notices are retained in the copied files.
See the [upstream README](vendor/wesep-real-tse/README.md) for its licensing
statement and third-party checkpoint terms.

## Local Mac CPU environment

Use Python 3.10 for the local CPU inference check. The separate
`requirements-inference.txt` keeps the baseline PyTorch/torchaudio versions but
uses Apple Silicon-compatible NumPy/SciPy versions. It also includes packages
that the pinned WeSpeaker dependency imports eagerly, even for unused features.
This is an adapted inference environment, not a reproduction of the upstream
training environment. `constraints-build.txt` keeps older packages compatible
with their build tools and the runtime NumPy ABI.

For a fresh setup, use a named Conda environment whose path has no spaces:

```bash
conda create --name cs230-inference --override-channels -c conda-forge python=3.10 pip -y
conda activate cs230-inference
python -m pip install --build-constraint constraints-build.txt -r requirements-inference.txt
PYTHONPATH="$PWD/vendor/wesep-real-tse" python vendor/wesep-real-tse/evaluate.py --help
```

The build-constraint option requires pip 25.3 or newer. The local environment
created in this workspace is `.venv`; its hdbscan wheel was built separately
in a temporary environment without spaces because Conda's compiler flags
break with spaces in the prefix. Named environments avoid that workaround.
Installed packages and model weights are excluded from Git. AWS GPU training
will use its own validated environment.

Local verification: dependency consistency (`pip check`), the inference CLI,
and a causal model forward pass on CPU all passed. A randomly initialized
model processed one second of synthetic input in 0.48 seconds with four CPU
threads; this excludes startup and is not a pretrained extraction benchmark.
The installed package versions are recorded in `requirements-inference.lock.txt`
for macOS arm64 / Python 3.10.22. The first pretrained inference check is recorded
below.

## First inference run

For AWS training, start from the upstream Python 3.10 setup instructions
in `vendor/wesep-real-tse/README.md`. Install a CUDA-enabled matching
PyTorch/torchaudio pair, the upstream requirements, and the pinned WeSpeaker
dependency documented there. Our tested GPU environment and training-smoke
commands are now documented in [AWS setup](docs/AWS_GPU_SETUP.md) and
[tiny training](docs/TINY_TRAINING.md). For local CPU inference, use the environment described
above. Do not assume the example training recipe works unchanged on a new machine.

Download the official `spk_emb_causal_100` checkpoint and its matching
`config.yaml` from the upstream README's checkpoint link. Put both files in
`pretrained/spk_emb_causal_100/`. Checkpoints and datasets stay outside Git.

The official [checkpoint download](https://drive.google.com/uc?export=download&id=1M4UqK2A2EeHmQ0pCevYqBgaYn3RvklgC)
is `real-tse-ckpt.zip`, approximately 1 GB, containing all four variants. Extract
the `spk_emb_causal_100` folder with its supplied configuration. Its checkpoint
already contains the extraction model's speaker-encoder parameters; the separate
speaker-encoder checkpoint path in the example training recipe is a training
setup requirement, not a second download for this full-model inference path.

From the project root, after installing dependencies:

```bash
mkdir -p outputs
bash scripts/run_baseline.sh \
  --pretrain pretrained/spk_emb_causal_100 \
  --mixture /absolute/path/to/mixture.wav \
  --enroll /absolute/path/to/enrollment.wav \
  --output outputs/baseline.wav \
  --device cuda
```

Use `--device cpu` for a CPU inference check. This wrapper only locates the
vendored package and forwards arguments; it does not change upstream inference.
The upstream CLI processes a whole file. It is not a measured streaming system.
To use the local environment without activation, prefix the wrapper command
with `PATH="$PWD/.venv/bin:$PATH"`.

## First REAL-T local inference check

The official `spk_emb_causal_100` checkpoint and its matching configuration have
been downloaded. Their original ZIP CRC values and local SHA256 checksums were
verified. Exact source information and expected hashes are recorded in
`configs/spk_emb_causal_100.json`; model files remain outside Git.

The example comes from the English AMI subset of REAL-T **DEV**, at dataset
revision `39ca3b88ffd4ce6078c1d045a3e8711fa2bd2f17`:

| Item | Value |
| --- | --- |
| Mixture | `EN2002d_mixture_590.94_597.38` (6.44 seconds) |
| Enrollment | `EN2002a_FEO072_816.53_822.42` (5.89 seconds) |
| Target speaker | `FEO072` |
| Number of speakers in mixture | 3 |
| Overlapping speech | 5.2 seconds |
| Input audio format | Original 16 kHz mono WAV |

The source CSV explicitly pairs these two recordings. Audio, the source row,
target transcript, file hashes and dataset card are saved under
`data/real_t_smoke/`. Source: [REAL-T dataset](https://huggingface.co/datasets/REAL-TSE/REAL-T).
The dataset card records its licensing and upstream corpus attribution. REAL-T
paper citations are included in `references.bib`.

Download only the required model, with the pinned SHA256 checks:

```bash
python scripts/download_causal_checkpoint.py
```

With checkpoint files in place, run from the project root:

```bash
.venv/bin/python scripts/download_first_example.py
.venv/bin/python scripts/run_local_example.py
```

The downloader retrieves only this pinned development pair and checks the audio
hashes. The runner verifies both checkpoint and audio hashes, loads the unchanged
upstream model on CPU, and saves:

- `outputs/first_local_baseline/extracted.wav`: extracted target speech.
- `outputs/first_local_baseline/run.json`: source versions, settings, timing and
  output checksums/statistics.

The first run on the M2 MacBook Air used four CPU threads: model loading took
0.45 seconds and extraction took 2.54 seconds for 6.44 seconds of input (RTF
0.394). These times exclude download/setup and extraction timing excludes model
loading and process imports. This was whole-file inference with upstream output
normalization enabled and enrollment VAD disabled. That inference-only step
established a working pipeline. The subsequent English WER check is recorded
below; SI-SDR and streaming latency have not been measured. The original
checkpoint configuration was not changed for this run.

## English word-error scoring of the first example

`vendor/real-tse-evaluation/` is an unchanged source copy of the official
[REAL-TSE-Challenge evaluator](https://github.com/REAL-TSE/REAL-TSE-Challenge),
revision `8bde4f147d452de43834b5c0a4efdb85811fd5dd`. Its original MIT license is
retained. The source and scope are recorded in `configs/evaluation_source.json`.
The ASR backend and WER/TER functions are reused from that source; our script
only supplies the two audio conditions, one reference row and local file paths,
records results, and generates an additional diagnostic word alignment.

Scoring uses the official English Zipformer release
`sherpa-onnx-zipformer-gigaspeech-2023-12-12`, sherpa-onnx 1.12.30, FP32 weights,
greedy decoding, four CPU threads, official transcript normalization and
`meeteval` word-error scoring. Both conditions use identical settings. The
reference directory contains only the selected trial, so missing predictions
for other AMI development trials do not affect this score.

| Condition | Word errors / 24 reference words | WER | Substitutions | Deletions | Insertions |
| --- | --- | --- | --- | --- | --- |
| Original mixture | 13 / 24 | 54.17% | 5 | 5 | 3 |
| Extracted target speech | 1 / 24 | 4.17% | 0 | 1 | 0 |

This is a 50-percentage-point absolute reduction and 92.31% relative WER
reduction on this trial. The extracted transcript's sole remaining error is
omitting the reference's standalone `w` token. The raw contraction `IT'D` is
expanded by the official normalizer, matching the reference's `it would`.
The supplied reference was not edited or manually corrected.

These are results for one short, previously selected functional-check example,
not an estimate of performance across REAL-T. One word error changes this
trial's WER by 4.17 percentage points. ASR errors reflect both the extraction
and recognizer. Speaker similarity, activity F1 and DNSMOS were not computed.

The local scoring environment and ASR checkpoint are installed. For a fresh
environment, install `requirements-scoring.txt` alongside the inference
requirements (prefer a named Conda environment without spaces when building
native dependencies). Download and run from the project root:

```bash
.venv/bin/python vendor/real-tse-evaluation/utils/download_zipformer.py --only en --dest "$PWD/pretrained/asr"
.venv/bin/python scripts/score_local_example.py
```

Evidence under `outputs/first_local_baseline/scoring/`:

- `results.json`: reference, both hypotheses, normalized text, official error
  counts, diagnostic alignments, model hashes, source revision and timings.
- `summary.csv`: the comparison table in machine-readable form.
- `transcripts.txt`: readable transcript comparison.
- `mixture/TER.csv` and `extracted/TER.csv`: official per-trial scoring outputs.

## Local future-dependency audit

Run locally, without training or changing upstream code/checkpoint files:

```bash
.venv/bin/python scripts/audit_local_latency.py
.venv/bin/python scripts/check_latency_controls.py
```

The main audit follows the official verifier's 8-second random input,
5-second enrollment, five perturbation positions (1.000, 2.000, 1.234, 2.346,
3.459 seconds), future perturbation scale 0.5 and primary absolute threshold
`1e-5`. It additionally tests the real DEV clip and eight positions across one
8 ms hop on synthetic input. Exact sample positions/phases are recorded. It
checks thresholds `1e-4` and `1e-6` for sensitivity and handles the no-response
case explicitly. The source procedure is the pinned evaluator's
`utils/latency_verification.py`.

These are **future-dependency estimates from whole-file calls**, not measured
input-to-output streaming latency. At each point, only future input samples
change, while enrollment and inference RNG state are held fixed. A difference
in earlier output reveals dependence on that future input.

Measured at the primary threshold:

| Condition | Observed future dependency |
| --- | --- |
| Raw model, five official positions, synthetic audio | 23.50–26.31 ms |
| Raw model, including hop-phase sweep, synthetic audio | 23.50–27.44 ms |
| Raw model, five official positions, REAL-T speech | 23.25–25.56 ms |
| Whole-file peak-normalized output, both inputs | Every tested future perturbation also changed output at sample 0 |

For example, changing REAL-T input only from 2.000 seconds onward first changes
the raw output at 1.976625 seconds (23.375 ms earlier). With the current wrapper's
whole-file peak normalization, the same future change affects output from
0.000 seconds. Actual wrapper calls match the audit's raw/normalized stages
exactly. Holding the normalization gain constant across both signals removes
the global effect, isolating its cause. This frozen gain is diagnostic only:
it uses an offline baseline peak and is not a proposed streaming controller.

The code also adds random dither during enrollment fbank extraction, even in
evaluation mode. Repeated identical inputs without RNG control differ by up
to `8.25e-5` (synthetic) and `0.0027485` (REAL-T), exceeding the audit threshold.
Resetting the RNG before each inference produces bit-identical repeats.
Separately disabling enrollment dither temporarily also produces bit-identical
repeats without RNG resets, confirming the source. That setting is restored
within the diagnostic process; production settings and saved weights remain
unchanged.

No raw-output differences were found more than one 32 ms analysis window before
the perturbation in these tests. Lowering the threshold to `1e-6` detects up to
29.25 ms on synthetic input, showing why threshold crossings should not be
reported as exact latency bounds. The nominal reference remains 24 ms
algorithmic delay plus an 8 ms hop/buffering interval under the
[challenge convention](https://real-tse.github.io/challenge/).

The original-window streaming implementation now caches one enrollment
embedding, emits raw output without whole-file peak normalization, and preserves
recurrent state and analysis/synthesis buffers. Its validation checks whole-file
agreement and future-audio independence. The old offline runner intentionally
retains peak normalization; use the streaming class for latency work. This audit alone
does not establish frame processing time, deadline compliance, hardware latency
or a latency–quality curve.

Evidence is saved under `outputs/latency_audit/`: `results.json` records every
comparison and repeatability check; `future_dependency.csv` flattens the
threshold results; `control_checks.json` verifies wrapper equivalence and the
dither diagnostic; NPZ files retain example output traces. The main audit took
86.6 seconds on CPU with four threads. No training or quality rescoring was
performed during the audit.

## What to reuse and extend

| Upstream file or directory (under `vendor/wesep-real-tse/`) | Purpose |
| --- | --- |
| `evaluate.py`, `wesep/cli/extractor.py` | Load a checkpoint and extract one target speaker |
| `wesep/models/tse_bsrnn_spk.py` | Combine enrollment features and separator |
| `wesep/modules/separator/bsrnn.py` | Band-split recurrent separator |
| `wesep/modules/feature/speech.py` | STFT/iSTFT; eventual windowing intervention |
| `wesep/modules/speaker/` | Enrollment/speaker representation |
| `wesep/dataset/` | Dataset, enrollment cues, batching and augmentation |
| `wesep/bin/train.py`, `wesep/utils/executor.py` | Training, validation and checkpoint orchestration; eventual distillation integration |
| `examples/audio/librimix/` | Starting training recipe and configuration |

Initial inspection: the LibriMix example config selects `causal: False`, batch
size 15, and a separate pretrained speaker encoder path. It is not yet our
causal, single-GPU training configuration. The training entry point uses CUDA
and NCCL via `torchrun`, even for a single GPU. Data paths and recipe working
directory assumptions must be checked before starting training.

The STFT wrapper uses PyTorch's default centering, and the inference wrapper
can normalize output using the complete waveform. Audit these alongside
recurrent state handling when implementing streaming. A causal model flag alone
does not establish end-to-end latency.

For scoring real conversations, use the separate official
[REAL-T evaluation toolkit](https://github.com/REAL-TSE/REAL-TSE-Challenge).
Pin its revision, dataset release, English subset and ASR backend before
comparing scores. The evaluator is now copied under `vendor/real-tse-evaluation/`;
one DEV audio pair is downloaded locally. Large weights and working data/output
directories remain outside Git; curated evidence and the three short example
clips are checked in under `results/`.

## AWS execution plan

Follow the instructors' guide: one On-Demand `g4dn.xlarge` in Oregon
(`us-west-2`), using the official Amazon Deep Learning Base OSS Nvidia Driver
GPU AMI (Ubuntu 24.04, x86_64). This provides a 16 GB NVIDIA T4 GPU and 16 GiB
host RAM. Start with batch size 1 and few data workers, then measure memory.
Teacher/student training needs its own memory check. The guide's Python 3.12 /
TensorFlow neural-style example is separate from this project's Python 3.10 /
PyTorch environment.

1. Check credit balance, expiration, eligible services and any course account
   restrictions in Billing. Credits were redeemed; check balance/expiry as usage
   proceeds. Credits apply to eligible usage automatically.
2. Select an allowed region and check its Running On-Demand G and VT instances
   quota; a g4dn.xlarge needs 4 vCPUs in that quota bucket. The user reported
   approval on November 8; verify the applied quota in Oregon before launch.
   Account status is not queried by this repository.
3. Configure a usage/cost alert that can show consumption before credits.
   Budget notifications are delayed and are not a hard spending cap.
4. Launch an AWS Deep Learning AMI compatible with the chosen GPU. Use separate
   team identities and restrict SSH to your IPs (or use Session Manager).
5. Clone this project on EC2, install the environment, stage data/checkpoints
   on persistent EBS storage, and verify `nvidia-smi` and PyTorch CUDA access.
6. Run one pretrained inference example, then a tiny training/resume check.
   Measure seconds per step and memory before estimating a full-run budget.
7. Save checkpoints/logs on persistent storage and back them up to S3. Stop
   the instance when idle. EBS storage and some other resources still incur
   costs while compute is stopped; do not rely on temporary instance storage
   for the only copy of results.

No AWS resources have been created through this work. Local pretrained CPU inference and English
ASR/WER scoring have been verified on one REAL-T DEV example. A 64-update
warm-started training/save/resume check passed on custom LibriSpeech fixtures.
Training and evaluation across a benchmark set have not yet been run.
