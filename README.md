# Target speaker extraction at low latency

CS230 project by Mia Xiao and Mia Lapiere. We study quality versus latency
for target speaker extraction, with knowledge distillation and asymmetric
analysis/synthesis windows as proposed interventions.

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

## First inference run

On the training machine, start from the upstream Python 3.10 setup instructions
in `vendor/wesep-real-tse/README.md`. Install a CUDA-enabled matching
PyTorch/torchaudio pair, the upstream requirements, and the pinned WeSpeaker
dependency documented there. These dependencies have not yet been installed or
validated for this project. Do not assume the example training recipe works
unchanged on a new machine.

Download the official `spk_emb_causal_100` checkpoint and its matching
`config.yaml` from the upstream README's checkpoint link. Put both files in
`pretrained/spk_emb_causal_100/`. Checkpoints and datasets stay outside Git.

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
comparing scores. No evaluation toolkit or datasets are copied here yet.

## AWS execution plan

Use one Linux NVIDIA GPU EC2 instance for the initial experiment. Start with
On-Demand while debugging. A `g5.xlarge` (one 24 GB A10G GPU) is a candidate,
subject to account eligibility, regional quota, current price and a memory
smoke check. It has only 16 GiB host RAM; start with a small batch and few data
workers. A `g5.2xlarge` keeps the same GPU but adds CPU and host memory if data
loading needs it. Teacher/student training needs its own memory measurement.

1. Check credit balance, expiration, eligible services and any course account
   restrictions in Billing. Credits apply to eligible usage automatically.
2. Select an allowed region and check its Running On-Demand G and VT instances
   quota; a g5.xlarge needs 4 vCPUs in that quota bucket.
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

No AWS resources have been created. The baseline has been copied and inspected,
but inference and training have not yet been run.
