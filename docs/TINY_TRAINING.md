# Tiny CUDA training/save/resume check — November 8, 2026

**Policy update, November 9:** new project runs now freeze encoder BatchNorm
statistics as well as parameters; see [TRAINING_POLICY.md](TRAINING_POLICY.md).
The results below used the earlier policy and are preserved as historical
evidence. The updated policy has passed CPU integration checks; it has not
been rerun through CUDA training/resume. For exact historical reproduction,
check out `cd895ef8a7af28ddb9c78178b377533893d6f94d`.

The shared T4 completed 64 optimizer updates across two separate processes.
All 12 restoration/progress checks passed. This is a warm-started infrastructure
check with the original frontend, not a baseline training reproduction or a
latency–quality result. Full evidence is in
[results/2026-11-08-tiny-training](../results/2026-11-08-tiny-training/README.md).

## Reproduce on AWS

After the [GPU inference environment](AWS_GPU_SETUP.md) is installed, run from
the repository root:

```bash
source .venv/bin/activate
python -m pip install --no-cache-dir -c constraints-aws-inference.txt -r requirements-training-smoke.txt
python -m pip check
python scripts/prepare_tiny_training.py
python scripts/run_tiny_training.py
```

The runner chooses a new timestamped `runs/tiny_training_*` directory. Use
`--run-dir runs/NEW_NAME` to select a new directory explicitly; existing paths
are rejected to preserve their evidence. Download/verify the original complete
checkpoint with `scripts/download_causal_checkpoint.py` first if not present.
The completed run on the shared instance is
`runs/tiny_training_check_20261108_v2`.

Training dependencies and the tested Linux environment are in
`requirements-training-smoke.txt` and `requirements-aws-training.lock.txt`.
The latter is a platform-specific installed-version record. Run first/resume
logs, generated configurations, metrics and checkpoints stay under `runs/`.
Both checkpoints remain on AWS; weights and working audio are excluded from Git.

## Training data

The preparation helper retrieves 20 utterances from the
[OpenSLR LibriSpeech mirror](https://huggingface.co/datasets/openslr/librispeech_asr),
revision `71cacbfb7e2354c4226d01e70d77d5fca3d04ba1`, clean `train.100` split.
It verifies the dataset API revision and records source IDs, file hashes and
generation details. HTTP 429/5xx responses are retried. Existing generated data
are checked against the saved hash manifest on reuse. The API must still serve
the pinned revision; a changed revision is rejected rather than silently used.

Sixteen three-second clean two-speaker mixtures are repeated twice per epoch.
Each speaker has a separate enrollment utterance. Four validation mixtures use
two other speakers from the same original training split. These speakers are
held out only from this small update set; the released checkpoint may already
have seen them during pretraining. No REAL-T DEV/test audio is used for training.

These are **custom smoke fixtures derived from LibriSpeech**, not the published
LibriMix mixture list or its loudness-normalization recipe. Do not report this
as a LibriMix benchmark. Source data are CC BY 4.0; attribution and references
are in the result manifest, result README, and `references.bib`.

## Configuration and what the check proves

- Original causal 32 ms window / 8 ms hop, 16 kHz; one T4, FP32, AMP off.
- Warm start from the complete `spk_emb_causal_100` checkpoint. This includes
  the speaker encoder, so its external initialization path is set to null and
  encoder parameters are explicitly frozen. This differs from training a
  randomly initialized separator with a separately downloaded encoder.
- Loader batch size 1, two workers, prefetch 2. Upstream collate expands one
  two-speaker mixture into **two target-speaker examples**: `[2, 1, 48000]`.
- Debug fine-tuning learning rate 1e-4 → 2.5e-5 over the same 64-step horizon
  in both processes, Adam, original SI-SDR loss and parameter-wise clipping.
  This debug LR is not the untouched full training recipe's 1e-3 initial LR.
- Fixed enrollment selection, no waveform/noise/reverb augmentation, shuffle
  off, cuDNN benchmarking and TF32 off for this debug run. Enrollment fbank
  dither remains at the original setting.

`tiny_training_worker.py` invokes the original `wesep.bin.train.train`, dataset,
collate, model, executor, loss, optimizer and checkpoint helpers. It instruments
loss/gradient finiteness, timing, memory and restoration, without editing vendor
files. Both stages have a two-epoch scheduler horizon. Stage one deliberately
stops immediately after saving checkpoint 1; this preserves that horizon while
testing a fresh-process restart. Stage two restores checkpoint 1, begins at
epoch 2, and saves checkpoint 2 after another 32 updates.

Immediately after load, every model tensor, the complete Adam state, scheduler
state and disabled-scaler state are compared exactly to the saved checkpoint.
All losses and measured gradient norms are finite. Trainable parameters changed,
and all 506 initialized Adam state entries advanced from step 32 to step 64.
The runner fails if its required progress/restoration checks fail.

This proves epoch-boundary resume for this configuration. Upstream checkpoints
do not save RNG or data-loader iterator state; exact sample/randomness replay,
mid-epoch resume, AMP training, and uninterrupted-vs-resumed trajectory equality
were not tested.

## Findings before a larger run

| Measurement | Epoch 1 | Resumed epoch 2 |
| --- | --- | --- |
| Updates | 32 | 32 |
| Mean training negative SI-SDR loss (lower is better) | -14.591 | -16.779 |
| Mean tiny-validation loss | -0.269 | +0.155 |
| Train-loop seconds/update, including startup/data overhead | 0.714 | 0.606 |
| Peak PyTorch allocated GPU memory | 4.06 GiB | 4.06 GiB |
| Peak PyTorch reserved GPU memory | 4.52 GiB | 4.52 GiB |

Training loss improved, but the tiny validation result worsened. The validation
set has only four constructed mixtures and is not a research-quality estimate;
this run demonstrates functioning optimization and resume, not improved
generalization. No REAL-T quality scoring was performed for this checkpoint.

**Encoder freezing quirk:** upstream freezes encoder parameters but leaves its
BatchNorm buffers in train mode. A checkpoint comparison found 174 changed
encoder state entries, all BatchNorm running statistics/counters; no other
encoder state entries changed. Shared-module state dictionaries can expose
aliases, so this is an entry count, not a count of distinct layers. This does
not establish the cause of the validation change. The project policy for
new controlled runs now keeps the encoder in eval mode, consistently across
conditions; the upstream snapshot and historical run remain unchanged.

The first setup attempt encountered an HTTP 502 (resolved by retries), and the
first trainer attempt stopped before updates because the generated config
omitted `data_type`, normally supplied by `run.sh`. The helper now sets it to
`raw`. The failed attempt is retained on AWS in the unsuffixed run directory;
the `_v2` run is the completed result.

Next: select a fixed REAL-T development subset, prepare valid short-delay
frontends, and plan the full training data/storage. A full LibriMix generation
will not fit in the roughly 17 GiB currently free on the root disk. Keep the
existing source/checkpoint and original-window control for comparisons.
