# Tiny training/save/resume evidence — November 8, 2026 (Pacific)

Historical-policy note: this result used parameter-only encoder freezing.
New project runs also freeze BatchNorm statistics; see
[the policy and CPU check](../../docs/TRAINING_POLICY.md). The exact scripts
whose hashes are recorded here are available at commit
`cd895ef8a7af28ddb9c78178b377533893d6f94d`; current default training code has
changed. The original raw logs, configs and results are preserved unchanged.

**Passed:** 64 updates, split across two fresh trainer processes, with exact
restoration of model, Adam, scheduler and disabled-scaler state. All 12 final
checks passed; gradients/losses stayed finite and trained weights changed.
Adam steps progressed 32 → restored 32 → 64. No merge was performed.

| Measurement | First epoch | Resumed second epoch |
| --- | --- | --- |
| Training loss, negative SI-SDR | -14.591 | -16.779 |
| Tiny validation loss | -0.269 | +0.155 |
| Seconds per update (train-loop average) | 0.714 | 0.606 |
| Peak PyTorch allocated memory | 4.06 GiB | 4.06 GiB |

The mean of the first eight training losses was -14.021; the last eight was
-16.244. Training improved on the tiny update set; validation did not improve.
This is a warm-started infrastructure test, not a benchmark or quality claim.

## Files and reproduction

- `results.json`: overall assertions, complete phase metrics and per-step loss.
- `first_metrics.json`, `resume_metrics.json`: stage-specific evidence.
- `first.yaml`, `resume.yaml`: exact generated configurations used on AWS.
- `first.log`, `resume.log`: complete successful trainer logs.
- `data_manifest.json`: exact training-split source utterances, dataset revision,
  mixture construction, train/validation membership and hashes of working files.
- `checkpoint_sha256.txt`: hashes of the two checkpoints retained on AWS.
- `code_sha256.json`: hashes of the exact project/upstream files used.
- `encoder_buffer_check.json`: BatchNorm-buffer diagnostic.
- `pip_check.txt`: training environment consistency check.

See [docs/TINY_TRAINING.md](../../docs/TINY_TRAINING.md) for the commands,
configuration choices, resume mechanism and important limitations.
Run location: `~/cs230_target_speaker_extraction/runs/tiny_training_check_20261108_v2`.
Both roughly 240 MiB checkpoints remain on EC2, excluded from Git. The recorded
source commit was `17eab1e698a931489e9ee59fadbc27950e994d67` plus the project
scripts versioned with this evidence; the vendored source was unchanged.

## Dataset attribution and limits

The fixtures derive from [LibriSpeech](https://www.openslr.org/12), by
Vassil Panayotov, Guoguo Chen, Daniel Povey and Sanjeev Khudanpur, via the
[OpenSLR Hugging Face mirror](https://huggingface.co/datasets/openslr/librispeech_asr/tree/71cacbfb7e2354c4226d01e70d77d5fca3d04ba1),
clean `train.100` split, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Our changes: select 20 utterances, crop three-second source/enrollment clips,
scale source RMS/gain, and construct two-speaker sums with aligned targets.
No source or generated training audio is included in this Git snapshot; the
manifest and preparation script reproduce the working assets. See
[references.bib](../../references.bib) for attribution.

Sixteen unique training mixtures are repeated twice per epoch; four validation
mixtures use two other speakers from the same original training split. They
are held out from the smoke updates, not necessarily from checkpoint pretraining.
These are not the official LibriMix mixtures, and no REAL-T data were used for
training. The pretrained original-window model was fine-tuned; no lower-delay
student was trained. Exact RNG/data-loader replay and AMP resume were not tested.

Encoder parameters stayed frozen, but upstream train-mode BatchNorm buffers
updated. This is documented rather than silently changed; its relationship to
the validation loss change has not been established.
