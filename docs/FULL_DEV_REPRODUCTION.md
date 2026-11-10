# Full-DEV TER reproduction

This is an evaluation-only attempt to reproduce the published
`BSRNN_EMB_CAUSAL` full-DEV TER of **0.705**. It uses the released
`spk_emb_causal_100` checkpoint, not a newly trained model. The target is a
reference number; completion and matching it are assessed explicitly.

The November 9 run completed all **1,991 pairs** at **0.699840906 TER**, versus
the published **0.705** (0.516 percentage points lower). This is a close,
approximate reproduction; it does **not** match at three-decimal precision.
The full official evaluator and independent edit-count/audio-hash audit pass.
See [results and remaining mismatch](../results/2026-11-09-full-dev/README.md).

## Why this baseline

The project proposal, Sections 5–6, starts from the released causal band-split
RNN and calls for reproducing its published score before the latency study.
Public weights and a training recipe make this feasible within project compute
and time constraints. The causal speaker-embedding variant provides a fixed
enrollment cue and a tractable recurrent core for controlled streaming and
window changes. Related non-causal models provide candidate distillation
teachers, whose quality still needs to be measured rather than assumed.

The choice supports studying latency versus quality with a fixed model family;
it was not established by a comparison showing this to be the strongest real
conversation extractor. The authors describe these synthetic-data-trained
systems as reference baselines, with weak real-world TER. Reproducing their
score verifies our starting point; it does not establish hearing-aid readiness.

## Data and metric

The frozen protocol is `configs/real_t_full_dev_selection.json`, SHA256
`903842ceadf054bb973517335db4c60e9db5e4e6e2d4e0522f164f0a0888ec8d`.
All original DEV metadata rows are included, without duration, transcript-length,
language or quality filtering:

| Corpus | Pairs |
|---|---:|
| AISHELL-4 | 240 |
| AMI | 592 |
| AliMeeting | 481 |
| CHiME6 | 545 |
| DipCo | 133 |
| **Total** | **1,991** |

There are 1,270 English and 721 Mandarin pairs, 528 distinct mixture WAVs, and
242 distinct enrollment WAVs. Their 770 WAV hashes are checked against the
dataset's published LFS object IDs. The dataset revision is
`39ca3b88ffd4ce6078c1d045a3e8711fa2bd2f17`; metadata checksums are frozen.

TER uses English word error rate and Mandarin character error rate. The main
full-DEV score is the **unweighted mean of per-trial TER**, matching the official
summary convention. It is not the word-weighted corpus WER headline used for
our 100-mixture English AMI pilot. The English-only and per-corpus means are
reported separately. No EVAL1/EVAL2 or other official quality metric is run.

## Inference and scoring controls

- The unmodified official `tse_baseline/tse_inference.py::process_tse_row`
  performs extraction, using the unchanged pretrained weights/configuration.
- A fresh model is loaded per corpus, following the official multi-corpus
  script structure. Preserve the original CSV row order and continuous Torch
  RNG within each corpus. This differs from resetting seed 42 on every trial
  in the earlier diagnostic pilot. Cached records preserve CPU/CUDA RNG state
  after inference so a resumed run retains the original sequence of draws.
- No streaming wrapper, enrollment-embedding injection, new training policy,
  distillation or shorter window is used. Normal output gain is enabled, VAD off.
- The official script's deterministic settings are used, with TF32 off.
  The upstream constructor reenables cuDNN benchmarking; the runner restores
  benchmarking off after construction to avoid per-length autotuning. This
  runtime choice and package/model hashes are recorded rather than hidden.
- ASR uses the official FP32 English and Mandarin Zipformer models, greedy
  decoding, CPU, two ASR threads on this four-vCPU instance. Text normalization
  and per-trial TER are from the pinned unchanged evaluator. Independent edit
  counts and the official overall-mean function check the completed scores.
- The exact PCM16 output WAV is transcribed, then retained as lossless FLAC.
  Conversion must reproduce every PCM16 sample exactly before the temporary
  WAV is deleted. This controls disk growth without changing the scored audio.
- Each completed trial is saved and hash-checked on reuse. The job stops safely
  if less than 1 GiB of free space remains. Training data are not removed.

## Commands

```bash
python scripts/download_real_t_full_dev.py
python vendor/real-tse-evaluation/utils/download_zipformer.py --only zh --dest pretrained/asr
python scripts/evaluate_full_dev.py --device cuda
python scripts/summarize_full_dev.py
```

The English ASR and extraction checkpoint use the earlier setup instructions.
The downloader also retrieves/verifies the five pinned metadata CSVs under
`data/real_t_full_dev/DEV`; the selection contains their checksums and complete
rows. The recorded full input manifest is `data/real_t_full_dev/manifest.json`.

A preliminary `--limit-per-corpus 1` run checks both languages and all five
corpora. Such a report is marked incomplete and does not score absent rows as
empty hypotheses. The full run can resume those first five cached trials with
the same settings and RNG states. Only a report with 1,991 completed trials,
`complete: true` and `official_evaluator_verified: true` is a full result.

Working results are in `outputs/full_dev_official` on EC2. Probe and full logs
are `outputs/full_dev_probe.log` and `outputs/full_dev_run.log`.
The result reports the difference from 0.705 and whether it agrees at the
published three-decimal precision. A mismatch must be reported as a mismatch,
then investigated for release, checkpoint, inference/RNG, ASR and aggregation
differences. Do not change trial selection or references to force agreement.

## Sources

- [Official challenge report, baseline systems](https://arxiv.org/html/2607.15198v1#S4).
- [Official evaluation toolkit](https://github.com/REAL-TSE/REAL-TSE-Challenge),
  pinned in `configs/evaluation_source.json`.
- [Official baseline toolkit](https://github.com/REAL-TSE/wesep-real-tse),
  pinned in `upstream.json`.
- [REAL-T dataset](https://huggingface.co/datasets/REAL-TSE/REAL-T), pinned above;
  original corpus and dataset citations are in `references.bib`.
