# Target speaker extraction at low latency

CS230 project by Mia Xiao and Mia Lapiere. We study how reducing a target
speaker extractor's delay affects speech quality, and whether teacher
supervision and asymmetric analysis/synthesis windows can recover that quality.

## Start here

- [Project handoff](docs/HANDOFF.md): current findings, limitations and next decisions.
- [Reproduction guide](docs/REPRODUCE.md): environment setup and experiment commands.
- [Experiment index](results/README.md): all completed reports and detailed evidence.

## Current results

The matched distillation pilot is complete. Teacher-assisted training slightly
outperforms matched clean-only continued training, but **both worsen REAL-T
recognition relative to the unchanged starting student**. Keep that starting
checkpoint as our current student reference.

| Model | Synthetic validation SI-SDR ↑ | REAL-T/AMI WER ↓ |
|---|---:|---:|
| Starting short-window student | 4.99 dB | **57.23%** |
| Student +512 clean-only updates | 5.08 dB | 62.62% |
| Student +512 teacher-assisted updates | 5.11 dB | 62.05% |
| Frozen noncausal VoxCeleb BSRNN teacher | **16.84 dB** | **44.53%** |

These use the same 500 synthetic mixtures / 1,000 targets and frozen 100-mixture
English REAL-T/AMI panel. The teacher is an offline reference with different
training history and architecture. It is not deployed with the student.
[Teacher qualification](results/2026-11-09-voxceleb-teacher/README.md) and
[matched distillation results](results/2026-11-09-distillation-pilot/README.md)
include scores, curves, transcripts, audits and provenance.

Earlier results establish the baseline and lower-delay control:

- **Released baseline:** mean TER **0.69984** on all 1,991 official DEV pairs,
  versus published **0.705**. This is a close approximate reproduction;
  the remaining discrepancy is unresolved. [Full-DEV report](results/2026-11-09-full-dev/README.md).
- **Shorter window:** reducing the active Hann window from 32 to 16 ms while
  keeping FFT512 preserves pretrained tensor shapes. With an 8 ms hop, nominal
  window-minus-hop delay falls from **24 to 8 ms**. Measured sample waiting
  falls from **24–31.94 to 8–15.94 ms** under 8 ms input pushes, excluding
  compute, audio I/O, startup and end-only flush.
  [Window pilots](results/2026-11-09-matched-windows/README.md).
- **Quality depends on the evaluation:** released32/adapted32/adapted16/lower-LR
  adapted32 score **61.58/63.64/57.23/60.75% WER** on the frozen AMI panel.
  The short-window gain is concentrated in one meeting family; synthetic
  SI-SDR ranks the models differently.
  [Four-checkpoint comparison](results/2026-11-09-real-t-checkpoints/README.md).

These are single-seed adaptation pilots, not converged training or a complete
latency–quality curve. All training so far fine-tunes existing weights. The
prepared pool has 5,000 training mixtures, but each 512-update pilot visits
497 distinct mixtures; the distillation continuation replays those batches.
Asymmetric windows, broader real-speech evaluation and the proposal's additional
delay points remain pending. WER above is word-weighted English recognition
error; full-DEV TER averages per-trial English WER and Mandarin CER and is not
directly comparable.

## Run the first local check

Follow the [reproduction guide](docs/REPRODUCE.md) to create the Python 3.10
inference/scoring environment, then run from the repository root:

```bash
python scripts/download_causal_checkpoint.py
python scripts/download_first_example.py
python scripts/run_local_example.py
python vendor/real-tse-evaluation/utils/download_zipformer.py --only en --dest "$PWD/pretrained/asr"
python scripts/score_local_example.py
```

The initial example is a functional check, not a representative benchmark.
For stateful raw-output streaming, run `python scripts/validate_streaming.py`.
The offline example retains whole-file peak normalization; the streaming path
must use raw output or past-only gain. See [AWS setup](docs/AWS_GPU_SETUP.md)
for the separately verified CUDA environment and the reproduction guide for
training prerequisites. Fast regression checks:

```bash
python -m unittest discover -s tests -v
```

## Repository and assets

`vendor/` contains pinned upstream code; `scripts/` contains our wrappers,
training policies, streaming implementation and audits. `configs/` records
selections and protocols, `docs/` explains reproduction, and `results/` stores
compact evidence. Large datasets, model checkpoints, environments and working
output remain outside Git. Each report records asset locations and hashes;
a fresh clone does not include the trained student checkpoints.

## Upstream attribution

`vendor/wesep-real-tse/` is a complete source copy, excluding Git metadata, of
[REAL-TSE/wesep-real-tse](https://github.com/REAL-TSE/wesep-real-tse) at revision
[`d9ed77d788e9bc8ca08d15854defe404e4593773`](https://github.com/REAL-TSE/wesep-real-tse/tree/d9ed77d788e9bc8ca08d15854defe404e4593773),
recorded in [upstream.json](upstream.json). It is a source snapshot, not a fork
or submodule. Its implementation was written by the upstream WeSep / REAL-TSE
contributors; our project additions live outside that snapshot.

Cite the code snapshot and Shuai Wang et al., “WeSep: A Scalable and Flexible
Toolkit Towards Generalizable Target Speaker Extraction,” *Interspeech 2024*,
4273–4277, [doi:10.21437/Interspeech.2024-1840](https://doi.org/10.21437/Interspeech.2024-1840).
The evaluator, datasets and separate legacy VoxCeleb teacher also have source
and model provenance in their reports and [references.bib](references.bib).
Original copyright/license notices are retained; see the
[upstream README](vendor/wesep-real-tse/README.md) for licensing and checkpoint terms.
