# Target speaker extraction at low latency

CS230 project by Mia Xiao and Mia Lapiere. Given a mixture and an enrollment
recording of one speaker, we try to extract that speaker's voice. We study how
shorter delays affect separation and recognition, and whether asymmetric
windows or teacher supervision recover quality.

## Start here

- Read the final scores, per-trial evidence and checkpoint provenance. [Matched 8 ms evaluation](results/2026-12-03-matched-8ms/README.md).
- Recompute the final comparison from the checked-in scores with Bash and
  Python 3. This works from a fresh checkout without a GPU, model weights or
  audio downloads.

  ```bash
  bash scripts/verify_heldout_results.sh
  ```

- Run inference, set up training or rerun scoring. [Reproduction guide](docs/REPRODUCE.md) · [Held-out evaluation protocol](docs/HELDOUT_EVALUATION.md).
- Find earlier experiments and their raw evidence. [Experiment index](results/README.md).

## Final results

The symmetric and asymmetric models used the same training budget of 512
updates, one seed and an 8 ms nominal delay. The symmetric model uses 16 ms
analysis and synthesis windows. The asymmetric model uses 32 ms analysis and
16 ms synthesis.

| Held-out test | Trials or targets | Symmetric | Asymmetric | Asymmetric change |
|---|---:|---:|---:|---:|
| REAL-T EVAL1 mean token error rate ↓ | 1,930 | 70.80% | 70.67% | −0.13 percentage points |
| REAL-T EVAL2 mean token error rate ↓ | 3,000 | 74.90% | 74.50% | −0.40 percentage points |
| Libri2Mix TEST mean SI-SDR ↑ | 1,000 | 4.07 dB | 5.41 dB | +1.33 dB |

REAL-T token error rate (TER) averages trial-level English word error and
Mandarin character error. English error fell and Mandarin error rose on both
splits. Differences use the unrounded scores. [Per-language and per-corpus results](results/2026-12-03-matched-8ms/paired_comparison.json).

Under 8 ms input pushes, the symmetric 8 ms control waited 8–15.94 ms for
the needed audio samples. In the recorded-audio timing check on an M2 MacBook
Air, the tested symmetric streamers missed 99.2–99.6% of 8 ms processing
deadlines. The trained asymmetric model was evaluated offline. [Timing records](results/2026-12-03-matched-8ms/laptop_timing_quiet/summary.json) · [Trained asymmetric delay check](https://github.com/miaxiaozl/cs230_target_speaker_extraction/blob/67a3d05af24169d9f530fee118412859d1041624/results/2026-12-02-asymmetric-pilot/trained_asym16_delay.json).

On the 1,991 REAL-T DEV pairs, the released 24 ms baseline scored **69.98%**
TER versus the published **70.50%**. The adapted symmetric 8 ms model scored
**70.10%**. In a separate 3,072-update comparison, clean-only adaptation scored
**70.03%**, waveform distillation **70.12–70.15%**, and frozen ASR feature
distillation **70.09%**. [Baseline reproduction](results/2026-11-09-full-dev/README.md) · [Distillation and matched controls](docs/SYMMETRIC_8MS_HANDOFF.md).

## Run the first local check

Activate the Python 3.10 environment, then run from the repository root.
[Local environment setup](docs/REPRODUCE.md#local-environment).

```bash
python scripts/download_causal_checkpoint.py
python scripts/download_first_example.py
python scripts/run_local_example.py
```

This downloads the released checkpoint and one pinned REAL-T example, then
writes the extracted audio to `outputs/first_local_baseline/extracted.wav`.
That recording is a functional check. To score it, download the English ASR
model and run the scorer. [Example and scoring commands](docs/REPRODUCE.md#first-extraction-and-quantitative-score).

The full streaming check uses the same extraction assets and can take several
minutes on a laptop. [Streaming validation](docs/REPRODUCE.md#future-dependence-and-streaming-validation).

The unit tests use the installed Python dependencies and synthetic fixtures.

```bash
python -m unittest discover -s tests -v
```

## Where to find the code

| Task | Entry points |
|---|---|
| Single example | [Extract the target](scripts/run_local_example.py) · [Score the extraction](scripts/score_local_example.py) |
| Streaming and delay | [Original-window streamer](scripts/streaming_tse.py) · [Short-window streaming probe](scripts/probe_fixed_fft.py) · [Laptop timing](scripts/benchmark_laptop_streaming.py) |
| Model windows and training | [Window configuration and checkpoint loading](scripts/frontend_policy.py) · [Asymmetric windows](scripts/asymmetric_frontend.py) · [Symmetric training entry point](scripts/train_with_frozen_encoder.py) · [Asymmetric training at its recorded revision](https://github.com/miaxiaozl/cs230_target_speaker_extraction/tree/67a3d05af24169d9f530fee118412859d1041624/results/2026-12-02-asymmetric-pilot) |
| Full evaluation | [REAL-T scorer](scripts/evaluate_full_dev.py) · [Libri2Mix scorer](scripts/score_librimix_split.py) · [Pinned final run plan](results/2026-12-03-matched-8ms/plan.json) |
| Evidence and history | [Experiment index](results/README.md) · [Reproduction protocols](docs/REPRODUCE.md) · [November project handoff](docs/HANDOFF.md) |

`configs/` contains experiment settings and dataset selections. `results/`
contains reports, per-trial records and historical run artifacts. `vendor/`
contains the pinned upstream snapshots. Local inputs and outputs go in
`data/`, `pretrained/`, `runs/` and `outputs/`.

The released checkpoint is downloadable. The two trained checkpoints used
for the final comparison require access to project storage. Their paths,
configuration hashes and weight hashes are recorded in the final run plan.
The archived results can be verified with the command above using the files
in Git. [Final model and input manifest pins](results/2026-12-03-matched-8ms/plan.json).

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
