# Held-out scoring and laptop timing

[Completed held-out comparison and archived per-trial scores](../results/2026-12-03-matched-8ms/README.md).

Verify the published aggregates from a checkout with
`bash scripts/verify_heldout_results.sh`. The remaining steps rerun scoring
from audio. Activate the local Python environment for data preparation or the
Linux CUDA environment for GPU scoring. [Environment setup](REPRODUCE.md#local-environment) · [CUDA setup](AWS_GPU_SETUP.md).

Use DEV to choose a saved model and fix its settings. Keep the model weights
and configuration fixed while scoring the reserved recordings. Report
recognition on the official REAL-T splits and signal quality on the reserved
Libri2Mix split. Run the laptop timing check on DEV audio.

## REAL-T EVAL1 and EVAL2

The preparation script pins revision `39ca3b88ffd4ce6078c1d045a3e8711fa2bd2f17`.
It includes the 1,930 EVAL1 pairs in the corrected challenge selection, plus
all 3,000 EVAL2 pairs. EVAL1 excludes the 70 published AMI pairs by the exact
mixture and enrollment pair. Both released splits contain transcripts.
[Dataset card and documented exclusions](https://huggingface.co/datasets/REAL-TSE/REAL-T).

```bash
python scripts/prepare_real_t_heldout.py
python scripts/download_real_t_full_dev.py \
  --selection data/real_t_eval1/selection.json --destination data/real_t_eval1
python scripts/download_real_t_full_dev.py \
  --selection data/real_t_eval2/selection.json --destination data/real_t_eval2
```

The selections record reference metadata and published audio hashes. The
downloader reuses verified audio on retries. Each split has its own input
manifest and should have a separate results directory per checkpoint.
The initial checksum audit and DEV rehearsals are recorded in the
[archived readiness report](../results/2026-12-03-matched-8ms/dev_preflight/readiness.json).

Once the saved models have been chosen on DEV, the existing REAL-T scorer can
run a pinned split. This example uses the already trained symmetric 8 ms
control and runs EVAL1. Replace the checkpoint path, hash, window and output
directory for the chosen model and repeat with EVAL2. Use `--device cuda` on
the shared GPU host with the inputs and Zipformer weights staged there.

```bash
python scripts/evaluate_full_dev.py \
  --device cuda \
  --selection data/real_t_eval1/selection.json --dataset-dir data/real_t_eval1 \
  --checkpoint-dir runs/matched_windows_20261109/short16 \
  --checkpoint-sha256 50edbfe0113e85764912fecadb2769ef2d3497bc68c7539383002b64d2bdf27a \
  --expected-window 256 --label short16 --output-dir outputs/heldout/eval1_short16
```

The scorer saves each trial before moving on, including its transcript,
lossless output and random state. On completion it verifies TER against the
official evaluator. Record mean trial TER separately for EVAL1 and EVAL2 and
include the English-only breakdown, which is mean trial WER.

Use `--frontend asymmetric` with Mia Lapiere's saved checkpoint for either
scorer. The loader restores its 512-sample analysis and 256-sample synthesis
windows from the saved configuration and checks that the checkpoint records
the same settings. The final `asym16` weights on EC2 have SHA-256
`36e3a89a388870108a5fc05030c373246e1f6cba10843d2a67d1c0f88003e71e`
at `runs/asymmetric_20261202/asym16/avg_model.pt`.
[Checkpoint and training record](https://github.com/miaxiaozl/cs230_target_speaker_extraction/blob/67a3d05af24169d9f530fee118412859d1041624/results/2026-12-02-asymmetric-pilot/README.md).

For a DEV rehearsal, substitute the local two-trial DEV selection and data
directory in the REAL-T command above. Use `--frontend asymmetric --label asym16`
with the asymmetric checkpoint path and hash, and write to a new rehearsal
output directory. For Libri2Mix, use
`--split dev --dataset-dir data/heldout_dryrun_librimix` with the same checkpoint
options. The preflight fixtures are separate from the reserved test data.

## Libri2Mix TEST

The original selection uses 500 clean two-speaker mixtures, 1,000 targets,
and fixed enrollment from different utterances by the same speaker. Use the
archived selection and manifest to reproduce it locally.

```bash
python scripts/download_librimix_metadata.py
python scripts/download_librispeech.py --splits test-clean
python scripts/prepare_librimix_subset.py --split test
```

Once the models are fixed, use the waveform scorer. It reports mean SI-SDR
and improvement over the unprocessed mixture on the same samples. It
checks inputs against the prepared manifest and saves both target scores for
each completed mixture.

```bash
python scripts/score_librimix_split.py \
  --split test --device cuda --checkpoint-dir runs/matched_windows_20261109/short16 \
  --checkpoint-sha256 50edbfe0113e85764912fecadb2769ef2d3497bc68c7539383002b64d2bdf27a \
  --expected-window 256 --output-dir outputs/heldout/librimix_short16
```

## Replay the pinned six-run comparison

Stage both checkpoint directories from project storage, including each
`config.yaml` and `avg_model.pt`. The pinned runner checks source files,
checkpoint hashes and every input file before scoring. The REAL-T scorer also
needs the English and Mandarin Zipformer checkpoints. [Run plan](../results/2026-12-03-matched-8ms/plan.json).

```bash
python vendor/real-tse-evaluation/utils/download_zipformer.py --dest pretrained/asr
report=results/2026-12-03-matched-8ms
run_dir=outputs/heldout_full_matched_8ms
mkdir -p "$run_dir"
cp "$report/run.py" "$report/plan.json" "$run_dir/"
python "$run_dir/run.py" --verify-only
```

Once verification passes on the CUDA host, run `python "$run_dir/run.py"` to
score or resume the six jobs. The runner keeps its status and logs in `run_dir`.

## Laptop timing on DEV

On the MacBook Air, run the benchmark with one CPU thread. It uses the same
8 ms chunks and the same fixed-FFT streaming implementation for the released
baseline, the lower-learning-rate 24 ms model, and the two symmetric 8 ms
controls. It times the first 2.048 seconds of each of three REAL-T DEV clips
and checks the streamed output against raw whole-file inference. The
comparison uses one pass through the clips per model, or 768 input blocks.
Run after scoring and data preparation jobs finish so they do not compete
with the timing process.

```bash
python scripts/benchmark_laptop_streaming.py \
  --repeats 1 --blocks 256 --output-dir outputs/laptop_streaming_quiet
```

[The archived quiet-run summary](../results/2026-12-03-matched-8ms/laptop_timing_quiet/summary.json) aggregates the per-push times and
release waits saved per model, clip and repeat. The benchmark reports how
often one 8 ms block takes more than 8 ms to process. Sample wait measures
how much audio must arrive before a sample can be released. Processing
times and sample waits are separate from device playback delay. The run
feeds recorded audio already in memory and excludes microphone and speaker
I/O, enrollment setup, and end-of-stream flush from the block timing.
The preliminary longer timing runs overlapped setup jobs and are saved
separately in `outputs/laptop_streaming/`.
