# Reproduction guide

Run commands from the repository root. Local inference and scoring were
verified on an M2 MacBook Air with 16 GB RAM and Python 3.10.22. For Linux CUDA,
use the separate environment and trainer setup. [AWS environment](AWS_GPU_SETUP.md) · [Training dependencies](TINY_TRAINING.md).

## Verify the final results without model assets

```bash
bash scripts/verify_heldout_results.sh
```

The command uses Python 3 and the checked-in scores and manifests to recompute
the matched 8 ms comparison. It works in a fresh checkout. To rerun inference
and scoring, stage both trained checkpoints and datasets using the pinned paths
and hashes. [Archived evidence](../results/2026-12-03-matched-8ms/README.md) · [Held-out scoring setup](HELDOUT_EVALUATION.md).

## Local environment

```bash
git clone https://github.com/miaxiaozl/cs230_target_speaker_extraction.git
cd cs230_target_speaker_extraction
conda create --name cs230-inference --override-channels -c conda-forge python=3.10 pip -y
conda activate cs230-inference
python -m pip install 'pip>=25.3'
python -m pip install --build-constraint constraints-build.txt -r requirements-inference.txt -r requirements-scoring.txt
python -m pip check
```

Use an environment prefix **without spaces**; older native dependencies can
fail to compile otherwise. macOS may need Apple Command Line Tools. The original
project-local `.venv` needed separate hdbscan/meeteval wheel builds for this
reason. On the existing workspace, `.venv/bin/python` can be used directly.

Inference requirements adapt older NumPy/SciPy pins for Apple Silicon and pin
WeSpeaker to the upstream revision. WeSpeaker's eager imports also require
frontend/diarization dependencies. Build constraints retain `pkg_resources`
and a compatible NumPy ABI. Optional ESPnet/audio-backend warnings did not
prevent verified runs. The inference/scoring lockfiles record macOS arm64;
use the AWS guide and Linux environment records for GPU work.

## First extraction and quantitative score

```bash
python scripts/download_causal_checkpoint.py
python scripts/download_first_example.py
python scripts/run_local_example.py
python vendor/real-tse-evaluation/utils/download_zipformer.py --only en --dest "$PWD/pretrained/asr"
python scripts/score_local_example.py
```

The checkpoint helper retrieves the official `spk_emb_causal_100` config and
weights using resumable HTTP ranges, verifies ZIP integrity and the fingerprints
in `configs/spk_emb_causal_100.json`, and reuses correct existing files. It needs
about 237 MB compressed, rather than the full roughly 1 GB multi-model archive.
For a manual fallback, extract the model folder from the
[official archive](https://drive.google.com/uc?export=download&id=1M4UqK2A2EeHmQ0pCevYqBgaYn3RvklgC)
into `pretrained/`, then run the helper to verify it. Keep the supplied config
unchanged. Complete-model inference does not need a separate encoder checkpoint.

The example helper downloads a pinned 16 kHz mono REAL-T DEV/AMI mixture,
enrollment and metadata, checking their hashes. The English ASR download is
about 310 MB; scoring uses the official FP32 Zipformer backend, greedy decoding
and transcript normalization, with only the processed reference row.

| Location | Contents |
|---|---|
| `data/real_t_smoke/` | Original mixture/enrollment, manifest and target transcript |
| `outputs/first_local_baseline/` | Extracted WAV, source hashes, settings and timings |
| `outputs/first_local_baseline/scoring/` | Official per-condition CSVs, edit alignment and summary |

The [first report](../results/2026-11-07/README.md) contains the preserved result:
13/24 word errors in the mixture versus 1/24 extracted. This single functional
example is not the benchmark. It uses whole-file inference/peak normalization.

## Future dependence and streaming validation

```bash
python scripts/audit_local_latency.py
python scripts/check_latency_controls.py
python scripts/validate_streaming.py --threads 1
python -m unittest discover -s tests -v
```

The first two commands write `outputs/latency_audit/`. They compare perturbations
with fixed RNG, raw output and normalization controls. Frozen global gain is a
diagnostic, not an online gain policy. These tests measure future dependence,
not hardware latency or real-time compliance. See the [initial audit](../results/2026-11-07/README.md).

Streaming validation needs the downloaded checkpoint/example and writes to
`outputs/streaming/`. The streamer caches enrollment, carries time-LSTM state
and emits raw output. Validation requires finite nonempty equal-shaped outputs,
CPU float32 maximum absolute error ≤3e-6, exact repeatability and unchanged
already-released prefixes after eight suffix perturbations. It also tests
reset, irregular/empty pushes and flush. It exits nonzero on correctness
failure; processing-budget misses are reported separately.
[Hardened validation report](../results/2026-11-08-streaming-validation/README.md).

Original-window `StreamingTSE` uses CPU buffers. Reflect padding requires more
than 256 input samples. Output length is rounded down to 128 samples; up to 127
trailing input samples have no output, and some end samples arrive only at
`flush()`. Sample waiting excludes compute, backlog and device buffering;
reported throughput is not a real-time guarantee. Emit raw output or use a
past-only gain controller; concatenating output and normalizing by its global
peak reintroduces future dependence.

A Python integration can import `StreamingTSE` from `scripts/streaming_tse.py`,
compute one enrollment embedding, and consume each `push(block)` result before
calling `flush()`. The original wrapper retains whole-file normalization for
historical offline reproduction. For short-window checkpoints use
`load_project_extractor` from `scripts/frontend_policy.py`; weights alone do
not restore the active window. See [frontend integration](MATCHED_WINDOW_PILOTS.md).

## Evaluation and training protocols

Read these in dependency order. The detailed guides retain exact commands,
source/config hashes and preprocessing decisions; the
[experiment index](../results/README.md) links completed outcomes.

| Stage | Protocol and prerequisites |
|---|---|
| Small English DEV pilot | [20 trials](DEV20_EVALUATION.md); inference/scoring assets above |
| Fixed larger English panel | [100 distinct mixtures](DEV100_EVALUATION.md); frozen selection, AMI only |
| Full official multilingual DEV | [Full-DEV TER](FULL_DEV_REPRODUCTION.md); all 1,991 pairs, English/Mandarin ASR, native extraction and corpus-wise RNG |
| Full DEV checkpoint comparison | Recompute from archived scores with `python3 scripts/compare_full_dev_trained.py` |
| Training data preparation | [Libri2Mix subset](LIBRIMIX_DATA.md); verified sources, custom enrollments, 5,000/500/500 train/dev/test |
| Encoder training policy | [Frozen parameters and BatchNorm](TRAINING_POLICY.md); remains fixed across parent train/eval transitions |
| Frontend feasibility | [Fixed-FFT investigation](FIXED_FFT_FEASIBILITY.md); framing, reconstruction, tensor compatibility and timing |
| Matched window training | [32/16 ms pilots](MATCHED_WINDOW_PILOTS.md); prepared training data, released weights, frontend-aware save/resume |
| Original-window LR control | [Lower LR](LOWER_LR_PILOT.md); same data/budget, fresh warm-start from released weights |
| Adapted real-speech evaluation | [Four checkpoints](REAL_T_CHECKPOINT_COMPARISON.md); prior models, frozen 100-mixture panel and identical ASR/gain/enrollment policy |
| Stronger teacher qualification | [VoxCeleb BSRNN](VOXCELEB_TEACHER_COMPARISON.md); public weights, pinned legacy code, saved student traces/caches and prior REAL-T audio |
| Matched student continuation | [Distillation pilot](DISTILLATION_PILOT.md); identical starting short16, cached crops/features/teacher targets, clean-only versus clean+teacher loss |
| Asymmetric training | [Training configs, commands and DEV results at the recorded revision](https://github.com/miaxiaozl/cs230_target_speaker_extraction/tree/67a3d05af24169d9f530fee118412859d1041624/results/2026-12-02-asymmetric-pilot) |
| Final matched 8 ms scoring and timing | [REAL-T EVAL1/EVAL2, Libri2Mix TEST and laptop benchmark with pinned checkpoints and manifests](HELDOUT_EVALUATION.md) |

Teacher download entry points:

```bash
python scripts/download_voxceleb_checkpoint.py
python scripts/download_voxceleb_source.py
```

The qualification protocol deliberately uses training-aligned enrollment
preprocessing rather than the legacy CLI's different feature path. It is not
an exact reproduction of that CLI's published score. The matched distillation
protocol records the shared-GPU allocator workaround and discarded failure;
its continuation script applies to that recorded run, not arbitrary failures.
Existing run directories are guarded: preserve evidence and inspect logs before
retrying. Use a new named experiment/protocol for new data or budgets.

## Evidence and evaluation boundaries

Project code, tests, configs, selections, compact scores/transcripts/plots and
provenance belong in Git. Large audio caches, datasets, environments and model
checkpoints remain ignored; report paths/hashes identify the local and EC2
archives. Preserve completed snapshots rather than overwriting them. Historical
`new_work_committed` / `new_work_pushed` flags describe experiment completion;
repository history records later publication.

The evaluator's optional Git submodules are not initialized; pinned revisions
are in `configs/evaluation_source.json`. The verified English path does not
need them. Other CUDA/VAD paths require separate setup/validation. Full-DEV TER,
word-weighted AMI WER and synthetic SI-SDR measure different quantities; do not
compare them as interchangeable scores or use DEV/test audio for training.
See the final comparison for measured outcomes and evaluation limits.
[Matched 8 ms report](../results/2026-12-03-matched-8ms/README.md).
