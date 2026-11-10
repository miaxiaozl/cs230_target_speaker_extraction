# Reproduce the local baseline, score and audit

Run commands from this repository's root. The verified machine was an M2
MacBook Air with 16 GB RAM, Python 3.10.22 and four CPU threads. These are local
CPU instructions; the separately checked CUDA environment and tiny training
run are in [AWS setup](AWS_GPU_SETUP.md) and [tiny training](TINY_TRAINING.md).

## 1. Clone and create the environment

```bash
git clone https://github.com/miaxiaozl/cs230_target_speaker_extraction.git
cd cs230_target_speaker_extraction
conda create --name cs230-inference --override-channels -c conda-forge python=3.10 pip -y
conda activate cs230-inference
python -m pip install 'pip>=25.3'
python -m pip install --build-constraint constraints-build.txt -r requirements-inference.txt -r requirements-scoring.txt
python -m pip check
```

Use a named environment whose **environment prefix has no spaces**. Older
native dependencies can fail to compile with Conda prefixes containing spaces.
On macOS, a working C/C++ toolchain may be needed (Apple Command Line Tools).
The originally created project-local `.venv` needed separate temporary wheel
builds for hdbscan and meeteval for this reason; named environments avoid that
specific path problem. The pinned setuptools build constraint restores the
`pkg_resources` interface expected by older dependencies, while NumPy is pinned
to the same ABI for builds and runtime.

The inference requirements adapt older NumPy/SciPy pins for Apple Silicon.
WeSpeaker is pinned to the upstream-recommended Git revision. Its eager imports
require several frontend/diarization dependencies even though this experiment
uses only ECAPA speaker embeddings. Optional ESPnet and deprecated audio-backend
warnings were observed without preventing these runs.

`requirements-inference.lock.txt` records the earlier inference environment;
`requirements-scoring.lock.txt` records the combined inference/scoring environment.
These are macOS arm64 snapshots, not portable AWS GPU lockfiles. Start with the
direct requirements above on another machine.

For the existing local workspace only, commands can instead use
`.venv/bin/python` without activating a named environment. Scripts locate the
project root themselves; no global PYTHONPATH changes are required.

## 2. Download the causal extraction checkpoint

```bash
python scripts/download_causal_checkpoint.py
```

This retrieves only `spk_emb_causal_100/config.yaml` and `avg_model.pt` from the
official archive using resumable HTTP ranges. It verifies ZIP integrity and
the SHA256 hashes in `configs/spk_emb_causal_100.json`. Existing correct files
are verified and reused. About 237 MB of compressed checkpoint data is needed;
the full archive containing all four models is about 1 GB. Downloads and package
setup took much longer than the actual inference/scoring jobs.

If automatic downloading is unavailable, use the [official archive](https://drive.google.com/uc?export=download&id=1M4UqK2A2EeHmQ0pCevYqBgaYn3RvklgC),
extract that model folder into `pretrained/`, and rerun the helper to verify it.
Keep the supplied configuration unchanged. A separate ECAPA checkpoint is not
needed for this complete-model inference path; training initialization is different.

## 3. Download the pinned REAL-T pair and extract speech

```bash
python scripts/download_first_example.py
python scripts/run_local_example.py
```

The downloader fetches the paired mixture/enrollment WAV files and metadata from
REAL-T DEV/AMI revision `39ca3b88ffd4ce6078c1d045a3e8711fa2bd2f17`. It verifies
the original 16 kHz mono audio and expected hashes. Only the selected pair is
needed; the full dataset is not required for this check.

Outputs:

- `data/real_t_smoke/mixture.wav`, `enrollment.wav`: original audio.
- `data/real_t_smoke/manifest.json`, `target_transcript.txt`, `dataset_card.md`.
- `outputs/first_local_baseline/extracted.wav`: target-speaker output.
- `outputs/first_local_baseline/run.json`: settings, source hashes and timings.

The original run took 2.54 seconds of extraction plus 0.45 seconds for model
loading; timing varies by machine and startup conditions. This command uses
whole-file inference and upstream peak normalization, not streaming inference.

## 4. Download English ASR weights and score both audio conditions

```bash
python vendor/real-tse-evaluation/utils/download_zipformer.py --only en --dest "$PWD/pretrained/asr"
python scripts/score_local_example.py
```

The English ASR archive is approximately 310 MB. The official backend prefers
FP32 encoder/decoder/joiner weights and uses greedy decoding. The scoring script
calls the unchanged official ASR backend and TER/WER functions. It uses only one
reference metadata row, avoiding accidental penalties for unprocessed trials.

Outputs are in `outputs/first_local_baseline/scoring/`: `results.json`,
`summary.csv`, each condition's official `TER.csv` and raw `predicted.csv`.
The JSON contains normalized reference/hypothesis strings and one minimum-edit
alignment. Error locations can be ambiguous when words repeat; official error
counts and WER are the reported scores. The first run produced 13/24 errors for
the mixture and 1/24 for extraction; the remaining extracted error omits `w`.

The checked-in transcript comparison and evidence from that run are available
without running anything under [results/2026-11-07](../results/2026-11-07/README.md).

## 5. Run the future-dependency audit and controls

```bash
python scripts/audit_local_latency.py
python scripts/check_latency_controls.py
```

Allow roughly a couple of minutes on the tested laptop. The main audit uses
the original model and verifier settings, synthetic and real speech inputs,
multiple hop positions and thresholds. RNG state is held fixed between each
baseline/perturbed pair. It records the earliest threshold-crossing output
change, with an explicit no-response case, for raw output and two normalization
controls. A frozen baseline gain isolates the effect of changing the global
peak; that frozen gain is diagnostic only, not an online controller.

The second command confirms equivalence to the actual inference wrapper and
temporarily disables enrollment dither to identify the source of repeatability
variation. It restores the setting within its process. Neither command edits
upstream source files, checkpoint files, or the existing extracted audio.

Outputs under `outputs/latency_audit/`: `results.json`, `future_dependency.csv`,
`control_checks.json` and saved NPZ traces. These measure **future dependence**;
they do not measure hardware delay, real streaming output times or per-block
deadline compliance.

## 6. Check original-window streaming

Added by Mia Lapiere, November 7, 2026.

```bash
python scripts/validate_streaming.py --threads 1
```

Requires steps 2 and 3. Allow several minutes; duration varies with local load.
It runs the stateful streamer in
`scripts/streaming_tse.py` with several push sizes and compares each result
with whole-file inference that uses the same cached enrollment embedding. Neither
path applies peak normalization. It also records when each output sample is
released and the compute time per push. Outputs go to `outputs/streaming/`:
`results.json`, `streaming_extracted.wav` and `whole_file_raw.wav` (raw float
audio, so quieter than the normalized `extracted.wav`). The original run is in
[results/2026-11-07-streaming](../results/2026-11-07-streaming/README.md); the
[November 8 validation](../results/2026-11-08-streaming-validation/README.md)
records the hardening and a local rerun.

The command saves a `validation` summary and named `checks` to `results.json`
and exits nonzero if a correctness check fails. Comparisons require identical
shapes, nonempty finite output, and maximum absolute error at most **3e-6**
(CPU float32; the synthetic checks reach about 1.6e-6). The cached reference
and seeded enrollment checks must match exactly. Eight loud suffix perturbations
must leave already-released audio exactly unchanged; reset, irregular/empty
pushes and end-of-stream checks are also included. Failure diagnostics are saved
before the final failure exit. Unexpected execution/setup errors also exit
nonzero and may occur before a report can be saved.

Processing-budget misses are reported separately and do not fail numerical
validation. Real-time performance depends on hardware and run conditions; the
November 8 rerun missed even the 32 ms processing budget. Sample availability
excludes compute, scheduling backlog and audio-device buffering. The original
window still has nominal 24 ms algorithmic delay plus 8 ms block buffering.

Run the fast failure-reporting regression tests without loading a checkpoint:

```bash
python -m unittest discover -s tests -v
```

The streamer currently uses CPU buffers. It rejects streams no longer than
256 samples because the original reflect padding needs more input. At end of
stream it matches upstream output length, rounded down to a multiple of 128
samples (up to 127 trailing input samples have no output). The final 384 output
samples in the REAL-T example are released only by `flush()`.

To stream other audio from Python:

```python
from streaming_tse import StreamingTSE   # with scripts/ on sys.path
import torch

model = extractor.model.cpu().eval()
with torch.no_grad():
    torch.manual_seed(0)  # reproducible one-time enrollment dither
    emb = model.spk_ft.spkemb.compute(enrollment.cpu())  # (1, T) at 16 kHz
streamer = StreamingTSE(model, emb)
out = [streamer.push(block) for block in blocks] + [streamer.flush()]
```

Use the returned pieces as they become available in an online application.
The example collects them only for convenience. Emit raw audio or apply a
past-only gain controller; do not normalize the concatenated stream by its
whole-recording peak. The older `run_local_example.py` intentionally retains
whole-file normalization for the original offline reproduction.

## 7. Evaluate the fixed twenty-trial English DEV pilot

After inference/scoring setup and both extraction/English-ASR checkpoints:

```bash
python scripts/download_dev20.py
python scripts/evaluate_dev20.py --threads 4 --output-dir outputs/real_t_dev20_pilot
```

See [DEV20_EVALUATION.md](DEV20_EVALUATION.md) for the prespecified selection,
word-weighted aggregation, hashes, output-length convention and limitations.
The completed pilot and official per-trial CSVs are saved in
[results/2026-11-09-dev20](../results/2026-11-09-dev20/README.md).
Future training uses the separate [fixed encoder policy](TRAINING_POLICY.md).
The original checkpoint and this DEV evaluation are not fine-tuned on DEV data.

## Preserve results and continue

Large models, working audio directories, local environments, and generated
output are ignored by Git. Compact evidence and the three short example audio
clips from the completed run are checked in under `results/`.
Do not overwrite that snapshot with a different run; save later experiments
under a new clearly identified result directory with their configuration and
source revisions. Keep final evaluation data out of model tuning/training.

The copied evaluator's optional upstream Git submodules are not initialized;
their pinned commits are listed in `configs/evaluation_source.json`. They are
not required by the verified English ASR/WER path. The full upstream CUDA/VAD
pipeline would need its own setup and validation.

See [HANDOFF.md](HANDOFF.md) for the current blockers, proposed training
configuration and prioritized next tasks. No student training, asymmetric
frontend or distillation is included yet. A warm-started original-window
training/save/resume smoke check passed on CUDA; full benchmark training is pending.
Original-window stateful streaming
is implemented and validated as described in section 6.

## Expanded evaluation and training data

For the frozen 100-mixture evaluation and CPU/CUDA scoring protocol, see
[DEV100_EVALUATION.md](DEV100_EVALUATION.md). For the larger Libri2Mix subset,
checksum-verified sources, leakage checks, and the prepared one-GPU fine-tuning
configuration, see [LIBRIMIX_DATA.md](LIBRIMIX_DATA.md). The data are prepared;
no larger training run or latency–quality experiment is implied.

## Full multilingual DEV TER

See [FULL_DEV_REPRODUCTION.md](FULL_DEV_REPRODUCTION.md) for all 1,991 official
DEV pairs, published input hashes, English/Mandarin ASR setup, native extraction,
continuous corpus-wise RNG, and independent final auditing. The completed
[November 9 result](../results/2026-11-09-full-dev/README.md) is **0.69984 TER**
against a published **0.705**, a close approximate reproduction with the
remaining mismatch explicitly unresolved. This is evaluation of released
weights, not training reproduction or a latency–quality experiment.

## Matched fixed-FFT window adaptation

[MATCHED_WINDOW_PILOTS.md](MATCHED_WINDOW_PILOTS.md) documents independent active
window configuration, prefix-aligned full-utterance loss, frontend-aware
checkpoint restoration/inference and all four pilot launch commands. The
[completed results](../results/2026-11-09-matched-windows/README.md) compare 512
matched updates for 32 ms and 16 ms windows, with full validation and trained
streaming checks. These are preliminary adaptation results; no adapted REAL-T
WER or converged training is implied.

## Lower learning rate, same original window

[LOWER_LR_PILOT.md](LOWER_LR_PILOT.md) specifies a fresh original-checkpoint
warm-start with exactly the prior original-window data/seeds/budget and a
tenfold lower schedule, 1e-5→5e-6. The completed
[comparison and full audit](../results/2026-11-09-lower-lr/README.md) score
8.70 dB after 512 updates versus 8.07 dB for the prior schedule and 8.65 dB
for the unchanged reference. Only the original-window LR was changed.

## Four-checkpoint real-speech comparison

[REAL_T_CHECKPOINT_COMPARISON.md](REAL_T_CHECKPOINT_COMPARISON.md) runs and
audits the released checkpoint and all three final 512-update adaptations on
the same frozen 100-mixture English AMI panel. Word-weighted WER is 61.58%,
63.64%, 57.23% and 60.75% for released32, original32, short16 and lower-LR
original32 respectively. The short-window gain is concentrated in one meeting
family; the other three get worse. Every saved output and score passes the
AWS and local audits. [Results and limitations](../results/2026-11-09-real-t-checkpoints/README.md).
This is offline-normalized ASR evaluation, not full DEV TER or measured total
streaming latency. No new training was started for this comparison.
