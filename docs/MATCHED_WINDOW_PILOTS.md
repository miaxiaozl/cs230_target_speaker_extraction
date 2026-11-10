# Matched original-window and 16 ms-window training pilots

The project training entry point now separates FFT size from the active audio
window. Both configurations retain the original 512-point FFT, 257 bins, band
dimensions and complete pretrained state. No layer is reinitialized. The
original speaker encoder's parameters and BatchNorm statistics remain frozen.

## Configuring and restoring the frontend

Inside `model_args.tse_model`, the original `separator.win: 512` still defines
the FFT/band dimensions. Add an independent field:

```yaml
frontend:
  fft_size: 512
  analysis_window: 256
  synthesis_window: 256
  hop_length: 128
```

Use 512 for both active windows in the matched original-window control. These
sample counts correspond to 16/32 ms windows at 16 kHz with an 8 ms hop.
The opt-in project wrapper replaces parameter-free STFT/iSTFT modules, leaving
all state-dict keys intact. Existing configs without this field retain their
original frontend.

Train using `scripts/train_with_frozen_encoder.py`, which installs the fixed
encoder, independent-window, checkpoint-metadata and validation policies before
calling the unchanged upstream trainer. A direct call to the vendored trainer
does not install these project policies.

Every new resumable checkpoint contains `project_frontend` metadata. The
project loader rejects a resume under a different active window even though
the weights have identical shapes. Legacy checkpoint resume is accepted only
for the original window. Intentional initialization from the released weights
uses `model_init`, rather than pretending to resume a short-window run.

For file inference, use `frontend_policy.load_project_extractor(model_dir)`
from the `scripts` import path. The directory must contain `config.yaml` and
`avg_model.pt` (a symlink to the final full checkpoint is sufficient). The native
WeSep loader alone ignores the additional frontend field and would silently
restore the original active window. The project loader applies the field and
verifies checkpoint metadata. Existing `StreamingTSE` still supports only its
original frontend; the separately validated `ProbeStreamer` handles the
fixed-FFT shorter-window schedule.

For example, from the repo root in the existing environment:

```python
import sys
sys.path[:0] = ["scripts", "vendor/wesep-real-tse"]
from frontend_policy import load_project_extractor

extractor = load_project_extractor("runs/matched_windows_20261109/short16")
extractor.set_output_norm(False)  # raw output, matching streaming checks
```

This loader still provides whole-file inference. Use the validated streaming
scheduler for chunked delivery and exclude whole-file peak normalization when
measuring online future dependence.

## Full-utterance validation alignment

Native iSTFT output length is `128 * floor(input_samples / 128)`. Random
three-second training crops are hop-aligned, but full validation recordings
often are not. The project loss wrapper checks matching batch/channel shapes
and allows omission of only the final **0–127 target samples**, matching the
available output prefix. It rejects larger or reversed mismatches. Inputs are
still complete recordings. Both windows use this same convention; there is no
zero-padding of predictions or arbitrary cropping of mismatched examples.
Per-batch traces record input, scored and omitted sample counts.

## Prespecified pilot protocol

Exact configs and hashes are under `configs/matched_windows_pilot/`.

| Setting | Both pilots |
|---|---|
| Initialization | Released causal `spk_emb_causal_100`, exact same tensors |
| FFT / hop | 512 / 128 samples |
| Active analysis/synthesis windows | Control 512; candidate 256 samples |
| Training pool | Prepared 5,000 Libri2Mix train mixtures |
| Budget | Two epochs of 256 updates: 512 updates per arm |
| Batch | One mixture, expanded to two target examples |
| Training segments | Random three-second crops, matched by actual hashes |
| Optimizer | Fresh Adam, LR 1e-4 → 5e-5, weight decay 1e-4 |
| Objective | Mean negative SI-SDR, gradient clipping 5 |
| Precision / GPU | FP32, one AWS T4, single-process NCCL/DDP |
| Conditioning | Encoder parameters and statistics frozen; dither retained |
| Validation | All 500 prepared dev mixtures / 1,000 targets, fixed enrollment |
| Validation times | Zero updates, 256 updates, 512 updates |
| Resume | Fresh OS process between epochs; exact model/Adam/scheduler/scaler/frontend checks |

This is a bounded adaptation pilot, not a full pass through 5,000 mixtures,
training convergence, or reproduction of the original 150-epoch recipe.
The number of distinct mixtures actually consumed is reported from traces.
No reserved Libri2Mix test or REAL-T data enter gradient updates or loss-based
checkpoint selection. There is one seed; no multi-seed robustness claim.

DataLoader generators/worker seeds and Python/NumPy/Torch/CUDA RNG are controlled
separately. Validation resets its RNG and restores training RNG afterwards.
Training resets to seed `4200 + epoch`; validation uses 1701 at every check.
cuDNN benchmarking and TF32 are off; deterministic algorithms are enabled.
Every consumed batch records mixture/target/enrollment hashes and the actual
speaker encoder input features. These must match across windows. Epoch-two
data/RNG are intentionally reset by policy after resume; this is not a claim
that native checkpoints capture arbitrary mid-epoch loader/RNG state.

## Commands and evidence

From the project root on the prepared EC2 instance:

```bash
OMP_NUM_THREADS=4 MPLBACKEND=Agg CUBLAS_WORKSPACE_CONFIG=:4096:8 \
python -m torch.distributed.run --standalone --nproc_per_node=1 \
  scripts/matched_training_worker.py \
  --config configs/matched_windows_pilot/original32_first.yaml --stage first

OMP_NUM_THREADS=4 MPLBACKEND=Agg CUBLAS_WORKSPACE_CONFIG=:4096:8 \
python -m torch.distributed.run --standalone --nproc_per_node=1 \
  scripts/matched_training_worker.py \
  --config configs/matched_windows_pilot/original32_resume.yaml --stage resume
```

Repeat with `short16_first.yaml` and `short16_resume.yaml`. Use a new experiment
directory for a new trial. First-stage stopping occurs deliberately after its
saved checkpoint and validation. Raw logs, batch traces and metrics are under
`runs/matched_windows_20261109/{original32,short16}`.

Completed [results and learning curves](../results/2026-11-09-matched-windows/README.md)
include strict batch/feature comparisons and trained-checkpoint inference tests.
For a full local archive audit, run `scripts/summarize_matched_pilots.py` with
both midpoint and final checkpoints present; remote midpoints have been
archived locally to reclaim disk space. Plotting uses `matplotlib==3.8.4` from
the existing training requirements.

Disk space is limited. Only newly created midpoint checkpoints may be removed,
after a local archive copy has been SHA256-verified and fresh-process resume has
passed. Retain the final full checkpoint for each arm on EC2 and locally.
Saving requires at least 1 GiB free beyond a 300 MiB checkpoint allowance.
Prepared datasets, pretrained weights and historical checkpoints are preserved.

Local checks: `python scripts/check_frontend_training.py` verifies real-model
CPU warm-start, an optimizer update, model/Adam/scheduler serialization, frozen
encoder state, and rejection of cross-window resume. `python -m unittest
discover -s tests -v` includes negative tests for waveform alignment and missing
or mismatched frontend metadata. The worker separately checks GPU gradients,
initial tensor equality, frozen encoder state and fresh-process restoration.

## Interpretation

Negative validation loss is reported also as positive SI-SDR in dB: higher
SI-SDR is better. Compare zero-update and trained models within each window,
then compare the two final models at equal update budgets. Training loss on
random crops and validation loss on full utterances are different distributions;
their numerical gap alone is not a clean overfitting diagnosis.

Frontend timing evidence is in [FIXED_FFT_FEASIBILITY.md](FIXED_FFT_FEASIBILITY.md):
the nominal delay changes from 24 to 8 ms, with sample availability about
24–31.94 versus 8–15.94 ms under 8 ms input pushes, excluding compute/audio I/O.
Those are feasibility measurements; any post-training parity checks should be
identified separately. Synthetic validation SI-SDR is not real-conversation
WER, hearing-aid suitability, or a completed multi-point latency–quality curve.

Source code is the cited WeSep/REAL-TSE baseline; wrappers/instrumentation are
project additions. The checkpoint payload follows the upstream schema with
added frontend metadata. See `references.bib`, [data provenance](LIBRIMIX_DATA.md),
and [PyTorch reproducibility guidance](https://docs.pytorch.org/docs/2.7/notes/randomness.html).
