# Asymmetric analysis/synthesis frontend — design checks, November 28, 2026

These checks were run before asymmetric fine-tuning. The trained model and
its later evaluations are documented in the [final 8 ms report](../2026-12-03-matched-8ms/README.md).

Author: Mia Lapiere. First step of the asymmetric-window comparison in
[the symmetric 8 ms handoff](../../docs/SYMMETRIC_8MS_HANDOFF.md). CPU-only checks
on a laptop; **no training yet**. Code: [`scripts/asymmetric_frontend.py`](../../scripts/asymmetric_frontend.py),
checks: [`scripts/check_asymmetric_frontend.py`](../../scripts/check_asymmetric_frontend.py),
raw output: [`check.json`](check.json).

## Design

Dual-window low-delay STFT after Mauler & Martin (EUSIPCO 2007). FFT 512,
hop 128 (8 ms) at 16 kHz; frame samples indexed oldest → newest:

| Window | Shape | Nonzero samples |
|---|---|---|
| Analysis | rises as sqrt(Hann₇₆₈) over samples 0–383, falls as sqrt(Hann₂₅₆) over 384–511; peak 1.0 at 384 | all 512 (32 ms) |
| Synthesis | chosen so analysis × synthesis = Hann₂₅₆ | last 256 (16 ms) |

- The product Hann₂₅₆ overlap-adds to exactly 1 at hop 128, so reconstruction
  needs no envelope correction except at the start of a signal.
- Frames sit where the released model's frames sit (`torch.stft(center=True)`:
  frame *t* spans samples [128t−256, 128t+256)), so FFT phases match what the
  pretrained weights saw. Only the window shape changes; all tensors load unchanged.
- Frame *t* writes output samples [128t, 128t+256). Output sample *n* is final once
  input reaches *n* − (*n* mod 128) + 255: **128–255 samples (8–15.94 ms) of
  waiting, the same as the symmetric 16 ms window**, while the separator sees a
  full 32 ms of input per frame.
- Drop-in modules `AsymmetricSTFT` / `AsymmetricISTFT` keep the call signatures of
  the vendored STFT/iSTFT; `install_asymmetric_frontend(model)` swaps them in.
  This offline prototype accepts FFT 512 and hop 128. Project checkpointing and
  `StreamingTSE` reject models with the asymmetric transforms installed.

## Results

**Windows.** Steady-state overlap-add of analysis × synthesis lies in
[0.9999999999999998, 1.0000000000000004].

**Reconstruction** (iSTFT(STFT(x)), no model):

| Signal | Samples in → out | Max error after first 8 ms |
|---|---|---:|
| Noise | 16,000 → 16,000 | 4.8e−7 |
| Noise | 16,077 → 16,000 | 7.2e−7 |
| Noise | 48,000 → 48,000 | 7.2e−7 |
| LibriSpeech mixture | 48,000 → 48,000 | 6.0e−8 |

Output length is floor(N/128)·128, as with the existing frontend. The first hop
is covered by a single frame and its first 3 samples are set to zero (envelope
below 1e−3); this is a start-of-signal boundary, like the streamer's startup.

**Future dependence** of the full pretrained model (released weights, cached
enrollment embedding; 10 perturbations at different hop phases; first output
change above 1e−6):

| Frontend | Output changes this far before the perturbation |
|---|---|
| Released 32 ms | 375–464 samples (23.4–29.0 ms) |
| Symmetric 16 ms | 123–221 samples (7.7–13.8 ms) |
| **Asymmetric** | **127–232 samples (7.9–14.5 ms)** |

The asymmetric frontend stays inside the 16 ms bound; its lookahead matches the
symmetric 16 ms control.

**Untrained quality**: released weights, no fine-tuning, mean SI-SDR on the 20
local LibriSpeech mixtures from `scripts/prepare_tiny_training.py`:

| Frontend | Train split (32 targets) | Val split (8 targets) |
|---|---:|---:|
| Released 32 ms | 13.80 dB | 10.56 dB |
| Symmetric 16 ms | 0.24 dB | −0.22 dB |
| Asymmetric | **3.97 dB** | −0.30 dB |

Swapping the window without training hurts both low-delay frontends. Asymmetric
starts higher on the train split; 8 val targets are too few to separate them.
This is a sanity check, not a quality result; the comparison is after
matched fine-tuning.

## Not done yet

1. Load and save through the project frontend policy (`frontend_policy.py`
   currently only accepts symmetric windows) and guard resumes against the wrong window.
2. Streaming support and the streamer's whole-file equality check (the current
   streamer assumes symmetric Hann windows).
3. Untrained SI-SDR on the 500-mixture Libri2Mix dev split (EC2).
4. Matched fine-tuning against the handoff's symmetric controls, then AMI-100 and
   full-DEV TER; compute time and missed deadlines recorded separately.

Reproduce from the repository root (needs `pretrained/spk_emb_causal_100` and
`data/tiny_training` from `scripts/prepare_tiny_training.py`):

```bash
.venv/bin/python scripts/check_asymmetric_frontend.py
```

The script exits with an error if window overlap-add, reconstruction, or the
asymmetric 255-sample lookahead bound fails. The regression tests below run
without the pretrained checkpoint or speech data.

```bash
.venv/bin/python -m unittest discover -s tests -p test_asymmetric_frontend.py
```
