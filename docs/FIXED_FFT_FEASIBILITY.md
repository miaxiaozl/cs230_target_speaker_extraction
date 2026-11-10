# Shorter active windows with a fixed FFT

This investigation separates the number of **actual audio samples used per
frame** from the number of **FFT positions**. They are coupled by the upstream
BSRNN constructor but need not be coupled mathematically.

## The two approaches

1. Changing the upstream `separator.win` from 512 to 256 changes both the
   active window and FFT size. Frequency bins fall from 257 to 129. The band
   widths, learned input projections/normalization and output mask projections
   change shape, preventing a strict load of the original separator weights.
2. Keep the FFT at 512, but set the parameter-free analysis and synthesis
   modules to a shorter `win_length`. The frequency grid remains 257 bins and
   all 32 original bands and learned tensor shapes remain intact. Initialize
   from the complete checkpoint, without skipping or resizing any weights.

The second approach passes the numerical feasibility checks and is the
preferred next experiment. Retaining the FFT grid does not retain the information from a 32 ms
window: shorter real observations still change spectral resolution and the
input distribution. Adaptation training and a matched original-window training
control remain necessary for a meaningful quality comparison.

The initial complete local run confirms that all **948 checkpoint state
entries** load strictly and remain identical for all three active window sizes.
Directly shrinking the FFT instead changes **160 of 504 separator state
shapes**: 96 in the input normalization/projection modules and 64 in the output
mask modules. The speaker encoder and recurrent core can be retained, but the
fixed-FFT route avoids needing any partial-load/reinitialization strategy.

## Exact prototype framing

For a 256-sample active window, multiply those 256 real samples by a Hann
window and pad the result with **128 zeros on each side** before a 512-point
FFT. For a 384-sample active window, pad 64 zeros on each side. This matches
PyTorch's centering of a shorter window inside `n_fft` positions. Padding only
on the right changes phase and would be a different frontend.

After the inverse 512-point FFT, keep the central 256 (or 384) samples,
multiply by the same Hann window, overlap-add with a 128-sample hop, and divide
by the sum of overlapping squared Hann windows. Zero FFT padding is supplied
immediately; it does not require waiting for extra audio.

The prototype reflects only half the active window at stream boundaries,
matching the samples that have nonzero window support in the whole-file
PyTorch transform. Start/end behavior and output length are included in the
whole-file versus streaming checks. Very short streams requiring alternative
boundary handling are not covered.

The existing `scripts/streaming_tse.py` correctly guards its original
`n_fft == win_length` assumption. It cannot be used directly for this variant.
The isolated `ProbeStreamer` in `scripts/probe_fixed_fft.py` reuses its recurrent
state machine but supplies the new framing and overlap-add. The existing
streamer and vendored source remain unchanged.

## Sample availability and a scheduling quirk

With **128-sample input pushes** (8 ms), the prototype's steady-state sample
waiting times are:

| Active window | FFT | Nominal window-minus-hop | Extra push-alignment wait | Measured sample wait |
|---|---:|---:|---:|---:|
| 32 ms / 512 samples | 512 | 24 ms | 0 ms | 24–31.9375 ms |
| 24 ms / 384 samples | 512 | 16 ms | 4 ms | 20–27.9375 ms |
| 16 ms / 256 samples | 512 | 8 ms | 0 ms | 8–15.9375 ms |

Waiting is measured from receipt of input sample `i` (input count `i+1`) until
the push supplying enough samples to finalize that output sample. Startup and
the samples emitted only by end-of-stream flush are excluded. These values
exclude wall-clock computation and physical audio I/O. They include the
within-output-block waiting that affects early samples in each 8 ms block.

For the middle candidate, the centered window requires samples 192 positions
ahead of its frame center, which is halfway between 128-sample input pushes.
Each frame therefore waits an extra 64 samples (4 ms) for the next push. The
initial probe incorrectly expected no alignment penalty and failed exactly the
two middle-candidate availability assertions; all weight, reconstruction,
gradient, parity and future-prefix checks passed. The corrected analytical
expectation accounts for this phase. The final probe also checks 64-sample
input pushes: parity passes and waiting falls to **16–23.9375 ms**, confirming
that supplying those frames earlier removes the additional wait without
changing the model or 128-sample output hop.

The final partial synthetic push (77 samples) also arrives earlier than the
next full push. It lowers that ending block's minimum wait to 16.8125 ms for
the middle candidate. The real example is hop-aligned and has the ranges in
the table. A second expected-bound assertion caught this difference. A separate
integer frame-support/receipt-count calculation now matches all six recorded
ranges and the four-ms push control. The raw assertion failure is preserved;
the final audit resolves it without changing any inference output. The probe
uses the corrected prediction for future runs.

This is a scheduling issue worth measuring, not a reason to reinitialize
weights. The first comparison should use the 32 ms and 16 ms active windows,
which align with the same 8 ms input-push schedule. An 8 ms nominal algorithmic
delay still does not establish sub-10 ms total delay.

## Reproduce the investigation

Use the existing local environment, original checkpoint and original REAL-T
smoke-example inputs:

```bash
.venv/bin/python scripts/probe_fixed_fft.py
.venv/bin/python scripts/summarize_fixed_fft_probe.py
```

Results are written to `outputs/fixed_fft_probe/results.json`. The probe checks:

- strict full-checkpoint loading and equality of every saved tensor;
- which tensors mismatch under the alternative of shrinking the FFT itself;
- analysis/synthesis identity reconstruction, including non-hop-aligned lengths;
- finite backward gradients through the changed frontend and separator, without
  performing any optimizer update;
- whole-file/streaming parity on real and synthetic audio with regular and
  irregular pushes, including start/end samples;
- actual input-sample availability of streamed output, separately from compute;
- eight perturbation phases, unchanged already-released prefixes, and
  threshold sensitivity of measured future dependence.

The enrollment embedding is computed once with seed 42 and shared by all
comparisons. Whole-file peak normalization is excluded from both paths because
it introduces future dependence unrelated to the STFT. This is a feasibility
check, not ASR/WER evaluation, training, or a real-time performance guarantee.
The [saved result and independent timing audit](../results/2026-11-09-fixed-fft/README.md)
include the raw report and exact executed script, including the subsequently
resolved expectation error. No neural computation was repeated solely to
correct that arithmetic expectation.

## Integration requirements and current status

Update: [training integration and matched AWS pilots](MATCHED_WINDOW_PILOTS.md)
are now complete. Both trained checkpoints also pass the raw streaming checks;
[results](../results/2026-11-09-matched-windows/README.md) distinguish these new
measurements from the original feasibility probe. The checklist below records
the design requirements that led to this integration.

Introduce explicit FFT size and active analysis/synthesis window settings in a
project model/config entry point, retaining the original values as defaults.
The probe deliberately leaves `sep_model.win == 512` because that constructor
field defines the pretrained frequency dimensions. Treating it as the effective
temporal support would give an incorrect delay report. Future production code
should name these settings separately and route them through checkpoint
restoration and the streaming scheduler.

Then use the fixed FFT for both the original-window control and shorter-window
candidate, preserving every pretrained tensor. Validate the CUDA training and
save/resume path after integration; this local probe does not establish those.
Measure quality after matched training, and report algorithmic delay, block
buffering and computation separately. No claim of sub-10 ms total delay follows
from an 8 ms algorithmic-delay setting with an 8 ms hop.

## Sources

- [PyTorch 2.7 STFT documentation](https://docs.pytorch.org/docs/2.7/generated/torch.stft.html):
  frequency-bin count, window padding and frame centering.
- Copied original code: `vendor/wesep-real-tse/wesep/modules/separator/bsrnn.py`,
  `vendor/wesep-real-tse/wesep/modules/feature/speech.py`, and
  `vendor/wesep-real-tse/wesep/models/tse_bsrnn_spk.py`.
- Original streaming state machine by Mia Lapiere: `scripts/streaming_tse.py`.
  Exact source/checkpoint hashes accompany the probe results.
