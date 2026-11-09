# Original-window streaming — November 7, 2026

Author: Mia Lapiere. New experiment directory; the earlier
[2026-11-07 baseline evidence](../2026-11-07/README.md) is unchanged.

Stateful block streaming of the unchanged `spk_emb_causal_100` checkpoint at
its original 512-sample window and 128-sample hop (16 kHz). Implementation:
[`scripts/streaming_tse.py`](../../scripts/streaming_tse.py). Check:
[`scripts/validate_streaming.py`](../../scripts/validate_streaming.py).
Run with `--threads 1` on an M2 MacBook Air (16 GB), Python 3.10.22, torch 2.7.1.
Full numbers are in [results.json](results.json).

## What streaming changes

- Audio is pushed in chunks of any size. STFT frames are formed as soon as their
  samples exist, using the same reflect padding as `torch.stft(center=True)`.
- The time-direction LSTM (`band_rnn`, one per each of the 6 layers) carries its
  `(h, c)` state between calls. Every other stage works within a single frame:
  channel-wise layer norms, 1×1 convolutions, the across-band `band_comm` LSTM
  and the speaker-embedding multiply.
- Output is released by overlap-add once no later frame can change it, divided
  by the same window envelope `torch.istft` uses.
- No whole-file peak normalization: raw model output is emitted.
- The enrollment embedding is computed once (dither seeded) and reused.

## Findings

| Check | Result |
| --- | --- |
| Cached-embedding whole-file reference vs unpatched upstream forward (same dither) | Identical (max difference 0) |
| Streaming vs whole-file, REAL-T clip, pushes of 128 / 37 / 1000 / 16000 / all samples | SNR 128.5–165.6 dB; max difference 2.6e-8 (output peak 0.047) |
| Streaming vs whole-file, synthetic noise, lengths 8 s / 3.005 s / 1000 samples | SNR 123.5–133.4 dB |
| Output availability, 128-sample pushes | Each sample released 384–511 input samples (24.0–31.9 ms) after it arrived; last 384 samples released at end-of-stream flush |
| Compute per 128-sample push (8 ms budget) | Median 8.90 ms, p95 9.04 ms; all 802 pushes over budget; 1.11× real time |
| Compute per 256-sample push (16 ms budget) | Median 17.85 ms; 1.11× real time |
| Compute per 512-sample push (32 ms budget) | Median 21.14 ms, max 21.64 ms; none over budget; 0.66× real time |

Interpretation:

These timings describe this original run. The November 8 local rerun reproduced
the audio agreement and availability but ran more slowly: median 17.7 ms for
8 ms pushes and 38.3 ms for 32 ms pushes. Real-time performance and the profiling /
thread observations below are not guarantees for another run or machine. See
the [follow-up validation](../2026-11-08-streaming-validation/README.md).

- Streaming reproduces whole-file inference to float32 rounding, including the
  start and end of the signal, so it can replace whole-file inference in later
  comparisons. The differences come from operation order, not missing context.
- The measured release times confirm the nominal convention: 24 ms of
  algorithmic lookahead from the window, plus up to 8 ms of block buffering.
- On this laptop CPU the model cannot quite keep up with 8 ms blocks. About
  4.7 ms per frame is the across-band `band_comm` LSTM (32 sequential steps,
  both directions, 6 layers); about 2.2 ms is the 32 separate mask heads. More
  threads do not help (1, 2 and 4 threads measured 8.8–9.0 ms). Compute time is
  separate from the algorithmic delay above and depends on the hardware.

## Limitations

- One REAL-T clip plus synthetic noise; quality was not rescored because the
  streaming output equals the whole-file raw output to ~1e-8.
- Raw output has no gain control. Past-only gain is not implemented.
- End-of-stream reflect padding needs the stream to end; a live stream would
  stop at the last online release (384 samples before the end).
- Timing is Python/PyTorch eager wall time on one machine, with no attempt yet
  to optimize (for example batching the 32 mask heads or TorchScript).
