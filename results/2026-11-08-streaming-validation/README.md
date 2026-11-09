# Streaming validation follow-up — November 8, 2026

Follow-up to the original streaming implementation at
`978f82a31d35689e04fafcbd8eb3290264b87e93`. Model modules, weights, window/hop
and inference scheduling are unchanged. The only edit to `streaming_tse.py`
documents its existing CPU-buffer limitation.

## Changes

- Numerical comparisons now require identical nonempty shapes, finite samples,
  and maximum absolute error at most 3e-6 (CPU float32; measured synthetic
  differences reach about 1.6e-6). Cached-reference equality and seeded
  enrollment repeatability are checked exactly.
- Named correctness checks and an overall `validation.passed` status are saved
  before a failed check makes the command exit nonzero. NaN/Infinity diagnostics
  are JSON-safe. Deadline misses are reported separately, not treated as
  numerical failures.
- Eight future-suffix perturbations at different hop positions must leave
  already-released audio bit-for-bit unchanged. Tests also cover irregular /
  empty chunks, cached enrollment, reset during/after a stream, repeated flush,
  rejection of pushes after flush, unchanged returned audio, and short inputs.
- Six fast regression tests ensure that invalid predictions fail, reports are
  preserved on failure, and silent or float32-rounding-level output is accepted.
- Current-status documentation now distinguishes implemented streaming from
  pending lower-delay frontends/training and records user-reported AWS quota
  approval. No EC2 resources were launched during this work.

## Reproduce

Use the environment, checkpoint and REAL-T audio setup in
[docs/REPRODUCE.md](../../docs/REPRODUCE.md), then run from the project root:

```bash
python -m unittest discover -s tests -v
python scripts/validate_streaming.py --threads 1 --seed 0
```

`results.json` is the full hardened-validator run, including numerical
comparisons, named checks, future perturbations, boundaries and timings.
Both commands passed locally: six regression tests and all 58 full-model
correctness checks, including all eight future-audio perturbations.
Environment: Python 3.10.22, PyTorch 2.7.1,
macOS 26.5.1 ARM64, CPU, one Torch thread. Existing checkpoint/config hashes
were verified by the validator. Large model files and generated audio remain
outside Git. Do not interpret the numerical SNR as a speech-quality score.

## Performance qualification

`review_results.json` preserves the unchanged branch validator's local rerun
before the validation fixes. Audio agreement and sample availability reproduced,
but its processing times were slower than the original submitted snapshot:

| Push size | Original median | Local review median | Local review p95 | Local review over budget |
| --- | --- | --- | --- | --- |
| 8 ms | 8.90 ms | 17.68 ms | 35.91 ms | 802/802 |
| 16 ms | 17.85 ms | 33.28 ms | 43.06 ms | 400/400 |
| 32 ms | 21.14 ms | 38.29 ms | 59.69 ms | 198/199 |

These are individual runs, not isolated hardware benchmarks; the cause of the
speed difference was not established. Timing from the hardened run is retained
separately in `results.json`. None of these measurements guarantees physical
real-time latency. Per-push timing excludes enrollment, end-of-stream flush,
audio-device buffering and scheduling backlog.

## Scope and remaining limitations

This resolves dependence on the entire recording in the new streaming path:
raw output avoids whole-file peak gain, and enrollment is cached. The original
offline runner still enables whole-file normalization. Use `StreamingTSE` for
latency experiments and do not add whole-file gain downstream. A past-only gain
controller is optional while raw output is acceptable.

The frontend retains finite lookahead: nominal 24 ms algorithmic delay plus
8 ms buffering, with 24.0–31.9375 ms sample availability at 8 ms pushes before
compute/device delays. This does not implement the 4/8/16 ms delay candidates.
The final 384 output samples of the REAL-T clip need end-of-stream flush.
The wrapper uses CPU float32 buffers, rejects streams of at most 256 samples,
and matches upstream's output-length rounding to multiples of 128 samples.
Quality was not rescored; one REAL-T example plus synthetic inputs is an
implementation check, not a representative quality benchmark.
