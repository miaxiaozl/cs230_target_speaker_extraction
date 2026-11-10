# Fixed-FFT shorter-window investigation — November 9, 2026

**Decision: retain the 512-point FFT and shorten only the active analysis and
synthesis windows. This preserves the complete pretrained checkpoint; no
weight resizing, partial transfer or layer reinitialization is required.**

All three configurations retain 257 frequency bins, 32 original bands,
25,049,608 parameter elements and all 948 full-model state entries. A strict
checkpoint load succeeds and every saved tensor remains identical, including
after the backward-only gradient check. There are no optimizer updates.

| Active window | FFT | Hop | Steady sample wait with 8 ms input pushes |
|---|---:|---:|---:|
| 32 ms / 512 samples | 512 | 8 ms | 24–31.9375 ms |
| 24 ms / 384 samples | 512 | 8 ms | 20–27.9375 ms |
| 16 ms / 256 samples | 512 | 8 ms | 8–15.9375 ms |

These waits measure sample availability in the prototype scheduler, excluding
computation, audio I/O, startup and end-only flush. They are not a real-time
guarantee or proof of sub-10 ms total delay. The fixed FFT is zero-padded around
the active window; those zero positions do not require future audio.

Simply reducing the original `separator.win` also reduces the FFT. That would
change **160 of 504 separator state shapes** (96 normalization/input-projection
entries and 64 output-mask entries), making strict checkpoint reuse impossible.
The fixed-FFT route avoids that extra initialization difference between models.

## Checks and limitations

The probe uses the actual released checkpoint on CPU, with one shared cached
enrollment embedding and raw output on both paths. Analysis/synthesis identity
reconstruction, finite backward gradients, regular/irregular streaming parity,
output lengths and finite samples are checked. Eight future-perturbation phases
must leave already-released streaming samples bit-identical. Exact code/input
hashes, thresholds and per-check results are in [the raw run](raw_run.json).
[The independent final audit](analysis.json) passes: **113 remaining checks**
and **seven independently predicted timing ranges** agree with the observations.
Across the tested signals, maximum identity reconstruction error is
6.56e-7 and maximum streaming/whole-file difference is 1.49e-6 (tolerance 3e-6).

The middle candidate exposed a real scheduling quirk: its half-window is 192
samples, offset by 64 samples from the 128-sample input-push grid. Frames wait
an additional **4 ms** for the next push. The initial run incorrectly expected
no offset and failed two availability assertions while all numerical/weight
checks passed. The final probe includes the corrected analytical bound and a
separate 64-sample input-push control to test that explanation. This quirk is
documented rather than attributed to the FFT or hidden by the nominal
window-minus-hop formula.

The follow-up model run passed that control but exposed one additional error
in the expected timing bound: the final synthetic input push contains only
77 samples. It arrives before the next full 128-sample push and reduces the
middle candidate's minimum wait to **16.8125 ms** for that ending block. Its
real-audio input is hop-aligned and retains the 20–27.9375 ms range in the
table. An independent integer frame-support/receipt-count calculation matches
all six measured ranges and the four-ms push control. This corrects the timing
expectation without rerunning or altering model outputs. The raw report retains
its failed expectation assertion; the separate final audit records its
resolution. The probe's expectation logic is fixed for future runs.

Shortening the actual observation still changes the spectrum and model input
distribution. Retaining weights does **not** establish retained quality. No ASR,
WER, trained-quality comparison, CUDA check or training/save/resume integration
was run. The existing production streamer and vendored model sources remain
unchanged. The isolated prototype supports only the released causal
speaker-embedding model and the three window settings above.

The next step is explicit FFT/window configuration in the project training
entry point and streaming scheduler, followed by matched original-window and
shorter-window adaptation runs. The first comparison should use the original
32 ms window versus the 16 ms window: both align with the same 8 ms input pushes.

## Reproduction

```bash
.venv/bin/python scripts/probe_fixed_fft.py
.venv/bin/python scripts/summarize_fixed_fft_probe.py
```

Working evidence is in `outputs/fixed_fft_probe`; the earlier timing-expectation
failure and its exact script remain in `outputs/fixed_fft_probe_initial`.
See [implementation details and sources](../../docs/FIXED_FFT_FEASIBILITY.md).
The probe subclasses the streaming state machine implemented by Mia Lapiere;
source hashes identify the exact reused and new code. The
[exact executed probe](executed_probe.py) is saved with its raw report; the
current script includes the subsequent timing-expectation fix. These additions were
made locally; no EC2 job, commit, push or merge was performed for this task.
