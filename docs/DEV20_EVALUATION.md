# Prespecified English REAL-T DEV evaluation

This pilot evaluates the untouched `spk_emb_causal_100` checkpoint on 20
English DEV/AMI trials. The fixed selection was committed before scoring in
`f1f8329`, using metadata from REAL-T revision
`39ca3b88ffd4ce6078c1d045a3e8711fa2bd2f17`.
See [results](../results/2026-11-09-dev20/README.md) for the aggregate, per-trial
scores, original references/predictions, manifests and example output audio.

## Reproduce locally

Use the inference/scoring environment in [REPRODUCE.md](REPRODUCE.md), download
the official causal extraction checkpoint and English Zipformer weights, then:

```bash
python scripts/download_dev20.py
python scripts/evaluate_dev20.py --threads 4 --output-dir outputs/real_t_dev20_pilot
```

The download helper reuses/validates a saved manifest and checks original mono
16 kHz files. The evaluator verifies every input hash, extraction checkpoint
hashes and the ASR weights against the original pinned scoring run. Trial caches
are tied to the selection, code hash, checkpoint/ASR weights and inference
settings; changed settings require a new output directory. Per-trial outputs
are saved as the run progresses, so an interrupted run can resume without
dropping difficult trials. A completed uncached local run took about 255 seconds
under its recorded conditions; this is not a hardware benchmark.

The model uses whole-file upstream inference, VAD off, output peak normalization
on, and Torch seed 42 reset per trial for enrollment dither. ASR uses the official
English Zipformer backend, FP32 weights, greedy decoding and the evaluator's
reference/hypothesis normalizers. Both conditions are scored against the same
target-speaker transcript. Every individual WER and reference-word count is
cross-checked against the official `evaluate_TER` output; independent edit
alignment verifies each error total. Aggregate WER is **total errors / total
reference words**, not the unweighted mean of utterance WERs.

The runner preserves upstream output length: `floor(input_samples / hop) * hop`.
It records the omitted tail (0–96 samples in this set; up to 127 possible) rather
than padding or modifying model output. An initial overly strict length check
was corrected to this documented upstream convention before the completed run.

## Selection and scope

`configs/real_t_dev20_selection.json` freezes the selection rule, seed,
metadata checksum and all 20 metadata rows. Eligible trials are English AMI DEV
mixtures/enrollments of 5–30 seconds with at least five reference whitespace
words. The previously scored mixture is excluded. A fixed RNG chooses one
enrollment/target per distinct mixture, shuffles candidates within recordings,
then samples round-robin over shuffled recording IDs until 20 are selected.
No ASR/model score is used for selection; no trial is replaced after scoring.

The sample contains 20 distinct mixtures, 15 recording IDs and 13 target
speakers, totaling 392.47 seconds. AMI sessions/speakers can be related across
recordings; these are not 20 independent corpus samples. The duration/reference
filters and recording balancing define a pilot slice, not an unbiased estimate
of the complete English REAL-T benchmark. DEV is held out from our training and
reserved for development; a final untouched test split remains separate.

## Interpretation

Corpus WER was 58.19% on mixtures and 56.29% after extraction (490 → 474 errors
over 842 reference words). Twelve trials improved, two tied and six worsened.
The gain is modest and much smaller than the earlier single easy example.
Insertions fell (262 → 142), while deletions rose (59 → 188). These ASR error
patterns justify inspecting target suppression/interference cases, but do not
by themselves prove which acoustic/model failure caused a recognition error.

This is one component of the official evaluation: no speaker similarity,
activity F1, DNSMOS or clean-reference signal metric was measured. WER reflects
both extraction and recognition errors. It may exceed 100% because insertions
are not capped. The BatchNorm change is a future-training policy; it does not
change this untouched eval-mode checkpoint or explain these baseline scores.

The quality evaluation follows the offline upstream normalization convention.
Do not present its wall times as streaming latency or assume a future raw/causal
gain path has identical ASR scores without measuring that path. Use the fixed
trials for later controlled comparisons and report all cases, including failures.
