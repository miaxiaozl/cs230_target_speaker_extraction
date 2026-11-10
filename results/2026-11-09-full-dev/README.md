# Full official DEV TER — November 9, 2026

**Approximate reproduction, not an exact published-score match.** The unchanged
released `spk_emb_causal_100` checkpoint scored **0.699840906 TER** over all
**1,991 official DEV mixture–enrollment pairs**. The challenge report lists
**0.705** for `BSRNN_EMB_CAUSAL`: our result is 0.005159094 lower, or **0.516
percentage points**. It rounds to 0.700, not 0.705. Lower is better. This is
evaluation of released weights, not reproduction of their training process.

| Corpus | Pairs | Mean trial TER |
|---|---:|---:|
| AISHELL-4 | 240 | 0.639139 |
| AMI | 592 | 0.650328 |
| AliMeeting | 481 | 0.639492 |
| CHiME6 | 545 | 0.848305 |
| DipCo | 133 | 0.639650 |
| **All DEV** | **1,991** | **0.699841** |

English-only mean trial WER is **0.734169** (1,270 pairs); Mandarin mean trial
CER is **0.639374** (721 pairs). These are averages of individual trials, not
token-weighted totals. The primary score is the official unweighted mean over
all 1,991 trial error rates; rates above 1 are retained, as in the evaluator.
There is no full-DEV mixture-condition score in this experiment, so it does not
measure the full-set improvement over unprocessed mixtures.

## What was verified

- No pair was excluded or replaced based on quality. The pinned metadata cover
  all five corpora, 528 mixture WAVs and 242 enrollment WAVs.
- All 770 input WAVs match the dataset's published LFS SHA256 object IDs.
  Checkpoint/config hashes match the recorded official download.
- Extraction calls the unchanged official `process_tse_row` and original
  callable `Extractor`, with native GPU enrollment, normal output normalization
  and VAD disabled. No streaming wrapper, shorter window, fine-tuning or
  distillation is involved.
- The official FP32 English and Mandarin Zipformer recognizers and unchanged
  normalization/TER functions are used. The full official evaluator and its
  overall aggregation agree with every saved trial score and the primary mean.
- All 1,991 saved audio hashes pass, and a separate edit-distance implementation
  recomputes all 1,991 error counts. PCM16 WAVs were scored first, then stored
  as sample-identical lossless FLAC; the conversion was verified per trial.
- The callable Extractor class is identical between the evaluator's referenced
  WeSep commit and our source snapshot. The 12 intervening commits change no
  model math; the three-line extractor-file change is outside that class.
  Source comparison evidence is saved here.

Inference/scoring took **2,318 seconds (38.6 minutes)** on the AWS T4 instance,
excluding downloads and the initial five-pair probe. ASR used CPU with two
threads. This elapsed time is not a streaming latency measurement. The probe
was explicitly incomplete; its cached first trial per corpus was resumed with
the saved RNG state.

## Remaining mismatch and runtime sensitivity

The exact cause of the 0.00516 gap from the paper has **not been isolated**.
Published aggregate scores alone do not provide a per-trial transcript target
for diagnosing it. Public release revisions, package/hardware differences and
enrollment dither/RNG behavior remain possible explanations, not established
causes. We have not changed selection, references or aggregation to force a
match, and we do not claim the lower score is a model improvement.

This run initializes the model once per corpus and preserves continuous RNG in
CSV row order. It uses deterministic inference flags and restores cuDNN
benchmarking off after the upstream constructor reenables it. The earlier
100-pair pilot instead fixed a CPU enrollment draw separately for each trial
and used four ASR threads. On those same 100 pairs the present runtime gives
token-weighted WER **62.45%**, versus **61.58%** in the preserved pilot; 68 raw
transcripts differ and the largest failures persist. Several runtime choices
changed together, so this comparison does not isolate a cause or establish
that either setting is intrinsically more accurate.

The authors describe these synthetic-English-trained systems as lower-bound
reference baselines. Our close full-set score is consistent with weak real
conversation performance. It does not establish that the system is strong
enough for hearing aids or that a related non-causal model will be a good
distillation teacher. No other published quality metric or EVAL split was run.

## Evidence and reproduction

- [Protocol, controls and commands](../../docs/FULL_DEV_REPRODUCTION.md).
- [Compact complete report](results.json): settings, hashes, all transcripts,
  per-trial edits and per-corpus/language results.
- [Independent audit](analysis.json), [official scores](TER.csv),
  [simple per-trial table](summary.csv), [corpus table](corpus_summary.csv).
- [Frozen complete protocol](protocol.json), original metadata in
  `ground_truth/`, and all five `*_predicted.csv` files.
- [EC2 packages](environment.txt), [source comparison](upstream_source_comparison.json),
  [Extractor equivalence](extractor_class_comparison.json),
  [prior-pilot runtime comparison](pilot100_native_comparison.json).

Raw resumable trial records, RNG states and all 1,991 FLAC files are retained
under `outputs/full_dev_official` both locally and on EC2. The compact report
omits RNG byte blobs and duplicate protocol rows, preserving the SHA256 of the
full raw report. No original model or evaluator source was edited. EC2's base
Git revision is `cd895ef`; the executed runner and official-function SHA256s,
rather than a claim of a clean committed checkout, identify the actual code.

After retrieval, run `python scripts/summarize_full_dev.py` locally to verify
the evidence again. Large working inputs/audio/models are ignored by Git.
Current code/docs/results have not been committed or pushed as part of this task.
The shared EC2 is idle but remains running; about **1.9 GiB** of root disk is
free. Review storage before larger training. Prepared training data remain intact.

## Sources and rationale

The [official report, Section IV and Table V](https://arxiv.org/html/2607.15198v1#S4)
defines the reference model and published score. Code is from the
[official baseline](https://github.com/REAL-TSE/wesep-real-tse) and
[official evaluation toolkit](https://github.com/REAL-TSE/REAL-TSE-Challenge).
Dataset and source-corpus citations are in `references.bib` at the project root.

The original proposal, Sections 5–6, chose a released causal BSRNN to make
controlled latency/window and distillation experiments affordable, and planned
published-score reproduction first. It was a practical, reproducible model
family choice, not the outcome of a comparison establishing the strongest
real-world extractor. Related non-causal variants are candidate teachers whose
quality still needs to be measured.
