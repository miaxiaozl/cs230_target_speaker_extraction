# Saved evidence — November 7, 2026

These are compact copies of the completed local runs so they can be inspected
directly from GitHub. The original generated paths in the JSON records refer to
the local `data/` and `outputs/` layout; reproduce those assets with the
[reproduction guide](../../docs/REPRODUCE.md).

Listen: [original mixture](audio/mixture.wav),
[target-speaker enrollment](audio/enrollment.wav),
[extracted target speech](audio/extracted.wav).

## Findings

- Pretrained CPU extraction processed the 6.44-second REAL-T DEV/AMI mixture
  in 2.54 seconds, plus 0.45 seconds for model loading.
- Official English WER fell from 54.17% (13/24 errors) to 4.17% (1/24).
  The only remaining extracted-transcript error omits standalone `w`.
- Controlled raw-model future dependence was 23.25–25.56 ms on REAL-T and
  23.50–27.44 ms across synthetic tests including hop phases, at threshold 1e-5.
- Whole-file peak normalization lets a future input change affect output from
  sample 0. Enrollment dithering must also be controlled for a valid comparison.

This is one functional example and an engineering audit. It is not a full
benchmark reproduction, a trained latency–quality curve or a novel method result.
Future-dependency estimates are distinct from actual streaming/hardware latency.

## Files

- `audio/mixture.wav`, `audio/enrollment.wav`, `audio/extracted.wav`: the three
  short clips (about 0.6 MB total), available for listening without installing
  the environment or downloading model weights.
- `inference/run.json`: complete inference setup, provenance and timing.
- `scoring/results.json`: both transcripts, official scores, word alignments,
  ASR model hashes, source version and timing.
- `scoring/transcripts.txt`, `summary.csv`: readable comparison and score table.
- `scoring/mixture/` and `scoring/extracted/`: original per-condition official
  CSV outputs and ASR predictions.
- `scoring/ground_truth/AMI_meta.csv`: selected reference metadata row.
- `latency_audit/results.json`: all 17 perturbations, RNG controls and thresholds.
- `latency_audit/future_dependency.csv`: 153 output-stage/threshold comparisons.
- `latency_audit/control_checks.json`: actual-wrapper and dither confirmations.
- `sources/dataset_card.md`, `sources/example_manifest.json`: exact dataset
  revision, original filenames, audio checksums and dataset attribution.

Model weights, caches, full datasets and NPZ traces are not included; their
download or regeneration commands are provided. The extraction model source/weights and
supplied configuration remain unchanged. The dither-off setting was temporary
within a diagnostic process only.

## Source attribution

Model and evaluator sources are recorded in `upstream.json` and `configs/` at
the repository root, with original source notices retained in `vendor/`.
Paper and code citations are in [references.bib](../../references.bib).

The audio and transcript/annotation portions of these records are derived from
[REAL-T](https://huggingface.co/datasets/REAL-TSE/REAL-T/tree/39ca3b88ffd4ce6078c1d045a3e8711fa2bd2f17),
by Shaole Li, Shuai Wang, Jiangyu Han, Ke Zhang, Wupeng Wang and Haizhou Li,
and its AMI subset. REAL-T identifies its distributed annotations as
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); that attribution
and license apply to the reused audio/transcripts/annotations and extracted
audio adaptation here. The underlying [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/)
is credited to the AMI project / Jean Carletta and identified by the dataset
card as CC BY 4.0. The selected reference transcript is unchanged; ASR hypotheses
and diagnostic alignments are additional generated outputs. Original dataset
terms and corpus citations are retained in `sources/dataset_card.md`. This
notice does not relicense the separately licensed code or model weights.
