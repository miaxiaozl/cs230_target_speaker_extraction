# Twenty-trial English REAL-T DEV baseline — November 9, 2026

**Corpus WER: 58.19% mixture → 56.29% extracted**, a reduction of 1.90
percentage points. Twelve trials improved, two tied, and six worsened. All
20 trials completed and matched the official evaluator's per-trial scores and
word counts; none were removed or replaced after scoring.

| Condition | Errors / reference words | Corpus WER | Substitutions | Deletions | Insertions |
| --- | --- | --- | --- | --- | --- |
| Original mixture | 490 / 842 | 58.19% | 169 | 59 | 262 |
| Extracted target | 474 / 842 | 56.29% | 144 | 188 | 142 |

Unweighted mean trial WER was 69.62% → 62.55%; median was 64.91% → 61.17%.
The word-weighted corpus figure above is the primary aggregate. WER can exceed
100% because of insertions. The lower insertion count and higher deletion count
show why a larger evaluation is needed; they do not prove a particular model
failure mechanism. This pilot gain is much smaller than the first single-example
result, which should not be generalized to the dataset.

## Protocol and coverage

Untouched official `spk_emb_causal_100` checkpoint; no DEV fine-tuning. The
selection was frozen before scoring in commit `f1f8329`: 20 distinct English
DEV/AMI mixtures, 15 recording IDs, 13 target speakers, 392.47 seconds in total.
Selection balances recordings among eligible 5–30-second clips, selects one
enrollment/target per mixture with seed 20261109, and excludes the previously
scored mixture. This is a limited AMI pilot, not the full English benchmark or
20 independent conversations.

Extraction used CPU, four threads, seed 42 per trial, VAD off and the upstream
whole-file peak normalization. ASR used the same official English Zipformer
FP32 weights, greedy decoder and text normalizers as the first scoring run.
Hashes and exact settings are recorded. The new BatchNorm training policy has
no effect on this untouched eval-mode inference baseline. Reproduce with
[docs/DEV20_EVALUATION.md](../../docs/DEV20_EVALUATION.md).

## Files and examples

- `results.json`: complete settings, source/model hashes, all references and raw /
  normalized predictions, error counts, coverage and aggregate statistics.
- `summary.csv`: all 20 per-trial scores and counts for analysis/plotting.
- `data_manifest.json`: exact trial metadata, source paths and downloaded hashes.
- `ground_truth/AMI_meta.csv`: only the selected 20 official metadata rows.
- `mixture/`, `extracted/`: original prediction CSVs and official TER outputs.
- [largest improvement](examples/largest_improvement.wav): `dev20_05`, WER
  104.76% → 38.10%.
- [largest regression](examples/largest_regression.wav): `dev20_12`, WER
  44.93% → 66.67%.

The two listening examples were chosen after scoring solely to illustrate the
largest per-trial improvement/regression. The overall cohort was prespecified.
Full working audio remain in `data/real_t_dev20` and `outputs/real_t_dev20_v2`
on the evaluation machine, outside Git. The dataset's original transcripts
were not manually corrected. No speaker-similarity, activity-F1 or DNSMOS score
was computed. This is offline quality evaluation, not a streaming-latency result.

## Attribution

Audio/transcripts and the extracted adaptations derive from
[REAL-T](https://huggingface.co/datasets/REAL-TSE/REAL-T/tree/39ca3b88ffd4ce6078c1d045a3e8711fa2bd2f17),
by Shaole Li, Shuai Wang, Jiangyu Han, Ke Zhang, Wupeng Wang and Haizhou Li,
and its AMI subset. The distributed REAL-T material and extracted audio
adaptations here carry [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
The underlying AMI corpus is credited to the AMI project / Jean Carletta and
identified as CC BY 4.0 in the dataset card. The full source notice is retained
in [the original evidence](../2026-11-07/README.md#source-attribution) and
`references.bib`; these terms do not relicense the separate model/code.
