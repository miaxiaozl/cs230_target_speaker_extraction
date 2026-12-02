# Asymmetric 8 ms pilot — December 2, 2026

Author: Mia Lapiere. Matched comparison requested in
[the symmetric 8 ms handoff](../../docs/SYMMETRIC_8MS_HANDOFF.md): the same
512-update recipe as the symmetric `short16` control, changing only the
frontend. Design and CPU checks: [2026-11-28-asymmetric-frontend](../2026-11-28-asymmetric-frontend/README.md).

**Status:** complete. At the same 8 ms delay, the asymmetric window beats the
symmetric control on synthetic SI-SDR (+1.77 dB), AMI-100 WER (−1.71 points)
and full official DEV TER (−1.85 points, 95% CI excludes zero). It is also the
lowest full-DEV TER of any model in the project, including the released 24 ms
baseline.

## What was trained

| | Symmetric control `short16` | **Asymmetric `asym16`** |
|---|---|---|
| Analysis window | 256 samples (16 ms) | **512 samples (32 ms), asymmetric** |
| Synthesis window | 256 samples (16 ms) | 256 samples (16 ms) |
| FFT / hop | 512 / 128 (8 ms) | 512 / 128 (8 ms) |
| Nominal algorithmic delay | 8 ms | 8 ms |
| Measured sample wait (released weights) | 8–13.8 ms | 8–14.5 ms |
| Start | released `spk_emb_causal_100` | same |
| Updates / LR | 512, 1e-4 → 5e-5 | same |
| Data | 497 distinct Libri2Mix mixtures, same crops, enrollments and seed | same |
| Speaker encoder | parameters and BatchNorm frozen | same |

Configs: [`configs/asymmetric_pilot/`](../../configs/asymmetric_pilot/), identical to
`configs/matched_windows_pilot/short16_*.yaml` except the frontend and output paths.

## Results: synthetic validation SI-SDR

500 Libri2Mix dev mixtures (1,000 targets), mean SI-SDR in dB, higher is better.

| Updates | Symmetric `short16` | **Asymmetric `asym16`** | Difference |
|---:|---:|---:|---:|
| 0 (untrained) | −1.99 | **0.66** | +2.65 |
| 256 | 4.61 | **6.56** | +1.95 |
| 512 (final) | 4.99 | **6.76** | **+1.77** |

For reference, the 32 ms-window control trained the same way reached 8.07 dB
(24 ms delay). At the same 8 ms delay, the asymmetric window recovers 1.77 of
the 3.07 dB the symmetric short window lost (58%).

## Checks

- **Identical inputs:** all 1,256 first-stage and 756 resume-stage logged
  batches (training and validation) have identical mixture, target, enrollment
  and speaker-encoder-input hashes to `short16`'s (`training/*_batches.jsonl`).
- **Exact resume:** model, Adam, scheduler, scaler and frontend metadata restored
  exactly in a fresh process after update 256 (`training/resume_metrics.json`).
- **Frontend recorded:** both checkpoints record
  `window: asymmetric_dual`, analysis 512, synthesis 256.
- Training: 9.5 + 6.4 minutes on the shared T4, including three validation passes.

Checkpoints on the shared EC2 volume (excluded from Git), SHA-256 in
`training/checkpoint_sha256.txt`:
`runs/asymmetric_20261202/asym16/models/checkpoint_2.pt` (final; `avg_model.pt`
links to it for the evaluators).

## Limits

Single seed and 512 updates. Earlier pilots
showed synthetic SI-SDR does not reliably predict real-conversation WER, so the
REAL-T scores are the deciding comparison.

## REAL-T scoring

Same evaluators and protocols as the earlier checkpoints
(`scripts/evaluate_real_t.py`, `scripts/evaluate_full_dev.py`, now with
`--frontend asymmetric`); no REAL-T audio was used in training.

**AMI-100 panel** (100 English AMI DEV mixtures, 4,604 reference words):

| Model | Delay | Corpus WER ↓ | Mean trial WER ↓ | Word errors |
|---|---:|---:|---:|---:|
| Unprocessed mixture | — | 63.84% | 72.65% | 2,939 |
| Released 32 ms | 24 ms | 61.58% | 65.81% | 2,835 |
| Symmetric 8 ms `short16` | 8 ms | 57.23% | 64.11% | 2,635 |
| **Asymmetric 8 ms `asym16`** | **8 ms** | **55.52%** | **62.42%** | **2,556** |

Versus the mixture, `asym16` improves 67 trials, ties 7 and worsens 26
([`ami100/results.json`](ami100/results.json)).

**Full official DEV** (1,991 pairs, mean trial TER, lower is better; every run
passed the official evaluator check):

| Model | Delay | All | AISHELL-4 | AMI | AliMeeting | CHiME6 | DipCo | English | Mandarin |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Released 32 ms | 24 ms | 0.6998 | 0.6391 | 0.6503 | 0.6395 | **0.8483** | 0.6397 | 0.7342 | 0.6394 |
| Original-window adapted | 24 ms | 0.7047 | 0.5703 | 0.6650 | 0.6619 | 0.8614 | 0.6361 | 0.7463 | 0.6314 |
| Symmetric 8 ms `short16` | 8 ms | 0.7010 | 0.5687 | 0.6338 | 0.6558 | 0.8885 | 0.6342 | 0.7431 | 0.6268 |
| **Asymmetric 8 ms `asym16`** | **8 ms** | **0.6826** | **0.5441** | **0.6223** | 0.6441 | 0.8617 | **0.6054** | **0.7233** | **0.6108** |

Paired per-trial differences (2,000-resample bootstrap, seed 0;
[`full_dev_comparison.txt`](full_dev_comparison.txt)):

| `asym16` minus | Mean TER difference | 95% CI | Better / worse trials |
|---|---:|---|---|
| Symmetric 8 ms `short16` | **−0.0185** | [−0.0263, −0.0111] | 945 / 806 |
| Released 32 ms | −0.0173 | [−0.0265, −0.0081] | 1,001 / 748 |
| Original-window adapted | −0.0221 | [−0.0308, −0.0139] | 995 / 748 |

The best symmetric 8 ms model from the distillation study (heads-only clean
continuation, 3,072 extra updates) scored 0.7003; it used a different recipe,
so it is not the matched control here.

**Delay on the trained checkpoint**: perturbing future input changed output
127–231 samples (7.9–14.4 ms) before the perturbation, within the 255-sample
bound ([`trained_asym16_delay.json`](trained_asym16_delay.json)). Training did
not add lookahead.

## Interpretation

- At equal algorithmic delay, giving the separator 32 ms of past input through a
  long analysis window, while keeping a 16 ms synthesis window, improves both
  synthetic and real-conversation quality. Unlike the symmetric short window's
  AMI-panel gain, this improvement holds on full DEV, in both languages and in
  four of five corpora.
- CHiME6 remains the weakest corpus; the released 24 ms model is still best
  there (0.848 vs 0.862).
- Single seed and a 512-update budget; the reserved REAL-T evaluation split has
  not been used.

Files: `ami100/` and `full_dev/` hold per-trial records (transcripts, edit counts,
output hashes); extracted audio stays on EC2 under `~/asym_run/outputs/`.
`run_scoring2.sh` / `run_scoring.log` are the exact commands and timings
(AMI-100 2.6 min, full DEV 39 min on the T4).
