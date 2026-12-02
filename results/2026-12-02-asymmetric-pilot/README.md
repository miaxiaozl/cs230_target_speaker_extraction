# Asymmetric 8 ms pilot — December 2, 2026

Author: Mia Lapiere. Matched comparison requested in
[the symmetric 8 ms handoff](../../docs/SYMMETRIC_8MS_HANDOFF.md): the same
512-update recipe as the symmetric `short16` control, changing only the
frontend. Design and CPU checks: [2026-11-28-asymmetric-frontend](../2026-11-28-asymmetric-frontend/README.md).

**Status:** training complete. AMI-100 and full-DEV scoring in progress; this
file will be updated with their results.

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

Single seed, 512 updates, synthetic validation only so far. Earlier pilots
showed synthetic SI-SDR does not reliably predict real-conversation WER, so the
REAL-T scores below are the deciding comparison.

## REAL-T scoring

Pending: AMI-100 corpus WER (`short16`: 57.23%) and full official DEV TER
(`short16`: 70.10%), plus a future-dependence check on the trained checkpoint.
