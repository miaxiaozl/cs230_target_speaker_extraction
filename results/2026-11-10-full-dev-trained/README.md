# Full official DEV TER for the trained checkpoints — November 10, 2026

Author: Mia Lapiere. Extends the
[released-model full-DEV run](../2026-11-09-full-dev/README.md) to the three
512-update checkpoints from the [four-checkpoint comparison](../2026-11-09-real-t-checkpoints/README.md).
Run on the shared EC2 T4 with `scripts/evaluate_full_dev.py`, same protocol.

## Results

All 1,991 official DEV pairs per model; every run passed the official
evaluator check. Mean trial TER, lower is better.

| Model | Active window / algorithmic delay | All DEV | AISHELL-4 | AMI | AliMeeting | CHiME6 | DipCo | English | Mandarin |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| released32 (from 2026-11-09) | 32 ms / 24 ms | 0.6998 | 0.6391 | 0.6503 | 0.6395 | 0.8483 | 0.6397 | 0.7342 | 0.6394 |
| original32, LR 1e-4→5e-5 | 32 ms / 24 ms | 0.7047 | 0.5703 | 0.6650 | 0.6619 | 0.8614 | 0.6361 | 0.7463 | 0.6314 |
| short16, LR 1e-4→5e-5 | 16 ms / 8 ms | 0.7010 | 0.5687 | 0.6338 | 0.6558 | 0.8885 | 0.6342 | 0.7431 | 0.6268 |
| original32_lower_lr, LR 1e-5→5e-6 | 32 ms / 24 ms | **0.6944** | 0.6069 | 0.6444 | 0.6408 | 0.8486 | 0.6368 | **0.7313** | 0.6295 |

Paired per-trial difference versus released32 (95% paired bootstrap CI,
2,000 resamples, seed 0):

| Model | Mean TER difference | 95% CI | Better / worse / tied trials |
|---|---:|---|---|
| original32 | +0.0048 | [−0.0028, +0.0125] | 865 / 846 / 280 |
| short16 | +0.0012 | [−0.0086, +0.0107] | 937 / 823 / 231 |
| original32_lower_lr | −0.0054 | [−0.0100, −0.0007] | 795 / 604 / 592 |

## Interpretation

- The 8 ms model is statistically indistinguishable from the released 24 ms
  model on full DEV, despite 3.1 dB lower synthetic SI-SDR than the equally
  trained 24 ms control.
- Its large gain on the 100-mixture AMI panel does not generalize: AMI improves
  (0.650→0.634) but CHiME6 worsens (0.848→0.889).
- The lower-LR 32 ms model gives the only CI-excluding-zero gain, and it is small.
- Single seed, 512 updates, not converged; the short16/lower-LR cell is still missing.

## Protocol and checks

- `evaluate_full_dev.py` gained `--checkpoint-dir`, `--checkpoint-sha256`,
  `--expected-window` and `--label`. Trained checkpoints load through
  `frontend_policy.load_project_extractor`; the restored active window and the
  unchanged speaker-encoder state are checked before scoring. Defaults leave the
  released-model path unchanged.
- Check: on 1 pair per corpus, the edited script reproduced Mia's released run
  bit-identically (same PCM16 hashes and TER). Its settings signature differs
  only because it includes the edited script's hash.
- Runs used a separate EC2 checkout (`~/fulldev_trained`) at commit `f07cd5f`
  plus this script change, symlinked to the shared `data/`, `pretrained/` and
  `runs/`. Mia's checkout was not modified.
- Checkpoint hashes match `configs/real_t_checkpoint_comparison.json`.
- Runtime: short16 51 min, original32 42 min, original32_lower_lr 58 min.

## Files

- `<model>/results.json`: full per-trial records (transcripts, edit counts,
  output hashes, RNG states), settings and summaries.
- `<model>/TER.csv`: official evaluator output. `<model>/settings.json`: run signature.
- `comparison.txt`: output of `scripts/compare_full_dev_trained.py`.
- `run_three.sh`, `run_three.log`: exact commands and timings.
- Extracted audio (FLAC) remains on EC2 under `~/fulldev_trained/outputs/`.

Recompute the table and bootstrap intervals from the checked-in reports using
Python 3. Run from the repository root.

```bash
python3 scripts/compare_full_dev_trained.py
```
