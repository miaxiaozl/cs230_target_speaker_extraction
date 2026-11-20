# How much of the short-window student should adapt?

Start at the existing adapted short16 checkpoint, then compare the previous clean-only full-separator continuation with a new continuation that trains only the per-band complex mask output heads. Both use 512 updates, fresh Adam, the same clean SI-SDR objective, training examples, 3-second crops, enrollments, seeds, LR 1e-5 to 5e-6, and frozen speaker encoder. The starting student is the common zero-update control. The 16 ms window and hop of 8 ms give 8 ms nominal algorithmic delay in every condition.

Primary outcome: corpus WER on the existing 100-trial AMI DEV panel, evaluated at 0, 256, and 512 additional updates. Secondary: synthetic validation mean SI-SDR. The full-separator zero and final AMI scores are available from the previous pilot; score its saved midpoint and both new heads-only checkpoints with the same evaluation code. All checkpoint times are reported. The two time intervals establish a coarse trajectory, not an optimal stopping time. This is a single-seed comparison on a previously inspected panel.

Run from the prepared project checkout with `bash scripts/run_mask_heads.sh`. The wrapper in scripts/train_mask_heads.py applies the parameter freeze before DDP and optimizer creation. configs/mask_heads contains the two training stage configurations. The archived full-separator training traces are in results/2026-11-09-distillation-pilot/clean.

## Results

| Additional updates | Full separator AMI corpus WER | Mask heads only AMI corpus WER |
|---:|---:|---:|
| 0 (common starting student) | 57.23% | 57.23% |
| 256 | 62.27% | 57.67% |
| 512 | 62.62% | 57.49% |

All conditions use 4,604 reference words. At 512 updates the full separator made 2,883 errors and heads-only made 2,647, compared with 2,635 at the start. Heads-only made 332 fewer deletions than the full separator, partially offset by more insertions. The full-separator regression was already present by update 256. Heads-only scored slightly better at 512 than 256. The experiment supports freezing the backbone to preserve AMI recognition in this continuation; it does not establish an optimal stop before update 256 or a general result beyond this single seed and AMI panel. Raw GPU evaluations for the three newly scored checkpoints are included in the adjacent subdirectories. Run scripts/summarize_mask_heads.py to audit the comparison against the archived checkpoints and traces.
