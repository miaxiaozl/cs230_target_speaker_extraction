# Frozen encoder verification — November 9, 2026

The new project training policy freezes encoder parameters and keeps the
encoder in eval mode after every parent train/eval transition. Separator
training stays enabled. See [policy and entry points](../../docs/TRAINING_POLICY.md).

All eight unit/regression tests passed. `results.json` records the real-model
CPU check: two synthetic-input gradient updates, all five assertions passed.
All **221 encoder state entries** were unchanged, no encoder gradients were
created, and a separator parameter changed. Native checkpoint keys were loaded
strictly. No DEV audio was used for these optimizer steps.

This verifies policy behavior and gradient routing. It does not measure speech
quality, demonstrate CUDA resume under the new policy, or establish why the
earlier tiny validation loss increased. The old CUDA run is retained unchanged
under [2026-11-08-tiny-training](../2026-11-08-tiny-training/README.md).
