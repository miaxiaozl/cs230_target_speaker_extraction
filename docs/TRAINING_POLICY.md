# Fixed speaker encoder policy — November 9, 2026

For new project training runs, keep the pretrained speaker encoder's parameters
and BatchNorm running statistics fixed while the separator learns. The project
wrapper enforces both `requires_grad=False` and encoder eval mode after every
parent `train()` call, including calls propagated through DDP. Whole-model
validation still uses eval mode. This keeps speaker conditioning fixed across
original-window and future lower-delay comparisons; it is not a claim that
BatchNorm adaptation is always wrong or caused the old validation change.

## Entry points

The tiny-training runner now installs this policy automatically:

```bash
python scripts/run_tiny_training.py
```

For a full, separately prepared training configuration, use the project entry
point on the CUDA machine instead of invoking the vendored trainer directly:

```bash
python -m torch.distributed.run --standalone --nproc_per_node=1 \
  scripts/train_with_frozen_encoder.py --config /path/to/prepared_config.yaml
```

The config must contain the upstream trainer's required paths/settings and a
single-GPU `gpus: [0]` setting. This command is not itself a full training-data
preparation recipe. `scripts/training_policy.py` creates a project subclass
whose `train()` reasserts encoder eval mode; model state-dict keys remain
compatible with native checkpoints. The policy is applied before DDP and
optimizer construction. No vendored source or official checkpoint is edited.
Direct use of the upstream training entry point retains upstream behavior.

## Verification

```bash
python -m unittest discover -s tests -v
python scripts/check_training_policy.py
```

The eight unit/regression tests passed. The real-model CPU integration test
loads the official checkpoint strictly, performs two synthetic-input gradient
updates with repeated eval→train transitions, and verifies all 221 encoder state
entries remain bit-for-bit unchanged, encoder gradients stay absent, and a
separator parameter updates. All five integration assertions passed. Evidence:
[results/2026-11-09-training-policy](../results/2026-11-09-training-policy/README.md).
The current tiny-training worker additionally asserts that complete encoder
state stays unchanged during each training epoch.

The later [matched-window pilots](MATCHED_WINDOW_PILOTS.md) verify this policy
through 512 CUDA updates per arm and fresh-process checkpoint resume; complete
encoder state remains unchanged. The completed November 8 CUDA check used the earlier
parameter-only freeze policy; its original results and hashes remain historical
evidence rather than being relabeled as results of this change. To reproduce
that historical run exactly, use commit
`cd895ef8a7af28ddb9c78178b377533893d6f94d` and its recorded configuration.

The 20-trial quality evaluation uses the untouched official model in eval mode.
This training-only policy does not change those baseline inference outputs.
