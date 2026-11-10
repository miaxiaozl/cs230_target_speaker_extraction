# Larger training and validation data

The prepared data replace the 16-mixture smoke fixture for future controlled
fine-tuning. No larger training run is started by the preparation scripts.

Subsequent [matched-window AWS pilots](MATCHED_WINDOW_PILOTS.md) completed 512
updates per arm on 497 distinct mixtures from this pool and all 500 validation
mixtures. [Results](../results/2026-11-09-matched-windows/README.md) are separate
from data-preparation evidence; no full-pool or converged training is implied.

| Split | Mixtures | Native LibriSpeech split | Role |
|---|---:|---|---|
| train | 5,000 | train-clean-100 | Gradient updates |
| dev | 500 | dev-clean | Training validation and model selection |
| test | 500 | test-clean | Reserved; not scored or used for tuning in this task |

Mixtures use the official [LibriMix metadata](https://github.com/JorisCos/LibriMix/tree/b898ca375c03e4039cdb3dbe3dd485aad58ec7d1/metadata/Libri2Mix),
revision `b898ca375c03e4039cdb3dbe3dd485aad58ec7d1`: two sources, clean,
16 kHz, `min` alignment, official gains, PCM16. The clean mixture is formed from
the gain-scaled float32 sources before separate PCM16 writes, matching the
upstream generation order. Up to a few quantization units between a saved
mixture and the sum of saved targets are expected and checked. No WHAM noise
download is needed for `mix_clean`.

The protocol and source CSV checksums are fixed in
[configs/librimix_subset5000.json](../configs/librimix_subset5000.json).
Within each split, mixture IDs are ranked by
`SHA256("cs230-libri:20261109:" + mixture_ID)` and the requested prefix is taken.
There is no score-based selection or repeated dataset row. This is a subset,
not a reproduction of the complete 150-epoch published training recipe.

## Separation and enrollment

Train/dev/test speakers and source utterances are checked to be disjoint.
Each speaker has three enrollment utterances from the same native split,
excluded from **every selected mixture source** in that split. Enrollment clips
are centered crops, at most five seconds and at least three seconds long.
Training randomly chooses from these pools. Dev/test have one fixed,
hash-selected enrollment per mixture/target.

This custom enrollment protocol is deliberately explicit and leakage-checked;
it is **not** the official BUT SpeakerBeam enrollment map. Do not label scores
on these subsets as full official Libri2Mix benchmark results. Neither REAL-T
DEV nor REAL-T EVAL audio enters training, validation-loss data, or augmentation.

The original baseline probably already saw these train sources, and its
checkpoint selection may have used the original Libri2Mix dev split. These are
properly separated for **our future updates**, not proof of independence from
all upstream pretraining. REAL-T EVAL remains available for final evaluation.

## Prepare and verify

Run from the repository root in the existing environment:

```bash
python scripts/download_librimix_metadata.py
python scripts/download_librispeech.py --remove-archives --connections 8
python scripts/prepare_librimix_subset.py
python scripts/validate_librimix_subset.py
```

The metadata downloader verifies pinned CSV checksums and stores the source
metadata and revision file in `data/librimix_source_metadata/`. The CSVs are also
copied into the preparation evidence for convenient reproduction.

LibriSpeech comes from the official OpenSLR archives; published MD5 checksums
are verified before extraction. The large archive uses resumable byte ranges.
`--remove-archives` deletes only successfully verified/extracted downloaded
archives. Original FLACs and generated data remain. Preparation checks its
estimated additional storage plus a 2 GiB reserve before writing mixtures.

Working files on the shared instance are under:

```text
/home/ubuntu/cs230_target_speaker_extraction/data/librispeech_originals/
/home/ubuntu/cs230_target_speaker_extraction/data/librimix_subset5000/
  selection.json
  manifest.json
  validation_checks.json
  train/, dev/, test/
    mix_clean/, s1/, s2/, enrollment/
    samples.jsonl, raw.list, cues.yaml
    enrollment_pool.json, fixed_enrollment.json, records/
```

The manifest records source/archive provenance, audio hashes, durations, speaker
membership and alignment checks. The independent validator exercises actual
upstream dataset/collate batches and verifies split and enrollment separation.
The audio is excluded from Git; stopping EC2 retains its EBS files.

## Prepared training configuration

Preparation writes `configs/baseline_finetune_libri5000.yaml`. It warm-starts
the untouched original-window checkpoint, freezes speaker-encoder parameters
and BatchNorm statistics, uses one GPU, FP32, batch size 1 (two target examples
after collation), two loader workers, prefetch 2, and a 128-example shuffle
buffer to avoid loading thousands of full utterances per worker into RAM.
It uses three-second random training crops and an initial LR of 1e-4 for one
initial fine-tuning epoch. This is a starting configuration, not a tuned recipe.

Validation uses complete utterances and fixed enrollments. The opt-in
`dataset_args.validation_whole_utterance` flag is enforced by
`scripts/validation_policy.py` through the project training entry point; it
avoids fresh random validation crops. Training crops remain unchanged. The
original enrollment fbank dither remains enabled, so this is not a claim of
bit-identical repeated loss values without controlling RNG as well.

When a training experiment is requested, use:

```bash
python -m torch.distributed.run --standalone --nproc_per_node=1 \
  scripts/train_with_frozen_encoder.py \
  --config configs/baseline_finetune_libri5000.yaml
```

Preparation does **not** execute this command. Choose a new experiment directory
for each real comparison and use matched data, training budgets and policies.

## Attribution

LibriSpeech: Panayotov, Chen, Povey and Khudanpur, ICASSP 2015, CC BY 4.0,
[OpenSLR](https://www.openslr.org/12). LibriMix: Cosentino, Pariente, Cornell,
Deleforge and Vincent, *LibriMix: An Open-Source Dataset for Generalizable Speech
Separation*, 2020. Source gains/mixture definitions are from the pinned LibriMix
repository. Our changes are deterministic subset selection and enrollment
construction, with the generation settings above. See [references.bib](../references.bib).
