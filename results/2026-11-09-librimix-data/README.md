# Prepared larger training data — November 9, 2026

**Complete and validated on EC2; no larger training run started.**

| Split | Distinct mixtures | Target examples | Speakers | Mixture audio |
|---|---:|---:|---:|---:|
| train | 5,000 | 10,000 | 251 | 15.54 h |
| dev | 500 | 1,000 | 40 | 44.19 min |
| reserved test | 500 | 1,000 | 40 | 41.67 min |

Speaker and source-utterance overlap across splits is zero. Three independent
enrollment utterances per speaker are excluded from every selected mixture
source (753 train / 120 dev / 120 test enrollment clips). Training uses random
enrollment pools; dev/test map a fixed enrollment to each mixture/target.

The mixtures follow official Libri2Mix clean, 16 kHz, min-length metadata/gains;
this is a deterministic subset with a custom enrollment protocol. It is not
the complete published recipe or the BUT SpeakerBeam evaluation enrollment map.
Training sources overlap expected upstream pretraining, and upstream checkpoint
selection may have used Libri2Mix dev. The split guarantees apply to our updates,
not independence from every upstream use. REAL-T DEV/EVAL are excluded.

All three OpenSLR archive checksums passed. Generation checked mono 16 kHz
sources, clipping, finite samples and source/mixture alignment within PCM16
quantization tolerance. Generated audio hashes were checked again on reuse.
The independent validator confirmed split/enrollment membership and passed nine
actual upstream dataset/collate batches: finite inputs/targets/enrollments,
correct target expansion, aligned source sums, three-second training crops and
full-utterance dev/test validation. No optimizer was run.

The first loader check caught a missing `guaranteed: true` declaration in the
generated audio cue files. The declaration was added, files regenerated from
verified cached audio, and all loader checks then passed. It was a configuration
compatibility issue caught before training, not a change to the source audio.

## Files

- `protocol.json`: source revisions/checksums, subset and enrollment rules.
- `source_metadata/`: the three pinned official mixture CSVs and revision record.
- `selection.json`: exact selected mixture IDs.
- `manifest.json`: source archive proofs, per-split membership/durations,
  generated audio hashes and source/enrollment provenance.
- `validation_checks.json`: independent split/enrollment and loader results.
- `training_config.yaml`: one-GPU original-window fine-tuning starting config;
  also saved at `configs/baseline_finetune_libri5000.yaml`.
- `train/`, `dev/`, `test/`: JSONL sample lists, cue specifications and mappings;
  source/target/enrollment audio remains excluded from Git.

Actual audio is on the shared instance at
`/home/ubuntu/cs230_target_speaker_extraction/data/librimix_subset5000`.
Original FLACs remain under `data/librispeech_originals`. Generated mixture/target
WAVs total about 5.87 GB, plus enrollment clips and metadata. Approximately
3.3 GiB of root space remains; review storage before longer training or retaining
many checkpoints. The download archives were removed only after successful
checksum verification/extraction; stopping EC2 preserves the prepared data.

The prepared config freezes speaker-encoder weights and BatchNorm statistics,
keeps the original 32/8 ms frontend, and enables full-utterance validation through
the project entry point. The opt-in validation policy has three regression
tests; all 11 local tests passed. No test-set scoring or new model-quality claim
is made by these loader checks.

See [preparation/reproduction guide](../../docs/LIBRIMIX_DATA.md) for commands and
policy details. LibriSpeech is by Panayotov et al., ICASSP 2015, CC BY 4.0,
[OpenSLR](https://www.openslr.org/12). Mixture definitions/gains are by the
[LibriMix contributors](https://github.com/JorisCos/LibriMix/tree/b898ca375c03e4039cdb3dbe3dd485aad58ec7d1).
Our changes are subset selection and custom enrollment construction; citations
are in [references.bib](../../references.bib).
