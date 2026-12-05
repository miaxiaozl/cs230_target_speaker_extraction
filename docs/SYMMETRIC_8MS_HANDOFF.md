# Symmetric 8 ms control for asymmetric windowing

The matched asymmetric comparison used the original 512-update symmetric
control and later completed both REAL-T evaluation splits and Libri2Mix TEST.
[Final matched 8 ms results](../results/2026-12-03-matched-8ms/README.md).

**November 19, 2026.** The symmetric student reduced nominal algorithmic delay from 24 to 8 ms with full-DEV TER close to the released baseline (70.10% versus 69.98%). A stronger offline teacher scored 44.53% WER on the same AMI panel where the student scored 57.23%. Neither waveform matching nor frozen-ASR feature matching gave a meaningful recognition gain over matched clean-only training. We are closing this distillation comparison and moving on to window design. [Released and adapted baselines](../results/2026-11-10-full-dev-trained/README.md) · [Teacher qualification](../results/2026-11-09-voxceleb-teacher/README.md)

## Which control to use

| When comparing | Symmetric control on the shared EC2 volume, relative to the project root | Full-DEV TER |
|---|---|---:|
| Initial adaptation of released weights with the original 512-update recipe | `runs/matched_windows_20261109/short16/avg_model.pt` | 70.10% |
| Heads-only clean continuation through 3,072 additional updates | `runs/heads_4096/clean/3072/avg_model.pt` | 70.03% |

The project root on the shared volume is `~/cs230_target_speaker_extraction`. Each checkpoint needs its adjacent `config.yaml`. The SHA-256 values in table order are `50edbfe0113e85764912fecadb2769ef2d3497bc68c7539383002b64d2bdf27a` and `fd62dd1723b180ba85e55656cc1f3eefd6789eebb49018a930d6b111d1112b1b`. Git contains the configs, training code and evaluation evidence; model files and cached audio live on project storage. For a different initialization, trainable layer set, or update budget, run a symmetric clean control with that same recipe.

The symmetric frontend uses a 512-point FFT, 256-sample analysis and synthesis windows, and a 128-sample hop at 16 kHz. The 16 ms window and 8 ms hop give 8 ms nominal algorithmic delay. With 8 ms input blocks the measured sample wait was 8–15.94 ms before compute or I/O. For the asymmetric implementation, verify reconstruction, perturb future samples to check already-emitted audio, and compare at the same measured delay. Record compute time and deadline misses separately. [Frontend checks](FIXED_FFT_FEASIBILITY.md) · [Streaming validation](../results/2026-11-08-streaming-validation/README.md)

## What the training experiments established

- **Waveform quality and recognition can move in opposite directions on the same recordings.** On 500 transcript-eligible synthetic targets, continuation improved SI-SDR while WER rose from 23.08% to 23.54% (clean) and 23.45% (distilled). ASR on clean targets gave 2.78%. [Same-recording diagnostic](../results/synthetic-same-recording/README.md)
- **Training the whole separator could worsen recognition.** Lower-LR initial short-window adaptation from released weights scored 72.15% full-DEV TER for clean-only and 72.05% with the teacher. In a separate continuation experiment, restricting updates to the output mask heads preserved AMI recognition much better than updating the separator. [Initial adaptation](../results/initial_short16_distillation/comparison.json) · [Freezing comparison](../results/mask_heads_continuation/README.md)
- **More updates helped up to a point.** On AMI-100, the clean-only heads reached 56.62% WER at 3,072 additional updates and 57.06% at 4,096. All three branches worsened over that interval. The 0.10 branch split from the 0.25 branch at 2,048. Full DEV uses the common 3,072 checkpoint for every arm. [Through 2,048](../results/heads_extended/summary.json) · [Through 4,096](../results/heads_4096/summary.json)

| Symmetric 8 ms model | Full-DEV TER ↓ | Teacher-correct AMI words recovered ↑ | Previously correct AMI words lost ↓ |
|---|---:|---:|---:|
| Original adapted student | 70.10% | Reference | Reference |
| Clean-only heads | 70.03% | 35 | 50 |
| Waveform loss, weight 0.10 | 70.12% | 30 | 45 |
| Waveform loss, weight 0.25 | 70.15% | 31 | 46 |
| Frozen Whisper feature loss | 70.09% | 33 | 66 |

Full DEV averages per-trial TER on 1,991 pairs from five corpora. Clean-only gained 0.067 percentage points over the original. AMI and CHiME6 improved, AISHELL-4 and AliMeeting regressed, and DipCo was essentially unchanged. Excluding the 100 AMI pairs used for checkpoint selection preserved the ordering among clean-only, the original and the two waveform arms. All these are development results from one seed. [Per-corpus scores and paired differences](../results/full_dev_heads_3072/comparison.json)

The word analysis follows 645 reference-word occurrences where the teacher was right and the original student was wrong. Clean-only gained one net correct reference word and eliminated 27 net insertions. The ASR experiment replayed the same 1,024 updates from the clean 2,048 checkpoint, adding five times the cosine distance between frozen Whisper base.en encoder features on student and teacher audio. Independent Zipformer scoring found fewer recoveries and more losses than clean-only. The experiment covers one layer, coefficient and seed. [Word alignments](../results/ami_word_recovery_3072/summary.json) · [Recognition-aware protocol and scores](../results/recognition_distillation/README.md)

## November handoff and comparison scripts

The DEV findings supported using clean-only training for the primary 8 ms
architectural control. The December report records that comparison along with
the symmetric laptop timing checks. A complete 4/8/16/24 ms quality–delay
curve and live-audio timing remain outside the evaluated scope.

The recorded CUDA launchers expect the prepared project environment, caches
and parent checkpoints. The full-DEV launchers also use the separate scoring
checkout from the November runs. [Initial short-window adaptation](../scripts/run_initial_short16_distillation.sh) · [Heads through 2,048 updates](../scripts/run_extended_heads.sh) · [Heads through 4,096 updates](../scripts/run_heads_4096.sh) · [Full-DEV heads scoring](../scripts/run_full_dev_heads_3072.sh) · [ASR feature continuation](../scripts/run_recognition_distillation.sh).

To regenerate the comparison JSON in `results/` from the saved predictions,
run these commands from the repository root. Both use only Python's standard
library.

```bash
python3 scripts/analyze_ami_word_recovery.py
python3 scripts/compare_full_dev_heads_3072.py
```
