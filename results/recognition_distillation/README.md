# Recognition-aware distillation at 8 ms delay

Both branches start at the clean-only 2,048-update checkpoint with its Adam state. The comparator is the saved clean-only 3,072-update run. Replay its 1,024 training mixtures, target speakers, enrollment features, crop order, seeds, learning rate (0.000005), gradient clipping and mask-head freeze. Keep the fixed 3,072 endpoint regardless of AMI scores.

The experimental objective adds five times mean frame-wise cosine distance between frozen Whisper base.en encoder outputs for the student's extraction and the frozen separator teacher's extraction to the original negative clean-target SI-SDR. Five is a fixed exploratory coefficient, chosen before evaluation. The encoder sees standard 30-second padded inputs. The loss covers only the 150 frames of the real three-second crop. Training uses synthetic audio, with neither AMI references nor DEV transcripts. Evaluation uses the existing independent Zipformer recognizers.

Count recovered reference-word occurrences among the 645 original misses the teacher recognized on the 100 AMI trials, plus newly lost previously correct words. Repeat with reverse alignment as a sensitivity check. Full DEV uses official mean per-trial TER on all 1,991 pairs. Clean-only benchmarks are 35 recoveries, 50 losses, and 70.0333% full DEV TER. Report trade-offs if any endpoint regresses. Whisper base.en only supplies training features, so also inspect the English and Mandarin TER breakdowns.

## Results

At the fixed endpoint, the frozen-ASR student recovered 33 of the 645 teacher-correct words and lost 66 words the original student recognized. Clean-only recovered 35 and lost 50. Full-DEV TER was 70.0946% versus 70.0333% for clean-only across 1,991 trials. Reversing alignment tie-breaking preserved the ordering. All 1,024 training inputs and learning rates matched. [Verified comparison](comparison.json).
