# Same-recording recognition and waveform diagnostic

This evaluates the archived Libri2Mix development outputs for the adapted short16 student and the clean-only and teacher-assisted continuations at their fixed final update. The control is the saved clean target waveform. Every condition receives the same waveform duration per target. The student frontend drops at most 127 trailing samples (under 8 ms).

Libri2Mix was built in minimum-length mode. Every mixture ends with the shorter source. The longer source usually has spoken words beyond this boundary and its full LibriSpeech transcript would introduce spurious deletions. We compute WER for all sources whose original FLAC duration equals the uncropped mixture duration, including both if tied. This selects by duration before decoding and favors shorter utterances. We compute mean SI-SDR for the same selected targets and separately for all 1,000 validation targets. Clean-target SI-SDR against itself has no useful interpretation.

Starting from repository commit a8d4d89, run from the repository root with the project's Python environment and ignored raw archives available:

    .venv/bin/python scripts/score_synthetic_same_recording.py
    .venv/bin/python scripts/summarize_synthetic_same_recording.py

The scorer verifies each archived prediction/input file by SHA-256 and confirms that the matched validation inputs and output lengths agree across arms. It checks recomputed float64 SI-SDR against the original validation logs. For recognition, it uses peak 0.9 normalization, PCM16 quantization, CPU FP32 English GigaSpeech Zipformer, two threads, greedy decoding and the benchmark's English text normalization. The reference text and source lengths come from LibriSpeech dev-clean.tar.gz (MD5 42e2234ba48799c1f50f24a7926300a1). The ASR weights match results/2026-11-07/scoring/results.json. All four conditions use these settings.

scores.csv contains per-target recognition transcripts, word and edit counts, and student SI-SDR. Empty WER fields identify duration-ineligible targets. summary.json contains corpus WER (total edits divided by total reference words), mean target SI-SDR, and paired edit differences. These are descriptive development results for one training seed.

## Outcome

All 500 mixtures contributed one transcript-eligible target, totaling 7,434 reference words. Clean-target WER was 2.78%. Starting, clean-only continuation, and teacher-assisted continuation scored 23.08%, 23.54%, and 23.45% WER, with respective paired SI-SDR of 4.766, 4.836, and 4.870 dB. Independent meeteval scoring agreed for all 2,000 hypotheses. The continued models improved mean SI-SDR while adding 34 and 27 word errors over the starting student. Teacher supervision avoided seven errors versus matched clean-only training, with equal edit counts on 455 of 500 targets. The aggregate mismatch therefore occurs within synthetic validation as well as across datasets. A larger AMI regression may have additional causes. This single-seed diagnostic does not isolate them.
