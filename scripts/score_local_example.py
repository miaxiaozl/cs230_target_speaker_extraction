"""Score the existing mixture and extraction with official REAL-T English ASR/WER."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import sys
import time


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def align_words(reference, hypothesis):
    """Return one minimum-edit alignment for inspecting errors, not scoring."""
    ref, hyp = reference.split(), hypothesis.split()
    distance = [[0] * (len(hyp) + 1) for _ in range(len(ref) + 1)]
    for i in range(len(ref) + 1):
        distance[i][0] = i
    for j in range(len(hyp) + 1):
        distance[0][j] = j
    for i in range(1, len(ref) + 1):
        for j in range(1, len(hyp) + 1):
            distance[i][j] = min(distance[i - 1][j] + 1,
                                 distance[i][j - 1] + 1,
                                 distance[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    alignment, i, j = [], len(ref), len(hyp)
    while i or j:
        if i and j and distance[i][j] == distance[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            alignment.append({"operation": "match" if ref[i - 1] == hyp[j - 1] else "substitution",
                              "reference": ref[i - 1], "hypothesis": hyp[j - 1]})
            i, j = i - 1, j - 1
        elif i and distance[i][j] == distance[i - 1][j] + 1:
            alignment.append({"operation": "deletion", "reference": ref[i - 1], "hypothesis": ""})
            i -= 1
        else:
            alignment.append({"operation": "insertion", "reference": "", "hypothesis": hyp[j - 1]})
            j -= 1
    return list(reversed(alignment)), distance[-1][-1]


def main():
    start = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    root = Path(__file__).resolve().parents[1]
    source = root / "vendor/real-tse-evaluation"
    sys.path[:0] = [str(source), str(source / "utils")]
    import pandas as pd
    import torch
    import sherpa_onnx
    from asr import get_asr_model
    from asr.backends.zipformer_sherpa import _discover_files
    from asr_metrics import normalizer_for_transcript
    from calculate_TER import evaluate_TER
    from meeteval.wer.wer.siso import siso_word_error_rate

    torch.set_num_threads(args.threads)
    inference = json.loads((root / "outputs/first_local_baseline/run.json").read_text())
    example = inference["example"]
    output = root / "outputs/first_local_baseline/scoring"
    ground_truth = output / "ground_truth"
    ground_truth.mkdir(parents=True, exist_ok=True)
    row = example["row"]
    pd.DataFrame([row]).to_csv(ground_truth / "AMI_meta.csv", index=False)
    key = row["mixture_utterance"] + "-" + row["enrolment_speakers_utterance"]
    model_dir = root / "pretrained/asr/sherpa-onnx-zipformer-gigaspeech-2023-12-12"
    load_start = time.perf_counter()
    model = get_asr_model("zipformer-en", device="cpu", model_path=str(model_dir),
                          num_threads=args.threads, int8=False)
    model_load_seconds = time.perf_counter() - load_start
    conditions = {
        "mixture": (root / example["files"]["mixture"]["path"], example["files"]["mixture"]["sha256"]),
        "extracted": (root / inference["output"], inference["output_sha256"]),
    }
    results = {}
    for condition, (audio, expected_hash) in conditions.items():
        if sha256(audio) != expected_hash:
            raise RuntimeError(f"Audio hash mismatch: {audio}")
        t = time.perf_counter()
        raw_text = model.transcribe(str(audio), language="en")
        asr_seconds = time.perf_counter() - t
        predicted = output / condition / "AMI/zipformer-en/predicted.csv"
        predicted.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([{"utterance": key, "transcript": raw_text}]).to_csv(predicted, index=False)
        scored = evaluate_TER(str(ground_truth), {"AMI": str(predicted)})
        scored.to_csv(output / condition / "TER.csv", index=False)
        reference = normalizer_for_transcript(row["ground_truth_transcript"], "Ground Truth", "en")
        hypothesis = normalizer_for_transcript(raw_text, "Predicted", "en")
        error = siso_word_error_rate(reference, hypothesis)
        alignment, edit_count = align_words(reference, hypothesis)
        if edit_count != error.errors or abs(float(scored.iloc[0]["wer_or_cer"]) - error.error_rate) > 1e-12:
            raise RuntimeError("Official score and diagnostic alignment disagree")
        results[condition] = {
            "audio": str(audio.relative_to(root)), "audio_sha256": expected_hash,
            "raw_transcript": raw_text, "normalized_reference": reference,
            "normalized_hypothesis": hypothesis, "wer": error.error_rate,
            "reference_words": error.length, "errors": error.errors,
            "substitutions": error.substitutions, "deletions": error.deletions,
            "insertions": error.insertions, "asr_seconds": asr_seconds,
            "alignment": alignment,
        }
        print(condition, json.dumps({k: results[condition][k] for k in (
            "raw_transcript", "wer", "reference_words", "errors", "substitutions", "deletions", "insertions", "asr_seconds")}), flush=True)

    raw, extracted = results["mixture"]["wer"], results["extracted"]["wer"]
    report = {
        "evaluation_source": json.loads((root / "configs/evaluation_source.json").read_text()),
        "model": "zipformer-en", "sherpa_onnx_version": sherpa_onnx.__version__,
        "asr_model_release": model_dir.name,
        "asr_checkpoint_url": "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/" + model_dir.name + ".tar.bz2",
        "model_files": {Path(v).name: sha256(Path(v))
                        for v in _discover_files(model_dir).values()},
        "decoding": "greedy_search", "precision": "fp32", "device": "cpu",
        "threads": args.threads, "dataset": example,
        "asr_model_load_seconds": model_load_seconds, "results": results,
        "absolute_wer_reduction_percentage_points": 100 * (raw - extracted),
        "relative_wer_reduction": (raw - extracted) / raw if raw else None,
        "total_script_seconds": time.perf_counter() - start,
        "scope": "English ASR + official TER/WER component only; one DEV example. "
                 "Speaker similarity, activity F1 and DNSMOS were not run.",
        "alignment_note": "One optimal alignment; repeated words can make error locations ambiguous.",
    }
    (output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    with (output / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["condition", "wer", "errors", "reference_words", "substitutions", "deletions", "insertions", "asr_seconds"])
        writer.writeheader()
        for condition, result in results.items():
            writer.writerow({key: condition if key == "condition" else result[key] for key in writer.fieldnames})
    print("Saved", output / "results.json", flush=True)


if __name__ == "__main__":
    main()
