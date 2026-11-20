"""Verify the matched heads-only continuation and summarize corpus WER on AMI."""
import hashlib
import json
from pathlib import Path

import torch

from tiny_training_worker import steps

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/heads_extended"
RUNS = ROOT / "runs/heads_extended"
ORIGINAL = ROOT / "outputs/real_t_checkpoint_comparison_20261109/short16/results.json"
ARMS = {"clean": "mask_heads_continuation", "distilled": "mask_heads_distilled"}


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(report, baseline):
    assert report["complete"] and len(report["trials"]) == len(baseline["trials"]) == 100
    for key in ("device", "selection_sha256", "asr_model_files", "expected_window", "decoding",
                "precision", "threads", "seed_per_trial", "output_normalization", "vad"):
        assert report["settings"][key] == baseline["settings"][key], key
    changes = []
    words = errors = 0
    for trial, original in zip(report["trials"], baseline["trials"]):
        for key in ("trial_id", "row", "normalized_reference", "embedding_sha256", "output_samples"):
            assert trial[key] == original[key], key
        score = trial["conditions"]["extracted"]
        errors += score["errors"]
        words += score["reference_words"]
        changes.append(score["errors"] - original["conditions"]["extracted"]["errors"])
    assert words == 4604 and errors == report["aggregate"]["extracted"]["errors"]
    return dict(errors=errors, reference_words=words, wer_percent=100 * errors / words,
                delta_errors=sum(changes), better=sum(d < 0 for d in changes),
                worse=sum(d > 0 for d in changes), tied=changes.count(0))


def main():
    baseline = read(ORIGINAL)
    summary = {"original_8ms": summarize(baseline, baseline)}
    summary["distilled_256"] = summarize(read(OUT / "distilled_256/results.json"), baseline)
    traces = {}
    for arm, parent in ARMS.items():
        previous = ROOT / "runs" / parent / "models/checkpoint_2.pt"
        seen = set()
        for stage in ("first", "resume"):
            for line in (previous.parents[1] / f"{stage}_batches.jsonl").read_text().splitlines():
                record = json.loads(line)
                if record["phase"] == "train":
                    seen.update(record["key"])
        start = 512
        trace = []
        for end in (1024, 2048):
            directory = RUNS / arm / str(end)
            rows = [json.loads(line) for line in (directory / "training.jsonl").read_text().splitlines()]
            assert [r["step"] for r in rows] == list(range(start + 1, end + 1))
            for row in rows:
                assert row["lr"] == 5e-6 and row["key"] not in seen
                seen.add(row["key"])
                trace.append((row["step"], row["key"], row["input_sha256"]))
            ckpt = directory / "avg_model.pt"
            state = torch.load(ckpt, weights_only=True, map_location="cpu")
            assert state["updates"] == end and state["parent_sha256"] == digest(previous)
            assert state["alpha"] == (0 if arm == "clean" else 0.25)
            optimizer = steps(state["optimizers"][0])
            assert optimizer["min"] == optimizer["max"] == end
            label = f"{arm}_{end}"
            report = read(OUT / label / "results.json")
            assert report["settings"]["checkpoint"]["avg_model.pt"] == digest(ckpt)
            summary[label] = summarize(report, baseline)
            start, previous = end, ckpt
        traces[arm] = trace
    assert traces["clean"] == traces["distilled"] and len(traces["clean"]) == 1536
    path = ROOT / "results/heads_extended/summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2) + "\n")
    print(path.read_text())


if __name__ == "__main__":
    main()
