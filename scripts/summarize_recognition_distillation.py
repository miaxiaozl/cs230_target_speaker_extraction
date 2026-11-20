"""Verify matched training and evaluate the frozen-ASR feature loss against clean-only."""
import hashlib
import json
from pathlib import Path

import torch

from analyze_ami_word_recovery import TEACHER, analyze, trials
from compare_full_dev_heads_3072 import key, read

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/recognition_distillation"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    model = ROOT / "runs/heads_4096/recognition/3072"
    control = ROOT / "runs/heads_4096/clean/3072"
    new, old = ([json.loads(line) for line in (d / "training.jsonl").read_text().splitlines()]
                for d in (model, control))
    assert len(new) == len(old) == 1024
    for i, (a, b) in enumerate(zip(new, old), 2049):
        assert a["step"] == i and all(a[k] == b[k] for k in ("step", "key", "input_sha256", "lr"))
        assert abs(a["loss"] - (a["clean_loss"] + 5*a["asr_loss"])) < 1e-5
    state = torch.load(model / "avg_model.pt", map_location="cpu", weights_only=True)
    assert state["parent_sha256"] == digest(ROOT / "runs/heads_extended/clean/2048/avg_model.pt")
    assert state["updates"] == 3072 and state["recognition_distillation"]["weight"] == 5
    assert state["parent_sha256"] == torch.load(control / "avg_model.pt", map_location="cpu", weights_only=True)["parent_sha256"]
    ami_paths = {"clean": ROOT / "results/ami_word_recovery_3072/clean/results.json",
                 "recognition": OUT / "ami/results.json"}
    arms = {arm: trials(path) for arm,path in ami_paths.items()}
    teacher = trials(TEACHER)
    assert all(rows.keys() == teacher.keys() for rows in arms.values())
    for tid in teacher:
        for field in ("row", "embedding_sha256", "normalized_reference", "output_samples"):
            assert arms["clean"][tid][field] == arms["recognition"][tid][field]
    primary, _ = analyze(teacher, arms)
    reverse, _ = analyze(teacher, arms, reverse=True)
    summary = dict(primary=primary, reverse=reverse, full_dev={})
    hashes = {"recognition": digest(model / "avg_model.pt"), "clean": digest(control / "avg_model.pt")}
    reports = {"clean": read(ROOT / "results/full_dev_heads_3072/clean/results.json"),
               "recognition": read(OUT / "full_dev/results.json")}
    ref = reports["clean"]
    for arm, r in reports.items():
        assert r["complete"] and r["official_evaluator_verified"] and r["completed_trials"] == 1991
        assert hashes[arm] == r["settings"]["trained_checkpoint"]["avg_model.pt"] == read(ami_paths[arm])["settings"]["checkpoint"]["avg_model.pt"]
        for field in ref["settings"]:
            if field not in ("label","trained_checkpoint_dir","trained_checkpoint"):
                assert ref["settings"][field] == r["settings"][field], field
        assert len(r["trials"]) == len(ref["trials"]) == 1991
        for a,b in zip(r["trials"], ref["trials"]):
            assert key(a["row"]) == key(b["row"])
            assert all(a[f] == b[f] for f in ("normalized_reference","reference_tokens","output_samples"))
        summary["full_dev"][arm] = dict(overall=r["overall"], per_language=r["per_language"], per_corpus=r["per_corpus"])
    (OUT / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
