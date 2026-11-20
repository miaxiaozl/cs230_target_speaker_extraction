"""Compare official mean trial TER with the original short-window student."""
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "results/2026-11-10-full-dev-trained/short16/results.json"
OUT = ROOT / "results/full_dev_heads_3072"


def read(path):
    return json.loads(path.read_text())


def key(row):
    return (row["source"], row["mixture_utterance"], row["enrolment_speakers_utterance"])


def main():
    baseline = read(REF)
    assert baseline["complete"] and baseline["official_evaluator_verified"]
    original = {key(t["row"]): t for t in baseline["trials"]}
    panel = {key(t["row"]) for t in read(ROOT / "configs/real_t_dev100_selection.json")["trials"]}
    assert len(original) == 1991 and len(panel) == 100 and panel <= original.keys()
    groups = {"overall": list(original), **{
        name: [k for k in original if k[0] == name] for name in baseline["per_corpus"]
    }, "outside_100_selected_pairs": [k for k in original if k not in panel]}
    result = {name: {"trials": len(keys), "original_ter": mean(original[k]["ter"] for k in keys)}
              for name, keys in groups.items()}
    for arm in ("clean", "distilled_010", "distilled"):
        report = read(OUT / arm / "results.json")
        assert report["complete"] and report["official_evaluator_verified"]
        expected = read(ROOT / f"results/ami_word_recovery_3072/{arm}/results.json")["settings"]["checkpoint"]
        assert report["settings"]["trained_checkpoint"]["avg_model.pt"] == expected["avg_model.pt"]
        for setting in baseline["settings"]:
            if setting not in {"label", "trained_checkpoint_dir", "trained_checkpoint"}:
                assert baseline["settings"][setting] == report["settings"][setting], setting
        trials = {key(t["row"]): t for t in report["trials"]}
        assert trials.keys() == original.keys() and len(report["trials"]) == len(original)
        for k, t in trials.items():
            for field in ("row", "normalized_reference", "reference_tokens", "output_samples"):
                assert t[field] == original[k][field], (k, field)
        for name, keys in groups.items():
            delta = [trials[k]["ter"] - original[k]["ter"] for k in keys]
            result[name][arm] = dict(ter=mean(trials[k]["ter"] for k in keys),
                                     delta_pp=100 * mean(delta),
                                     better=sum(d < 0 for d in delta), worse=sum(d > 0 for d in delta))
    (OUT / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
