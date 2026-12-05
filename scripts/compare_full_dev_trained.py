"""Reproduce Mia Lapiere's full-DEV TER comparison from saved reports."""

import argparse
import json
from pathlib import Path
import random
from statistics import mean


RESULTS = Path(__file__).resolve().parents[1] / "results"
RELEASED = RESULTS / "2026-11-09-full-dev" / "results.json"
TRAINED = RESULTS / "2026-11-10-full-dev-trained"
MODELS = ("released32", "original32", "short16", "original32_lower_lr")


def load_report(path):
    with path.open(encoding="utf-8") as source:
        report = json.load(source)
    trials = {(trial["row"]["source"], trial["trial_id"]): trial for trial in report["trials"]}
    if not (report["complete"] and report["official_evaluator_verified"]
            and len(trials) == len(report["trials"]) == report["completed_trials"] == 1991):
        raise ValueError(f"Expected 1,991 unique, officially verified DEV trials in {path}")
    return report, trials


def print_comparison(reports, scores):
    corpora = list(reports["released32"]["per_corpus"])
    print("model".ljust(21), "ALL    ", " ".join(name[:10].ljust(10) for name in corpora),
          "EN      ZH      verified n")
    for name, report in reports.items():
        per_corpus = report["per_corpus"]
        per_language = report["per_language"]
        print(name.ljust(21), f"{report['overall']['macro_ter']:.4f} ",
              " ".join(f"{per_corpus[corpus]['macro_ter']:.4f}".ljust(10) for corpus in corpora),
              f"{per_language['en']['macro_ter']:.4f}  {per_language['zh']['macro_ter']:.4f}",
              report["official_evaluator_verified"], report["completed_trials"])

    baseline = scores["released32"]
    ordered_trials = sorted(baseline)
    for name in MODELS[1:]:
        differences = [scores[name][key]["ter"] - baseline[key]["ter"] for key in ordered_trials]
        better = sum(delta < -1e-12 for delta in differences)
        worse = sum(delta > 1e-12 for delta in differences)
        count = len(differences)
        rng = random.Random(0)
        bootstrap = sorted(mean(rng.choices(differences, k=count)) for _ in range(2000))
        print(f"{name} vs released: mean diff {mean(differences):+.4f}  "
              f"95% CI [{bootstrap[50]:+.4f}, {bootstrap[1949]:+.4f}]  "
              f"better {better} worse {worse} tied {count - better - worse}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in MODELS:
        default = RELEASED if name == "released32" else TRAINED / name / "results.json"
        parser.add_argument(f"--{name.replace('_', '-')}", type=Path, default=default,
                            help=f"path to the {name} results.json (defaults to the archived report)")
    args = parser.parse_args()

    reports, scores = {}, {}
    try:
        for name in MODELS:
            reports[name], scores[name] = load_report(getattr(args, name))
        baseline = scores["released32"]
        for name in MODELS[1:]:
            trials = scores[name]
            if trials.keys() != baseline.keys() or any(
                trial["row"] != baseline[key]["row"] for key, trial in trials.items()
            ):
                raise ValueError(f"{name} does not contain the same DEV trials as released32")
    except (OSError, ValueError) as error:
        parser.error(str(error))

    print_comparison(reports, scores)


if __name__ == "__main__":
    main()
