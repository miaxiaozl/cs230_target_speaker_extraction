"""Compare normalized ASR word occurrences at fixed 3,072-update checkpoints."""
import json
from collections import Counter
from pathlib import Path

from score_local_example import align_words

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/ami_word_recovery_3072"
TEACHER = ROOT / "results/2026-11-09-voxceleb-teacher/teacher_real_t.json"
ARMS = ("clean", "distilled_010", "distilled")


def trials(path):
    report = json.loads(path.read_text())
    rows = {row["trial_id"]: row for row in report["trials"]}
    assert report["complete"] and len(rows) == len(report["trials"]) == 100
    return rows


def positions(ref, condition, reverse):
    hyp = condition["normalized_hypothesis"]
    if reverse:
        ref = " ".join(reversed(ref.split()))
        hyp = " ".join(reversed(hyp.split()))
    edits, distance = align_words(ref, hyp)
    assert distance == condition["errors"]
    if reverse:
        edits.reverse()
    words = []
    gaps = [[]]
    for edit in edits:
        if edit["operation"] == "insertion":
            gaps[-1].append(edit["hypothesis"])
        else:
            words.append(edit["operation"])
            gaps.append([])
    assert len(words) == condition["reference_words"]
    return words, gaps


def retained(a, b):
    """Length of longest common subsequence of inserted words at one gap."""
    prev = [0] * (len(b) + 1)
    for word in a:
        cur = [0]
        for j, other in enumerate(b):
            cur.append(prev[j] + 1 if word == other else max(prev[j+1], cur[-1]))
        prev = cur
    return prev[-1]


def analyze(teacher, arms, reverse=False):
    totals = {a: Counter() for a in arms}
    evidence = []
    for tid, t in teacher.items():
        ref = t["normalized_reference"]
        base = t["conditions"]["student"]
        original, old_gaps = positions(ref, base, reverse)
        teach, _ = positions(ref, t["conditions"]["teacher"], reverse)
        eligible = {i for i in range(len(original)) if original[i] != "match" and teach[i] == "match"}
        row = {"trial_id": tid, "reference_words": ref.split(), "teacher_correct_student_missed": sorted(eligible), "arms": {}}
        for arm, records in arms.items():
            model = records[tid]
            assert all(model[k] == t[k] for k in ("row", "normalized_reference", "output_samples"))
            condition = model["conditions"]["extracted"]
            words, gaps = positions(ref, condition, reverse)
            recovered = {i for i, w in enumerate(words) if w == "match" and original[i] != "match"}
            lost = [i for i, w in enumerate(words) if w != "match" and original[i] == "match"]
            kept = sum(retained(a, b) for a,b in zip(old_gaps, gaps))
            added = sum(map(len,gaps)) - kept
            removed = sum(map(len,old_gaps)) - kept
            assert base["errors"] - len(recovered) + len(lost) + added - removed == condition["errors"]
            totals[arm].update(eligible=len(eligible), recovered=len(eligible & recovered),
                               other_recovered=len(recovered-eligible), lost=len(lost),
                               new_sub=sum(words[i]=="substitution" for i in lost),
                               new_del=sum(words[i]=="deletion" for i in lost),
                               new_ins=added, removed_ins=removed, net=condition["errors"]-base["errors"])
            row["arms"][arm] = dict(teacher_recoveries=sorted(eligible & recovered), other_recoveries=sorted(recovered-eligible),
                                    lost_words=lost, new_insertions=added, removed_insertions=removed)
        evidence.append(row)
    return totals, evidence


if __name__ == "__main__":
    teacher = trials(TEACHER)
    arms = {a: trials(ROOT / f"results/ami_word_recovery_3072/{a}/results.json") for a in ARMS}
    original = trials(ROOT / "results/2026-11-09-real-t-checkpoints/short16/results.json")
    assert all(recs.keys() == teacher.keys() for recs in [original, *arms.values()])
    for tid,t in teacher.items():
        assert t["conditions"]["student"]["normalized_hypothesis"] == original[tid]["conditions"]["extracted"]["normalized_hypothesis"]
    totals, evidence = analyze(teacher, arms)
    sensitivity, _ = analyze(teacher, arms, reverse=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "word_positions.json").write_text(json.dumps(evidence) + "\n")
    summary = dict(primary=totals, reverse_alignment=sensitivity)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
