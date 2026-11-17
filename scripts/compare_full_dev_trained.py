"""Compare full-DEV TER of trained checkpoints with released32 (Mia Lapiere).

Runs on the shared EC2 instance; paths point at its checkouts.
"""
import json, statistics
REL = "/home/ubuntu/cs230_target_speaker_extraction/outputs/full_dev_official/results.json"
rows = [("released32", json.load(open(REL)))]
for m in ["original32", "short16", "original32_lower_lr"]:
    try:
        rows.append((m, json.load(open(f"/home/ubuntu/fulldev_trained/outputs/full_dev_{m}/results.json"))))
    except FileNotFoundError:
        pass
corp = list(rows[0][1]["per_corpus"])
out = {}
print("model".ljust(21), "ALL    ", " ".join(c[:10].ljust(10) for c in corp), "EN      ZH      verified n")
for name, r in rows:
    pc = r["per_corpus"]; pl = r["per_language"]
    print(name.ljust(21), f"{r['overall']['macro_ter']:.4f} ",
          " ".join(f"{pc[c]['macro_ter']:.4f}".ljust(10) for c in corp),
          f"{pl['en']['macro_ter']:.4f}  {pl['zh']['macro_ter']:.4f}", r["official_evaluator_verified"], r["completed_trials"])
    out[name] = {"overall": r["overall"]["macro_ter"], "corpus": {c: pc[c]["macro_ter"] for c in corp},
                 "en": pl["en"]["macro_ter"], "zh": pl["zh"]["macro_ter"],
                 "trials": {(t["row"]["source"], t["trial_id"]): t["ter"] for t in r["trials"]}}
base = out["released32"]["trials"]
for name in out:
    if name == "released32":
        continue
    t = out[name]["trials"]; keys = sorted(set(base) & set(t))
    d = [t[k] - base[k] for k in keys]
    better = sum(x < -1e-12 for x in d); worse = sum(x > 1e-12 for x in d)
    # paired bootstrap 95% CI of mean TER difference
    import random
    random.seed(0); n = len(d)
    boots = sorted(statistics.mean(random.choices(d, k=n)) for _ in range(2000))
    print(f"{name} vs released: mean diff {statistics.mean(d):+.4f}  95% CI [{boots[50]:+.4f}, {boots[1949]:+.4f}]  better {better} worse {worse} tied {n-better-worse}")
