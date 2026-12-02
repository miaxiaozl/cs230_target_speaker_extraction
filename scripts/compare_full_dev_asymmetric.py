"""Full-DEV TER of the asymmetric 8 ms model versus the other checkpoints (Mia Lapiere).

Runs on the shared EC2 instance; paths point at its checkouts. Paired
per-trial differences use a 2,000-resample bootstrap (seed 0).
"""
import json
import random
import statistics

PATHS = {
    'released32': '/home/ubuntu/cs230_target_speaker_extraction/outputs/full_dev_official/results.json',
    'original32': '/home/ubuntu/fulldev_trained/outputs/full_dev_original32/results.json',
    'short16': '/home/ubuntu/fulldev_trained/outputs/full_dev_short16/results.json',
    'asym16': '/home/ubuntu/asym_run/outputs/full_dev_asym16/results.json',
}


def main():
    runs = {k: json.load(open(v)) for k, v in PATHS.items()}
    corpora = list(runs['released32']['per_corpus'])
    print('model'.ljust(11), 'ALL   ', ' '.join(c[:10].ljust(10) for c in corpora), 'EN     ZH     verified n')
    for name, r in runs.items():
        pc, pl = r['per_corpus'], r['per_language']
        print(name.ljust(11), f"{r['overall']['macro_ter']:.4f}",
              ' '.join(f"{pc[c]['macro_ter']:.4f}".ljust(10) for c in corpora),
              f"{pl['en']['macro_ter']:.4f} {pl['zh']['macro_ter']:.4f}",
              r['official_evaluator_verified'], r['completed_trials'])
    trials = {k: {(t['row']['source'], t['trial_id']): t['ter'] for t in r['trials']}
              for k, r in runs.items()}

    def compare(a, b):
        keys = sorted(set(trials[a]) & set(trials[b]))
        d = [trials[a][k] - trials[b][k] for k in keys]
        random.seed(0)
        boots = sorted(statistics.mean(random.choices(d, k=len(d))) for _ in range(2000))
        print(f'{a} - {b}: {statistics.mean(d):+.4f}  95% CI [{boots[50]:+.4f}, {boots[1949]:+.4f}]'
              f'  better {sum(x < -1e-12 for x in d)}  worse {sum(x > 1e-12 for x in d)}  n {len(d)}')

    for other in ('short16', 'released32', 'original32'):
        compare('asym16', other)


if __name__ == '__main__':
    main()
