"""Paired bootstrap 95% CIs for the matched 8 ms held-out comparison (Mia Lapiere).

Reads the per-trial records in final_results.tar.gz (extracted to a directory
given as the first argument) and reports asymmetric minus symmetric, overall,
by language and by corpus, plus Libri2Mix TEST SI-SDR. 2,000 resamples, seed 0.
These are the intervals in the final report's held-out table.

    mkdir -p /tmp/heldout && tar -xzf final_results.tar.gz -C /tmp/heldout
    python3 paired_bootstrap_ci.py /tmp/heldout
"""
import json
import random
import statistics
import sys
from pathlib import Path

RESAMPLES, SEED = 2000, 0


def interval(diffs):
    random.seed(SEED)
    boots = sorted(statistics.mean(random.choices(diffs, k=len(diffs)))
                   for _ in range(RESAMPLES))
    return (statistics.mean(diffs), boots[int(0.025 * RESAMPLES)],
            boots[int(0.975 * RESAMPLES) - 1])


def realt_rows(root, name):
    report = json.loads((root / name / 'results.json').read_text())
    return {t['trial_id']: t for t in report['trials']}


def librimix_targets(root, name):
    targets = {}
    for path in (root / name / 'trials').glob('*.json'):
        record = json.loads(path.read_text())
        for index, target in enumerate(record['targets']):
            targets[(record['mixture'], index)] = target['si_sdr_db']
    return targets


def main():
    root = Path(sys.argv[1])
    for split in ('eval1', 'eval2'):
        sym, asym = realt_rows(root, f'{split}_short16'), realt_rows(root, f'{split}_asym16')
        keys = sorted(set(sym) & set(asym))
        groups = {'overall': keys}
        for lang in ('en', 'zh'):
            groups[lang] = [k for k in keys if sym[k]['row']['language'] == lang]
        for corpus in sorted({sym[k]['row']['source'] for k in keys}):
            groups[corpus] = [k for k in keys if sym[k]['row']['source'] == corpus]
        for group, ks in groups.items():
            mean, low, high = interval([(asym[k]['ter'] - sym[k]['ter']) * 100 for k in ks])
            print(f'{split} {group:<11} n={len(ks):<5} asym-sym {mean:+.2f} pp  '
                  f'95% CI [{low:+.2f}, {high:+.2f}]')
    sym, asym = librimix_targets(root, 'librimix_short16'), librimix_targets(root, 'librimix_asym16')
    keys = sorted(set(sym) & set(asym))
    diffs = [asym[k] - sym[k] for k in keys]
    mean, low, high = interval(diffs)
    print(f'librimix_test n={len(keys)} asym-sym {mean:+.2f} dB  95% CI [{low:+.2f}, {high:+.2f}]'
          f'  asym higher on {sum(d > 0 for d in diffs)}/{len(diffs)}')


if __name__ == '__main__':
    main()
