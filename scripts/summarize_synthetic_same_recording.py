"""Verify complete paired coverage and summarize the same-recording diagnostic."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

out = Path('results/synthetic-same-recording')
with (out / 'scores.csv').open() as f:
    rows = list(csv.DictReader(f))
by_condition = defaultdict(dict)
for row in rows:
    key = (row['mixture'], row['source'])
    scores = by_condition[row['condition']]
    assert key not in scores
    scores[key] = row
control = by_condition['control']
assert set(by_condition) == {'control','starting','clean','distilled'}
assert len(control) == 1000 and len({k[0] for k in control}) == 500
keys = sorted(k for k, row in control.items() if row['words'])
words = np.array([int(control[k]['words']) for k in keys])
assert words.min() > 0
summary = {'mixtures': 500, 'paired_targets': len(keys), 'reference_words': int(words.sum()), 'models': {}}
errors = {}
for name, scores in by_condition.items():
    assert scores.keys() == control.keys()
    for key, row in scores.items():
        assert all(row[field] == control[key][field] for field in ['reference','words','samples','source_samples'])
    errors[name] = np.array([int(scores[k]['errors']) for k in keys])
    metrics = {'errors': int(errors[name].sum()), 'wer_percent': 100 * errors[name].sum() / words.sum()}
    if name != 'control':
        metrics['paired_mean_si_sdr_db'] = float(np.mean([float(scores[k]['si_sdr_db']) for k in keys]))
        metrics['all_mean_si_sdr_db'] = float(np.mean([float(v['si_sdr_db']) for v in scores.values()]))
    summary['models'][name] = metrics
for a, b in [('clean','starting'), ('distilled','starting'), ('distilled','clean')]:
    delta = errors[a] - errors[b]
    summary[f'{a}_minus_{b}'] = {'edits': int(delta.sum()), 'fewer_edits_targets': int((delta < 0).sum()),
                                 'more_edits_targets': int((delta > 0).sum()), 'tied': int((delta == 0).sum())}
print(json.dumps(summary, indent=2))
(out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
