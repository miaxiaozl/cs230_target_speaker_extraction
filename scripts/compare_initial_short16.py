"""Compare the two final full-DEV evaluations against the earlier short16 student."""
import json
import statistics
from pathlib import Path

root = Path(__file__).resolve().parents[1]
out = root / 'results/initial_short16_distillation'
paths = {'previous_short16': root / 'results/2026-11-10-full-dev-trained/short16/results.json',
         **{arm: out / arm / 'results.json' for arm in ('clean', 'distilled')}}
reports = {name: json.loads(path.read_text()) for name, path in paths.items()}
rows = {}
summary = {}
for name, report in reports.items():
    assert report['complete'] and report['official_evaluator_verified']
    trials = {(t['row']['source'], t['trial_id']): t for t in report['trials']}
    assert len(trials) == len(report['trials']) == 1991
    rows[name] = trials
    for t in trials.values():
        assert abs(t['errors'] / t['reference_tokens'] - t['ter']) < 1e-12
    mean = statistics.mean(t['ter'] for t in trials.values())
    assert abs(mean - report['overall']['macro_ter']) < 1e-12
    summary[name] = dict(mean_trial_ter=mean, per_corpus={k:v['macro_ter'] for k,v in report['per_corpus'].items()})
for other in ['clean','previous_short16']:
    a, b = rows['distilled'], rows[other]
    assert a.keys() == b.keys() and all(a[k]['row'] == b[k]['row'] for k in a)
    delta = [a[k]['ter'] - b[k]['ter'] for k in a]
    summary['distilled_vs_'+other] = dict(ter_points=100*statistics.mean(delta),
        better=sum(d<0 for d in delta), worse=sum(d>0 for d in delta), tied=sum(d==0 for d in delta))
(out / 'comparison.json').write_text(json.dumps(summary, indent=2)+'\n')
print(json.dumps(summary, indent=2))
