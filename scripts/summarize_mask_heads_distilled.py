"""Audit the heads-only distillation run against both prespecified AMI references."""
import hashlib
import json
from pathlib import Path

import torch

root = Path(__file__).resolve().parents[1]
run = root / 'runs/mask_heads_distilled'
out = root / 'results/mask_heads_distilled'
control = root / 'runs/mask_heads_continuation'
initial = root / 'runs/matched_windows_20261109/short16/models/checkpoint_2.pt'


def read(path):
    return json.loads(path.read_text())


def state(path):
    return torch.load(path, weights_only=True, map_location='cpu')['models'][0]


start = state(initial)
for epoch, stage in enumerate(('first', 'resume'), 1):
    m = read(run / f'{stage}_metrics.json')
    assert m['completed'] and m['encoder_state_unchanged']
    if epoch == 1:
        assert m['strict_initial_state_equal']
        assert hashlib.sha256(initial.read_bytes()).hexdigest() == m['protocol']['initial_checkpoint_sha256']['avg_model.pt']
    else:
        assert all(m['resume_checks'].values())
    ck = m['checkpoints'][0]
    path = root / ck['path']
    assert hashlib.sha256(path.read_bytes()).hexdigest() == ck['sha256']
    assert ck['optimizer_steps']['max'] == ck['optimizer_steps']['min'] == epoch*256
    s = state(path)
    assert s.keys() == start.keys()
    changed = [k for k in s if not torch.equal(s[k],start[k])]
    assert changed and all(k.startswith('sep_model.band_masker.mask.') for k in changed)
    a,b = ([json.loads(line) for line in (folder / f'{stage}_batches.jsonl').read_text().splitlines()] for folder in [run, control])
    assert len(a) == len(b) and sum(x['phase']=='train' for x in a)==256
    for x,y in zip(a,b):
        for k in ['phase','epoch','step','key','tensor_sha256','encoder_input_sha256']:
            assert x[k] == y[k]
        if x['phase']=='train':
            assert x['alpha']==.25 and y['alpha']==0 and x['teacher_sha256']==y['teacher_sha256'] and x['learning_rate']==y['learning_rate']

reports = {'starting':read(root/'outputs/real_t_checkpoint_comparison_20261109/short16/results.json'),
           'clean':read(root/'results/mask_heads_continuation/heads_512/results.json'),
           'distilled':read(out/'results.json')}
assert reports['distilled']['settings']['checkpoint']['avg_model.pt']==ck['sha256']
summary = {}
for name,r in reports.items():
    assert r['complete'] and len(r['trials'])==100
    for x,y in zip(r['trials'],reports['starting']['trials']):
        for k in ['trial_id','row','normalized_reference','embedding_sha256','output_samples']:
            assert x[k]==y[k]
    for k in ['asr_model_files','selection_sha256','expected_window','seed_per_trial','output_normalization','threads','vad']:
        assert r['settings'][k]==reports['starting']['settings'][k]
    scores=[t['conditions']['extracted'] for t in r['trials']]
    words=sum(t['reference_words'] for t in scores)
    errors=sum(t['errors'] for t in scores)
    assert words==4604 and errors==r['aggregate']['extracted']['errors']
    summary[name]={'errors':errors,'words':words,'wer_pct':100*errors/words}
summary['distilled']['synthetic_si_sdr_db']=m['validation'][-1]['si_sdr_db']
for name in ['starting','clean']:
    delta=[x['conditions']['extracted']['errors']-y['conditions']['extracted']['errors']
           for x,y in zip(reports['distilled']['trials'],reports[name]['trials'])]
    summary['distilled_vs_'+name]={'better':sum(d<0 for d in delta),'worse':sum(d>0 for d in delta),'tied':sum(d==0 for d in delta),'net_edits':sum(delta)}
(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
