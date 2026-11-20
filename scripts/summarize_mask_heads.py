"""Audit the matched pilot's trainable tensors, exposures, and AMI checkpoints."""
import hashlib
import json
from pathlib import Path

import torch

root = Path(__file__).resolve().parents[1]
out = root / 'results/mask_heads_continuation'
run = root / 'runs/mask_heads_continuation'
control = root / 'results/2026-11-09-distillation-pilot/clean'
initial = root / 'runs/matched_windows_20261109/short16/models/checkpoint_2.pt'


def read(path):
    return json.loads(path.read_text())


def trace(directory, stage):
    rows = (directory / f'{stage}_batches.jsonl').read_text().splitlines()
    return [json.loads(row) for row in rows]


def checkpoint(path):
    return torch.load(path, weights_only=True, map_location='cpu')['models'][0]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


initial_state = checkpoint(initial)
prefix = 'sep_model.band_masker.mask.'
baseline = read(root / 'outputs/real_t_checkpoint_comparison_20261109/short16/results.json')
reports = {'starting': baseline, 'full_512': read(control / 'real_t/results.json')}
metrics = {}
for epoch, stage in enumerate(['first', 'resume'], 1):
    r = read(run / f'{stage}_metrics.json')
    c = read(control / f'{stage}_metrics.json')
    assert r['completed'] and r['encoder_state_unchanged']
    assert r['protocol']['initial_checkpoint_sha256']['avg_model.pt'] == digest(initial)
    if epoch == 1:
        assert r['strict_initial_state_equal']
        metrics['starting'] = r['validation'][0]['si_sdr_db']
    else:
        assert all(r['resume_checks'].values())
    info = r['checkpoints'][0]
    path = root / info['path']
    assert digest(path) == info['sha256']
    state = checkpoint(path)
    assert state.keys() == initial_state.keys()
    changed = [n for n in state if not torch.equal(state[n], initial_state[n])]
    assert changed and all(n.startswith(prefix) for n in changed)
    assert info['optimizer_steps']['min'] == info['optimizer_steps']['max'] == epoch*256
    arm_trace, control_trace = trace(run, stage), trace(control, stage)
    assert len(arm_trace) == len(control_trace)
    for a,b in zip(arm_trace, control_trace):
        for k in ['phase','epoch','step','key','tensor_sha256','encoder_input_sha256']:
            assert a[k] == b[k], k
        if a['phase'] == 'train':
            assert a['learning_rate'] == b['learning_rate'] and a['alpha'] == b['alpha'] == 0
    for arm, report in [('heads',r),('full',c)]:
        label = f'{arm}_{epoch*256}'
        metrics[label] = report['validation'][-1]['si_sdr_db']
        if label not in reports:
            reports[label] = read(out / label / 'results.json')

summary = {}
for label, report in reports.items():
    assert report['complete'] and report['completed_trials'] == 100
    for a,b in zip(report['trials'],baseline['trials']):
        for k in ['trial_id','row','embedding_sha256','normalized_reference','output_samples']:
            assert a[k] == b[k], k
    for k in ['selection_sha256','asr_model_files','threads','seed_per_trial','output_normalization','vad','expected_window']:
        assert report['settings'][k] == baseline['settings'][k], k
    totals = {k:sum(t['conditions']['extracted'][k] for t in report['trials'])
              for k in ['errors','reference_words','deletions','insertions','substitutions']}
    assert totals['reference_words'] == 4604
    summary[label] = dict(**totals, wer=100*totals['errors']/totals['reference_words'],
                          si_sdr_db=metrics[label])
summary['mask_head_elements'] = sum(v.numel() for k,v in state.items() if k.startswith(prefix))
(out / 'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
