"""Check parent checkpoints, paired training inputs, and matched AMI evaluations."""
import json
from pathlib import Path

import torch

from summarize_extended_heads import ORIGINAL, ROOT, digest, read, summarize
from tiny_training_worker import steps


def trace(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def main():
    outputs = ROOT / 'outputs/heads_4096'
    cache = read(outputs / 'targets.json')
    fresh = [(row['key'][0], row['sha256']) for row in cache['rows']]
    assert cache['complete'] and len(fresh) == len({k for k, _ in fresh}) == 2048
    used = set()
    for arm, original in [('clean', 'mask_heads_continuation'), ('distilled', 'mask_heads_distilled')]:
        for stage in ('first', 'resume'):
            for row in trace(ROOT / 'runs' / original / f'{stage}_batches.jsonl'):
                if row['phase'] == 'train':
                    used.update(row['key'])
        for end in (1024, 2048):
            used.update(row['key'] for row in trace(ROOT / 'runs/heads_extended' / arm / str(end) / 'training.jsonl'))
    assert used.isdisjoint(k for k, _ in fresh)
    original_student = read(ORIGINAL)
    summary = {}
    for end in (3072, 4096):
        begin = end - 1024
        control = read(outputs / f'clean_{end}/results.json')
        for arm, alpha in [('clean', 0.0), ('distilled', 0.25), ('distilled_010', 0.10)]:
            parent_arm = 'distilled' if arm == 'distilled_010' else arm
            parent = (ROOT / 'runs/heads_extended' / parent_arm if begin == 2048 else
                      ROOT / 'runs/heads_4096' / arm) / str(begin) / 'avg_model.pt'
            directory = ROOT / 'runs/heads_4096' / arm / str(end)
            rows = trace(directory / 'training.jsonl')
            assert [r['step'] for r in rows] == list(range(begin + 1, end + 1))
            assert all(r['lr'] == 5e-6 for r in rows)
            assert [(r['key'], r['input_sha256']) for r in rows] == fresh[begin-2048:end-2048]
            checkpoint = directory / 'avg_model.pt'
            state = torch.load(checkpoint, weights_only=True, map_location='cpu')
            assert state['alpha'] == alpha and state['parent_sha256'] == digest(parent)
            optimizer = steps(state['optimizers'][0])
            assert optimizer['min'] == optimizer['max'] == state['updates'] == end
            label = f'{arm}_{end}'
            report = read(outputs / label / 'results.json')
            assert digest(checkpoint) == report['settings']['checkpoint']['avg_model.pt']
            result = summarize(report, control)
            result['delta_errors_vs_clean'] = result.pop('delta_errors')
            result['delta_errors_vs_original'] = summarize(report, original_student)['delta_errors']
            summary[label] = result
    path = ROOT / 'results/heads_4096/summary.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2) + '\n')
    print(path.read_text())


if __name__ == '__main__':
    main()
