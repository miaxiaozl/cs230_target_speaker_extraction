"""Run and resume the six pinned CS230 held-out evaluations on EC2."""

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]


def load(path):
    return json.loads(path.read_text())


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def verify(path, expected):
    actual = sha(path)
    if actual != expected:
        raise RuntimeError(f'Checksum mismatch for {path}: {actual}')


def write(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def now():
    return datetime.now(timezone.utc).isoformat()


def verify_inputs(plan):
    for file, digest in plan['code'].items():
        verify(ROOT / file, digest)
    for name, spec in plan['models'].items():
        directory = ROOT / spec['directory']
        verify(directory / 'config.yaml', spec['config_sha256'])
        verify(directory / 'avg_model.pt', spec['weights_sha256'])
        print(f'Verified {name} checkpoint and configuration', flush=True)
    for name, spec in plan['splits'].items():
        manifest_path = ROOT / spec['manifest']
        verify(manifest_path, spec['sha256'])
        manifest = load(manifest_path)
        if name == 'librimix':
            split = manifest['splits']['test']
            files = split['data_files'] + split['enrollment_files']
            verify(manifest_path.parent / 'test/fixed_enrollment.json', spec['enrollment_sha256'])
            verify(manifest_path.parent / 'test/samples.jsonl', split['samples_sha256'])
            count = split['target_examples']
        else:
            split = manifest['selection']
            files = manifest['files']
            verify(manifest_path.parent / 'selection.json', manifest['selection_sha256'])
            for file, digest in split['metadata_sha256'].items():
                verify(manifest_path.parent / split['split'] / file, digest)
            if {row['source_path']: row['sha256'] for row in files} != split['audio_sha256']:
                raise RuntimeError(f'{name} remote manifest does not match the pinned audio')
            count = split['expected_trials']
        if count != spec['count'] or len(files) != spec['audio_files']:
            raise RuntimeError(f'Unexpected input coverage for {name}')
        for file in files:
            verify(ROOT / file['path'], file['sha256'])
        print(f'Verified {name}: {count} trials or targets, {len(files)} audio files', flush=True)
    if shutil.disk_usage(OUT).free < 12 * 1024**3:
        raise RuntimeError('Need 12 GiB free for lossless outputs and per-trial records')


def command_for(split, name, plan, output):
    model = plan['models'][name]
    files = plan['splits'][split]
    common = ['--device', 'cuda', '--frontend', model['kind'],
              '--checkpoint-dir', model['directory'], '--checkpoint-sha256', model['weights_sha256'],
              '--output-dir', str(output.relative_to(ROOT))]
    if model['kind'] == 'symmetric':
        common += ['--expected-window', '256']
    if split == 'librimix':
        return [sys.executable, '-u', 'scripts/score_librimix_split.py', '--split', 'test',
                '--dataset-dir', files['directory'], '--threads', '2', *common]
    return [sys.executable, '-u', 'scripts/evaluate_full_dev.py', '--label', name,
            '--selection', files['directory'] + '/selection.json', '--dataset-dir', files['directory'],
            '--asr-threads', '2', *common]


def verify_result(split, name, plan, output):
    model = plan['models'][name]
    expected = plan['splits'][split]['count']
    if split == 'librimix':
        result = load(output / 'summary.json')
        settings = load(output / 'settings.json')
        if result['split'] != 'test' or result['targets'] != expected:
            raise RuntimeError(f'Incomplete or unexpected Libri2Mix result in {output}')
        if settings['weights'] != model['weights_sha256'] or settings['config'] != model['config_sha256']:
            raise RuntimeError(f'Incorrect Libri2Mix checkpoint in {output}')
        return_value = {key: result[key] for key in ('targets', 'si_sdr_db', 'mixture_si_sdr_db', 'improvement_db')}
    else:
        result = load(output / 'results.json')
        settings = result['settings']
        if not result['complete'] or not result['official_evaluator_verified'] or result['completed_trials'] != expected:
            raise RuntimeError(f'Incomplete or unverified REAL-T result in {output}')
        if result['protocol']['split'] != split.upper() or result['label'] != name:
            raise RuntimeError(f'Unexpected split or model label in {output}')
        if settings['trained_checkpoint'] != {
            'avg_model.pt': model['weights_sha256'], 'config.yaml': model['config_sha256'],
        }:
            raise RuntimeError(f'Incorrect REAL-T checkpoint in {output}')
        return_value = {'trials': expected, 'official_evaluator_verified': True,
                        'overall': result['overall'], 'per_language': result['per_language'],
                        'per_corpus': result['per_corpus']}
    frontend = settings['frontend']
    actual = [frontend['window'], frontend['analysis_window'], frontend['synthesis_window'],
              frontend['fft_size'], frontend['hop_length']]
    if settings['device'] != 'cuda' or actual != model['frontend']:
        raise RuntimeError(f'Unexpected device or model windows in {output}')
    return return_value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    plan_path = OUT / 'plan.json'
    plan = load(plan_path)
    if args.verify_only:
        verify_inputs(plan)
        return

    lock = (OUT / 'run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state_file = OUT / 'status.json'
    plan_digest = sha(plan_path)
    state = load(state_file) if state_file.exists() else dict(plan_sha256=plan_digest, jobs={})
    if state['plan_sha256'] != plan_digest:
        raise RuntimeError('Existing run uses a different evaluation plan')
    verify_inputs(plan)
    state.update(state='running', updated=now())
    write(state_file, state)
    summary = {}
    for split in plan['splits']:
        for name in plan['models']:
            job = f'{split}_{name}'
            output = OUT / job
            record = state['jobs'].setdefault(job, {})
            if record.get('state') != 'complete':
                output.mkdir(exist_ok=True)
                command = command_for(split, name, plan, output)
                record.update(state='running', started=now(), command=command)
                state.update(active=job, updated=now())
                write(state_file, state)
                print(f'{now()} Starting {job}', flush=True)
                try:
                    with (OUT / f'{job}.log').open('a') as log:
                        subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
                    result = verify_result(split, name, plan, output)
                except Exception as exc:
                    record.update(state='failed', error=str(exc), finished=now())
                    state.update(state='failed', updated=now())
                    write(state_file, state)
                    raise
                record.update(state='complete', finished=now())
                state.update(updated=now())
                write(state_file, state)
                print(f'{now()} Completed {job} {json.dumps(result, allow_nan=False)}', flush=True)
            summary[job] = verify_result(split, name, plan, output)
    write(OUT / 'summary.json', summary)
    state.update(state='complete', active=None, updated=now())
    write(state_file, state)


if __name__ == '__main__':
    main()
