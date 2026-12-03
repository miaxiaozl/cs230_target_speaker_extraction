"""Score SI-SDR on a prepared Libri2Mix evaluation split with fixed enrollment."""

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'vendor/wesep-real-tse'))

import numpy as np
import soundfile as sf
import torch

from evaluate_full_dev import sha
from frontend_policy import load_project_extractor, validate_scoring_frontend
from summarize_voxceleb_teacher import si_sdr


def read_audio(path):
    audio, rate = sf.read(ROOT / path, dtype='float32')
    if rate != 16000 or audio.ndim != 1 or not audio.size or not np.isfinite(audio).all():
        raise RuntimeError(f'Invalid mono 16 kHz audio: {path}')
    return audio


def write_json(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', required=True, choices=('dev', 'test'))
    parser.add_argument('--dataset-dir', type=Path, default=ROOT / 'data/librimix_subset5000')
    parser.add_argument('--checkpoint-dir', type=Path, required=True)
    parser.add_argument('--checkpoint-sha256', required=True)
    parser.add_argument('--expected-window', default=512, type=int, choices=(256, 384, 512))
    parser.add_argument('--frontend', choices=('symmetric', 'asymmetric'), default='symmetric',
                        help='asymmetric restores the trained 512-sample analysis / 256-sample synthesis windows')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('--threads must be positive')
    torch.set_num_threads(args.threads)
    checkpoint = ROOT / args.checkpoint_dir
    if sha(checkpoint / 'avg_model.pt') != args.checkpoint_sha256:
        raise RuntimeError('Checkpoint differs from its pinned hash')

    data = ROOT / args.dataset_dir
    directory = data / args.split
    manifest_path = data / f'{args.split}_manifest.json'
    if not manifest_path.exists():
        manifest_path = data / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    split = manifest['splits'][args.split]
    if not manifest['complete'] or sha(directory / 'samples.jsonl') != split['samples_sha256']:
        raise RuntimeError('Dataset preparation is incomplete or changed')
    if sha(directory / 'cues.yaml') != split['cues_sha256']:
        raise RuntimeError('Libri2Mix cue settings changed')
    rows = [json.loads(line) for line in (directory / 'samples.jsonl').read_text().splitlines()]
    enrollments = json.loads((directory / 'fixed_enrollment.json').read_text())
    if len(rows) != split['mixtures'] or len(enrollments) != split['target_examples']:
        raise RuntimeError('Split size differs from its manifest')
    files = {item['path']: item['sha256'] for name in ('data_files', 'enrollment_files') for item in split[name]}
    for path, digest in files.items():
        if sha(ROOT / path) != digest:
            raise RuntimeError(f'Audio checksum mismatch: {path}')
    extractor = load_project_extractor(checkpoint)
    frontend = validate_scoring_frontend(extractor.model, args.frontend, args.expected_window)
    extractor.set_device(args.device)
    extractor.set_vad(False)
    extractor.set_output_norm(False)
    signatures = dict(split=args.split, data=sha(manifest_path),
                      fixed_enrollment=sha(directory / 'fixed_enrollment.json'),
                      weights=args.checkpoint_sha256, config=sha(checkpoint / 'config.yaml'),
                      frontend=frontend, device=args.device, threads=args.threads,
                      torch=str(torch.__version__), code=sha(Path(__file__)),
                      loader=sha(ROOT / 'scripts/frontend_policy.py'),
                      metric=sha(ROOT / 'scripts/summarize_voxceleb_teacher.py'))
    signature = hashlib.sha256(json.dumps(signatures, sort_keys=True).encode()).hexdigest()
    out = ROOT / args.output_dir
    (out / 'trials').mkdir(parents=True, exist_ok=True)
    settings_path = out / 'settings.json'
    if settings_path.exists() and json.loads(settings_path.read_text())['signature'] != signature:
        raise RuntimeError('Output directory already contains a different run')
    write_json(settings_path, dict(signature=signature, **signatures))
    scores = []
    for row in rows:
        key = row['key']
        cache = out / 'trials' / f'{key}.json'
        if cache.exists():
            data = json.loads(cache.read_text())
            if (data['signature'], data['mixture']) != (signature, key):
                raise RuntimeError('Cached score does not match these inputs')
        else:
            mix_path = row['mix']['default'][0]
            mixture = read_audio(mix_path)
            entries = []
            for speaker in row['spk']:
                enroll_path = enrollments[f'{key}::{speaker}'][0]['path']
                target_path = row['src'][speaker][0]
                if not {mix_path, enroll_path, target_path} <= files.keys():
                    raise RuntimeError('Scoring audio missing from the verified manifest')
                target = read_audio(target_path)
                torch.manual_seed(42)
                speech = extractor.extract_speech(str(ROOT / mix_path), str(ROOT / enroll_path))[0].numpy()
                count = len(speech)
                if not np.isfinite(speech).all() or len(target) != len(mixture) or not 0 <= len(target) - count < 128:
                    raise RuntimeError(f'Model output does not match the target for {key}')
                prediction = float(si_sdr(speech, target[:count])[0])
                baseline = float(si_sdr(mixture[:count], target[:count])[0])
                entries.append(dict(speaker=speaker, scored_samples=count, si_sdr_db=prediction,
                                    mixture_si_sdr_db=baseline, improvement_db=prediction-baseline))
            data = dict(signature=signature, mixture=key, targets=entries)
            write_json(cache, data)
        scores.extend(data['targets'])
    report = dict(split=args.split, signature=signature, frontend=frontend, targets=len(scores),
                  **{name: statistics.mean(row[name] for row in scores)
                     for name in ('si_sdr_db', 'mixture_si_sdr_db', 'improvement_db')})
    if len(scores) != split['target_examples']:
        raise RuntimeError('Scoring did not cover every manifest target')
    write_json(out / 'summary.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
