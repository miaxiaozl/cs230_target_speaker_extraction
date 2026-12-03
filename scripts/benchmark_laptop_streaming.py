"""Time existing symmetric checkpoints with simulated 8 ms audio arrivals."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'vendor/wesep-real-tse'))

import soundfile as sf
import torch
from frontend_policy import frontend_settings, load_project_extractor
from probe_fixed_fft import ProbeStreamer, sha
from validate_streaming import compare

SAMPLE_RATE = 16000
BLOCK = 128
BUDGET_MS = 1000 * BLOCK / SAMPLE_RATE


def write_json(path, obj):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def select_inputs():
    manifest = json.loads((ROOT / 'data/real_t_full_dev/manifest.json').read_text())
    files = {entry['source_path']: entry for entry in manifest['files']}
    smoke = json.loads((ROOT / 'data/real_t_smoke/manifest.json').read_text())
    inputs = {'AMI': smoke['files']}
    for corpus in ('CHiME6', 'DipCo'):
        row = next(trial['row'] for trial in manifest['selection']['trials']
                   if trial['row']['source'] == corpus and float(trial['row']['mixture_duration']) >= 6.4)
        inputs[corpus] = {
            'mixture': files[f"REAL-T-dev/mixtures/{row['mixture_utterance']}.wav"],
            'enrollment': files[f"REAL-T-dev/enrolment_speakers/{row['enrolment_speakers_utterance']}.wav"],
        }
    return inputs


def read_audio(entry, frames=-1):
    path = ROOT / entry['path']
    if sha(path) != entry['sha256']:
        raise RuntimeError(f'Input checksum mismatch for {path}')
    audio, rate = sf.read(path, frames=frames, dtype='float32')
    if rate != SAMPLE_RATE or audio.ndim != 1 or not audio.size or not torch.isfinite(torch.from_numpy(audio)).all():
        raise RuntimeError(f'Expected finite mono 16 kHz audio in {path}')
    return torch.from_numpy(audio)


@torch.inference_mode()
def time_clip(model, mixture, enrollment):
    torch.manual_seed(42)
    compute_embedding = model.spk_ft.spkemb.compute
    embedding = compute_embedding(enrollment.unsqueeze(0))
    engine = ProbeStreamer(model, embedding)
    chunks = mixture.split(BLOCK)
    for chunk in chunks[:32]:
        engine.push(chunk)
    engine.reset()
    pieces, push_ms = [], []
    wait_min, wait_max = float('inf'), 0.0
    for chunk in chunks:
        start = time.perf_counter_ns()
        piece = engine.push(chunk)
        push_ms.append((time.perf_counter_ns() - start) / 1e6)
        if piece.numel():
            oldest_ms = (engine.n_input - (engine.n_output - piece.numel() + 1)) / 16
            newest_ms = (engine.n_input - engine.n_output) / 16
            wait_min, wait_max = min(wait_min, newest_ms), max(wait_max, oldest_ms)
        pieces.append(piece)
    start = time.perf_counter_ns()
    tail = engine.flush()
    flush_ms = (time.perf_counter_ns() - start) / 1e6
    model.spk_ft.spkemb.compute = lambda *args, **kwargs: embedding
    try:
        reference = model(mixture.reshape(1, 1, -1), enrollment.reshape(1, 1, -1))[0, 0]
    finally:
        model.spk_ft.spkemb.compute = compute_embedding
    parity = compare(torch.cat([*pieces, tail]), reference)
    if not parity['passed'] or not push_ms or wait_min == float('inf') or wait_min < 0:
        raise RuntimeError(f'Streaming validation failed: {parity}')
    return dict(push_ms=push_ms, flush_ms=flush_ms, flush_samples=tail.numel(),
                sample_wait_ms={'min': wait_min, 'max': wait_max}, whole_file_parity=parity)


def summarize(records):
    pushes = torch.tensor([value for run in records for value in run['push_ms']], dtype=torch.float64)
    misses = int((pushes > BUDGET_MS).sum())
    return dict(clips_and_repeats=len(records), blocks=pushes.numel(),
                p50_ms=float(pushes.quantile(0.50)), p95_ms=float(pushes.quantile(0.95)),
                deadline_misses=misses, deadline_miss_percent=100 * misses / pushes.numel(),
                processing_to_audio_ratio=float(pushes.mean()) / BUDGET_MS,
                sample_wait_ms={'min': min(r['sample_wait_ms']['min'] for r in records),
                                'max': max(r['sample_wait_ms']['max'] for r in records)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'outputs/laptop_streaming')
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--repeats', type=int, default=2)
    parser.add_argument('--blocks', type=int, default=800, help='128-sample blocks per clip')
    parser.add_argument('--model', action='append', help='Benchmark only the named model, repeatable')
    parser.add_argument('--clip', action='append', choices=['AMI', 'CHiME6', 'DipCo'])
    args = parser.parse_args()
    if min(args.threads, args.repeats) < 1 or args.blocks < 32:
        parser.error('Use positive threads and repeats and at least 32 blocks.')

    comparison = json.loads((ROOT / 'configs/real_t_checkpoint_comparison.json').read_text())
    models = {entry['label']: entry for entry in comparison['models']
              if entry['label'] in {'released32', 'original32_lower_lr', 'short16'}}
    models['short16_heads_clean3072'] = dict(checkpoint_dir='runs/heads_4096/clean/3072',
        checkpoint_sha256='fd62dd1723b180ba85e55656cc1f3eefd6789eebb49018a930d6b111d1112b1b',
        window_samples=256)
    if args.model and set(args.model) - models.keys():
        parser.error(f'Available models: {", ".join(models)}')

    torch.set_num_threads(args.threads)
    inputs = select_inputs()
    inputs = {name: files for name, files in inputs.items() if not args.clip or name in args.clip}
    clips = {name: (read_audio(files['mixture'], args.blocks * BLOCK), read_audio(files['enrollment']))
             for name, files in inputs.items()}
    if any(len(mixture) != args.blocks * BLOCK for mixture, _ in clips.values()):
        parser.error('Every selected recording must have the requested number of blocks.')
    hardware = subprocess.run(['/usr/sbin/system_profiler', 'SPHardwareDataType', '-json'],
                              text=True, capture_output=True, check=True)
    machine = json.loads(hardware.stdout)['SPHardwareDataType'][0]
    scope = ('In-memory REAL-T DEV playback into the common CPU symmetric streaming path. '
             'Compute excludes enrollment, flush, microphone/speaker I/O and device scheduling.')
    settings = dict(scope=scope, chip=machine['chip_type'], hardware=machine['machine_model'],
                    platform=platform.platform(), torch=str(torch.__version__), threads=args.threads,
                    block_samples=BLOCK, blocks_per_clip=args.blocks, deadline_ms=BUDGET_MS,
                    inputs=inputs, code={p: sha(ROOT / 'scripts' / p) for p in
                        ['benchmark_laptop_streaming.py', 'probe_fixed_fft.py', 'streaming_tse.py',
                         'frontend_policy.py', 'validate_streaming.py']})
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    combined = {}
    for name, config in models.items():
        if args.model and name not in args.model:
            continue
        checkpoint = ROOT / config['checkpoint_dir']
        weights_hash = sha(checkpoint / 'avg_model.pt')
        if weights_hash != config['checkpoint_sha256']:
            raise RuntimeError(f'Unexpected checkpoint bytes for {name}')
        identity = dict(settings=settings, weights_sha256=weights_hash,
                        config_sha256=sha(checkpoint / 'config.yaml'), window=config['window_samples'])
        signature = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        records = []
        model = None
        for repeat in range(1, args.repeats + 1):
            for clip, (mixture, enrollment) in clips.items():
                file = out / f'{name}_{clip}_{repeat}.json'
                if file.exists():
                    data = json.loads(file.read_text())
                    if data['signature'] != signature:
                        raise RuntimeError(f'{file} uses different run settings')
                else:
                    if model is None:
                        model = load_project_extractor(checkpoint).model.cpu().eval()
                        if frontend_settings(model)['analysis_window'] != config['window_samples']:
                            raise RuntimeError(f'Unexpected active window for {name}')
                    print(f'Timing {name}, {clip}, repeat {repeat}', flush=True)
                    data = dict(signature=signature, run=identity, clip=clip, repeat=repeat,
                                **time_clip(model, mixture, enrollment))
                    write_json(file, data)
                records.append(data)
        del model
        combined[name] = summarize(records)
        write_json(out / 'summary.json', dict(settings=settings, models=combined))
        print(name, combined[name], flush=True)


if __name__ == '__main__':
    main()
