"""Verify the pinned pretrained extraction model on CUDA; no training."""
from pathlib import Path
import hashlib
import json
import platform
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'vendor/wesep-real-tse'))
import numpy as np
import soundfile as sf
import torch
import torchaudio
import wesep


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    out_dir = ROOT / 'outputs/aws_gpu_baseline'
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError('PyTorch cannot access CUDA')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device('cuda:0')
    # Exercise allocation, forward, and backward on CUDA independently of the
    # extraction model. This does not validate the upstream training pipeline.
    probe = torch.randn(128, 128, device=device, requires_grad=True)
    probe.square().mean().backward()
    if not torch.isfinite(probe.grad).all():
        raise RuntimeError('Non-finite CUDA probe gradients')
    del probe
    torch.cuda.synchronize()

    checkpoint_dir = ROOT / 'pretrained/spk_emb_causal_100'
    provenance = json.loads((ROOT / 'configs/spk_emb_causal_100.json').read_text())
    for name, expected in provenance['sha256'].items():
        if sha256(checkpoint_dir / name) != expected:
            raise RuntimeError('Checkpoint checksum mismatch: ' + name)
    manifest = json.loads((ROOT / 'data/real_t_smoke/manifest.json').read_text())
    for role, entry in manifest['files'].items():
        if sha256(ROOT / entry['path']) != entry['sha256']:
            raise RuntimeError('Audio checksum mismatch: ' + role)
    mixture_path = ROOT / manifest['files']['mixture']['path']
    enrollment_path = ROOT / manifest['files']['enrollment']['path']
    duration = manifest['files']['mixture']['duration_seconds']

    began = time.perf_counter()
    extractor = wesep.load_model_local(str(checkpoint_dir))
    extractor.set_device('cuda')
    extractor.set_vad(False)
    extractor.set_output_norm(True)
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - began
    torch.cuda.reset_peak_memory_stats()

    def extract():
        # Freeze enrollment dither between timing repetitions on this device.
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        torch.cuda.synchronize()
        began = time.perf_counter()
        output = extractor.extract_speech(str(mixture_path), str(enrollment_path))
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - began
        if output is None or output.shape != (1, manifest['files']['mixture']['samples']):
            raise RuntimeError('Unexpected output shape')
        if not torch.isfinite(output).all() or not torch.any(output != 0):
            raise RuntimeError('Invalid or silent output')
        return output[0].detach().cpu(), elapsed

    cold, cold_seconds = extract()
    repeats = [extract() for _ in range(3)]
    timings = [seconds for _, seconds in repeats]
    output = repeats[-1][0]
    repeat_error = max(float((output - other).abs().max()) for other, _ in repeats)
    peak_allocated = torch.cuda.max_memory_allocated()
    peak_reserved = torch.cuda.max_memory_reserved()
    output_path = out_dir / 'extracted.wav'
    sf.write(output_path, output.numpy(), 16000, subtype='PCM_16')

    # Independent CPU/GPU raw-core agreement with the SAME cached CPU enrollment
    # embedding. CPU and CUDA draw dither differently even with the same seed;
    # this isolates numerical device differences from that known randomness.
    mix, sr = torchaudio.load(str(mixture_path))
    enroll, enroll_sr = torchaudio.load(str(enrollment_path))
    if sr != enroll_sr or sr != 16000:
        raise RuntimeError('Expected 16 kHz audio')
    core = extractor.model.cpu().eval()
    spkemb = core.spk_ft.spkemb
    original_compute = spkemb.compute
    with torch.no_grad():
        torch.manual_seed(42)
        embedding = original_compute(enroll)
    try:
        spkemb.compute = lambda *args, **kwargs: embedding
        with torch.no_grad():
            cpu_raw = core(mix, enroll)[0, 0].detach()
        core.cuda()
        spkemb.compute = lambda *args, **kwargs: embedding.to(device)
        with torch.no_grad():
            gpu_raw = core(mix.to(device), enroll.to(device))[0, 0].detach().cpu()
        torch.cuda.synchronize()
    finally:
        spkemb.compute = original_compute
    diff = (cpu_raw.double() - gpu_raw.double())
    error = float(diff.abs().max())
    snr = float(10 * torch.log10(cpu_raw.double().square().sum()
                                / diff.square().sum().clamp_min(1e-30)))
    agreement = error <= 1e-4 and snr >= 60
    sf.write(out_dir / 'cpu_cached_raw.wav', cpu_raw.numpy(), sr, subtype='FLOAT')
    sf.write(out_dir / 'gpu_cached_raw.wav', gpu_raw.numpy(), sr, subtype='FLOAT')
    driver = subprocess.check_output(['nvidia-smi', '--query-gpu=name,driver_version,memory.total',
                                     '--format=csv,noheader'], text=True).strip()
    result = {
        'scope': 'Whole-file pretrained CUDA inference smoke check, not streaming latency or training.',
        'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'python': platform.python_version(), 'platform': platform.platform(),
        'torch': torch.__version__, 'torchaudio': torchaudio.__version__,
        'torch_cuda_runtime': torch.version.cuda, 'cudnn': torch.backends.cudnn.version(),
        'cuda_available': torch.cuda.is_available(), 'gpu': torch.cuda.get_device_name(0),
        'driver_info': driver, 'cpu_threads': torch.get_num_threads(),
        'model': provenance['model'], 'checkpoint': provenance, 'example': manifest,
        'cuda_forward_backward_probe_passed': True,
        'model_load_and_transfer_seconds': load_seconds,
        'cold_extraction_seconds': cold_seconds,
        'warm_extraction_seconds': timings,
        'warm_median_seconds': statistics.median(timings),
        'warm_median_real_time_factor': statistics.median(timings) / duration,
        'gpu_repeat_max_abs_diff': repeat_error,
        'peak_cuda_allocated_mib': peak_allocated / 1024**2,
        'peak_cuda_reserved_mib': peak_reserved / 1024**2,
        'cpu_gpu_cached_embedding_agreement': {
            'max_abs_diff': error, 'snr_db': snr, 'passed': agreement,
            'max_abs_diff_tolerance': 1e-4, 'min_snr_db': 60,
            'note': 'Raw outputs with one identical CPU-computed embedding; separate from timed upstream-wrapper runs.'},
        'output': str(output_path.relative_to(ROOT)),
        'output_sha256': sha256(output_path), 'output_samples': output.numel(),
        'output_peak': float(output.abs().max()), 'output_rms': float(output.square().mean().sqrt()),
        'output_normalization': True, 'seed': 42, 'vad': False, 'tf32': False,
        'limitations': ['One REAL-T DEV example; no ASR rescoring.',
                        'No training data or upstream trainer/save/resume check.',
                        'Whole-file peak normalization retains offline future dependence.',
                        'PyTorch allocator peaks exclude some driver/library memory.'],
    }
    (out_dir / 'results.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, indent=2), flush=True)
    if not agreement:
        raise RuntimeError('CPU/GPU agreement failed; see saved diagnostics')


if __name__ == '__main__':
    main()
