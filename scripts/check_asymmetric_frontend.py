"""Checks for the asymmetric frontend (Mia Lapiere).

1. Window properties: analysis*synthesis overlap-adds to 1 at the hop.
2. Perfect reconstruction: iSTFT(STFT(x)) == x after the first hop.
3. Future dependence of the full pretrained model: perturbing input from sample p
   must leave every output sample before p - 255 unchanged, matching the 8-16 ms
   wait of the symmetric 16 ms window; the same test is run on that window.
4. Untrained quality: SI-SDR of released weights with the original 32 ms window,
   the symmetric 16 ms window and the asymmetric window, on the local tiny
   LibriSpeech mixtures (data/tiny_training), all with no fine-tuning.
"""
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'vendor/wesep-real-tse'), str(ROOT / 'scripts')]
from asymmetric_frontend import (FFT_SIZE as N, HOP_LENGTH as H, asymmetric_windows,
                                 AsymmetricSTFT, AsymmetricISTFT, install_asymmetric_frontend)

RECONSTRUCTION_ATOL = 2e-6


def windows_check():
    a, s = asymmetric_windows(N, H)
    product = a * s
    total = torch.zeros(N + 8 * H, dtype=torch.float64)
    for k in range(9):
        total[k * H:k * H + N] += product
    steady = total[N:N + H * 4]  # fully overlapped region
    return dict(analysis_peak_index=int(a.argmax()), analysis_max=float(a.max()),
                synthesis_nonzero=[int((s != 0).nonzero().min()), int((s != 0).nonzero().max())],
                ola_steady_min=float(steady.min()), ola_steady_max=float(steady.max()),
                analysis_continuous_jump=float((a[1:] - a[:-1]).abs().max()))


def reconstruction_check():
    stft, istft = AsymmetricSTFT(N, H), AsymmetricISTFT(N, H)
    g = torch.Generator().manual_seed(0)
    out = {}
    signals = {f'noise_{n}': torch.randn(1, n, generator=g) for n in (16000, 16000 + 77, 48000)}
    import soundfile as sf
    speech, _ = sf.read(ROOT / 'data/tiny_training/val/val_000_mix.wav', dtype='float32')
    signals['speech_val000'] = torch.from_numpy(speech).unsqueeze(0)
    for name, x in signals.items():
        y = istft(stft(x)[-1])
        if not torch.isfinite(y).all():
            raise RuntimeError(f'{name} reconstruction produced non-finite audio')
        n = y.shape[-1]
        err = (y - x[:, :n])[:, H:]  # first hop has single-frame coverage
        out[name] = dict(input=x.shape[-1], output=n, expected=(x.shape[-1] // H) * H,
                         max_abs_error_after_first_hop=float(err.abs().max()),
                         first_hop_max_abs_error=float((y - x[:, :n])[:, :H].abs().max()))
    return out


def load_model(frontend):
    import wesep
    from frontend_policy import configure_frontend
    ex = wesep.load_model_local(str(ROOT / 'pretrained/spk_emb_causal_100'))
    ex.set_device('cpu')
    model = ex.model.eval()
    if frontend == 'sym16':
        configure_frontend(model, dict(fft_size=512, analysis_window=256,
                                       synthesis_window=256, hop_length=128))
    elif frontend == 'asym':
        install_asymmetric_frontend(model)
    return model


@torch.no_grad()
def future_dependence(model, threshold=1e-6):
    g = torch.Generator().manual_seed(1)
    mix = torch.randn(1, 16000 * 4, generator=g).clamp(-1, 1) * 0.3
    enroll = torch.randn(1, 16000 * 2, generator=g).clamp(-1, 1) * 0.3
    torch.manual_seed(0)
    emb = model.spk_ft.spkemb.compute(enroll)
    original = model.spk_ft.spkemb.compute
    model.spk_ft.spkemb.compute = lambda *a, **k: emb
    try:
        base = model(mix, enroll)[0, 0]
        if not torch.isfinite(base).all():
            raise RuntimeError('Unperturbed model output contains non-finite samples')
        waits = []
        for p in [20000 + k * 37 for k in range(8)] + [32000, 40001]:
            pert = mix.clone()
            pert[:, p:] += 0.5 * torch.randn(1, mix.shape[1] - p, generator=g)
            out = model(pert, enroll)[0, 0]
            if not torch.isfinite(out).all():
                raise RuntimeError(f'Perturbation at sample {p} produced non-finite audio')
            changed = ((out - base).abs() > threshold).nonzero()
            if changed.numel() == 0:
                raise RuntimeError(f'No output changed above {threshold} after perturbing sample {p}')
            waits.append(p - int(changed.min()))
    finally:
        model.spk_ft.spkemb.compute = original
    return dict(threshold=threshold, perturbations=len(waits),
                earliest_change_before_perturbation_samples=max(waits),
                latest_change_before_perturbation_samples=min(waits),
                max_lookahead_ms=max(waits) / 16)


def si_sdr(est, ref, eps=1e-8):
    est, ref = est - est.mean(), ref - ref.mean()
    proj = (est @ ref) / (ref @ ref + eps) * ref
    noise = est - proj
    return float(10 * torch.log10((proj @ proj + eps) / (noise @ noise + eps)))


@torch.no_grad()
def untrained_quality(model):
    import torchaudio
    data = ROOT / 'data/tiny_training'
    result = {}
    for split in ('train', 'val'):
        seen, scores = set(), []
        for line in (data / split / 'samples.jsonl').read_text().splitlines():
            row = json.loads(line)
            if row['key'] in seen:
                continue
            seen.add(row['key'])
            mix, _ = torchaudio.load(str(ROOT / row['mix']['default'][0]))
            for spk in row['spk']:
                enroll, _ = torchaudio.load(str(data / split / f'enroll_{spk}.wav'))
                target, _ = torchaudio.load(str(ROOT / row['src'][spk][0]))
                torch.manual_seed(0)
                est = model(mix, enroll)[0, 0]
                n = min(est.numel(), target.shape[-1])
                scores.append(si_sdr(est[:n], target[0, :n]))
        result[split] = dict(targets=len(scores), mean_si_sdr_db=round(sum(scores) / len(scores), 3))
    return result


def validate_report(report):
    windows = report['windows']
    steady = (windows['ola_steady_min'], windows['ola_steady_max'])
    if not all(abs(value - 1.0) <= 1e-12 for value in steady):
        raise RuntimeError(f'Steady overlap-add must equal 1, observed range {steady}')
    for name, result in report['reconstruction'].items():
        if result['output'] != result['expected']:
            raise RuntimeError(f'{name} reconstructed {result["output"]} samples, expected {result["expected"]}')
        error = result['max_abs_error_after_first_hop']
        if not error <= RECONSTRUCTION_ATOL:
            raise RuntimeError(f'{name} reconstruction error {error} exceeds {RECONSTRUCTION_ATOL} after the first hop')
    wait = report['future_dependence']['asym']['earliest_change_before_perturbation_samples']
    limit = 2 * H - 1
    if not wait <= limit:
        raise RuntimeError(f'Asymmetric lookahead of {wait} samples exceeds the {limit}-sample bound')


def main():
    torch.set_num_threads(4)
    report = dict(windows=windows_check(), reconstruction=reconstruction_check())
    report['future_dependence'], report['untrained_si_sdr'] = {}, {}
    for frontend in ('released32', 'sym16', 'asym'):
        model = load_model(frontend)
        report['future_dependence'][frontend] = future_dependence(model)
        report['untrained_si_sdr'][frontend] = untrained_quality(model)
    out = ROOT / 'outputs/asymmetric_frontend_check.json'
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    validate_report(report)


if __name__ == '__main__':
    main()
