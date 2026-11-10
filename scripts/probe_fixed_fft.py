"""Local feasibility audit: shorter Hann windows with unchanged 512-point FFT.

Experimental only: does not change the production streamer, training entry
point, vendored sources, or checkpoint. Reuses Mia Lapiere's StreamingTSE
state machine and recurrent computation, replacing only framing/overlap-add
initialization and FFT padding/cropping for this probe.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'vendor/wesep-real-tse'))

import torch
import torch.nn.functional as F
from streaming_tse import StreamingTSE
from validate_streaming import compare
from summarize_fixed_fft_probe import expected_wait_bounds
from wesep.modules.feature.speech import STFT, iSTFT


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def set_window(core, active_window):
    """Keep learned frequency dimensions fixed; replace parameter-free modules."""
    if active_window not in (512, 384, 256):
        raise ValueError('This probe supports only 512/384/256-sample windows')
    core.sep_model.stft = STFT(512, 128, active_window)
    core.sep_model.istft = iSTFT(512, 128, active_window)
    # sep_model.win stays 512: upstream uses it to construct frequency bands.
    # Effective temporal support comes from stft/istft.win_length, not .win.


class ProbeStreamer(StreamingTSE):
    """CPU-only fixed-FFT probe; original StreamingTSE is left unchanged."""

    def __init__(self, model, enroll_embedding):
        features = model.spk_configs['features']
        if {k for k, v in features.items() if v.get('enabled')} != {'spkemb'}:
            raise ValueError('Only the released speaker-embedding cue is tested')
        self.model = model
        self.sep = model.sep_model
        if model.training or any(b.band_rnn.bidirectional
                                 for b in self.sep.separator.separation):
            raise ValueError('Expected causal model in eval mode')
        self.win = self.sep.stft.win_length
        self.hop = self.sep.stft.hop_length
        self.n_fft = self.sep.stft.n_fft
        if (self.n_fft, self.hop) != (512, 128) or self.win not in (512, 384, 256):
            raise ValueError('Unsupported FFT/window/hop')
        if (self.sep.istft.n_fft, self.sep.istft.win_length,
                self.sep.istft.hop_length) != (self.n_fft, self.win, self.hop):
            raise ValueError('Analysis/synthesis settings differ')
        self.pad = self.win // 2
        self.fft_pad = (self.n_fft - self.win) // 2
        self.window = torch.hann_window(self.win)
        self.window_sq = self.window.square()
        self.emb = enroll_embedding.reshape(1, 1, -1, 1)
        self.reset()

    def _run_ready_frames(self):
        if self.frames_in.numel() < self.win:
            return torch.zeros(0)
        count = (self.frames_in.numel() - self.win) // self.hop + 1
        frames = self.frames_in.unfold(0, self.win, self.hop)[:count]
        self.frames_in = self.frames_in[count * self.hop:]
        # Center the active samples in 512 FFT positions, exactly as torch.stft
        # pads a shorter window. Padding only on the right changes FFT phase.
        padded = F.pad(frames * self.window, (self.fft_pad, self.fft_pad))
        spec = torch.fft.rfft(padded, n=self.n_fft, dim=-1).T.unsqueeze(0)
        estimated = self._model_frames(spec)
        time_frames = torch.fft.irfft(estimated.T, n=self.n_fft, dim=-1)
        time_frames = time_frames[:, self.fft_pad:self.fft_pad + self.win]
        out = []
        for frame in time_frames * self.window:
            self.ola += frame
            self.env += self.window_sq
            self.n_frames += 1
            out.append(self._release(self.hop))
        return torch.cat(out)


def stream(core, embedding, mixture, chunks):
    engine = ProbeStreamer(core, embedding)
    pieces, availability = [], []
    pos = index = 0
    while pos < mixture.numel():
        n = chunks[index % len(chunks)]
        piece = engine.push(mixture[pos:pos + n])
        pieces.append(piece)
        availability.append(torch.full((piece.numel(),), engine.n_input))
        pos += n
        index += 1
    piece = engine.flush()
    pieces.append(piece)
    availability.append(torch.full((piece.numel(),), -1))
    return torch.cat(pieces), torch.cat(availability)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--output-dir', default='outputs/fixed_fft_probe')
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('threads must be positive')
    import soundfile as sf
    import wesep
    from wesep.modules.separator.bsrnn import BSRNN

    began = time.perf_counter()
    torch.set_num_threads(args.threads)
    torch.manual_seed(20261109)
    out = ROOT / args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    (out/'executed_probe.py').write_bytes(Path(__file__).read_bytes())
    checkpoint = ROOT / 'pretrained/spk_emb_causal_100'
    provenance = json.loads((ROOT / 'configs/spk_emb_causal_100.json').read_text())
    for name, expected in provenance['sha256'].items():
        assert sha(checkpoint / name) == expected
    saved = torch.load(checkpoint / 'avg_model.pt', map_location='cpu', weights_only=False)
    state = saved['models'][0]
    core = wesep.load_model_local(str(checkpoint)).model.cpu().eval()
    loaded = core.load_state_dict(state, strict=True)
    assert not loaded.missing_keys and not loaded.unexpected_keys
    parameters = sum(v.numel() for v in core.parameters())
    manifest = json.loads((ROOT / 'data/real_t_smoke/manifest.json').read_text())
    audio = {}
    for role, meta in manifest['files'].items():
        path = ROOT / meta['path']
        assert sha(path) == meta['sha256']
        x, sr = sf.read(path, dtype='float32')
        assert sr == 16000 and x.ndim == 1
        audio[role] = torch.from_numpy(x)
    embedding_function = core.spk_ft.spkemb.compute
    torch.manual_seed(42)
    with torch.no_grad():
        embedding = embedding_function(audio['enrollment'].unsqueeze(0)).detach()
    core.spk_ft.spkemb.compute = lambda *a, **kw: embedding

    def forward(x, gradients=False):
        with torch.set_grad_enabled(gradients):
            return core(x.reshape(1, 1, -1), audio['enrollment'].reshape(1, 1, -1))[0, 0]

    generator = torch.Generator().manual_seed(20261109)
    noise = torch.randn(48000 + 77, generator=generator).clamp(-1, 1)
    report = dict(scope='CPU feasibility and numerical latency checks only; no optimization or quality benchmark',
        torch=torch.__version__, platform=platform.platform(), threads=args.threads,
        checkpoint=provenance, parameters=parameters, state_entries=len(state),
        original_separator_state_entries=len(core.sep_model.state_dict()),
        code_sha256={p:sha(ROOT / p) for p in [
            'scripts/probe_fixed_fft.py', 'scripts/streaming_tse.py',
            'scripts/summarize_fixed_fft_probe.py',
            'scripts/validate_streaming.py',
            'vendor/wesep-real-tse/wesep/modules/feature/speech.py',
            'vendor/wesep-real-tse/wesep/modules/separator/bsrnn.py']},
        baseline_source=json.loads((ROOT / 'upstream.json').read_text()),
        sample_inputs=manifest, candidates=[], checks={})

    def check(name, passed, **details):
        report['checks'][name] = dict(passed=bool(passed), **details)

    # Contrast with directly shrinking the upstream win/FFT constructor value.
    original_shapes = {k:tuple(v.shape) for k,v in core.sep_model.state_dict().items()}
    report['direct_fft_shrink'] = []
    for win in (384, 256):
        other = BSRNN(win=win, stride=128, causal=True)
        mismatches = [dict(key=k, original=list(original_shapes[k]), shortened=list(v.shape))
                      for k,v in other.state_dict().items() if tuple(v.shape) != original_shapes[k]]
        report['direct_fft_shrink'].append(dict(window_samples=win, frequency_bins=win//2+1,
            shape_mismatches=len(mismatches), mismatched_groups=dict(Counter(x['key'].split('.')[0] for x in mismatches)),
            mismatched_entries=mismatches))
        del other

    for win in (512, 384, 256):
        print('Checking active window', win, 'with FFT 512', flush=True)
        set_window(core, win)
        loaded = core.load_state_dict(state, strict=True)
        equal = all(torch.equal(v, core.state_dict()[k]) for k,v in state.items())
        check(f'{win}_strict_load_and_values', equal and not loaded.missing_keys and not loaded.unexpected_keys)
        item = dict(active_window_samples=win, active_window_ms=win/16, fft_size=512,
                    frequency_bins=257, hop_samples=128, band_widths=core.sep_model.band_split.band_width,
                    all_state_values_unchanged=equal, nominal_algorithmic_delay_ms=(win-128)/16,
                    roundtrips=[], streaming={}, perturbations=[])
        for n in (513, 1000, 4096, 48077):
            x = noise[:n].reshape(1, -1)
            spectrum = core.sep_model.stft(x)[-1]
            y = core.sep_model.istft(spectrum, length=n)
            err = float((y-x).abs().max())
            check(f'{win}_roundtrip_{n}', err < 2e-6 and y.shape == x.shape, max_abs_error=err)
            item['roundtrips'].append(dict(input_samples=n, max_abs_error=err))
        x = noise[:4096].clone().requires_grad_()
        y = forward(x, gradients=True)
        loss = (y - x[:len(y)]).square().mean()
        loss.backward()
        finite = bool(torch.isfinite(loss) and torch.isfinite(x.grad).all()
                      and all(torch.isfinite(p.grad).all() for p in core.parameters() if p.grad is not None))
        check(f'{win}_backpropagation', finite and bool(x.grad.abs().max() > 0))
        core.zero_grad(set_to_none=True)
        # No optimizer step: backward alone must not change pretrained state.
        check(f'{win}_weights_after_backward', all(torch.equal(v, core.state_dict()[k]) for k,v in state.items()))

        for label, mixture in [('real_t', audio['mixture']), ('synthetic', noise)]:
            ref = forward(mixture)
            item['streaming'][label] = {}
            for name, chunks in [('hop', [128]), ('irregular', [1, 333, 17, 256, 71])]:
                streamed, available = stream(core, embedding, mixture, chunks)
                result = compare(streamed, ref)
                check(f'{win}_{label}_{name}_parity', result['passed'], **{k:v for k,v in result.items() if k!='passed'})
                result['flush_only_samples'] = int((available < 0).sum())
                keep = (available >= 0) & (torch.arange(len(available)) >= win)
                delay = (available[keep] - (torch.arange(len(available))[keep]+1))/16
                result['steady_sample_wait_ms'] = dict(min=float(delay.min()), max=float(delay.max()))
                item['streaming'][label][name] = result
                if name == 'hop':
                    # A half-window that is not a multiple of the input push
                    # size delays frame readiness until the next push. For
                    # W=384, its 192-sample half-window adds 64 samples here.
                    alignment_wait = (-(win//2)) % 128
                    item['hop_push_alignment_wait_ms'] = alignment_wait/16
                    expected = expected_wait_bounds(win, 128, 128, len(mixture))
                    check(f'{win}_{label}_availability_bound',
                          float(delay.min())==expected['min'] and float(delay.max())==expected['max'])
            if win == 512 and label == 'real_t':
                original_stream = StreamingTSE(core, embedding)
                pieces = [original_stream.push(mixture[i:i+128]) for i in range(0,len(mixture),128)]
                pieces.append(original_stream.flush())
                check('original_streamer_control', compare(torch.cat(pieces), ref)['passed'])

        # Eight hop phases; identical cached enrollment for every forward.
        base = noise[:16384]
        ref = forward(base)
        streamed, availability = stream(core, embedding, base, [128])
        for phase in (0, 1, 16, 37, 64, 96, 112, 127):
            cut = 8192 + phase
            altered = base.clone()
            altered[cut:] += 0.5*torch.randn(len(base)-cut, generator=generator)
            changed = forward(altered)
            stream_changed, _ = stream(core, embedding, altered, [128])
            released = (availability >= 0) & (availability <= cut)
            prefix_equal = torch.equal(streamed[released], stream_changed[released])
            check(f'{win}_released_prefix_phase_{phase}', prefix_equal)
            diff = (changed-ref).abs()
            safe = float(diff[:cut-win].max())
            check(f'{win}_whole_safe_prefix_phase_{phase}', safe < 3e-6, max_abs_error=safe)
            sensitivity = {}
            for threshold in (1e-4, 1e-5, 1e-6):
                positions = torch.nonzero(diff > threshold).flatten()
                first = int(positions[0]) if len(positions) else None
                sensitivity[str(threshold)] = dict(first_changed_sample=first,
                    future_dependence_ms=None if first is None else (cut-first)/16)
            check(f'{win}_perturbation_detected_{phase}', sensitivity['1e-05']['first_changed_sample'] is not None)
            item['perturbations'].append(dict(cut_sample=cut, hop_phase=phase,
                released_prefix_bit_identical=prefix_equal, thresholds=sensitivity))
        primary = [p['thresholds']['1e-05']['future_dependence_ms'] for p in item['perturbations']]
        item['measured_future_dependence_ms_at_1e_5'] = dict(min=min(primary), max=max(primary))
        if win == 384:
            # A four-ms input push can supply the half-hop-offset frames as
            # soon as they exist, while output still advances in 8-ms hops.
            reference = forward(base)
            estimated, available = stream(core, embedding, base, [64])
            parity = compare(estimated, reference)
            check('384_four_ms_push_parity', parity['passed'])
            keep = (available >= 0) & (torch.arange(len(available)) >= win)
            delay = (available[keep]-(torch.arange(len(available))[keep]+1))/16
            item['four_ms_push_alignment_control'] = dict(
                parity=parity, min_wait_ms=float(delay.min()), max_wait_ms=float(delay.max()))
            check('384_four_ms_push_availability', float(delay.min())==16 and float(delay.max())==23.9375)
        report['candidates'].append(item)
        report['seconds'] = time.perf_counter()-began
        (out/'results.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    core.spk_ft.spkemb.compute = embedding_function
    report['passed'] = all(v['passed'] for v in report['checks'].values())
    report['seconds'] = time.perf_counter()-began
    report['not_tested'] = ['ASR/TER or trained quality', 'CUDA', 'optimizer/save/resume integration',
                           'production training config for independent window length',
                           'very short streams <=256 samples', 'physical I/O/compute latency']
    (out/'results.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(passed=report['passed'], checks=len(report['checks']),
        failed=[k for k,v in report['checks'].items() if not v['passed']], seconds=report['seconds']), indent=2), flush=True)
    if not report['passed']:
        raise SystemExit('Fixed FFT feasibility audit failed; inspect saved evidence')


if __name__ == '__main__':
    main()
