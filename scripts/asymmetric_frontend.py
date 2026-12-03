"""Asymmetric analysis/synthesis windows for the band-split RNN (Mia Lapiere).

Low-delay dual-window STFT after Mauler & Martin (EUSIPCO 2007): a long
analysis window gives the separator 32 ms of input per frame, while a short
synthesis window sets the output delay.

Layout, for FFT size N = 512 and hop M = 128 (16 kHz), frame index 0..N-1 from
oldest to newest sample:

- analysis w_a: rises as sqrt(Hann_{2(N-M)}) over the first N-M = 384 samples,
  then falls as sqrt(Hann_{2M}) over the last M = 128 samples;
- synthesis w_s: zero over the first N-2M = 256 samples; over the last 2M = 256
  samples it is chosen so that w_a * w_s = Hann_{2M}, which overlap-adds to
  exactly 1 at hop M.

Frames sit at the same positions as the released model's STFT
(``torch.stft(center=True)``: frame t spans original samples [128t-256, 128t+256)),
so FFT phases match what the pretrained weights expect. Frame t's synthesis
support is [128t, 128t+256): output sample n is final once input reaches
n - (n mod 128) + 255, i.e. 128-255 samples (8-15.94 ms) of waiting, the same as
the symmetric 16 ms window. Only the first hop (8 ms) of a signal is covered by a
single frame; it is reconstructed by envelope division like ``torch.istft``.

These modules are parameter-free and keep the STFT/iSTFT call signatures used by
``wesep.models.tse_bsrnn_spk``, so all pretrained tensors load unchanged.
"""
import torch
import torch.nn as nn


FFT_SIZE = 512
HOP_LENGTH = 128


def asymmetric_windows(n_fft=FFT_SIZE, hop=HOP_LENGTH):
    """Return (analysis, synthesis) windows of length n_fft (float64)."""
    if type(n_fft) is not int or type(hop) is not int or (n_fft, hop) != (FFT_SIZE, HOP_LENGTH):
        raise ValueError('The asymmetric prototype requires FFT 512 and hop 128')
    n, m = n_fft, hop
    rise = torch.hann_window(2 * (n - m), periodic=True, dtype=torch.float64)[: n - m].sqrt()
    product = torch.hann_window(2 * m, periodic=True, dtype=torch.float64)
    fall = product[m:].sqrt()
    analysis = torch.cat([rise, fall])
    synthesis = torch.zeros(n, dtype=torch.float64)
    tail = analysis[n - 2 * m:]
    synthesis[n - 2 * m:] = product / tail
    return analysis, synthesis


class AsymmetricSTFT(nn.Module):
    """Drop-in for wesep.modules.feature.speech.STFT with an asymmetric window."""

    is_asymmetric_prototype = True
    window_type = 'asymmetric_dual'
    # Set to True only by frontend_policy.configure_frontend, which records the
    # window in checkpoint metadata (Mia Lapiere); hand-installed modules stay
    # rejected by project checkpointing.
    project_registered = False

    def __init__(self, n_fft=FFT_SIZE, hop_length=HOP_LENGTH):
        super().__init__()
        self.n_fft, self.hop_length, self.win_length = n_fft, hop_length, n_fft
        self.active_length = n_fft  # nonzero analysis samples
        analysis, _ = asymmetric_windows(n_fft, hop_length)
        self.register_buffer('window', analysis.float(), persistent=False)

    def forward(self, y):
        if y.dim() not in (2, 3):
            raise ValueError('Only support 2D or 3D input')
        batch, samples, dims = y.shape[0], y.shape[-1], y.dim()
        if dims == 3:
            y = y.reshape(-1, samples)
        spec = torch.stft(y, self.n_fft, self.hop_length, self.n_fft,
                          window=self.window.to(y.device), center=True,
                          pad_mode='reflect', return_complex=True)
        if dims == 3:
            spec = spec.reshape(batch, -1, spec.shape[-2], spec.shape[-1])
        return spec.abs(), spec.angle(), spec.real, spec.imag, spec


class AsymmetricISTFT(nn.Module):
    """Drop-in for wesep.modules.feature.speech.iSTFT (complex input only)."""

    is_asymmetric_prototype = True
    window_type = 'asymmetric_dual'
    project_registered = False

    def __init__(self, n_fft=FFT_SIZE, hop_length=HOP_LENGTH):
        super().__init__()
        self.n_fft, self.hop_length, self.win_length = n_fft, hop_length, n_fft
        self.active_length = 2 * hop_length  # nonzero synthesis samples
        analysis, synthesis = asymmetric_windows(n_fft, hop_length)
        self.register_buffer('synthesis', synthesis.float(), persistent=False)
        self.register_buffer('product', (analysis * synthesis).float(), persistent=False)

    def forward(self, features, input_type='complex', length=None):
        if input_type != 'complex' or not torch.is_complex(features):
            raise ValueError('AsymmetricISTFT expects complex input')
        if features.dim() not in (3, 4):
            raise ValueError('Only support 3D or 4D input')
        dims, batch = features.dim(), features.shape[0]
        if dims == 4:
            nspk = features.shape[1]
            features = features.reshape(batch * nspk, features.shape[-2], -1)
        n, h = self.n_fft, self.hop_length
        frames = torch.fft.irfft(features.transpose(1, 2), n=n, dim=-1)  # (B, T, n)
        frames = frames * self.synthesis.to(frames.device)
        count = frames.shape[1]
        total = n + h * (count - 1)
        fold = lambda x, b: torch.nn.functional.fold(
            x.transpose(1, 2), output_size=(1, total), kernel_size=(1, n),
            stride=(1, h)).reshape(b, total)
        signal = fold(frames, frames.shape[0])
        envelope = fold(self.product.to(frames.device).expand(1, count, n), 1)
        # torch.stft(center=True) padded n//2 samples on each side.
        keep = h * (count - 1) if length is None else length
        signal = signal[:, n // 2:n // 2 + keep]
        envelope = envelope[:, n // 2:n // 2 + keep]
        signal = torch.where(envelope > 1e-3, signal / envelope.clamp_min(1e-3),
                             torch.zeros_like(signal))
        if dims == 4:
            signal = signal.reshape(batch, nspk, -1)
        return signal


def install_asymmetric_frontend(model, n_fft=FFT_SIZE, hop=HOP_LENGTH):
    """Swap the parameter-free transforms in place for whole-file experiments."""
    model = getattr(model, 'module', model)
    sep = model.sep_model
    if (sep.win, sep.stride) != (n_fft, hop):
        raise ValueError('FFT/hop must match the separator configuration')
    sep.stft = AsymmetricSTFT(n_fft, hop)
    sep.istft = AsymmetricISTFT(n_fft, hop)
    return model
