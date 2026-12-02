"""Stateful block streaming for the pretrained causal TSE_BSRNN_SPK baseline.

Author: Mia Lapiere (November 7, 2026).

This reuses the unchanged vendored modules and weights. It changes only how the
computation is scheduled: audio arrives in chunks, STFT frames are formed as
soon as their samples exist, the time-direction LSTM state is carried between
calls, and output is released by overlap-add once no later frame can change it.

Original window settings are kept (512-sample Hann window, 128-sample hop at
16 kHz). With these settings each 128-sample output block becomes final when the
input reaches 384 samples (24 ms) past that block's last sample. Counting the
block's own 8 ms of buffering, its first sample waits 511 samples.

Online-path differences from upstream whole-file inference:
- No whole-file peak normalization. Raw model output is emitted.
- The speaker embedding is computed once per enrollment and reused, so the
  enrollment fbank dither is drawn once rather than on every call.
- The STFT's start-of-signal reflect padding needs the first 257 input samples;
  the end-of-signal reflect padding is applied only when ``flush()`` is called.

Only the configuration used by the released ``spk_emb_causal_100`` checkpoint is
supported (causal separator, speaker-embedding cue with multiply fusion).
Buffers currently use CPU float32 tensors; move the model and embedding to CPU.
"""
import torch


class StreamingTSE:
    """Push mixture audio in chunks of any size; receive final output samples."""

    def __init__(self, model, enroll_embedding):
        """
        model: TSE_BSRNN_SPK in eval mode (e.g. ``Extractor.model``).
        enroll_embedding: (1, E) speaker embedding from
            ``model.spk_ft.spkemb.compute(enrollment)``.
        """
        features = model.spk_configs["features"]
        enabled = {name for name, cfg in features.items() if cfg.get("enabled")}
        if enabled != {"spkemb"}:
            raise ValueError(f"Unsupported speaker cues for streaming: {enabled}")
        sep = model.sep_model
        if (getattr(sep.stft, "is_asymmetric_prototype", False)
                or getattr(getattr(sep, "istft", None), "is_asymmetric_prototype", False)):
            raise ValueError("StreamingTSE does not support the asymmetric frontend prototype")
        if any(block.band_rnn.bidirectional for block in sep.separator.separation):
            raise ValueError("Time-direction RNN is bidirectional; not causal")
        if model.training:
            raise ValueError("Put the model in eval mode before streaming")

        self.model = model
        self.sep = sep
        self.win = sep.stft.win_length
        self.hop = sep.stft.hop_length
        if sep.stft.n_fft != self.win or self.win % self.hop:
            raise ValueError("Expected n_fft == win and win divisible by hop")
        self.pad = self.win // 2
        self.window = torch.hann_window(self.win)
        self.window_sq = self.window ** 2
        # (1, nband, feat, 1) multiplier, identical for every frame.
        self.emb = enroll_embedding.reshape(1, 1, -1, 1)
        self.reset()

    def reset(self):
        """Start a new stream with the same enrollment."""
        self.states = [None] * len(self.sep.separator.separation)
        self.raw = torch.zeros(0)        # input samples not yet start-padded
        self.started = False             # start reflect pad applied?
        self.tail = torch.zeros(0)       # last few input samples, for end pad
        self.frames_in = torch.zeros(0)  # padded samples awaiting framing
        self.ola = torch.zeros(self.win)
        self.env = torch.zeros(self.win)
        self.n_input = 0
        self.n_frames = 0
        self.n_padded_released = 0       # padded positions finalized so far
        self.n_output = 0
        self.finished = False

    # ----------------------------------------------------------------- input
    def push(self, chunk):
        """Add mixture samples (1-D tensor). Returns newly final output samples."""
        if self.finished:
            raise RuntimeError("Stream already flushed; call reset()")
        chunk = torch.as_tensor(chunk, dtype=torch.float32).reshape(-1)
        self.n_input += chunk.numel()
        self.tail = torch.cat([self.tail, chunk])[-(self.pad + 1):]
        if not self.started:
            self.raw = torch.cat([self.raw, chunk])
            if self.raw.numel() <= self.pad:
                return torch.zeros(0)
            # torch.stft(center=True) reflect pad: x[pad], ..., x[1], x[0], ...
            head = self.raw[1:self.pad + 1].flip(0)
            chunk = torch.cat([head, self.raw])
            self.raw = torch.zeros(0)
            self.started = True
        self.frames_in = torch.cat([self.frames_in, chunk])
        return self._run_ready_frames()

    def flush(self):
        """End the stream: apply end reflect padding and release the rest."""
        if self.finished:
            return torch.zeros(0)
        if self.n_input <= self.pad:
            raise ValueError("Stream shorter than reflect padding requires")
        out = [self._run_ready_frames()]
        end = self.tail[-(self.pad + 1):-1].flip(0)
        self.frames_in = torch.cat([self.frames_in, end])
        out.append(self._run_ready_frames())
        # torch.istft(center=True) keeps hop * (frames - 1) samples.
        total = self.hop * (self.n_frames - 1)
        remaining = total - self.n_output
        if remaining > 0:
            out.append(self._release(remaining))
        self.finished = True
        return torch.cat(out)

    # --------------------------------------------------------------- compute
    def _run_ready_frames(self):
        count = 0
        if self.frames_in.numel() >= self.win:
            count = (self.frames_in.numel() - self.win) // self.hop + 1
        if count == 0:
            return torch.zeros(0)
        frames = self.frames_in.unfold(0, self.win, self.hop)[:count]
        self.frames_in = self.frames_in[count * self.hop:]
        spec = torch.fft.rfft(frames * self.window, dim=-1).T.unsqueeze(0)
        est = self._model_frames(spec)  # (F, count) complex
        time_frames = torch.fft.irfft(est.T, n=self.win, dim=-1) * self.window
        out = []
        for frame in time_frames:
            self.ola += frame
            self.env += self.window_sq
            self.n_frames += 1
            out.append(self._release(self.hop))
        return torch.cat(out)

    def _release(self, n):
        """Shift out n finalized padded positions; return kept original ones."""
        values = self.ola[:n] / self.env[:n].clamp_min(1e-11)
        self.ola = torch.cat([self.ola[n:], torch.zeros(n)])
        self.env = torch.cat([self.env[n:], torch.zeros(n)])
        start = self.n_padded_released
        self.n_padded_released += n
        # Drop the start padding region (first `pad` padded positions).
        kept = values[max(self.pad - start, 0):]
        self.n_output += kept.numel()
        return kept

    @torch.no_grad()
    def _model_frames(self, spec):
        """spec: (1, F, T) complex mixture frames -> (F, T) complex estimate."""
        sep = self.sep
        spec_ri = torch.stack([spec.real, spec.imag], 1)
        subband_spec = sep.band_split(spec_ri)
        subband_mix_spec = sep.band_split(spec)
        feature = sep.subband_norm(subband_spec)                 # (1, nb, N, T)
        feature = self.model.spk_ft.spkemb.post(feature, self.emb)
        feature = self._separator(feature)
        est_ri = sep.band_masker(feature, subband_mix_spec)      # (1,2,S,F,T)
        return torch.complex(est_ri[0, 0, 0], est_ri[0, 1, 0])

    def _separator(self, x):
        separator = self.sep.separator
        B, nband, feat, T = x.shape
        x = x.reshape(B, nband * feat, T)
        for i, block in enumerate(separator.separation):
            band_in = x.reshape(B * block.nband, block.feature_dim, T)
            band_out, self.states[i] = _res_rnn_step(block.band_rnn, band_in,
                                                     self.states[i])
            band_out = band_out.reshape(B, block.nband, -1, T)
            band_out = band_out.permute(0, 3, 2, 1).reshape(B * T, -1,
                                                           block.nband)
            out = block.band_comm(band_out)
            x = out.reshape(B, T, -1, block.nband).permute(0, 3, 2, 1)
            x = x.reshape(B, nband * feat, T)
        return x.reshape(B, nband, feat, T)


def _res_rnn_step(res_rnn, x, state):
    """ResRNN.forward with an explicit LSTM state. x: (batch, dim, T)."""
    seq = res_rnn.norm(x).transpose(1, 2).contiguous()
    rnn_out, state = res_rnn.rnn(seq, state)
    proj = res_rnn.proj(rnn_out.reshape(-1, rnn_out.shape[2]))
    proj = proj.view(x.shape[0], x.shape[2], x.shape[1])
    return x + proj.transpose(1, 2), state
