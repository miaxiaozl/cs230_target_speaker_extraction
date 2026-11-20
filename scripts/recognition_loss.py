"""Frozen Whisper encoder loss on aligned, three-second target-speaker estimates."""
from pathlib import Path

import torch
import torch.nn.functional as F
import whisper
from torch.nn.attention import SDPBackend, sdpa_kernel

from cache_distillation_training import sha

WEIGHT_SHA = '25a8566e1d0c1e2231d1c762132cd20e0f96a85d16145c3a00adf5d1ac670ead'
WEIGHT = 5.0


class RecognitionLoss(torch.nn.Module):
    def __init__(self, device):
        super().__init__()
        path = Path(__file__).resolve().parents[1] / 'pretrained/asr/whisper/base.en.pt'
        assert sha(path) == WEIGHT_SHA
        self.encoder = whisper.load_model(str(path), device=device).encoder.float().eval()
        self.encoder.requires_grad_(False)

    def features(self, audio):
        audio = audio.reshape(-1, audio.shape[-1])
        assert audio.shape[-1] == 48000
        # Per-example log-mels preserve Whisper's per-example dynamic range.
        # The CPU frontend keeps the reflection-pad backward deterministic on CUDA.
        mels = torch.stack([whisper.log_mel_spectrogram(whisper.pad_or_trim(x.cpu())) for x in audio])
        with sdpa_kernel(SDPBackend.MATH):
            features = self.encoder(mels.to(audio.device))
        return features[:, :audio.shape[-1] // 320]

    def forward(self, student, teacher):
        assert student.shape == teacher.shape
        with torch.no_grad():
            target_features = self.features(teacher)
        return (1 - F.cosine_similarity(self.features(student), target_features, dim=-1)).mean()
