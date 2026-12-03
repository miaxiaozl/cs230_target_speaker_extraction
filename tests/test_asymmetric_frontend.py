"""Regression checks for the offline prototype without external assets."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from asymmetric_frontend import AsymmetricISTFT, AsymmetricSTFT, install_asymmetric_frontend
from check_asymmetric_frontend import RECONSTRUCTION_ATOL, validate_report, windows_check
from frontend_policy import (
    frontend_settings, save_project_checkpoint, validate_resume_frontend, validate_scoring_frontend,
)
from streaming_tse import StreamingTSE


class AsymmetricFrontendTests(unittest.TestCase):
    def test_batched_reconstruction_and_gradients(self):
        generator = torch.Generator().manual_seed(0)
        signal = torch.randn(2, 3, 1101, generator=generator, requires_grad=True)
        reconstructed = AsymmetricISTFT()(AsymmetricSTFT()(signal)[-1])

        self.assertEqual(reconstructed.shape, (2, 3, 1024))
        torch.testing.assert_close(reconstructed[..., :3], torch.zeros_like(signal[..., :3]))
        torch.testing.assert_close(
            reconstructed[..., 128:], signal[..., 128:1024], rtol=0, atol=RECONSTRUCTION_ATOL,
        )
        reconstructed.square().mean().backward()
        self.assertTrue(torch.isfinite(signal.grad).all())

    def test_rejects_unsupported_settings(self):
        for transform in (AsymmetricSTFT, AsymmetricISTFT):
            for n_fft, hop in ((512, 256), (512, 64), (512, 0), (384, 128)):
                with self.subTest(transform=transform.__name__, n_fft=n_fft, hop=hop):
                    with self.assertRaisesRegex(ValueError, 'requires FFT 512 and hop 128'):
                        transform(n_fft, hop)

    def test_streaming_and_checkpoints_reject_the_prototype(self):
        symmetric = SimpleNamespace(n_fft=512, hop_length=128, win_length=512)
        model = SimpleNamespace(
            spk_configs={'features': {'spkemb': {'enabled': True}}},
            training=False,
            state_dict=dict,
            sep_model=SimpleNamespace(win=512, stride=128, stft=symmetric, istft=symmetric),
        )
        recorded = {'project_frontend': [frontend_settings(model)]}
        install_asymmetric_frontend(model)

        with self.assertRaisesRegex(ValueError, 'StreamingTSE does not support the asymmetric'):
            StreamingTSE(model, torch.zeros(1, 1))
        with self.assertRaisesRegex(ValueError, 'Project checkpoints do not support the asymmetric'):
            frontend_settings(model)
        with self.assertRaisesRegex(ValueError, 'Project checkpoints do not support the asymmetric'):
            validate_resume_frontend([model], recorded)
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'prototype.pt'
            with self.assertRaisesRegex(ValueError, 'Project checkpoints do not support the asymmetric'):
                save_project_checkpoint([model], [], [], None, path)
            self.assertFalse(path.exists())

    def test_scoring_requires_the_checkpoint_window_type(self):
        symmetric = SimpleNamespace(n_fft=512, hop_length=128, win_length=256)
        model = SimpleNamespace(sep_model=SimpleNamespace(
            win=512, stride=128, stft=symmetric, istft=symmetric,
        ))
        validate_scoring_frontend(model, 'symmetric', 256)
        with self.assertRaisesRegex(RuntimeError, 'Restored frontend differs'):
            validate_scoring_frontend(model, 'asymmetric', 256)

        install_asymmetric_frontend(model)
        model.sep_model.stft.project_registered = True
        model.sep_model.istft.project_registered = True
        settings = validate_scoring_frontend(model, 'asymmetric', 512)
        self.assertEqual((settings['window'], settings['analysis_window'], settings['synthesis_window']),
                         ('asymmetric_dual', 512, 256))
        with self.assertRaisesRegex(RuntimeError, 'Restored frontend differs'):
            validate_scoring_frontend(model, 'symmetric', 256)

    def test_report_rejects_failed_reconstruction_and_excess_lookahead(self):
        reconstruction = {'output': 1024, 'expected': 1024, 'max_abs_error_after_first_hop': 0.0}
        lookahead = {'earliest_change_before_perturbation_samples': 255}
        report = {
            'windows': windows_check(),
            'reconstruction': {'noise': reconstruction},
            'future_dependence': {'asym': lookahead},
        }
        validate_report(report)

        reconstruction['max_abs_error_after_first_hop'] = 1.0
        with self.assertRaisesRegex(RuntimeError, 'reconstruction error'):
            validate_report(report)
        reconstruction['max_abs_error_after_first_hop'] = 0.0
        lookahead['earliest_change_before_perturbation_samples'] = 256
        with self.assertRaisesRegex(RuntimeError, 'exceeds the 255-sample bound'):
            validate_report(report)


if __name__ == '__main__':
    unittest.main()
