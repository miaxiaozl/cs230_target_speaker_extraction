"""Guard silent frontend mismatch and invalid loss alignment."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from frontend_policy import AlignedWaveformLoss,frontend_settings,validate_resume_frontend


def model(window):
    return SimpleNamespace(sep_model=SimpleNamespace(
        stft=SimpleNamespace(n_fft=512,win_length=window,hop_length=128),
        istft=SimpleNamespace(n_fft=512,win_length=window,hop_length=128)))


class FrontendPolicyTests(unittest.TestCase):
    def test_equal_shapes_do_not_allow_cross_window_resume(self):
        recorded={'project_frontend':[frontend_settings(model(512))]}
        validate_resume_frontend([model(512)],recorded)
        with self.assertRaisesRegex(ValueError,'frontend mismatch'):
            validate_resume_frontend([model(256)],recorded)

    def test_legacy_resume_is_only_allowed_for_original_window(self):
        validate_resume_frontend([model(512)],{})
        with self.assertRaisesRegex(ValueError,'legacy checkpoint'):
            validate_resume_frontend([model(256)],{})

    def test_only_available_partial_hop_is_omitted(self):
        criterion=AlignedWaveformLoss(torch.nn.MSELoss())
        output=torch.ones(2,1,256,requires_grad=True)
        target=torch.cat([torch.ones(2,1,256),torch.zeros(2,1,77)],-1)
        loss=criterion(output,target)
        self.assertEqual(loss.item(),0)
        loss.backward();self.assertTrue(torch.isfinite(output.grad).all())
        for wrong in [torch.ones(2,1,384),torch.ones(2,1,255),torch.ones(1,1,256)]:
            with self.assertRaises(ValueError):criterion(output,wrong)


if __name__=='__main__':unittest.main()
