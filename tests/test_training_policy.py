"""Frozen encoder must survive parent train/eval transitions and optimization."""
from pathlib import Path
import sys
import unittest

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from training_policy import frozen_encoder_class


class ExampleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.spk_ft = nn.Module()
        self.spk_ft.encoder = nn.Sequential(nn.BatchNorm1d(4), nn.Linear(4, 4))
        self.separator = nn.Linear(4, 4)

    def forward(self, x):
        return self.separator(x * self.spk_ft.encoder(x))


class TrainingPolicyTests(unittest.TestCase):
    def test_training_changes_separator_but_preserves_complete_encoder_state(self):
        torch.manual_seed(7)
        model = frozen_encoder_class(ExampleModel)()
        before = {k:v.clone() for k,v in model.spk_ft.encoder.state_dict().items()}
        separator_before = model.separator.weight.detach().clone()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        for _ in range(3):
            model.eval()
            model.train()
            self.assertFalse(model.spk_ft.encoder.training)
            self.assertTrue(model.separator.training)
            optimizer.zero_grad()
            model(torch.randn(8, 4)).square().mean().backward()
            optimizer.step()
        self.assertTrue(all(torch.equal(v, model.spk_ft.encoder.state_dict()[k])
                            for k,v in before.items()))
        self.assertTrue(all(p.grad is None and not p.requires_grad
                            for p in model.spk_ft.encoder.parameters()))
        self.assertFalse(torch.equal(separator_before, model.separator.weight))

    def test_checkpoint_keys_remain_compatible_with_original_model(self):
        original = ExampleModel()
        fixed = frozen_encoder_class(ExampleModel)()
        fixed.load_state_dict(original.state_dict(), strict=True)
        original.load_state_dict(fixed.state_dict(), strict=True)
        fixed.eval()
        self.assertTrue(all(not m.training for m in fixed.modules()))


if __name__ == '__main__':
    unittest.main()
