"""CPU integration check of fixed encoder state with a real pretrained model."""
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'vendor/wesep-real-tse'))
import torch
import yaml
import wesep
from training_policy import frozen_encoder_class


def main():
    torch.set_num_threads(4)
    checkpoint = ROOT / 'pretrained/spk_emb_causal_100'
    native = wesep.load_model_local(str(checkpoint)).model.cpu()
    config = yaml.safe_load((checkpoint / 'config.yaml').read_text())['model_args']['tse_model']
    config['speaker']['speaker_model']['speaker_encoder'].update(pretrained=None, freeze=True)
    model = frozen_encoder_class(type(native))(config)
    model.load_state_dict(native.state_dict(), strict=True)
    del native
    encoder = model.spk_ft.encoder
    before = {k:v.clone() for k,v in encoder.state_dict().items()}
    name, parameter = next((n,p) for n,p in model.named_parameters() if p.requires_grad)
    parameter_before = parameter.detach().clone()
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
    generator = torch.Generator().manual_seed(20261109)
    for _ in range(2):
        model.eval()
        model.train()
        assert model.training and model.sep_model.training and not encoder.training
        optimizer.zero_grad()
        mixture = torch.randn(2, 1, 16000, generator=generator) * 0.05
        enrollment = torch.randn(2, 1, 16000, generator=generator) * 0.05
        loss = model(mixture, [enrollment]).square().mean()
        assert torch.isfinite(loss)
        loss.backward()
        optimizer.step()
    same = all(torch.equal(v, encoder.state_dict()[k]) for k,v in before.items())
    changed = not torch.equal(parameter_before, parameter)
    checks = dict(encoder_parameters_and_buffers_unchanged=same,
        encoder_has_no_gradients=all(p.grad is None and not p.requires_grad for p in encoder.parameters()),
        separator_parameter_updated=changed,
        train_mode_keeps_encoder_eval=not encoder.training,
        strict_pretrained_state_load=True)
    report = dict(passed=all(checks.values()), checks=checks, device='cpu',
        torch=torch.__version__, optimizer_steps=2, seed=20261109,
        encoder_state_entries=len(before), representative_separator_parameter=name,
        scope='Synthetic-input configuration test, not a training-quality or CUDA-resume result.',
        code_sha256={name:hashlib.sha256((ROOT/'scripts'/name).read_bytes()).hexdigest()
                     for name in ['training_policy.py','check_training_policy.py']})
    out = ROOT / 'outputs/training_policy_check'
    out.mkdir(parents=True,exist_ok=True)
    (out/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)
    if not report['passed']:
        raise RuntimeError('Training policy integration check failed')


if __name__ == '__main__':
    main()
