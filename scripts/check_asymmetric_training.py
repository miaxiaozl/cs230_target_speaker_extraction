"""CPU integration check for the asymmetric frontend in training (Mia Lapiere).

Mirrors scripts/check_frontend_training.py for the dual window: strict
warm-start, one update with the encoder fixed, save/restore through the
project checkpoint format, wrong-window resume rejection in both directions,
and reload through load_project_extractor (the path the evaluators use).
"""
from copy import deepcopy
import gc
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'vendor/wesep-real-tse'), str(ROOT / 'scripts')]
import torch
import yaml
from wesep.models import get_model
from training_policy import frozen_encoder_class
from frontend_policy import (independent_window_class, save_project_checkpoint,
                             validate_resume_frontend, frontend_settings,
                             load_project_extractor)
from asymmetric_frontend import AsymmetricSTFT, AsymmetricISTFT

ASYM = dict(fft_size=512, analysis_window=512, synthesis_window=256,
            hop_length=128, window='asymmetric_dual')
SYM16 = dict(fft_size=512, analysis_window=256, synthesis_window=256, hop_length=128)


def same(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a.cpu(), b.cpu())
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def main():
    torch.set_num_threads(4)
    full = yaml.safe_load((ROOT / 'pretrained/spk_emb_causal_100/config.yaml').read_text())
    config = deepcopy(full['model_args']['tse_model'])
    config['speaker']['speaker_model']['speaker_encoder'].update(pretrained=None, freeze=True)
    native = torch.load(ROOT / 'pretrained/spk_emb_causal_100/avg_model.pt',
                        map_location='cpu', weights_only=True)['models'][0]
    cls = independent_window_class(frozen_encoder_class(get_model('TSE_BSRNN_SPK')))
    out = ROOT / 'outputs/asymmetric_training_check'
    out.mkdir(parents=True, exist_ok=True)
    checks = {}
    g = torch.Generator().manual_seed(41)
    mix = torch.randn(2, 1, 4096, generator=g) * 0.05
    enroll = torch.randn(2, 1, 16000, generator=g) * 0.05

    cfg = deepcopy(config)
    cfg['frontend'] = dict(ASYM)
    model = cls(cfg)
    model.load_state_dict(native, strict=True)
    checks['strict_warm_start'] = same(model.state_dict(), native)
    checks['modules_are_asymmetric'] = (isinstance(model.sep_model.stft, AsymmetricSTFT)
                                        and isinstance(model.sep_model.istft, AsymmetricISTFT))
    checks['metadata'] = frontend_settings(model) == dict(
        version=1, fft_size=512, analysis_window=512, synthesis_window=256,
        hop_length=128, window='asymmetric_dual', center=True, pad_mode='reflect')
    checks['no_new_state_keys'] = set(model.state_dict()) == set(native)

    encoder = {k: v.clone() for k, v in model.spk_ft.encoder.state_dict().items()}
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.9)
    model.train()
    checks['encoder_stays_eval'] = not model.spk_ft.encoder.training
    optimizer.zero_grad()
    output = model(mix, [enroll])
    checks['output_shape'] = list(output.shape) == [2, 1, 4096]
    loss = (output - mix).square().mean()
    loss.backward()
    checks['finite_gradients'] = bool(torch.isfinite(loss)) and all(
        torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    optimizer.step()
    scheduler.step()
    checks['encoder_unchanged'] = same(encoder, model.spk_ft.encoder.state_dict())
    checks['separator_changed'] = not same(model.state_dict(), native)

    path = out / 'asym.pt'
    save_project_checkpoint([model], [optimizer], [scheduler], None, path)
    state = torch.load(path, map_location='cpu', weights_only=True)
    validate_resume_frontend([model], state)
    checks['recorded_frontend_is_asymmetric'] = state['project_frontend'][0]['window'] == 'asymmetric_dual'
    restored = cls(cfg)
    restored.load_state_dict(state['models'][0], strict=True)
    checks['model_restore'] = same(restored.state_dict(), model.state_dict())

    sym_cfg = deepcopy(config)
    sym_cfg['frontend'] = dict(SYM16)
    sym = cls(sym_cfg)
    try:
        validate_resume_frontend([sym], state)
        checks['asym_checkpoint_rejected_by_sym16_model'] = False
    except ValueError:
        checks['asym_checkpoint_rejected_by_sym16_model'] = True
    sym_state = dict(state, project_frontend=[frontend_settings(sym)])
    try:
        validate_resume_frontend([restored], sym_state)
        checks['sym16_checkpoint_rejected_by_asym_model'] = False
    except ValueError:
        checks['sym16_checkpoint_rejected_by_asym_model'] = True

    # Evaluator path: a model directory with config.yaml + avg_model.pt.
    model_dir = out / 'model_dir'
    model_dir.mkdir(exist_ok=True)
    saved = deepcopy(full)
    saved['model_args']['tse_model']['frontend'] = dict(ASYM)
    (model_dir / 'config.yaml').write_text(yaml.safe_dump(saved))
    shutil.copy(path, model_dir / 'avg_model.pt')
    extractor = load_project_extractor(model_dir)
    checks['evaluator_reload_frontend'] = frontend_settings(extractor.model) == frontend_settings(model)
    model.eval()
    with torch.no_grad():
        # Same RNG state for both: enrollment fbank dither is random.
        torch.manual_seed(0)
        a = model(mix, [enroll])
        torch.manual_seed(0)
        b = extractor.model.eval()(mix, [enroll])
    checks['evaluator_reload_same_output'] = torch.equal(a, b)

    del model, restored, sym, extractor, optimizer, scheduler, state
    gc.collect()
    shutil.rmtree(out / 'model_dir')
    path.unlink()
    report = dict(passed=all(checks.values()), checks=checks, torch=torch.__version__,
                  device='cpu', scope='One synthetic update; serialization and reload, not a quality result')
    (out / 'results.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    if not report['passed']:
        raise RuntimeError('Asymmetric training check failed')


if __name__ == '__main__':
    main()
