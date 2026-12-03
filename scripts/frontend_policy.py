"""Independent active windows, unchanged FFT/bands, and guarded resume metadata."""
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
import os

import torch


class AlignedWaveformLoss(torch.nn.Module):
    """Native iSTFT omits a final partial hop; score only its available prefix."""
    def __init__(self, loss, hop=128):
        super().__init__()
        self.loss = loss
        self.hop = hop

    def forward(self, output, target):
        missing = target.shape[-1]-output.shape[-1]
        if output.shape[:-1] != target.shape[:-1] or not 0 <= missing < self.hop:
            raise ValueError(f'Unexpected waveform/target shape mismatch: {output.shape}, {target.shape}')
        return self.loss(output,target[..., :output.shape[-1]])


def frontend_settings(model):
    model = getattr(model, 'module', model)
    sep = model.sep_model
    prototype = [getattr(t, 'is_asymmetric_prototype', False) for t in (sep.stft, sep.istft)]
    if any(prototype):
        # Asymmetric dual windows are recorded only when installed through
        # configure_frontend (Mia Lapiere); hand-installed prototypes stay rejected.
        registered = all(getattr(t, 'project_registered', False) for t in (sep.stft, sep.istft))
        if not (all(prototype) and registered):
            raise ValueError('Project checkpoints do not support the asymmetric frontend prototype')
        return dict(version=1, fft_size=sep.stft.n_fft,
                    analysis_window=sep.stft.active_length,
                    synthesis_window=sep.istft.active_length,
                    hop_length=sep.stft.hop_length, window=sep.stft.window_type,
                    center=True, pad_mode='reflect')
    return dict(version=1, fft_size=sep.stft.n_fft,
                analysis_window=sep.stft.win_length,
                synthesis_window=sep.istft.win_length,
                hop_length=sep.stft.hop_length, window='periodic_hann',
                center=True, pad_mode='reflect')


def validate_scoring_frontend(model, kind, symmetric_window):
    """Verify the scorer is using the window recorded for this model."""
    settings = frontend_settings(model)
    if kind == 'asymmetric':
        expected = ('asymmetric_dual', 512, 256, 512, 128)
    else:
        expected = ('periodic_hann', symmetric_window, symmetric_window, 512, 128)
    actual = tuple(settings[field] for field in
                   ('window', 'analysis_window', 'synthesis_window', 'fft_size', 'hop_length'))
    if actual != expected:
        raise RuntimeError(f'Restored frontend differs from the scoring configuration: {settings}')
    return settings


def configure_frontend(model, settings=None):
    """Replace only parameter-free transforms; preserve all learned state keys."""
    from wesep.modules.feature.speech import STFT, iSTFT
    sep = model.sep_model
    if settings is None:
        return frontend_settings(model)
    settings = dict(settings)
    # Optional 'window': 'asymmetric_dual' selects the dual-window frontend
    # (scripts/asymmetric_frontend.py); omitted means symmetric periodic Hann.
    window = settings.pop('window', 'periodic_hann')
    expected_keys = {'fft_size', 'analysis_window', 'synthesis_window', 'hop_length'}
    if set(settings) != expected_keys:
        raise ValueError('frontend requires exactly ' + str(sorted(expected_keys)) + ' plus optional window')
    if any(type(v) is not int for v in settings.values()):
        raise ValueError('Frontend dimensions must be integer sample counts')
    n, a, s, h = (settings[k] for k in ['fft_size','analysis_window','synthesis_window','hop_length'])
    if (n,h) != (sep.win,sep.stride):
        raise ValueError('FFT/hop must match separator.win/stride; active windows are separate')
    cues = {k for k,v in model.spk_configs['features'].items() if v.get('enabled')}
    if cues != {'spkemb'}:
        raise ValueError('Independent windows are validated only for the speaker-embedding model')
    if window == 'asymmetric_dual':
        if (n, h, a, s) != (512, 128, 512, 256):
            raise ValueError('Validated asymmetric frontend is FFT512/hop128, analysis 512, synthesis 256')
        import sys
        here = str(Path(__file__).resolve().parent)
        if here not in sys.path:
            sys.path.insert(0, here)
        from asymmetric_frontend import AsymmetricSTFT, AsymmetricISTFT
        sep.stft, sep.istft = AsymmetricSTFT(n, h), AsymmetricISTFT(n, h)
        sep.stft.project_registered = sep.istft.project_registered = True
        return frontend_settings(model)
    if window != 'periodic_hann':
        raise ValueError('Unknown frontend window: ' + str(window))
    if n != 512 or h != 128 or a != s or a not in (512,384,256):
        raise ValueError('Validated frontend supports FFT512/hop128 and symmetric windows512/384/256')
    sep.stft = STFT(n,h,a)
    sep.istft = iSTFT(n,h,s)
    return frontend_settings(model)


@lru_cache(maxsize=None)
def independent_window_class(base_class):
    class IndependentWindowModel(base_class):
        def __init__(self, config):
            config = deepcopy(config)
            settings = config.pop('frontend',None)
            super().__init__(config)
            configure_frontend(self,settings)
    IndependentWindowModel.__name__ = 'IndependentWindow' + base_class.__name__
    return IndependentWindowModel


def validate_resume_frontend(models, state):
    current = [frontend_settings(m) for m in models]
    recorded = state.get('project_frontend')
    if recorded is None:
        if any(v['analysis_window']!=v['fft_size'] or v['synthesis_window']!=v['fft_size'] for v in current):
            raise ValueError('Cannot resume a shorter window from a legacy checkpoint without frontend metadata; use model_init for intentional warm-starting')
    elif recorded != current:
        raise ValueError(f'Checkpoint frontend mismatch: recorded={recorded}, requested={current}')


def save_project_checkpoint(models, optimizers, schedulers, scaler, path):
    """Native WeSep checkpoint fields plus explicit frontend metadata.

    Payload follows wesep/utils/checkpoint.py (upstream Apache-2.0); add the
    parameter-free settings so equal-shaped weights cannot silently resume
    under the wrong active window. Atomic replacement avoids partial files.
    """
    state = dict(models=[getattr(m,'module',m).state_dict() for m in models],
                 optimizers=[o.state_dict() for o in optimizers],
                 schedulers=[s.state_dict() if s else None for s in schedulers],
                 scaler=scaler.state_dict() if scaler else None,
                 project_frontend=[frontend_settings(m) for m in models])
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    torch.save(state,temp)
    os.replace(temp,path)


def install_frontend_policy(trainer):
    original_model = trainer.get_model
    original_load = trainer.load_checkpoint
    original_parse = trainer.parse_loss
    trainer.get_model = lambda name: independent_window_class(original_model(name))
    trainer.save_checkpoint = save_project_checkpoint
    trainer.parse_loss = lambda name: [AlignedWaveformLoss(loss) for loss in original_parse(name)]
    def load(models,optimizers,schedulers,scaler,path,*args,**kwargs):
        state = torch.load(path,map_location='cpu',weights_only=True)
        validate_resume_frontend(models,state)
        return original_load(models,optimizers,schedulers,scaler,path,*args,**kwargs)
    trainer.load_checkpoint = load


def load_project_extractor(model_dir):
    """File-inference loader that actually applies saved active-window settings.

    The native loader ignores the new optional config field. Calling it alone
    for a short-window trained model would silently use a 32 ms window.
    """
    import yaml
    import wesep
    directory = Path(model_dir)
    config = yaml.safe_load((directory/'config.yaml').read_text())
    extractor = wesep.load_model_local(str(directory))
    configure_frontend(extractor.model,config['model_args']['tse_model'].get('frontend'))
    state = torch.load(directory/'avg_model.pt',map_location='cpu',weights_only=True)
    validate_resume_frontend([extractor.model],state)
    return extractor
