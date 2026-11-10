"""Instrument the unchanged upstream trainer; stop after one saved epoch if asked."""
import argparse
import importlib
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'vendor/wesep-real-tse'))
import torch
import torch.distributed as dist
import yaml
from training_policy import install_training_policy


def same(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a.detach().cpu(), b.detach().cpu())
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def steps(optimizer):
    values = [int(x['step']) for x in optimizer['state'].values() if 'step' in x]
    return {'min': min(values), 'max': max(values), 'state_entries': len(values)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--stage', choices=['first', 'resume'], required=True)
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    out = Path(config['exp_dir'])
    out.mkdir(parents=True, exist_ok=True)
    report = {'stage': args.stage, 'losses': {'train': [], 'val': []},
              'epochs': [], 'checkpoints': [], 'resume_checks': {},
              'gradient_checks': 0, 'max_parameter_gradient_norm': 0,
              'backend': 'single-GPU NCCL/DDP, FP32, cuDNN benchmark off'}
    train = importlib.import_module('wesep.bin.train')
    install_training_policy(train)
    report['speaker_encoder_policy'] = 'frozen_parameters_and_eval_statistics'
    executor = importlib.import_module('wesep.utils.executor')
    original_seed = train.set_seed
    original_parse = train.parse_loss
    original_train = train.Executor.train
    original_cv = train.Executor.cv
    original_clip = executor.clip_gradients
    original_save = train.save_checkpoint
    original_load = train.load_checkpoint
    current = {'phase': 'train', 'parameter': None, 'before': None}

    def seed(value):
        original_seed(value)
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    train.set_seed = seed
    torch.set_num_threads(4)

    def loss_hook(module, inputs, output):
        value = float(output.detach().mean())
        if not math.isfinite(value):
            raise RuntimeError('Non-finite ' + current['phase'] + ' loss')
        report['losses'][current['phase']].append(value)

    def parse_loss(value):
        losses = original_parse(value)
        for loss in losses:
            loss.register_forward_hook(loss_hook)
        return losses
    train.parse_loss = parse_loss

    def clip(model, limit):
        norms = original_clip(model, limit)
        if not norms or not all(math.isfinite(x) for x in norms):
            raise RuntimeError('Missing or non-finite gradients')
        report['gradient_checks'] += 1
        report['max_parameter_gradient_norm'] = max(
            report['max_parameter_gradient_norm'], max(norms))
        return norms
    executor.clip_gradients = clip

    def train_epoch(self, dataloader, models, epoch_iter, *pos, **kw):
        current['phase'] = 'train'
        module = models[0].module
        if current['parameter'] is None:
            name, parameter = next((n, p) for n, p in module.named_parameters() if p.requires_grad)
            current['parameter'], current['before'] = name, parameter.detach().cpu().clone()
            report['representative_parameter'] = name
            report['trainable_parameters'] = sum(p.numel() for p in module.parameters() if p.requires_grad)
            report['frozen_parameters'] = sum(p.numel() for p in module.parameters() if not p.requires_grad)
            batch = next(iter(dataloader))
            report['collated_mix_shape'] = list(batch['wav_mix'].shape)
            report['collated_target_shape'] = list(batch['wav_target'].shape)
            current['encoder_before'] = {k:v.detach().cpu().clone()
                for k,v in module.spk_ft.encoder.state_dict().items()}
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        began = time.perf_counter()
        result = original_train(self, dataloader, models, epoch_iter, *pos, **kw)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - began
        if not same(module.spk_ft.encoder.state_dict(), current['encoder_before']):
            raise RuntimeError('Frozen encoder parameters or buffers changed')
        report['encoder_state_unchanged'] = True
        report['epochs'].append(dict(epoch=kw['epoch'], train_loss=result[0],
            updates=epoch_iter, seconds=elapsed, seconds_per_update=elapsed/epoch_iter,
            peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2,
            peak_reserved_mib=torch.cuda.max_memory_reserved()/1024**2))
        return result
    train.Executor.train = train_epoch

    def cv(self, *pos, **kw):
        current['phase'] = 'val'
        result = original_cv(self, *pos, **kw)
        report['epochs'][-1]['val_loss'] = result[0]
        return result
    train.Executor.cv = cv

    class StopAfterSave(Exception):
        pass

    def save(models, optimizers, schedulers, scaler, path):
        original_save(models, optimizers, schedulers, scaler, path)
        state = torch.load(path, map_location='cpu', weights_only=True)
        finite = all(bool(torch.isfinite(v).all()) for v in state['models'][0].values())
        if not finite:
            raise RuntimeError('Non-finite saved model')
        changed = not torch.equal(current['before'], state['models'][0][current['parameter']])
        if not changed:
            raise RuntimeError('Representative trainable parameter did not change')
        report['checkpoints'].append(dict(path=str(path), bytes=Path(path).stat().st_size,
            model_finite=finite, parameter_changed=True,
            optimizer_steps=steps(state['optimizers'][0]),
            scheduler=state['schedulers'][0], scaler=state['scaler']))
        if args.stage == 'first':
            raise StopAfterSave()
    train.save_checkpoint = save

    def load(models, optimizers, schedulers, scaler, path, *pos, **kw):
        original_load(models, optimizers, schedulers, scaler, path, *pos, **kw)
        state = torch.load(path, map_location='cpu', weights_only=True)
        checks = dict(model_exact=same(models[0].module.state_dict(), state['models'][0]),
            optimizer_exact=same(optimizers[0].state_dict(), state['optimizers'][0]),
            scheduler_exact=same(schedulers[0].state_dict(), state['schedulers'][0]),
            scaler_exact=same(scaler.state_dict(), state['scaler']))
        report['resume_checks'] = checks
        report['restored_optimizer_steps'] = steps(optimizers[0].state_dict())
        if not all(checks.values()):
            raise RuntimeError('Restored checkpoint state differs: ' + str(checks))
    train.load_checkpoint = load

    began = time.perf_counter()
    try:
        train.train(config=args.config)
        if args.stage == 'first':
            raise RuntimeError('Expected a deliberate stop after checkpoint 1')
        report['completed'] = True
    except StopAfterSave:
        report['completed'] = True
        report['deliberate_stop_after_checkpoint'] = True
    finally:
        report['elapsed_seconds'] = time.perf_counter() - began
        (out / (args.stage + '_metrics.json')).write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
