"""Matched clean-target versus cached teacher supervision in the native trainer."""
import argparse
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'vendor/wesep-real-tse'))
import numpy as np
import torch
import torch.distributed as dist
import yaml
from training_policy import install_training_policy
from validation_policy import install_validation_policy
from frontend_policy import install_frontend_policy,frontend_settings
from tiny_training_worker import same,steps


def seed_worker(worker_id):
    value=torch.initial_seed()%2**32
    random.seed(value);np.random.seed(value)


def tensor_hash(tensor):
    array=tensor.detach().cpu().contiguous().numpy()
    return hashlib.sha256(str((array.dtype.str,array.shape)).encode()+array.tobytes()).hexdigest()


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True)
    parser.add_argument('--stage',choices=['first','resume'],required=True)
    args=parser.parse_args();config=yaml.safe_load(Path(args.config).read_text())
    out=ROOT/config['exp_dir'];out.mkdir(parents=True,exist_ok=True)
    report=dict(stage=args.stage,completed=False,epochs=[],validation=[],resume_checks={},
                checkpoints=[],gradient_checks=0,frontend=None,
                protocol=config['pilot_protocol'],code_sha256={p:sha(ROOT/'scripts'/p) for p in [
                    'distillation_training_worker.py','frontend_policy.py','training_policy.py',
                    'validation_policy.py','train_with_frozen_encoder.py']})
    report['vendor_sha256']={p:sha(ROOT/'vendor/wesep-real-tse'/p) for p in [
        'wesep/bin/train.py','wesep/utils/executor.py','wesep/modules/feature/speech.py',
        'wesep/modules/separator/bsrnn.py','wesep/models/tse_bsrnn_spk.py']}
    cache=ROOT/config['distillation']['cache_dir']
    target_report=json.loads((cache/'targets.json').read_text())
    assert target_report['complete'] and target_report['teacher_updates']==0
    assert target_report['teacher_weights_unchanged'] and target_report['teacher_gradients_absent']
    assert target_report['teacher_checkpoint_sha256']==config['distillation']['teacher_checkpoint_sha256']
    cached={(r['epoch'],r['step']):r for r in target_report['rows']}
    report['teacher_targets_report_sha256']=sha(cache/'targets.json')
    report['distillation']=config['distillation']
    if args.stage=='first':
        expected=config['pilot_protocol']['initial_checkpoint_sha256']['avg_model.pt']
        if sha(ROOT/config['model_init']['tse_model'])!=expected:
            raise RuntimeError('Starting student checkpoint hash changed')
    trainer=importlib.import_module('wesep.bin.train')
    install_training_policy(trainer);install_frontend_policy(trainer);install_validation_policy(trainer)
    executor=importlib.import_module('wesep.utils.executor')
    old_seed=trainer.set_seed;old_parse=trainer.parse_loss
    old_train=trainer.Executor.train;old_cv=trainer.Executor.cv
    old_clip=executor.clip_gradients;old_save=trainer.save_checkpoint;old_load=trainer.load_checkpoint
    current={'phase':None,'batch':None,'epoch':None}
    torch.set_num_threads(4)

    def seed(value):
        old_seed(value)
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        torch.use_deterministic_algorithms(True)
    trainer.set_seed=seed

    trace_file=(out/(args.stage+'_batches.jsonl')).open('w')
    def loss_hook(module,inputs,output):
        values=output.detach().flatten().cpu().tolist()
        if len(values)!=2 or not all(math.isfinite(v) for v in values):
            raise RuntimeError('Expected two finite target losses per mixture')
        record=current['batch']
        record.update(losses=values,mean_loss=sum(values)/len(values),
                      scored_samples=inputs[0].shape[-1],
                      omitted_tail_samples=inputs[1].shape[-1]-inputs[0].shape[-1])
        if not record.get('encoder_input_sha256'):raise RuntimeError('Missing speaker-feature trace')
        trace_file.write(json.dumps(record,allow_nan=False)+'\n');trace_file.flush()
    class MixedLoss(torch.nn.Module):
        def __init__(self,clean_loss):
            super().__init__();self.clean_loss=clean_loss
        def forward(self,output,target):
            clean=self.clean_loss(output,target)
            if current['phase']=='train':
                teacher=current['teacher'].to(output.device)
                assert not teacher.requires_grad and teacher.grad_fn is None
                assert teacher.shape==output.shape
                # Keep the control's actual backward graph clean-target-only.
                alpha=config['distillation']['alpha']
                if alpha:
                    kd=self.clean_loss(output,teacher)
                    combined=clean+alpha*kd
                else:
                    with torch.no_grad():kd=self.clean_loss(output.detach(),teacher)
                    combined=clean
                current['batch'].update(clean_losses=clean.detach().flatten().cpu().tolist(),
                    teacher_losses=kd.detach().flatten().cpu().tolist(),alpha=alpha,
                    learning_rate=current['optimizer'].param_groups[0]['lr'])
                assert torch.allclose(combined.detach(),clean.detach()+alpha*kd.detach(),atol=1e-6,rtol=1e-6)
                return combined
            return clean
    def parse_loss(name):
        losses=old_parse(name)
        result=[]
        for loss in losses:
            loss.loss.reduction='none'
            mixed=MixedLoss(loss);mixed.register_forward_hook(loss_hook);result.append(mixed)
        return result
    trainer.parse_loss=parse_loss

    class TracedLoader:
        def __init__(self,loader):self.loader=loader
        def __iter__(self):
            for i,batch in enumerate(self.loader):
                current['batch']=dict(phase=current['phase'],epoch=current['epoch'],step=i+1,
                    key=batch['key'],tensor_sha256={k:tensor_hash(batch[k]) for k in ['wav_mix','wav_target','audio_aux']},
                    shapes={k:list(batch[k].shape) for k in ['wav_mix','wav_target','audio_aux']})
                if current['phase']=='train':
                    meta=cached[(current['epoch'],i+1)]
                    assert meta['key']==batch['key'] and meta['tensor_sha256']==current['batch']['tensor_sha256']
                    target_path=ROOT/meta['teacher_path'];assert sha(target_path)==meta['teacher_sha256']
                    with np.load(target_path,allow_pickle=False) as values:
                        current['teacher']=torch.from_numpy(values['prediction'].copy())
                    current['teacher_metadata']=meta
                    current['batch']['teacher_sha256']=meta['teacher_sha256']
                yield batch

    def encoder_hook(module,inputs):
        current['batch']['encoder_input_sha256']=tensor_hash(inputs[0])
        if current['phase']=='train':
            assert current['batch']['encoder_input_sha256']==current['teacher_metadata']['encoder_input_sha256']

    def prediction_hook(module,inputs,output):
        if current['phase']=='val' and current['epoch']==2:
            if isinstance(output,(tuple,list)):output=output[0]
            directory=out/'validation_outputs';directory.mkdir(exist_ok=True)
            path=directory/f"{current['batch']['step']:03d}.npz"
            np.savez_compressed(path,prediction=output.detach().cpu().numpy())
            current['batch'].update(output_path=str(path.relative_to(ROOT)),output_sha256=sha(path))

    def prepare(model):
        module=model.module
        report['frontend']=frontend_settings(module)
        if report['frontend']['analysis_window'] != config['model_args']['tse_model']['frontend']['analysis_window']:
            raise RuntimeError('Actual window does not match config')
        if not current.get('hook_installed'):
            module.spk_ft.encoder.register_forward_pre_hook(encoder_hook)
            module.register_forward_hook(prediction_hook)
            current['hook_installed']=True
            current['encoder_before']={k:v.detach().cpu().clone() for k,v in module.spk_ft.encoder.state_dict().items()}
            current['first_parameter']=next(n for n,p in module.named_parameters() if p.requires_grad)
            current['parameter_before']=dict(module.named_parameters())[current['first_parameter']].detach().cpu().clone()
            if args.stage=='first':
                original=torch.load(ROOT/config['model_init']['tse_model'],map_location='cpu',weights_only=True)['models'][0]
                report['strict_initial_state_equal']=same(module.state_dict(),original)
                if not report['strict_initial_state_equal']:raise RuntimeError('Initial model tensors differ from starting student checkpoint')
                del original
        return module

    def cv(self,dataloader,models,val_iter,criterion,*pos,**kw):
        val_iter=config['pilot_protocol']['validation_mixtures']
        module=prepare(models[0]);phase=current.get('requested_val_phase','val')
        current.update(phase=phase,epoch=kw['epoch'])
        # Fixed full-utterance validation: same worker/enrollment-dither RNG for
        # every checkpoint and both windows; restore training RNG afterwards.
        py=random.getstate();npstate=np.random.get_state()
        dataloader.generator=torch.Generator().manual_seed(1701)
        dataloader.worker_init_fn=seed_worker
        started=time.perf_counter()
        try:
            with torch.random.fork_rng(devices=[0]):
                seed(1701)
                result=old_cv(self,TracedLoader(dataloader),models,val_iter,criterion,*pos,**kw)
        finally:
            random.setstate(py);np.random.set_state(npstate)
        torch.cuda.synchronize()
        report['validation'].append(dict(phase=phase,epoch=kw['epoch'],mixtures=val_iter,
                loss=result[0],si_sdr_db=-result[0],seconds=time.perf_counter()-started))
        if not same(module.spk_ft.encoder.state_dict(),current['encoder_before']):raise RuntimeError('Encoder changed during validation')
        return result
    trainer.Executor.cv=cv

    # Capture the untouched validation loader/criteria at construction for a
    # zero-update measurement before the first optimizer step.
    original_dataloader=trainer.DataLoader
    loaders=[]
    def dataloader(*pos,**kw):
        kw['generator']=torch.Generator().manual_seed(42)
        kw['worker_init_fn']=seed_worker
        loader=original_dataloader(*pos,**kw);loaders.append(loader);return loader
    trainer.DataLoader=dataloader
    criteria=[]
    original_parse=trainer.parse_loss
    def capture_losses(name):
        value=original_parse(name);criteria.extend(value);return value
    trainer.parse_loss=capture_losses

    def train_epoch(self,dataloader,models,epoch_iter,*pos,**kw):
        module=prepare(models[0])
        if args.stage=='first' and not report['validation']:
            current['requested_val_phase']='baseline_val'
            cv(self,loaders[1],models,config['pilot_protocol']['validation_mixtures'],criteria,epoch=0,enable_amp=False,
               logger=kw['logger'],log_batch_interval=50,device=torch.device('cuda'))
            current.pop('requested_val_phase')
        epoch=kw['epoch'];seed(4200+epoch)
        dataloader.generator=torch.Generator().manual_seed(4200+epoch)
        dataloader.worker_init_fn=seed_worker
        current.update(phase='train',epoch=epoch)
        current['optimizer']=pos[0][0]
        torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();started=time.perf_counter()
        result=old_train(self,TracedLoader(dataloader),models,epoch_iter,*pos,**kw)
        torch.cuda.synchronize()
        if not same(module.spk_ft.encoder.state_dict(),current['encoder_before']):raise RuntimeError('Frozen encoder state changed during training')
        report['encoder_state_unchanged']=True
        report['epochs'].append(dict(epoch=epoch,updates=epoch_iter,loss=result[0],
            seconds=time.perf_counter()-started,peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2))
        return result
    trainer.Executor.train=train_epoch

    def clip(model,limit):
        norms=old_clip(model,limit)
        if not norms or not all(math.isfinite(v) for v in norms):raise RuntimeError('Invalid gradients')
        report['gradient_checks']+=1
        return norms
    executor.clip_gradients=clip

    class StopAfterFirstSave(Exception):pass
    def save(models,optimizers,schedulers,scaler,path):
        if shutil.disk_usage(out).free < 1024**3+300*1024**2:
            raise RuntimeError('Insufficient space for checkpoint plus 1 GiB reserve')
        old_save(models,optimizers,schedulers,scaler,path)
        state=torch.load(path,map_location='cpu',weights_only=True)
        state['project_distillation']=dict(config['distillation'],teacher_targets_report_sha256=sha(cache/'targets.json'))
        temp=Path(path).with_suffix('.tmp');torch.save(state,temp);os.replace(temp,path)
        if not all(torch.isfinite(v).all() for v in state['models'][0].values()):raise RuntimeError('Non-finite checkpoint')
        changed=not torch.equal(current['parameter_before'],state['models'][0][current['first_parameter']])
        if not changed:raise RuntimeError('Trainable separator parameter did not change')
        report['checkpoints'].append(dict(path=str(path),sha256=sha(path),bytes=Path(path).stat().st_size,
            optimizer_steps=steps(state['optimizers'][0]),frontend=state['project_frontend'],parameter_changed=True))
        if args.stage=='first':raise StopAfterFirstSave()
    trainer.save_checkpoint=save

    def load(models,optimizers,schedulers,scaler,path,*pos,**kw):
        state=torch.load(path,map_location='cpu',weights_only=True)
        assert state['project_distillation']==dict(config['distillation'],teacher_targets_report_sha256=sha(cache/'targets.json'))
        old_load(models,optimizers,schedulers,scaler,path,*pos,**kw)
        report['resume_checks']=dict(model_exact=same(models[0].module.state_dict(),state['models'][0]),
            optimizer_exact=same(optimizers[0].state_dict(),state['optimizers'][0]),
            scheduler_exact=same(schedulers[0].state_dict(),state['schedulers'][0]),
            scaler_exact=same(scaler.state_dict(),state['scaler']),frontend_exact=state['project_frontend']==[frontend_settings(models[0])],
            distillation_exact=True)
        report['restored_optimizer_steps']=steps(optimizers[0].state_dict())
        if not all(report['resume_checks'].values()):raise RuntimeError('Resume state differs')
    trainer.load_checkpoint=load

    started=time.perf_counter()
    try:
        trainer.train(config=args.config)
        if args.stage=='first':raise RuntimeError('Missing first-stage checkpoint stop')
        report['completed']=True
    except StopAfterFirstSave:
        report['completed']=True;report['deliberate_stop_after_first_epoch']=True
    finally:
        trace_file.close();report['elapsed_seconds']=time.perf_counter()-started
        report['trace_sha256']=sha(out/(args.stage+'_batches.jsonl'))
        (out/(args.stage+'_metrics.json')).write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        if dist.is_initialized():dist.destroy_process_group()


if __name__=='__main__':main()
