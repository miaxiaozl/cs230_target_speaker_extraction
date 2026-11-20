"""Matched continuation from the two saved step-512 Adam states. Run from repo root."""
import argparse
import json
import os
from pathlib import Path
import random
import sys

import numpy as np
import torch
import yaml

from cache_distillation_training import inputs, seed, sha
from frontend_policy import frontend_settings, independent_window_class, validate_resume_frontend
from tiny_training_worker import same, steps
from training_policy import frozen_encoder_class

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'outputs/heads_extended'
ORIG = {'clean':'mask_heads_continuation','distilled':'mask_heads_distilled'}


def fresh_cache(start, count, out):
    config = yaml.safe_load((ROOT/'configs/mask_heads_distilled/first.yaml').read_text())
    old = set()
    for arm in ORIG.values():
        for stage in ('first','resume'):
            for line in (ROOT/'runs'/arm/f'{stage}_batches.jsonl').read_text().splitlines():
                row = json.loads(line)
                if row['phase']=='train':
                    old.update(row['key'])
    if start == 2048:
        for arm in ORIG:
            for end in (1024, 2048):
                trace = ROOT/'runs/heads_extended'/arm/str(end)/'training.jsonl'
                old.update(json.loads(line)['key'] for line in trace.read_text().splitlines())
    pool = [line for line in (ROOT/config['train_data']).read_text().splitlines() if json.loads(line)['key'] not in old]
    selected = random.Random(20261118 if start == 512 else 20261119).sample(pool,count)
    lists = {}
    for i in range(count // 256):
        epoch = start // 256 + i + 1
        path = out/f'epoch_{epoch}.list'
        path.write_text('\n'.join(selected[i*256:(i+1)*256])+'\n')
        lists[epoch] = path
    inputs(config,out,256,fresh_lists=lists)


def train(arm, begin, end, start, count, out):
    sys.path.insert(0,str(ROOT/'vendor/wesep-real-tse'))
    import auraloss
    from wesep.models import get_model
    from wesep.utils.funcs import clip_gradients
    parent_arm = 'distilled' if arm == 'distilled_010' else arm
    recognition = arm == 'recognition'
    if recognition:
        from recognition_loss import RecognitionLoss, WEIGHT, WEIGHT_SHA
        assert (begin,end) == (2048,3072)
        parent_arm = 'clean'
    base = ROOT/'runs'/ORIG[parent_arm]
    directory = ROOT/'runs'/out.name/arm
    directory.mkdir(parents=True,exist_ok=True)
    config = yaml.safe_load((base/'config.yaml').read_text())
    alpha = config['distillation']['alpha']
    assert alpha == (0 if parent_arm=='clean' else .25)
    if arm == 'distilled_010':
        alpha = 0.10
        config['distillation']['alpha'] = alpha
    if recognition:
        feature_loss = RecognitionLoss('cuda')
        config['recognition_distillation'] = dict(asr='whisper-base.en', asr_sha256=WEIGHT_SHA,
            feature='final encoder layer, cosine distance on 150 unpadded frames', weight=WEIGHT)
    source = base/'models/checkpoint_2.pt' if begin==512 else directory/f'{begin}/avg_model.pt'
    if begin == start == 2048:
        source = ROOT/'runs/heads_extended'/parent_arm/'2048/avg_model.pt'
        parent_report = json.loads((OUT/f'{parent_arm}_2048/results.json').read_text())
        assert sha(source) == parent_report['settings']['checkpoint']['avg_model.pt']
    if begin==512:
        assert sha(source)==json.loads((base/'resume_metrics.json').read_text())['checkpoints'][0]['sha256']
    saved = torch.load(source,map_location='cpu',weights_only=True)
    cls = independent_window_class(frozen_encoder_class(get_model(config['model']['tse_model'])))
    model = cls(config['model_args']['tse_model']).cuda().train()
    model.load_state_dict(saved['models'][0],strict=True)
    validate_resume_frontend([model],saved)
    model.requires_grad_(False)
    model.sep_model.band_masker.mask.requires_grad_(True)
    params = list(model.parameters())
    opt = torch.optim.Adam(params,**config['optimizer_args']['tse_model'])
    opt.load_state_dict(saved['optimizers'][0])
    assert same(opt.state_dict(),saved['optimizers'][0]) and steps(opt.state_dict())['min']==steps(opt.state_dict())['max']==begin
    for param in params:
        assert bool(opt.state.get(param))==param.requires_grad
    assert sum(p.numel() for p in params if p.requires_grad)==11054084
    for group in opt.param_groups:
        group['lr']=5e-6
    loss_fn = auraloss.time.SISDRLoss(reduction='none').cuda()
    records = json.loads((out/'targets.json').read_text())
    assert records['complete'] and len(records['rows'])==count
    assert records['teacher_checkpoint_sha256']==config['distillation']['teacher_checkpoint_sha256']
    assert len({r['key'][0] for r in records['rows']})==count
    output = directory/str(end)
    output.mkdir(exist_ok=True)
    trace = output/'training.jsonl'
    with trace.open('w') as log:
        for step in range(begin+1,end+1):
            row = records['rows'][step-start-1]
            assert (row['epoch']-1)*256+row['step']==step
            path = ROOT/row['path']
            assert sha(path)==row['sha256']
            with np.load(path) as arr:
                mix,target,enroll,features = [torch.from_numpy(arr[k]).cuda() for k in ('mix','target','enrollment','features')]
            # Replay the identical dithered enrollment features used by the frozen teacher.
            hook = model.spk_ft.encoder.register_forward_pre_hook(lambda _m,_args: (features,))
            seed(20261118+step)
            estimate = model(mix,[enroll])
            hook.remove()
            if isinstance(estimate,(tuple,list)): estimate=estimate[0]
            loss = loss_fn(estimate,target).mean()
            extra = {}
            if alpha or recognition:
                tpath=ROOT/row['teacher_path']
                assert sha(tpath)==row['teacher_sha256']
                with np.load(tpath) as arr: teacher=torch.from_numpy(arr['prediction']).cuda()
                if recognition:
                    auxiliary = feature_loss(estimate, teacher)
                    if step == begin + 1:
                        gradients = [torch.autograd.grad(term, estimate, retain_graph=True)[0].norm().item()
                                     for term in (loss, WEIGHT * auxiliary)]
                        assert all(np.isfinite(v) and v > 0 for v in gradients)
                        extra['waveform_gradient_norms_clean_and_weighted_asr'] = gradients
                    extra.update(clean_loss=loss.item(), asr_loss=auxiliary.item())
                    loss = loss + WEIGHT * auxiliary
                else:
                    loss = loss + alpha*loss_fn(estimate,teacher).mean()
            opt.zero_grad()
            loss.backward()
            norms=clip_gradients(model,5.)
            assert torch.isfinite(loss) and norms and np.isfinite(norms).all()
            opt.step()
            log.write(json.dumps(dict(step=step,key=row['key'][0],input_sha256=row['sha256'],lr=5e-6,loss=loss.item(),**extra))+'\n')
            if step%64==0: log.flush(); print(arm,step,flush=True)
    assert steps(opt.state_dict())['min']==steps(opt.state_dict())['max']==end
    state=model.state_dict()
    changed=[k for k,v in state.items() if not torch.equal(v.cpu(),saved['models'][0][k])]
    assert changed and all(k.startswith('sep_model.band_masker.mask.') for k in changed)
    result=dict(models=[state],optimizers=[opt.state_dict()],project_frontend=[frontend_settings(model)],
                continuation_lr=5e-6,parent_sha256=sha(source),updates=end,alpha=alpha)
    if recognition:
        assert all(p.grad is None and not p.requires_grad for p in feature_loss.parameters())
        result['recognition_distillation'] = config['recognition_distillation']
    tmp=output/'tmp.pt'
    torch.save(result,tmp); tmp.replace(output/'avg_model.pt')
    (output/'config.yaml').write_text(yaml.safe_dump(config, sort_keys=False) if arm == 'distilled_010' or recognition else (base/'config.yaml').read_text())


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['inputs','clean','distilled','distilled_010','recognition'])
    parser.add_argument('--begin',type=int,choices=[512,1024,2048,3072])
    parser.add_argument('--end',type=int,choices=[1024,2048,3072,4096])
    args=parser.parse_args()
    os.chdir(ROOT)
    start, count, out = (2048, 2048, ROOT/'outputs/heads_4096') if (args.begin or 512) >= 2048 else (512, 1536, OUT)
    out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(4)
    if args.stage=='inputs': fresh_cache(start, count, out)
    else:
        assert (args.begin,args.end) in [(512,1024),(1024,2048),(2048,3072),(3072,4096)]
        assert args.stage != 'distilled_010' or start == 2048
        train(args.stage,args.begin,args.end,start,count,out)
