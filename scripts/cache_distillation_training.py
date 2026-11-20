"""Cache exact training crops/features, then frozen legacy-teacher predictions."""
import argparse
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import sys
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
ROOT=Path(__file__).resolve().parents[1]


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tensor_hash(tensor):
    a=tensor.detach().cpu().contiguous().numpy()
    return hashlib.sha256(str((a.dtype.str,a.shape)).encode()+a.tobytes()).hexdigest()


def seed_worker(_):
    import numpy as np
    import torch
    value=torch.initial_seed()%2**32;random.seed(value);np.random.seed(value)


def seed(value):
    import numpy as np
    import torch
    random.seed(value);np.random.seed(value);torch.manual_seed(value);torch.cuda.manual_seed_all(value)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True)


def inputs(config,out,limit, fresh_lists=None):
    import numpy as np
    import torch
    import yaml
    sys.path.insert(0,str(ROOT/'vendor/wesep-real-tse'))
    from torch.utils.data import DataLoader
    from wesep.dataset.dataset import Dataset
    from wesep.dataset.collate import BASE_COLLECT_KEYS,build_collect_keys,tse_collate_fn
    from frontend_policy import load_project_extractor
    manifest_path=ROOT/'data/librimix_subset5000/manifest.json'
    manifest=json.loads(manifest_path.read_text())
    for item in manifest['splits']['train']['data_files']+manifest['splits']['train']['enrollment_files']:
        assert sha(ROOT/item['path'])==item['sha256'],item['path']
    keys={split:{json.loads(line)['key'] for line in (ROOT/f'data/librimix_subset5000/{split}/samples.jsonl').read_text().splitlines()}
          for split in ['train','dev','test']}
    assert not keys['train']&(keys['dev']|keys['test'])
    source=ROOT/'runs/matched_windows_20261109/short16'
    assert sha(source/'avg_model.pt')==config['pilot_protocol']['initial_checkpoint_sha256']['avg_model.pt']
    previous=[]
    for name in ['first_batches.jsonl','resume_batches.jsonl']:
        previous.extend(json.loads(l) for l in (source/name).read_text().splitlines())
    previous={(r['epoch'],r['step']):r for r in previous if r['phase']=='train'}
    extractor=load_project_extractor(source);core=extractor.model.cuda().train()
    core.spk_ft.encoder.eval();core.requires_grad_(False)
    before={k:v.detach().cpu().clone() for k,v in core.state_dict().items()}
    captured={}
    hook=core.spk_ft.encoder.register_forward_pre_hook(lambda _m,inputs:captured.update(features=inputs[0].detach().clone()))
    collect=build_collect_keys(yaml.safe_load((ROOT/config['train_cues']).read_text()),config['dataset_args'],BASE_COLLECT_KEYS)
    records=[]
    for epoch in (fresh_lists or [1,2]):
        train_list = fresh_lists[epoch] if fresh_lists else ROOT/config['train_data']
        dataset=Dataset('raw',str(train_list),config['dataset_args'],state='train',repeat_dataset=not fresh_lists,cues_yaml=str(ROOT/config['train_cues']))
        dataset.set_epoch(epoch)
        loader=DataLoader(dataset,**config['dataloader_args'],collate_fn=partial(tse_collate_fn,collect_keys=collect),
                          generator=torch.Generator().manual_seed(4200+epoch),worker_init_fn=seed_worker)
        seed(4200+epoch)
        for index,batch in enumerate(loader):
            if index==limit:break
            step=index+1;prior=None if fresh_lists else previous[(epoch,step)]
            hashes={k:tensor_hash(batch[k]) for k in ['wav_mix','wav_target','audio_aux']}
            if prior: assert batch['key']==prior['key'] and hashes==prior['tensor_sha256']
            assert all(k in keys['train'] and k not in keys['dev']|keys['test'] for k in batch['key'])
            with torch.no_grad():
                prediction=core(batch['wav_mix'].float().cuda(),[batch['audio_aux'].float().cuda()])
                if isinstance(prediction,(tuple,list)):prediction=prediction[0]
            features=captured['features']
            if prior: assert tensor_hash(features)==prior['encoder_input_sha256']
            assert batch['wav_mix'].shape==(2,1,48000) and prediction.shape==batch['wav_target'].shape
            path=out/'inputs'/f'epoch{epoch}_{step:03d}.npz';path.parent.mkdir(exist_ok=True)
            np.savez_compressed(path,mix=batch['wav_mix'].numpy(),target=batch['wav_target'].numpy(),enrollment=batch['audio_aux'].numpy(),
                                features=features.cpu().numpy(),initial_student_output=prediction.cpu().numpy())
            records.append(dict(epoch=epoch,step=step,key=batch['key'],speakers=batch['spk'],tensor_sha256=hashes,
                                encoder_input_sha256=tensor_hash(features),path=str(path.relative_to(ROOT)),sha256=sha(path)))
            if step%64==0:print('Cached training inputs',epoch,step,flush=True)
    if fresh_lists:
        observed = [r['key'][0] for r in records]
        expected = {json.loads(line)['key'] for path in fresh_lists.values() for line in path.read_text().splitlines()}
        assert len(observed) == len(set(observed)) == len(fresh_lists)*limit and set(observed)==expected
    hook.remove()
    assert all(torch.equal(v.detach().cpu(),before[k]) for k,v in core.state_dict().items())
    report=dict(complete=limit==256,rows=records,batches=len(records),targets=2*len(records),
                distinct_mixtures=len({r['key'][0] for r in records}),data_manifest_sha256=sha(manifest_path),
                initial_checkpoint_sha256=sha(source/'avg_model.pt'),weights_unchanged=True,
                validation_or_test_used=False,source_sha256=sha(Path(__file__)))
    (out/'inputs.json').write_text(json.dumps(report,indent=2)+'\n')
    return {k:v for k,v in report.items() if k!='rows'}


def targets(config,out,limit):
    import numpy as np
    import torch
    from evaluate_voxceleb_teacher import load_teacher,independent_si_sdr,WEIGHT_SHA
    seed(1701);model,_,source=load_teacher();model=model.cuda().eval().requires_grad_(False)
    assert WEIGHT_SHA==config['distillation']['teacher_checkpoint_sha256']
    original={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    path=out/'inputs.json';data=json.loads(path.read_text());records=[]
    for row in data['rows']:
        if row['step']>limit:continue
        file=ROOT/row['path'];assert sha(file)==row['sha256']
        with np.load(file,allow_pickle=False) as arrays:
            mix=torch.from_numpy(arrays['mix'].copy()).cuda();features=torch.from_numpy(arrays['features'].copy()).cuda()
            target=torch.from_numpy(arrays['target'].copy()).cuda();student=torch.from_numpy(arrays['initial_student_output'].copy()).cuda()
        assert tensor_hash(mix)==row['tensor_sha256']['wav_mix'] and tensor_hash(features)==row['encoder_input_sha256']
        with torch.no_grad():
            prediction=model(mix.squeeze(1),features)[0].unsqueeze(1)
            assert prediction.shape==target.shape and torch.isfinite(prediction).all()
            scores=independent_si_sdr(prediction,target).flatten().cpu().tolist()
            baseline=independent_si_sdr(student,target).flatten().cpu().tolist()
        output=out/'targets'/f'epoch{row["epoch"]}_{row["step"]:03d}.npz';output.parent.mkdir(exist_ok=True)
        np.savez_compressed(output,prediction=prediction.cpu().numpy())
        records.append(dict(**row,teacher_path=str(output.relative_to(ROOT)),teacher_sha256=sha(output),
                            teacher_si_sdr_db=scores,initial_student_si_sdr_db=baseline))
        if row['step']%64==0:print('Cached teacher targets',row['epoch'],row['step'],flush=True)
    assert all(torch.equal(v.detach().cpu(),original[k]) for k,v in model.state_dict().items())
    assert all(p.grad is None for p in model.parameters())
    report=dict(complete=data['complete'] and limit==256,rows=records,batches=len(records),
                inputs_report_sha256=sha(path),teacher_checkpoint_sha256=WEIGHT_SHA,
                teacher_mean_si_sdr_db=statistics.mean(v for r in records for v in r['teacher_si_sdr_db']),
                initial_student_mean_si_sdr_db=statistics.mean(v for r in records for v in r['initial_student_si_sdr_db']),
                teacher_weights_unchanged=True,teacher_gradients_absent=True,teacher_updates=0,
                source_commit=source['commit'],source_sha256=sha(Path(__file__)),
                scope='Training crops only; these training scores are not validation results. Teacher sees the full exact three-second crop.')
    (out/'targets.json').write_text(json.dumps(report,indent=2)+'\n')
    return {k:v for k,v in report.items() if k!='rows'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task',choices=['inputs','targets'],required=True)
    parser.add_argument('--config',default='configs/distillation_pilot/clean_first.yaml')
    parser.add_argument('--output',default='outputs/distillation_pilot_20261109')
    parser.add_argument('--limit',type=int,default=256)
    args=parser.parse_args();assert 0<args.limit<=256
    import torch,yaml
    torch.set_num_threads(4);out=ROOT/args.output;out.mkdir(parents=True,exist_ok=True)
    config=yaml.safe_load((ROOT/args.config).read_text());started=time.perf_counter()
    report=inputs(config,out,args.limit) if args.task=='inputs' else targets(config,out,args.limit)
    print(json.dumps(dict(**report,seconds=time.perf_counter()-started),indent=2),flush=True)


if __name__=='__main__':main()
