"""Reproduce the 8 ms student's validation and cache identical teacher inputs."""
import argparse
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'vendor/wesep-real-tse'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tensor_hash(tensor):
    array=tensor.detach().cpu().contiguous().numpy()
    return hashlib.sha256(str((array.dtype.str,array.shape)).encode()+array.tobytes()).hexdigest()


def seed_worker(_):
    import numpy as np
    import torch
    seed=torch.initial_seed()%2**32
    random.seed(seed);np.random.seed(seed)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',default='outputs/voxceleb_teacher_20261109')
    parser.add_argument('--limit',type=int)
    args=parser.parse_args()
    import auraloss
    import numpy as np
    import torch
    import yaml
    from torch.utils.data import DataLoader
    from wesep.dataset.dataset import Dataset
    from wesep.dataset.collate import BASE_COLLECT_KEYS,build_collect_keys,tse_collate_fn
    from frontend_policy import load_project_extractor,frontend_settings
    from validation_policy import dataset_arguments
    out=ROOT/args.output;cache=out/'validation_inputs';cache.mkdir(parents=True,exist_ok=True)
    checkpoint=ROOT/'runs/matched_windows_20261109/short16'
    expected='50edbfe0113e85764912fecadb2769ef2d3497bc68c7539383002b64d2bdf27a'
    assert sha(checkpoint/'avg_model.pt')==expected
    config=yaml.safe_load((checkpoint/'config.yaml').read_text())
    manifest_path=ROOT/'data/librimix_subset5000/manifest.json'
    manifest=json.loads(manifest_path.read_text());dev=manifest['splits']['dev']
    for item in dev['data_files']+dev['enrollment_files']:
        assert sha(ROOT/item['path'])==item['sha256'],item['path']
    assert sha(ROOT/config['val_samples'])==dev['samples_sha256']
    assert sha(ROOT/config['val_cues'])==dev['cues_sha256']
    prior_path=checkpoint/'resume_batches.jsonl'
    prior=[json.loads(line) for line in prior_path.read_text().splitlines()]
    prior=[r for r in prior if r['phase']=='val' and r['epoch']==2]
    assert len(prior)==500
    limit=500 if args.limit is None else args.limit
    if not 0<limit<=500:parser.error('limit must be in 1..500')
    torch.set_num_threads(4)
    extractor=load_project_extractor(checkpoint)
    core=extractor.model.cuda().eval()
    assert frontend_settings(core)['analysis_window']==256
    criterion=auraloss.time.SISDRLoss(reduction='none').cuda()
    features={}
    def capture(_,inputs):features['value']=inputs[0].detach().clone()
    hook=core.spk_ft.encoder.register_forward_pre_hook(capture)
    dataset_config=dataset_arguments(config['dataset_args'],'val')
    dataset=Dataset('raw',str(ROOT/config['val_data']),dataset_config,state='val',
                    repeat_dataset=True,cues_yaml=str(ROOT/config['val_cues']))
    cue=yaml.safe_load((ROOT/config['val_cues']).read_text())
    collect=build_collect_keys(cue,config['dataset_args'],BASE_COLLECT_KEYS)
    loader=DataLoader(dataset,**config['dataloader_args'],
                      collate_fn=partial(tse_collate_fn,collect_keys=collect),
                      generator=torch.Generator().manual_seed(1701),worker_init_fn=seed_worker)
    random.seed(1701);np.random.seed(1701);torch.manual_seed(1701)
    torch.cuda.manual_seed_all(1701)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    rows=[];started=time.perf_counter()
    for i,batch in enumerate(loader):
        if i==limit:break
        previous=prior[i]
        assert batch['key']==previous['key']
        hashes={k:tensor_hash(batch[k]) for k in ['wav_mix','wav_target','audio_aux']}
        assert hashes==previous['tensor_sha256'],('validation inputs changed',i)
        mix=batch['wav_mix'].float().cuda();enroll=batch['audio_aux'].float().cuda()
        target=batch['wav_target'].float().cuda()
        with torch.no_grad():
            output=core(mix,[enroll])
            if isinstance(output,(tuple,list)):output=output[0]
            n=output.shape[-1]
            assert 0<=target.shape[-1]-n<128
            losses=criterion(output,target[...,:n]).flatten()
        assert tensor_hash(features['value'])==previous['encoder_input_sha256'],('enrollment features changed',i)
        values=losses.cpu().tolist()
        delta=max(abs(a-b) for a,b in zip(values,previous['losses']))
        assert delta<1e-4,('student score reproduction failed',i,delta)
        path=cache/f'{i:03d}.npz'
        np.savez_compressed(path,mix=batch['wav_mix'].numpy(),target=batch['wav_target'].numpy(),
                            enrollment=batch['audio_aux'].numpy(),features=features['value'].cpu().numpy(),
                            student_output=output.detach().cpu().numpy())
        row=dict(index=i,key=batch['key'],speakers=batch['spk'],tensor_sha256=hashes,
                 encoder_input_sha256=tensor_hash(features['value']),input_samples=target.shape[-1],
                 scored_samples=n,student_si_sdr_db=[-v for v in values],
                 prior_loss_max_abs_difference=delta,cache_path=str(path.relative_to(ROOT)),cache_sha256=sha(path))
        rows.append(row)
        if (i+1)%25==0 or i+1==limit:print('Student validation',i+1,'/',limit,flush=True)
    hook.remove()
    assert len(rows)==limit
    assert sha(checkpoint/'avg_model.pt')==expected
    report=dict(complete=limit==500,mixtures=len(rows),targets=2*len(rows),trials=rows,
                mean_si_sdr_db=sum(sum(r['student_si_sdr_db']) for r in rows)/(2*len(rows)),
                checkpoint_sha256=expected,config_sha256=sha(checkpoint/'config.yaml'),
                dataset_manifest_sha256=sha(manifest_path),prior_trace_sha256=sha(prior_path),
                source_sha256=sha(Path(__file__)),frontend=frontend_settings(core),
                torch=torch.__version__,seconds=time.perf_counter()-started,
                scope='Raw full-utterance validation, fixed native available prefix; identical actual input tensors and encoder features to the prior 512-update short16 validation. No training or test-set use.')
    (out/'student_synthetic.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='trials'},indent=2),flush=True)


if __name__=='__main__':main()
