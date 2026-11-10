"""Independently audit split/enrollment separation and exercise real trainer batches."""
import collections
import hashlib
import json
import os
from pathlib import Path
import random
import sys

import numpy as np
import torch
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'vendor/wesep-real-tse'))
from validation_policy import dataset_arguments
from wesep.dataset.dataset import Dataset
from wesep.dataset.collate import BASE_COLLECT_KEYS,build_collect_keys,tse_collate_fn


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    os.chdir(ROOT);torch.set_num_threads(2)
    root=ROOT/'data/librimix_subset5000'
    manifest=json.loads((root/'manifest.json').read_text())
    spec_path=ROOT/'configs/librimix_subset5000.json'
    if not manifest['complete'] or sha(spec_path)!=manifest['configuration_sha256']:
        raise RuntimeError('Dataset not complete or configuration changed')
    config=yaml.safe_load((ROOT/'configs/baseline_finetune_libri5000.yaml').read_text())
    report={'all_split_and_enrollment_checks_passed':True,'gradient_updates':0,'splits':{}}
    seen_speakers={};seen_utterances={}
    for split,expected in [('train',5000),('dev',500),('test',500)]:
        directory=root/split
        rows=[json.loads(line) for line in (directory/'samples.jsonl').read_text().splitlines()]
        assert len(rows)==expected and len({r['key'] for r in rows})==expected
        assert sha(directory/'samples.jsonl')==manifest['splits'][split]['samples_sha256']
        assert (directory/'raw.list').read_bytes()==(directory/'samples.jsonl').read_bytes()
        speakers={s for r in rows for s in r['spk']}
        utterances={u for r in rows for u in r['key'].split('_')}
        pools=json.loads((directory/'enrollment_pool.json').read_text())
        fixed=json.loads((directory/'fixed_enrollment.json').read_text())
        assert set(pools)==speakers and len(fixed)==expected*2
        for spk,items in pools.items():
            assert len(items)==3
            for item in items:
                assert item['utt_id'].split('-')[0]==spk
                assert item['utt_id'] not in utterances
                assert (ROOT/item['path']).exists()
        for row in rows:
            for i,spk in enumerate(row['spk']):
                assert row['key'].split('_')[i].split('-')[0]==spk
                assert fixed[row['key']+'::'+spk][0] in pools[spk]
        seen_speakers[split]=speakers;seen_utterances[split]=utterances
        cue=yaml.safe_load((directory/'cues.yaml').read_text())
        args=dataset_arguments(config['dataset_args'],'train' if split=='train' else 'val')
        random.seed(42);np.random.seed(42);torch.manual_seed(42)
        dataset=Dataset('raw',str(directory/'raw.list'),args,
            state='train' if split=='train' else 'val',repeat_dataset=False,cues_yaml=str(directory/'cues.yaml'))
        collect=build_collect_keys(cue,args,BASE_COLLECT_KEYS)
        iterator=iter(dataset);batches=[]
        for _ in range(3):
            batch=tse_collate_fn([next(iterator)],collect)
            for key in ['wav_mix','wav_target','audio_aux']:
                assert torch.isfinite(batch[key]).all()
                assert batch[key].shape[0]==2 and batch[key].shape[1]==1
            mix,target=batch['wav_mix'],batch['wav_target']
            assert torch.equal(mix[0],mix[1])
            error=float((mix[0]-target[0]-target[1]).abs().max())
            assert error<=3/32768
            if split=='train':assert mix.shape[-1]==48000
            else:
                import soundfile as sf
                key=batch['key'][0]
                original=next(r for r in rows if r['key']==key)
                assert mix.shape[-1]==sf.info(ROOT/original['mix']['default'][0]).frames
            batches.append({'mix_shape':list(mix.shape),'target_shape':list(target.shape),
                            'enrollment_shape':list(batch['audio_aux'].shape),'sum_max_error':error})
        report['splits'][split]={'mixtures':len(rows),'speakers':len(speakers),'loader_batches':batches,
            'enrollment_source_overlap':0,'whole_utterance_validation':args.get('whole_utt',False)}
    for a,b in [('train','dev'),('train','test'),('dev','test')]:
        assert not seen_speakers[a]&seen_speakers[b]
        assert not seen_utterances[a]&seen_utterances[b]
    report['cross_split_speaker_overlap']=0
    report['cross_split_source_utterance_overlap']=0
    report['script_sha256']=sha(Path(__file__))
    path=root/'validation_checks.json';path.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
