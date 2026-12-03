"""Prepare official clean mixture subsets and leakage-checked custom enrollment cues."""
import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import soundfile as sf
import yaml
from download_librispeech import ARCHIVES

ROOT=Path(__file__).resolve().parents[1]


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def rank(text):return hashlib.sha256(('cs230-libri:20261109:'+text).encode()).hexdigest()


def relative(path):return str(path.relative_to(ROOT))


def write_audio(path,audio):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp.wav')
    sf.write(tmp,audio,16000,subtype='PCM_16')
    tmp.replace(path)
    return dict(path=relative(path),sha256=sha(path),samples=len(audio),sample_rate=16000)


def make_config(output,config_path):
    config=yaml.safe_load((ROOT/'vendor/wesep-real-tse/examples/audio/librimix/confs/tse_bsrnn_spk.yaml').read_text())
    original=yaml.safe_load((ROOT/'pretrained/spk_emb_causal_100/config.yaml').read_text())
    config['model_args']=deepcopy(original['model_args'])
    config['model_args']['tse_model']['speaker']['speaker_model']['speaker_encoder'].update(pretrained=None,freeze=True)
    config['dataloader_args'].update(batch_size=1,num_workers=2,prefetch_factor=2)
    config['dataset_args'].update(shuffle=True,sample_num_per_epoch=0,chunk_len=48000,
                                  validation_whole_utterance=True)
    config['dataset_args']['shuffle_args']['shuffle_size']=128
    config.update(exp_dir='runs/baseline_finetune_libri5000',data_type='raw',gpus=[0],
        num_epochs=1,num_avg=1,save_epoch_interval=1,log_batch_interval=50,enable_amp=False,
        speaker_encoder_policy='frozen_parameters_and_eval_statistics')
    for prefix,split in [('train','train'),('val','dev')]:
        for key,file in [('data','raw.list'),('samples','samples.jsonl'),('cues','cues.yaml')]:
            config[f'{prefix}_{key}']=relative(output/split/file)
    config['model_init']['tse_model']='pretrained/spk_emb_causal_100/avg_model.pt'
    config['scheduler_args']['tse_model'].update(initial_lr=1e-4,final_lr=2.5e-5,
        num_epochs=1,warm_up_epoch=0,warm_from_zero=False)
    config_path.write_text(yaml.safe_dump(config,sort_keys=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=('dev', 'test'), help='Materialize just one evaluation split')
    args = parser.parse_args()
    spec_path=ROOT/'configs/librimix_subset5000.json'
    spec=json.loads(spec_path.read_text());signature=sha(spec_path)
    metadata=ROOT/'data/librimix_source_metadata'
    originals=ROOT/'data/librispeech_originals/LibriSpeech'
    output=ROOT/'data/librimix_subset5000';output.mkdir(parents=True,exist_ok=True)
    selected={};speakers={};utterances={}
    archive_proofs=[]
    for split,conf in spec['splits'].items():
        source=metadata/conf['metadata_filename']
        if sha(source)!=conf['metadata_sha256']:raise RuntimeError('Metadata checksum mismatch')
        rows=sorted(csv.DictReader(source.open()),key=lambda row:rank(row['mixture_ID']))[:conf['count']]
        if len(rows)!=conf['count']:raise RuntimeError('Insufficient mixture metadata')
        selected[split]=rows
        ids={Path(r[f'source_{n}_path']).stem for r in rows for n in [1,2]}
        utterances[split]=ids;speakers[split]={uid.split('-')[0] for uid in ids}
        if args.split is None or args.split == split:
            if not (originals/conf['source_split']).is_dir():raise RuntimeError('Run download_librispeech.py first')
            proof_path=originals.parent/(conf['source_split']+'.verified.json')
            if not proof_path.exists():raise RuntimeError('Source archive extraction is not complete')
            proof=json.loads(proof_path.read_text())
            if proof['md5']!=ARCHIVES[conf['source_split']][0]:raise RuntimeError('Source archive proof mismatch')
            archive_proofs.append(proof)
        for r in rows:
            paths=[Path(r[f'source_{n}_path']) for n in [1,2]]
            if any(p.parts[0]!=conf['source_split'] for p in paths):raise RuntimeError('Incorrect native source split')
            if paths[0].stem.split('-')[0]==paths[1].stem.split('-')[0]:raise RuntimeError('Same-speaker mixture')
    for a,b in [('train','dev'),('train','test'),('dev','test')]:
        if speakers[a]&speakers[b] or utterances[a]&utterances[b]:raise RuntimeError('Cross-split speaker/utterance leakage')
    selection=dict(configuration_sha256=signature,mixtures={s:[r['mixture_ID'] for r in rows] for s,rows in selected.items()})
    selection_path=output/'selection.json'
    if selection_path.exists() and json.loads(selection_path.read_text())!=selection:
        raise RuntimeError('Refusing to replace an existing dataset selection')
    selection_path.write_text(json.dumps(selection,indent=2)+'\n')
    if args.split:
        selected = {args.split: selected[args.split]}
    estimated=0
    for split,rows in selected.items():
        for row in rows:
            if (output/split/'records'/(row['mixture_ID']+'.json')).exists():continue
            frames=min(sf.info(originals/row[f'source_{i}_path']).frames for i in [1,2])
            estimated+=frames*6+3*44
    estimated+=sum(len(speakers[split]) for split in selected)*spec['enrollment_pool_per_speaker']*spec['enrollment_max_seconds']*32000
    free=shutil.disk_usage(output).free
    print('Additional audio estimate',round(estimated/1e9,2),'GB; available',round(free/1e9,2),'GB',flush=True)
    if estimated+2*1024**3>free:raise RuntimeError('Insufficient space with 2 GiB reserve; use a larger data volume')
    report={'configuration':spec,'configuration_sha256':signature,'selection_sha256':sha(selection_path),
        'cross_split_speaker_overlap':0,'cross_split_utterance_overlap':0,'real_t_training_files':0,
        'splits':{},'script_sha256':sha(Path(__file__)),'source_archives':archive_proofs,
        'estimated_additional_audio_bytes':estimated,'free_bytes_before_generation':free}
    for split,rows in selected.items():
        conf=spec['splits'][split];directory=output/split
        directory.mkdir(exist_ok=True)
        pool=collections.defaultdict(list)
        for p in (originals/conf['source_split']).rglob('*.flac'):
            speaker=p.stem.split('-')[0]
            if speaker in speakers[split] and p.stem not in utterances[split]:pool[speaker].append(p)
        cues={};enrollment_provenance=[]
        for speaker in sorted(speakers[split]):
            items=[]
            for source in sorted(pool[speaker],key=lambda p:rank(p.stem)):
                info=sf.info(source)
                if info.samplerate!=16000 or info.channels!=1:raise RuntimeError('Invalid enrollment audio format')
                if info.frames<spec['enrollment_min_seconds']*16000:continue
                n=min(info.frames,round(spec['enrollment_max_seconds']*16000))
                offset=(info.frames-n)//2
                audio,sr=sf.read(source,start=offset,stop=offset+n,dtype='float32')
                target=directory/'enrollment'/(source.stem+'.wav')
                entry=write_audio(target,audio)
                items.append(dict(utt_id=source.stem,path=relative(target)))
                enrollment_provenance.append(dict(source=relative(source),source_sha256=sha(source),
                    speaker=speaker,start_sample=offset,**entry))
                if len(items)==spec['enrollment_pool_per_speaker']:break
            if len(items)!=spec['enrollment_pool_per_speaker']:raise RuntimeError('Insufficient independent enrollment: '+speaker)
            cues[speaker]=items
        (directory/'enrollment_pool.json').write_text(json.dumps(cues,indent=2)+'\n')
        cache=directory/'records';cache.mkdir(exist_ok=True)
        def generate(row):
            key=row['mixture_ID'];record_path=cache/(key+'.json')
            if record_path.exists():
                record=json.loads(record_path.read_text())
                if record['configuration_sha256']!=signature:raise RuntimeError('Cached dataset settings changed')
                for f in record['files']:
                    if sha(ROOT/f['path'])!=f['sha256']:raise RuntimeError('Cached audio checksum mismatch')
                return record
            source_audio=[];source_info=[]
            for i in [1,2]:
                p=originals/row[f'source_{i}_path']
                audio,sr=sf.read(p,dtype='float32')
                if sr!=16000 or audio.ndim!=1 or not np.isfinite(audio).all():raise RuntimeError('Invalid source audio')
                source_audio.append(audio*float(row[f'source_{i}_gain']))
                source_info.append(dict(path=relative(p),sha256=sha(p),gain=float(row[f'source_{i}_gain'])))
            n=min(map(len,source_audio));source_audio=[a[:n] for a in source_audio]
            mixture=source_audio[0]+source_audio[1]
            if n<512 or np.max(np.abs(mixture))>=1 or any(np.max(np.abs(a))>=1 for a in source_audio):
                raise RuntimeError('Too-short or clipping official mixture: '+key)
            files=[write_audio(directory/sub/(key+'.wav'),a) for sub,a in zip(['mix_clean','s1','s2'],[mixture,*source_audio])]
            decoded=[sf.read(ROOT/f['path'],dtype='float32')[0] for f in files]
            error=float(np.max(np.abs(decoded[0]-decoded[1]-decoded[2])))
            if error>3/32768:raise RuntimeError('Mixture/clean-target alignment failure')
            spk=[Path(row[f'source_{i}_path']).stem.split('-')[0] for i in [1,2]]
            sample=dict(key=key,spk=spk,mix={'default':[files[0]['path']]},
                src={speaker:[files[i+1]['path']] for i,speaker in enumerate(spk)})
            record=dict(configuration_sha256=signature,row=row,sample=sample,files=files,
                original_sources=source_info,seconds=n/16000,quantized_sum_max_error=error)
            tmp=record_path.with_suffix('.tmp');tmp.write_text(json.dumps(record)+'\n');tmp.replace(record_path)
            return record
        with ThreadPoolExecutor(max_workers=4) as workers:
            records=[]
            for i,record in enumerate(workers.map(generate,rows),1):
                records.append(record)
                if i%250==0 or i==len(rows):print(split,i,'/',len(rows),'mixtures prepared',flush=True)
        samples=''.join(json.dumps(r['sample'])+'\n' for r in records)
        (directory/'samples.jsonl').write_text(samples);(directory/'raw.list').write_text(samples)
        fixed={}
        for record in records:
            key=record['sample']['key']
            for speaker in record['sample']['spk']:
                candidates=cues[speaker]
                choice=int(rank(key+'::'+speaker),16)%len(candidates)
                fixed[key+'::'+speaker]=[candidates[choice]]
        (directory/'fixed_enrollment.json').write_text(json.dumps(fixed,indent=2)+'\n')
        cue={'cues':{'audio':{'type':'raw','required':True,'guaranteed':True,'scope':'speaker','policy':{
            'type':'random' if split=='train' else 'fixed','key':'spk_id' if split=='train' else 'mix_spk_id',
            'resource':relative(directory/('enrollment_pool.json' if split=='train' else 'fixed_enrollment.json'))}}}}
        (directory/'cues.yaml').write_text(yaml.safe_dump(cue,sort_keys=False))
        all_enroll={item['utt_id'] for items in cues.values() for item in items}
        if all_enroll&utterances[split]:raise RuntimeError('Enrollment utterance reused as mixture source')
        report['splits'][split]=dict(mixtures=len(records),target_examples=2*len(records),
            speakers=len(speakers[split]),speaker_ids=sorted(speakers[split]),source_utterances=len(utterances[split]),
            enrollment_utterances=len(all_enroll),enrollment_source_overlap=0,
            seconds=sum(r['seconds'] for r in records),enrollment_files=enrollment_provenance,
            samples_sha256=sha(directory/'samples.jsonl'),cues_sha256=sha(directory/'cues.yaml'),
            data_files=[f for r in records for f in r['files']],
            max_quantized_sum_error=max(r['quantized_sum_max_error'] for r in records),
            enrollment_policy='random_pool' if split=='train' else 'fixed_per_mixture_target')
    if args.split is None:
        config_path=ROOT/'configs/baseline_finetune_libri5000.yaml'
        make_config(output,config_path)
        report['training_config_sha256']=sha(config_path)
    report['complete']=True
    manifest = output / (f'{args.split}_manifest.json' if args.split else 'manifest.json')
    tmp=manifest.with_suffix('.tmp');tmp.write_text(json.dumps(report,indent=2)+'\n');tmp.replace(manifest)
    print(json.dumps({s:{k:v[k] for k in ['mixtures','speakers','seconds','enrollment_utterances']} for s,v in report['splits'].items()},indent=2),flush=True)
    print('READY; training was not started',flush=True)


if __name__=='__main__':main()
