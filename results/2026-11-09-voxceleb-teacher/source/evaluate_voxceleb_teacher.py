"""Evaluate unchanged legacy VoxCeleb BSRNN on fixed synthetic and REAL-T inputs."""
import argparse
import copy
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import statistics
import sys
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
ROOT=Path(__file__).resolve().parents[1]
TEACHER=ROOT/'pretrained/bsrnn_ecapa_vox1'
SOURCE=TEACHER/'source'
WEIGHT_SHA='3d0502171eab31b7cf25835f35d1969b415bb95f2ac52e2c5e2a743ebd8f90e5'
CONFIG_SHA='3bd99d6029a837f9db4a6e57e2cd7bf2f9af226dc3be95ae9862d34af628530d'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tensor_hash(tensor):
    a=tensor.detach().cpu().contiguous().numpy()
    return hashlib.sha256(str((a.dtype.str,a.shape)).encode()+a.tobytes()).hexdigest()


def load_teacher():
    import torch
    import yaml
    assert sha(TEACHER/'avg_model.pt')==WEIGHT_SHA
    assert sha(TEACHER/'config.yaml')==CONFIG_SHA
    provenance=json.loads((SOURCE/'source_provenance.json').read_text())
    for name,digest in provenance['source_files_sha256'].items():assert sha(SOURCE/name)==digest,name
    sys.path.insert(0,str(SOURCE))
    from wesep.models.bsrnn import BSRNN
    config=yaml.safe_load((TEACHER/'config.yaml').read_text())
    kwargs=dict(config['model_args']['tse_model']);kwargs['spk_model_init']=None
    model=BSRNN(**kwargs)
    state=torch.load(TEACHER/'avg_model.pt',map_location='cpu',weights_only=True)['models'][0]
    model.load_state_dict(state,strict=True)
    assert all(torch.equal(v,state[k]) for k,v in model.state_dict().items())
    assert (model.sr,model.win,model.stride)==(16000,512,128)
    assert all(block.band_rnn.rnn.bidirectional for block in model.separator.separation[1:])
    assert kwargs['spk_feat'] and kwargs['joint_training'] and not kwargs['multi_fuse']
    fb=config['dataset_args']['fbank_args']
    assert fb==dict(dither=1.0,frame_length=25,frame_shift=10,num_mel_bins=80)
    model.eval()
    return model,config,provenance


def independent_si_sdr(prediction,target):
    import torch
    a=prediction.double();b=target.double()
    a=a-a.mean(-1,keepdim=True);b=b-b.mean(-1,keepdim=True)
    scaled=(a*b).sum(-1,keepdim=True)/(b.square().sum(-1,keepdim=True)+1e-8)*b
    return 10*torch.log10((scaled.square().sum(-1)+1e-8)/((a-scaled).square().sum(-1)+1e-8))


def synthetic(model,out,limit):
    import auraloss
    import numpy as np
    import torch
    student_path=out/'student_synthetic.json'
    student=json.loads(student_path.read_text())
    rows=student['trials'] if limit is None else student['trials'][:limit]
    criterion=auraloss.time.SISDRLoss(reduction='none').cuda()
    records=[];started=time.perf_counter()
    predictions=out/'teacher_validation_outputs';predictions.mkdir(exist_ok=True)
    for row in rows:
        path=ROOT/row['cache_path'];assert sha(path)==row['cache_sha256']
        with np.load(path,allow_pickle=False) as saved:
            tensors={k:torch.from_numpy(saved[k].copy()) for k in ['mix','target','enrollment','features','student_output']}
        for current,old in [('mix','wav_mix'),('target','wav_target'),('enrollment','audio_aux')]:
            assert tensor_hash(tensors[current])==row['tensor_sha256'][old]
        assert tensor_hash(tensors['features'])==row['encoder_input_sha256']
        with torch.no_grad():
            prediction=model(tensors['mix'].squeeze(1).cuda(),tensors['features'].cuda())[0].unsqueeze(1)
            n=row['scored_samples'];target=tensors['target'][...,:n].cuda()
            assert prediction.shape==tensors['target'].shape
            scores=-criterion(prediction[...,:n],target).flatten()
            independent=independent_si_sdr(prediction[...,:n],target).flatten()
            student_check=independent_si_sdr(tensors['student_output'],tensors['target'][...,:n]).flatten()
            delta=float((scores.double()-independent).abs().max())
            assert delta<1e-3,('SI-SDR implementation disagreement',row['index'],delta)
            assert max(abs(a-b) for a,b in zip(student_check.tolist(),row['student_si_sdr_db']))<1e-3
            full_scores=-criterion(prediction,tensors['target'].cuda()).flatten()
        assert torch.isfinite(prediction).all() and torch.isfinite(scores).all()
        output=predictions/f"{row['index']:03d}.npz"
        np.savez_compressed(output,prediction=prediction.cpu().numpy())
        records.append(dict(index=row['index'],key=row['key'],speakers=row['speakers'],
                            input_sha256=row['tensor_sha256'],features_sha256=row['encoder_input_sha256'],
                            scored_samples=n,teacher_output_samples=prediction.shape[-1],
                            student_si_sdr_db=row['student_si_sdr_db'],teacher_si_sdr_db=scores.cpu().tolist(),
                            teacher_full_length_si_sdr_db=full_scores.cpu().tolist(),
                            independent_score_max_abs_difference=delta,
                            output_path=str(output.relative_to(ROOT)),output_sha256=sha(output)))
        if len(records)%25==0 or len(records)==len(rows):print('Teacher validation',len(records),'/',len(rows),flush=True)
    report=dict(complete=student['complete'] and len(records)==500,trials=records,mixtures=len(records),targets=2*len(records),
                student_mean_si_sdr_db=statistics.mean(v for r in records for v in r['student_si_sdr_db']),
                teacher_mean_si_sdr_db=statistics.mean(v for r in records for v in r['teacher_si_sdr_db']),
                teacher_full_length_mean_si_sdr_db=statistics.mean(v for r in records for v in r['teacher_full_length_si_sdr_db']),
                student_report_sha256=sha(student_path),seconds=time.perf_counter()-started,
                scope='Same actual 500 validation mixtures, 1000 targets, enrollments and fbank features as the reproduced student; raw output, common available prefix, no training or test-set scoring.')
    return report


def aggregate(trials,condition):
    values=[t['conditions'][condition] for t in trials]
    counts={k:sum(v[k] for v in values) for k in ['errors','reference_words','substitutions','deletions','insertions']}
    return dict(**counts,corpus_wer=counts['errors']/counts['reference_words'],mean_trial_wer=statistics.mean(v['wer'] for v in values))


def real_t(model,out,limit):
    import numpy as np
    import pandas as pd
    import soundfile as sf
    import torch
    import torchaudio
    import sherpa_onnx
    sys.path[:0]=[str(ROOT/'vendor/real-tse-evaluation'),str(ROOT/'vendor/real-tse-evaluation/utils')]
    from asr import get_asr_model
    from asr.backends.zipformer_sherpa import _discover_files
    from asr_metrics import normalizer_for_transcript
    from calculate_TER import evaluate_TER
    from meeteval.wer.wer.siso import siso_word_error_rate
    from score_local_example import align_words
    student_path=ROOT/'outputs/real_t_checkpoint_comparison_20261109/short16/results.json'
    student=json.loads(student_path.read_text())
    assert student['complete'] and len(student['trials'])==100
    assert student['settings']['checkpoint']['avg_model.pt']=='50edbfe0113e85764912fecadb2769ef2d3497bc68c7539383002b64d2bdf27a'
    selection_path=ROOT/'configs/real_t_dev100_selection.json'
    selection=json.loads(selection_path.read_text())
    assert student['settings']['selection_sha256']==sha(selection_path)
    manifest=json.loads((ROOT/'data/real_t_dev100/manifest.json').read_text())
    assert student['data_manifest']==manifest
    files={x['source_path']:x for x in manifest['files']}
    for f in files.values():assert sha(ROOT/f['path'])==f['sha256']
    old={t['trial_id']:t for t in student['trials']}
    for t in old.values():
        assert sha(ROOT/student['output_dir']/'audio'/(t['trial_id']+'.wav'))==t['output_sha256']
    encoder_path=ROOT/'vendor/wesep-real-tse/wesep/modules/speaker/encoder.py'
    spec=importlib.util.spec_from_file_location('project_training_fbank',encoder_path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    fbank=module.Fbank_kaldi(num_mel_bins=80,frame_length=25,frame_shift=10,dither=1.0,sample_rate=16000).cpu().eval()
    speaker=copy.deepcopy(model.spk_model).cpu().eval()
    asr_dir=ROOT/'pretrained/asr/sherpa-onnx-zipformer-gigaspeech-2023-12-12'
    asr_files={Path(p).name:sha(p) for p in _discover_files(asr_dir).values()}
    assert asr_files==student['settings']['asr_model_files']
    assert student['settings']['threads']==4 and student['settings']['asr_device']=='cpu'
    assert student['settings']['torch']==torch.__version__ and student['settings']['sherpa_onnx']==sherpa_onnx.__version__
    settings=dict(student_report_sha256=sha(student_path),checkpoint_sha256=WEIGHT_SHA,
                  selection_sha256=sha(selection_path),asr_model_files=asr_files,asr='zipformer-en',
                  decoding='greedy_search',threads=4,asr_device='cpu',device='cuda',precision='fp32',
                  enrollment_device='cpu',seed_per_trial=42,tf32=False,output_normalization=True,
                  normalization_peak=.9,vad=False,enrollment_preprocessing='training-aligned: scale32768, fbank80/25ms/10ms/dither1, mean normalization',
                  fbank_source_sha256=sha(encoder_path),script_sha256=sha(Path(__file__)),
                  legacy_source_sha256=sha(SOURCE/'source_provenance.json'))
    signature=hashlib.sha256(json.dumps(settings,sort_keys=True).encode()).hexdigest()
    directory=out/'real_t';audio=directory/'audio';cache=directory/'trials'
    audio.mkdir(parents=True,exist_ok=True);cache.mkdir(exist_ok=True)
    asr=get_asr_model('zipformer-en',device='cpu',model_path=str(asr_dir),num_threads=4,int8=False)
    chosen=selection['trials'] if limit is None else selection['trials'][:limit]
    records=[];started=time.perf_counter()
    for item in chosen:
        name=item['trial_id'];row=item['row'];previous=old[name]
        assert row==previous['row']
        saved=cache/(name+'.json');wave=audio/(name+'.wav')
        if saved.exists():
            value=json.loads(saved.read_text());assert value['signature']==signature and sha(wave)==value['output_sha256']
            records.append(value);continue
        mix=files['REAL-T-dev/mixtures/'+row['mixture_utterance']+'.wav']
        enroll=files['REAL-T-dev/enrolment_speakers/'+row['enrolment_speakers_utterance']+'.wav']
        x,sr=torchaudio.load(ROOT/mix['path']);e,esr=torchaudio.load(ROOT/enroll['path'])
        assert sr==esr==16000
        torch.manual_seed(42);torch.cuda.manual_seed_all(42)
        with torch.no_grad():
            features=fbank(e);embedding=speaker(features)
            if isinstance(embedding,tuple):embedding=embedding[-1]
            embedding=embedding.cuda()
        original=model.spk_model.forward
        model.spk_model.forward=lambda *_a,**_k:embedding
        try:
            with torch.no_grad():raw=model(x.cuda(),features.cuda())[0]
        finally:model.spk_model.forward=original
        assert raw.shape==(1,mix['samples']) and torch.isfinite(raw).all()
        n=previous['output_samples'];assert 0<=raw.shape[-1]-n<128
        raw=raw[...,:n].cpu();peak=raw.abs().max()
        normalized=raw/peak*.9 if peak>0 else raw
        sf.write(wave,normalized[0].numpy(),16000,subtype='PCM_16')
        reference=normalizer_for_transcript(row['ground_truth_transcript'],'Ground Truth','en')
        assert reference==previous['normalized_reference']
        transcript=asr.transcribe(str(wave),language='en')
        hypothesis=normalizer_for_transcript(transcript,'Predicted','en')
        error=siso_word_error_rate(reference,hypothesis)
        _,edits=align_words(reference,hypothesis);assert edits==error.errors
        value=dict(trial_id=name,row=row,signature=signature,normalized_reference=reference,
                   features_sha256=tensor_hash(features),embedding_sha256=tensor_hash(embedding),
                   output_sha256=sha(wave),output_samples=n,omitted_tail_samples=mix['samples']-n,
                   conditions=dict(mixture=previous['conditions']['mixture'],student=previous['conditions']['extracted'],
                                   teacher=dict(raw_transcript=transcript,normalized_hypothesis=hypothesis,
                                                wer=error.error_rate,errors=error.errors,reference_words=error.length,
                                                substitutions=error.substitutions,deletions=error.deletions,insertions=error.insertions)))
        saved.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');records.append(value)
        print(name,'student',round(value['conditions']['student']['wer'],4),'teacher',round(error.error_rate,4),flush=True)
    truth=directory/'ground_truth';truth.mkdir(exist_ok=True)
    pd.DataFrame([t['row'] for t in records]).to_csv(truth/'AMI_meta.csv',index=False)
    for condition in ['student','teacher']:
        predictions=[dict(utterance=t['row']['mixture_utterance']+'-'+t['row']['enrolment_speakers_utterance'],
                          transcript=t['conditions'][condition]['raw_transcript']) for t in records]
        folder=directory/condition;folder.mkdir(exist_ok=True)
        path=folder/'predicted.csv';pd.DataFrame(predictions).to_csv(path,index=False)
        official=evaluate_TER(str(truth),{'AMI':str(path)});official.to_csv(folder/'TER.csv',index=False)
        assert len(official)==len(records)
        for i,t in enumerate(records):
            assert abs(float(official.iloc[i]['wer_or_cer'])-t['conditions'][condition]['wer'])<1e-12
            assert int(official.iloc[i]['transcript_length'])==t['conditions'][condition]['reference_words']
    return dict(complete=len(records)==100,trials=records,settings=settings,signature=signature,
                aggregate={c:aggregate(records,c) for c in ['mixture','student','teacher']},
                seconds=time.perf_counter()-started,
                scope='Same frozen 100 English AMI DEV trials; teacher inputs use its training-aligned fbank and shared CPU enrollment policy. Student outputs are checksum-verified archived results. Teacher waveform cropped to identical available prefix and peak-normalized to 0.9 before PCM16 ASR scoring. No DEV training.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task',choices=['synthetic','real_t'],required=True)
    parser.add_argument('--output',default='outputs/voxceleb_teacher_20261109')
    parser.add_argument('--limit',type=int)
    args=parser.parse_args()
    import torch
    torch.set_num_threads(4);torch.manual_seed(1701)
    model,config,source=load_teacher()
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    model=model.cuda().eval()
    out=ROOT/args.output;out.mkdir(parents=True,exist_ok=True)
    report=synthetic(model,out,args.limit) if args.task=='synthetic' else real_t(model,out,args.limit)
    assert sha(TEACHER/'avg_model.pt')==WEIGHT_SHA
    report.update(checkpoint_sha256=WEIGHT_SHA,config_sha256=CONFIG_SHA,
                  legacy_source_commit=source['commit'],source_sha256=sha(Path(__file__)),
                  strict_state_entries=len(model.state_dict()),parameters=sum(p.numel() for p in model.parameters()),
                  noncausal=True,teacher_training_config=config,torch=torch.__version__,gradient_updates=0)
    path=out/('teacher_synthetic.json' if args.task=='synthetic' else 'teacher_real_t.json')
    path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ['trials','teacher_training_config']},indent=2),flush=True)


if __name__=='__main__':main()
