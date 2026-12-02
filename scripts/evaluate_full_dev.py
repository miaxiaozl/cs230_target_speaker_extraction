"""Attempt full official DEV TER with unchanged inference and lossless retained audio."""
import argparse
import base64
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
VENDOR=ROOT/'vendor/real-tse-evaluation'
sys.path[:0]=[str(ROOT/'vendor/wesep-real-tse'),str(VENDOR),str(VENDOR/'utils')]


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--asr-threads',type=int,default=2)
    parser.add_argument('--output-dir',default='outputs/full_dev_official')
    parser.add_argument('--limit-per-corpus',type=int,help='Debug only; report remains incomplete')
    # Trained project checkpoints (Mia Lapiere, November 2026). Defaults keep the
    # released-model run, and its settings signature, exactly as before.
    parser.add_argument('--checkpoint-dir',default='pretrained/spk_emb_causal_100')
    parser.add_argument('--checkpoint-sha256',help='Required pinned avg_model.pt hash for a trained checkpoint')
    parser.add_argument('--expected-window',type=int,choices=[256,384,512],default=512)
    parser.add_argument('--frontend',choices=['symmetric','asymmetric'],default='symmetric',help='asymmetric: dual window, analysis 512 / synthesis 256')
    parser.add_argument('--label',default='released32')
    args=parser.parse_args()
    if args.asr_threads<1 or (args.limit_per_corpus is not None and args.limit_per_corpus<1):parser.error('Limits/threads must be positive')
    import numpy as np
    import pandas as pd
    import soundfile as sf
    import torch
    import sherpa_onnx
    import wesep
    from asr import get_asr_model
    from asr.backends.zipformer_sherpa import _discover_files
    from asr_metrics import normalizer_for_transcript
    from calculate_TER import evaluate_TER
    from aggregate_eval_summary import mean_overall
    from meeteval.wer.wer.siso import siso_word_error_rate
    from score_local_example import align_words
    torch.set_num_threads(4)
    source=VENDOR/'tse_baseline/tse_inference.py'
    spec=importlib.util.spec_from_file_location('official_inference',source)
    official=importlib.util.module_from_spec(spec);spec.loader.exec_module(official)
    if args.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    protocol_path=ROOT/'configs/real_t_full_dev_selection.json'
    protocol=json.loads(protocol_path.read_text())
    manifest=json.loads((ROOT/'data/real_t_full_dev/manifest.json').read_text())
    assert manifest['selection_sha256']==sha(protocol_path)
    files={f['source_path']:f for f in manifest['files']}
    for path,expected in protocol['audio_sha256'].items():
        entry=files[path]
        if entry['sha256']!=expected or sha(ROOT/entry['path'])!=expected:raise RuntimeError('Published audio hash mismatch: '+path)
    released=ROOT/'pretrained/spk_emb_causal_100'
    provenance=json.loads((ROOT/'configs/spk_emb_causal_100.json').read_text())
    for name,digest in provenance['sha256'].items():
        if sha(released/name)!=digest:raise RuntimeError('Checkpoint changed')
    checkpoint=ROOT/args.checkpoint_dir
    is_released=checkpoint.resolve()==released.resolve()
    if is_released and (args.checkpoint_sha256 or args.expected_window!=512 or args.label!='released32' or args.frontend!='symmetric'):
        parser.error('Released checkpoint uses the default hash, window and label')
    if not is_released:
        if not args.checkpoint_sha256:parser.error('--checkpoint-sha256 is required for trained weights')
        if sha(checkpoint/'avg_model.pt')!=args.checkpoint_sha256:raise RuntimeError('Trained checkpoint differs from its pinned hash')
        from frontend_policy import load_project_extractor,frontend_settings
        probe=load_project_extractor(checkpoint)
        frontend=frontend_settings(probe.model)
        if args.frontend=='asymmetric':
            if (frontend['window'],frontend['analysis_window'],frontend['synthesis_window'])!=('asymmetric_dual',512,256):
                raise RuntimeError('Restored frontend is not the asymmetric dual window')
        elif frontend['window']!='periodic_hann' or frontend['analysis_window']!=args.expected_window or frontend['synthesis_window']!=args.expected_window:
            raise RuntimeError('Restored active window does not match --expected-window')
        initial=torch.load(released/'avg_model.pt',map_location='cpu',weights_only=True)['models'][0]
        for key,value in probe.model.spk_ft.encoder.state_dict().items():
            if not torch.equal(value.cpu(),initial['spk_ft.encoder.'+key]):raise RuntimeError('Speaker encoder changed: '+key)
        del probe,initial
    def load_extractor():
        return wesep.load_model_local(str(checkpoint)) if is_released else load_project_extractor(checkpoint)
    names={'en':'sherpa-onnx-zipformer-gigaspeech-2023-12-12','zh':'sherpa-onnx-zipformer-multi-zh-hans-2023-9-2'}
    model_hashes={lang:{Path(p).name:sha(p) for p in _discover_files(ROOT/'pretrained/asr'/name).values()} for lang,name in names.items()}
    prior=json.loads((ROOT/'results/2026-11-07/scoring/results.json').read_text())
    assert model_hashes['en']==prior['model_files']
    settings=dict(protocol_sha256=sha(protocol_path),checkpoint=provenance['sha256'],asr_files=model_hashes,
        inference_function_sha256=sha(source),script_sha256=sha(Path(__file__)),
        device=args.device,device_name=torch.cuda.get_device_name(0) if args.device=='cuda' else platform.processor(),
        torch=torch.__version__,sherpa_onnx=sherpa_onnx.__version__,asr_threads=args.asr_threads,
        asr_precision='fp32',asr_decoding='greedy_search',asr_device='cpu',output_normalization=True,vad=False,
        seed='42 on fresh model initialization per corpus; continuous Torch RNG in CSV row order, preserved across resume',
        cudnn_benchmark=False,deterministic_algorithms=True,tf32=False)
    if not is_released:
        settings.update(label=args.label,trained_checkpoint_dir=args.checkpoint_dir,
            trained_checkpoint={name:sha(checkpoint/name) for name in ['config.yaml','avg_model.pt']},
            frontend=frontend,frontend_policy_sha256=sha(ROOT/'scripts/frontend_policy.py'))
    signature=hashlib.sha256(json.dumps(settings,sort_keys=True).encode()).hexdigest()
    out=ROOT/args.output_dir
    for folder in ['trials','audio','ground_truth','temporary_wav']:(out/folder).mkdir(parents=True,exist_ok=True)
    settings_path=out/'settings.json'
    if settings_path.exists() and json.loads(settings_path.read_text())['signature']!=signature:
        raise RuntimeError('Run directory already has different settings')
    settings_path.write_text(json.dumps(dict(settings=settings,signature=signature),indent=2)+'\n')
    for name,digest in protocol['metadata_sha256'].items():
        p=ROOT/'data/real_t_full_dev/DEV'/name
        if sha(p)!=digest:raise RuntimeError('Metadata changed')
        shutil.copy2(p,out/'ground_truth'/name)
    started=time.perf_counter()
    asr={lang:get_asr_model('zipformer-'+lang,device='cpu',model_path=str(ROOT/'pretrained/asr'/name),
        num_threads=args.asr_threads,int8=False) for lang,name in names.items()}
    def capture_rng():
        states={'cpu':torch.get_rng_state()}
        if args.device=='cuda':states['cuda']=torch.cuda.get_rng_state()
        return {k:base64.b64encode(v.cpu().numpy().tobytes()).decode() for k,v in states.items()}
    def restore_rng(states):
        tensors={k:torch.frombuffer(bytearray(base64.b64decode(v)),dtype=torch.uint8).clone() for k,v in states.items()}
        torch.set_rng_state(tensors['cpu'])
        if args.device=='cuda':torch.cuda.set_rng_state(tensors['cuda'])
    trials=[]
    for corpus in protocol['corpus_counts']:
        selected=[t for t in protocol['trials'] if t['row']['source']==corpus]
        if args.limit_per_corpus:selected=selected[:args.limit_per_corpus]
        model=load_extractor();model.set_device(args.device)
        # The upstream constructor reenables benchmarking; restore the official
        # inference module's intended flags to avoid per-length autotuning.
        torch.backends.cudnn.benchmark=False
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        state=capture_rng()
        print('CORPUS',corpus,'TRIALS',len(selected),flush=True)
        for trial in selected:
            tid=trial['trial_id'];row=trial['row'];cache=out/'trials'/(tid+'.json')
            if cache.exists():
                r=json.loads(cache.read_text())
                if r['signature']!=signature or r['row']!=row or sha(ROOT/r['audio_path'])!=r['audio_sha256']:
                    raise RuntimeError('Cached run changed; choose a new output directory')
                state=r['rng_after_inference'];trials.append(r);continue
            if shutil.disk_usage(out).free<1024**3:raise RuntimeError('Less than 1 GiB free; stopping safely for storage review')
            mix=row['mixture_utterance'];enroll=row['enrolment_speakers_utterance'];lang=row['language']
            mapping={mix:str(ROOT/files['REAL-T-dev/mixtures/'+mix+'.wav']['path']),
                     enroll:str(ROOT/files['REAL-T-dev/enrolment_speakers/'+enroll+'.wav']['path'])}
            restore_rng(state);began=time.perf_counter()
            produced=official.process_tse_row(mix,enroll,mapping,model,str(out/'temporary_wav'))
            if args.device=='cuda':torch.cuda.synchronize()
            inference_seconds=time.perf_counter()-began
            state=capture_rng();wav=Path(produced['path'])
            pcm,sr=sf.read(wav,dtype='int16')
            expected=files['REAL-T-dev/mixtures/'+mix+'.wav']['samples']//128*128
            if sr!=16000 or pcm.ndim!=1 or len(pcm)!=expected:raise RuntimeError('Output format/length mismatch')
            began=time.perf_counter();raw=asr[lang].transcribe(str(wav),language=lang);asr_seconds=time.perf_counter()-began
            reference=normalizer_for_transcript(row['ground_truth_transcript'],'Ground Truth',lang)
            hypothesis=normalizer_for_transcript(raw,'Predicted',lang)
            error=siso_word_error_rate(reference,hypothesis);_,edits=align_words(reference,hypothesis)
            if error.length<1 or edits!=error.errors:raise RuntimeError('Invalid reference/edit counts')
            # Preserve the exact PCM16 output in FLAC, not a lossy audio format.
            flac=out/'audio'/(tid+'.flac');temp=flac.with_suffix('.tmp.flac')
            sf.write(temp,pcm,sr,format='FLAC',subtype='PCM_16')
            decoded,sr2=sf.read(temp,dtype='int16')
            if sr2!=sr or not np.array_equal(decoded,pcm):raise RuntimeError('Lossless audio roundtrip failed')
            temp.replace(flac)
            r=dict(trial_id=tid,row=row,signature=signature,audio_path=str(flac.relative_to(ROOT)),
                audio_sha256=sha(flac),original_wav_sha256=sha(wav),pcm16_sha256=hashlib.sha256(pcm.tobytes()).hexdigest(),
                output_samples=len(pcm),raw_transcript=raw,normalized_reference=reference,normalized_hypothesis=hypothesis,
                errors=error.errors,reference_tokens=error.length,substitutions=error.substitutions,
                deletions=error.deletions,insertions=error.insertions,ter=error.error_rate,
                inference_seconds=inference_seconds,asr_seconds=asr_seconds,rng_after_inference=state)
            temp=cache.with_suffix('.tmp');temp.write_text(json.dumps(r,allow_nan=False)+'\n');temp.replace(cache)
            wav.unlink();trials.append(r)
            print(tid,'TER',round(error.error_rate,4),'COMPLETED',len(trials),'/',protocol['expected_trials'],flush=True)
        del model
        if args.device=='cuda':torch.cuda.empty_cache()
    predicted={}
    for corpus in protocol['corpus_counts']:
        path=out/(corpus+'_predicted.csv')
        rows=[{'utterance':t['row']['mixture_utterance']+'-'+t['row']['enrolment_speakers_utterance'],'transcript':t['raw_transcript']} for t in trials if t['row']['source']==corpus]
        pd.DataFrame(rows).to_csv(path,index=False);predicted[corpus]=str(path)
    complete=len(trials)==protocol['expected_trials']
    # Partial debug runs cannot invoke the full-reference evaluator: it would
    # silently score absent predictions as empty hypotheses.
    verification=False
    if complete:
        official_scores=evaluate_TER(str(out/'ground_truth'),predicted)
        official_scores.to_csv(out/'TER.csv',index=False)
        lookup={(t['row']['source'],t['row']['mixture_utterance'],t['row']['enrolment_speakers_utterance']):t for t in trials}
        assert len(official_scores)==1991
        for _,v in official_scores.iterrows():
            t=lookup[(v['source'],v['mixture_utterance'],v['enrolment_speakers_utterance'])]
            assert abs(float(v['wer_or_cer'])-t['ter'])<1e-12 and int(v['transcript_length'])==t['reference_tokens']
        official_mean=float(mean_overall(official_scores,['wer_or_cer']).iloc[0]['wer_or_cer'])
        assert abs(official_mean-statistics.mean(t['ter'] for t in trials))<1e-12
        verification=True
    def summarize(items):
        return dict(trials=len(items),macro_ter=statistics.mean(t['ter'] for t in items),
            errors=sum(t['errors'] for t in items),reference_tokens=sum(t['reference_tokens'] for t in items))
    overall=summarize(trials)
    result=dict(settings=settings,signature=signature,protocol=protocol,complete=complete,completed_trials=len(trials),
        official_evaluator_verified=verification,overall=overall,
        per_corpus={c:summarize([t for t in trials if t['row']['source']==c]) for c in protocol['corpus_counts']},
        per_language={l:summarize([t for t in trials if t['row']['language']==l]) for l in ['en','zh']},
        published_target=0.705,difference_from_published=overall['macro_ter']-.705,
        matches_published_rounded3=complete and f"{overall['macro_ter']:.3f}"=='0.705',
        trials=trials,seconds=time.perf_counter()-started,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        label=args.label,
        scope=('Unchanged model' if is_released else 'Trained project checkpoint '+args.label+' ('+('asymmetric window 512/256' if args.frontend=='asymmetric' else 'window '+str(args.expected_window))+', fixed speaker encoder)')+', all official DEV pairs; TER only, no training. Corpus-wise official initialization/order with continuous saved RNG. Original PCM16 output retained losslessly as FLAC. Benchmarking off after constructor. Public release/tool versions may differ from original experiment.')
    (out/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:result[k] for k in ['complete','completed_trials','overall','per_corpus','per_language','published_target','difference_from_published','matches_published_rounded3','seconds']},indent=2),flush=True)


if __name__=='__main__':main()
