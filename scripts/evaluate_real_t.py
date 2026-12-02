"""Score a frozen REAL-T selection with released or window-aware project weights."""
import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'vendor/wesep-real-tse'),
               str(ROOT/'vendor/real-tse-evaluation'),
               str(ROOT/'vendor/real-tse-evaluation/utils')]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--output-dir',default='outputs/real_t_dev100')
    parser.add_argument('--selection',default='configs/real_t_dev100_selection.json')
    parser.add_argument('--manifest',default='data/real_t_dev100/manifest.json')
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--checkpoint-dir',default='pretrained/spk_emb_causal_100')
    parser.add_argument('--checkpoint-sha256',help='Required pinned weight hash for an adapted checkpoint')
    parser.add_argument('--expected-window',type=int,choices=[256,384,512],default=512)
    parser.add_argument('--frontend',choices=['symmetric','asymmetric'],default='symmetric',help='asymmetric: dual window, analysis 512 / synthesis 256')
    parser.add_argument('--label',default='released32')
    parser.add_argument('--mixture-reference',help='Verified prior report supplying unchanged mixture ASR only')
    parser.add_argument('--limit',type=int,help='Positive debugging limit; never a completed 100-trial result')
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('--threads must be positive')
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
    from meeteval.wer.wer.siso import siso_word_error_rate
    from score_local_example import align_words
    from frontend_policy import load_project_extractor, frontend_settings

    torch.set_num_threads(args.threads)
    started = time.perf_counter()
    selection_path = ROOT/args.selection
    selection = json.loads(selection_path.read_text())
    manifest = json.loads((ROOT/args.manifest).read_text())
    if manifest['selection_sha256'] != sha(selection_path):
        raise RuntimeError('Selection changed after downloading; do not silently reuse data')
    files = {x['source_path']:x for x in manifest['files']}
    for entry in files.values():
        if sha(ROOT/entry['path']) != entry['sha256']:
            raise RuntimeError('Source audio checksum mismatch: '+entry['path'])
    released = ROOT/'pretrained/spk_emb_causal_100'
    checkpoint = ROOT/args.checkpoint_dir
    provenance = json.loads((ROOT/'configs/spk_emb_causal_100.json').read_text())
    for name,expected in provenance['sha256'].items():
        if sha(released/name) != expected:
            raise RuntimeError('Checkpoint checksum mismatch: '+name)
    checkpoint_hashes={name:sha(checkpoint/name) for name in ['config.yaml','avg_model.pt']}
    is_released=checkpoint.resolve()==released.resolve()
    if not is_released and not args.checkpoint_sha256:
        parser.error('--checkpoint-sha256 is required for adapted weights')
    if args.checkpoint_sha256 and checkpoint_hashes['avg_model.pt']!=args.checkpoint_sha256:
        raise RuntimeError('Adapted checkpoint differs from its pinned hash')
    model_dir = ROOT/'pretrained/asr/sherpa-onnx-zipformer-gigaspeech-2023-12-12'
    model_files = {Path(v).name:sha(Path(v)) for v in _discover_files(model_dir).values()}
    previous = json.loads((ROOT/'results/2026-11-07/scoring/results.json').read_text())
    if model_files != previous['model_files']:
        raise RuntimeError('ASR weights differ from the pinned first scoring run')
    code_sha256 = {name:sha(ROOT/'scripts'/name) for name in ['evaluate_real_t.py','frontend_policy.py','download_real_t_selection.py','select_real_t_dev100.py']}
    settings = dict(selection_sha256=sha(selection_path), checkpoint=checkpoint_hashes,
        asr_model_files=model_files, asr='zipformer-en', decoding='greedy_search',
        precision='fp32', device=args.device, asr_device='cpu', threads=args.threads, seed_per_trial=42,
        enrollment_device='cpu', tf32=False,
        output_normalization=True, vad=False, torch=torch.__version__,
        sherpa_onnx=sherpa_onnx.__version__,
        evaluator_source_sha256=sha(ROOT/'configs/evaluation_source.json'),
        script_sha256=sha(Path(__file__)), frontend_policy_sha256=code_sha256['frontend_policy.py'],
        label=args.label, expected_window=args.expected_window,
        **({'frontend_type':'asymmetric_dual'} if args.frontend=='asymmetric' else {}),
        inference_source_sha256={name:sha(ROOT/'vendor'/name) for name in [
            'wesep-real-tse/wesep/cli/extractor.py',
            'real-tse-evaluation/utils/calculate_TER.py',
            'real-tse-evaluation/utils/asr_metrics.py']})
    reference_trials={}
    if args.mixture_reference:
        reference_path=ROOT/args.mixture_reference
        reference=json.loads(reference_path.read_text())
        if not reference['complete'] or reference['completed_trials']!=len(selection['trials']):
            raise RuntimeError('Incomplete mixture reference')
        for key in ['selection_sha256','asr_model_files','asr','decoding','asr_device','threads',
                    'sherpa_onnx','evaluator_source_sha256']:
            if reference['settings'][key]!=settings[key]:
                raise RuntimeError('Mixture reference setting mismatch: '+key)
        if reference['data_manifest']!=manifest:
            raise RuntimeError('Mixture reference input manifest mismatch')
        reference_trials={t['trial_id']:t for t in reference['trials']}
        if set(reference_trials)!={t['trial_id'] for t in selection['trials']}:
            raise RuntimeError('Mixture reference trial coverage mismatch')
        settings['mixture_reference_sha256']=sha(reference_path)
    signature = hashlib.sha256(json.dumps(settings,sort_keys=True).encode()).hexdigest()
    out = ROOT/args.output_dir
    (out/'trials').mkdir(parents=True,exist_ok=True)
    (out/'audio').mkdir(exist_ok=True)
    (out/'ground_truth').mkdir(exist_ok=True)
    selected=selection['trials']
    if args.limit is not None:
        if args.limit<=0:parser.error('--limit must be positive')
        selected=selected[:args.limit]
    rows = [t['row'] for t in selected]
    if len({r['mixture_utterance'] for r in rows})!=len(rows):
        raise RuntimeError('Selection contains repeated mixtures')
    pd.DataFrame(rows).to_csv(out/'ground_truth/AMI_meta.csv',index=False)
    extractor = wesep.load_model_local(str(checkpoint)) if is_released else load_project_extractor(checkpoint)
    frontend=frontend_settings(extractor.model)
    if args.frontend=='asymmetric':
        # Asymmetric dual window (Mia Lapiere): analysis 512, synthesis 256.
        if (frontend['window'],frontend['analysis_window'],frontend['synthesis_window'])!=('asymmetric_dual',512,256):
            raise RuntimeError('Restored frontend is not the asymmetric dual window')
    elif frontend['window']!='periodic_hann' or frontend['analysis_window']!=args.expected_window or frontend['synthesis_window']!=args.expected_window:
        raise RuntimeError('Restored active window does not match protocol')
    initial_state=torch.load(released/'avg_model.pt',map_location='cpu',weights_only=True)['models'][0]
    encoder_state=extractor.model.spk_ft.encoder.state_dict()
    for key,value in encoder_state.items():
        if not torch.equal(value.cpu(),initial_state['spk_ft.encoder.'+key]):
            raise RuntimeError('Speaker encoder changed: '+key)
    del initial_state
    cpu_embedding=copy.deepcopy(extractor.model.spk_ft.spkemb).cpu().eval()
    if args.device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    extractor.set_device(args.device)
    extractor.set_vad(False)
    extractor.set_output_norm(True)
    asr = get_asr_model('zipformer-en',device='cpu',model_path=str(model_dir),
                        num_threads=args.threads,int8=False)
    results = []
    for trial in selected:
        trial_id,row = trial['trial_id'],trial['row']
        cache = out/'trials'/(trial_id+'.json')
        output_wav = out/'audio'/(trial_id+'.wav')
        if cache.exists():
            result = json.loads(cache.read_text())
            if result['signature']!=signature or sha(output_wav)!=result['output_sha256']:
                raise RuntimeError('Cached run settings/audio changed; choose a new output directory')
            if result['row']!=row:
                raise RuntimeError('Cached trial pairing changed')
            results.append(result)
            print('Reused',trial_id,flush=True)
            continue
        mixture = files['REAL-T-dev/mixtures/'+row['mixture_utterance']+'.wav']
        enrollment = files['REAL-T-dev/enrolment_speakers/'+row['enrolment_speakers_utterance']+'.wav']
        torch.manual_seed(42)
        # CPU embedding preserves the pilot's seeded enrollment dither on either device.
        import torchaudio
        began = time.perf_counter()
        enroll_audio,enroll_sr=torchaudio.load(str(ROOT/enrollment['path']))
        if enroll_sr!=16000:raise RuntimeError('Unexpected enrollment rate')
        with torch.no_grad():
            embedding=cpu_embedding.compute(enroll_audio).to(args.device)
        embedding_sha256=hashlib.sha256(embedding.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
        original_compute=extractor.model.spk_ft.spkemb.compute
        extractor.model.spk_ft.spkemb.compute=lambda *_a,**_k:embedding
        try:
            speech=extractor.extract_speech(str(ROOT/mixture['path']),str(ROOT/enrollment['path']))
            if args.device=='cuda':torch.cuda.synchronize()
        finally:
            extractor.model.spk_ft.spkemb.compute=original_compute
        extraction_seconds = time.perf_counter()-began
        hop = extractor.model.sep_model.stft.hop_length
        expected_samples = mixture['samples'] // hop * hop
        if speech is None or speech.shape!=(1,expected_samples):
            raise RuntimeError('Unexpected extraction length: '+trial_id)
        audio = speech[0].detach().cpu().numpy()
        if not np.isfinite(audio).all() or not np.any(audio):
            raise RuntimeError('Invalid extraction: '+trial_id)
        sf.write(output_wav,audio,16000,subtype='PCM_16')
        reference = normalizer_for_transcript(row['ground_truth_transcript'],'Ground Truth','en')
        if not reference.split():
            raise RuntimeError('Empty normalized reference: '+trial_id)
        result = dict(trial_id=trial_id,pilot_trial_id=trial.get('pilot_trial_id'),signature=signature,row=row,
            output_sha256=sha(output_wav),extraction_seconds=extraction_seconds,
            embedding_sha256=embedding_sha256,
            output_samples=len(audio), trailing_input_samples_without_output=mixture['samples']-len(audio),
            normalized_reference=reference,conditions={})
        for condition,path in [('mixture',ROOT/mixture['path']),('extracted',output_wav)]:
            if condition=='mixture' and reference_trials:
                old=reference_trials[trial_id]
                if old['row']!=row or old['normalized_reference']!=reference:
                    raise RuntimeError('Mixture reference pairing/transcript mismatch: '+trial_id)
                value=copy.deepcopy(old['conditions']['mixture'])
                _,edits=align_words(reference,value['normalized_hypothesis'])
                if edits!=value['errors'] or len(reference.split())!=value['reference_words']:
                    raise RuntimeError('Mixture reference edit counts invalid: '+trial_id)
                value['reused_from_report_sha256']=settings['mixture_reference_sha256']
                result['conditions'][condition]=value
                continue
            began = time.perf_counter()
            raw = asr.transcribe(str(path),language='en')
            elapsed = time.perf_counter()-began
            hypothesis = normalizer_for_transcript(raw,'Predicted','en')
            error = siso_word_error_rate(reference,hypothesis)
            _,edits = align_words(reference,hypothesis)
            if edits != error.errors:
                raise RuntimeError('Alignment/count mismatch: '+trial_id)
            result['conditions'][condition] = dict(raw_transcript=raw,
                normalized_hypothesis=hypothesis,wer=error.error_rate,
                errors=error.errors,reference_words=error.length,
                substitutions=error.substitutions,deletions=error.deletions,
                insertions=error.insertions,asr_seconds=elapsed)
        cache.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        results.append(result)
        print(trial_id,'WER',round(result['conditions']['mixture']['wer'],4),'->',
              round(result['conditions']['extracted']['wer'],4),flush=True)

    aggregate = {}
    for condition in ('mixture','extracted'):
        prediction_dir = out/condition
        prediction_dir.mkdir(exist_ok=True)
        predictions = [dict(utterance=r['row']['mixture_utterance']+'-'+r['row']['enrolment_speakers_utterance'],
                            transcript=r['conditions'][condition]['raw_transcript']) for r in results]
        predicted_path = prediction_dir/'predicted.csv'
        pd.DataFrame(predictions).to_csv(predicted_path,index=False)
        official = evaluate_TER(str(out/'ground_truth'),{'AMI':str(predicted_path)})
        official.to_csv(prediction_dir/'TER.csv',index=False)
        if len(official)!=len(rows):
            raise RuntimeError('Official evaluator row count differs')
        for i,result in enumerate(results):
            value = result['conditions'][condition]
            if abs(float(official.iloc[i]['wer_or_cer'])-value['wer'])>1e-12:
                raise RuntimeError('Official TER differs: '+result['trial_id'])
            if int(official.iloc[i]['transcript_length'])!=value['reference_words']:
                raise RuntimeError('Official reference length differs')
        counts = {key:sum(r['conditions'][condition][key] for r in results)
                  for key in ('errors','reference_words','substitutions','deletions','insertions')}
        aggregate[condition] = dict(**counts,corpus_wer=counts['errors']/counts['reference_words'],
            mean_trial_wer=statistics.mean(r['conditions'][condition]['wer'] for r in results),
            median_trial_wer=statistics.median(r['conditions'][condition]['wer'] for r in results))
    delta = [r['conditions']['mixture']['wer']-r['conditions']['extracted']['wer'] for r in results]
    report = dict(settings=settings,signature=signature,selection=selection,
        data_manifest=manifest,checkpoint=provenance,
        evaluation_source=json.loads((ROOT/'configs/evaluation_source.json').read_text()),
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        platform=platform.platform(),python=platform.python_version(),trials=results,
        aggregate=aggregate,improved_trials=sum(x>1e-12 for x in delta),
        tied_trials=sum(abs(x)<=1e-12 for x in delta),worse_trials=sum(x < -1e-12 for x in delta),
        absolute_wer_reduction_percentage_points=100*(aggregate['mixture']['corpus_wer']-aggregate['extracted']['corpus_wer']),
        total_audio_seconds=sum(float(r['mixture_duration']) for r in rows),
        total_script_seconds=time.perf_counter()-started,
        scope='Frozen English DEV/AMI selection; offline inference with CPU-seeded enrollment, optional CUDA separation. No DEV training, no speaker-similarity/F1/DNSMOS scoring. Adapted checkpoints are 512-update synthetic-training pilots, not converged models.',
        checkpoint_dir=args.checkpoint_dir, model_label=args.label, frontend=frontend,
        speaker_encoder_matches_released=True,
        completed_trials=len(results),expected_trials=len(selection['trials']),complete=len(results)==len(selection['trials']),
        device_name=torch.cuda.get_device_name(0) if args.device=='cuda' else platform.processor(),
        code_sha256=code_sha256,output_dir=args.output_dir)
    (out/'results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    with (out/'summary.csv').open('w',newline='') as f:
        columns=['trial_id','recording','speaker','duration_seconds','reference_words',
                 'mixture_wer','extracted_wer','mixture_errors','extracted_errors']
        writer=csv.DictWriter(f,fieldnames=columns)
        writer.writeheader()
        for r in results:
            writer.writerow(dict(trial_id=r['trial_id'],recording=r['row']['mixture_utterance'].split('_mixture_')[0],
                speaker=r['row']['speaker'],duration_seconds=r['row']['mixture_duration'],
                reference_words=r['conditions']['mixture']['reference_words'],
                mixture_wer=r['conditions']['mixture']['wer'],extracted_wer=r['conditions']['extracted']['wer'],
                mixture_errors=r['conditions']['mixture']['errors'],extracted_errors=r['conditions']['extracted']['errors']))
    print(json.dumps(dict(aggregate=aggregate,improved=report['improved_trials'],tied=report['tied_trials'],
                         worse=report['worse_trials']),indent=2),flush=True)


if __name__ == '__main__':
    main()
