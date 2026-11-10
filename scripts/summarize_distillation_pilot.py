"""Audit matched training, independent waveform scores and fixed-panel WER."""
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path
import shutil
import statistics

import numpy as np
import yaml
from score_local_example import align_words
from summarize_voxceleb_teacher import si_sdr

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'runs/distillation_pilot_20261109'
CACHE=ROOT/'outputs/distillation_pilot_20261109'
OUT=ROOT/'results/2026-11-09-distillation-pilot'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):return json.loads(Path(path).read_text())


def traces(path):return [json.loads(l) for l in path.read_text().splitlines()]


def aggregate(trials,condition):
    values=[t['conditions'][condition] for t in trials]
    fields=['errors','reference_words','substitutions','deletions','insertions']
    counts={k:sum(v[k] for v in values) for k in fields}
    return dict(**counts,corpus_wer=counts['errors']/counts['reference_words'],mean_trial_wer=statistics.mean(v['wer'] for v in values))


def main():
    import torch
    torch.set_num_threads(4)
    protocol=read(ROOT/'configs/distillation_pilot/protocol.json')
    status=read(CACHE/'run_status.json');assert status['complete']
    assert status['protocol_sha256']==sha(ROOT/'configs/distillation_pilot/protocol.json')
    assert all(s['returncode']==0 for s in status['stages'])
    for name,digest in status.get('runtime_supplements',{}).items():assert sha(ROOT/name)==digest,name
    if status.get('runtime_supplements'):
        assert status['runtime_environment']['PYTORCH_CUDA_ALLOC_CONF']=='expandable_segments:True'
        assert read(CACHE/'allocator_preflight_checks.json')['passed']
        allocator_comparison=read(CACHE/'allocator_probe_comparison.json')
        assert all(v['checkpoint_bytes_identical'] for stages in allocator_comparison.values() for v in stages.values())
    assert read(CACHE/'preflight_checks.json')['passed']
    for name,digest in protocol['executed_sources_sha256'].items():assert sha(ROOT/name)==digest,name
    for name,digest in protocol['config_sha256'].items():assert sha(ROOT/name)==digest,name
    inputs=read(CACHE/'inputs.json');targets=read(CACHE/'targets.json')
    assert inputs['complete'] and targets['complete'] and inputs['batches']==targets['batches']==512
    assert targets['inputs_report_sha256']==sha(CACHE/'inputs.json')
    assert targets['teacher_updates']==0 and targets['teacher_weights_unchanged'] and targets['teacher_gradients_absent']
    assert inputs['initial_checkpoint_sha256']==protocol['initial_checkpoint_sha256']['avg_model.pt']
    assert targets['teacher_checkpoint_sha256']==protocol['teacher_checkpoint_sha256']
    assert inputs['data_manifest_sha256']==protocol['data_manifest_sha256']
    train_targets={(r['epoch'],r['step']):r for r in targets['rows']}
    target_metric_delta=0.
    for row in targets['rows']:
        assert sha(ROOT/row['path'])==row['sha256'] and sha(ROOT/row['teacher_path'])==row['teacher_sha256']
        with np.load(ROOT/row['path'],allow_pickle=False) as arrays,np.load(ROOT/row['teacher_path'],allow_pickle=False) as prediction:
            score=si_sdr(prediction['prediction'],arrays['target'])
            target_metric_delta=max(target_metric_delta,float(np.max(np.abs(score-row['teacher_si_sdr_db']))))
    assert target_metric_delta<1e-6
    reference_path=ROOT/'outputs/voxceleb_teacher_20261109/student_synthetic.json'
    reference=read(reference_path);assert reference['complete']
    assert reference['checkpoint_sha256']==protocol['initial_checkpoint_sha256']['avg_model.pt']
    val_rows=reference['trials'];assert len(val_rows)==500
    initial=torch.load(ROOT/'runs/matched_windows_20261109/short16/avg_model.pt',map_location='cpu',weights_only=True)['models'][0]
    old_real_path=ROOT/'outputs/real_t_checkpoint_comparison_20261109/short16/results.json'
    old_real=read(old_real_path);assert old_real['complete']
    assert old_real['settings']['checkpoint']['avg_model.pt']==protocol['initial_checkpoint_sha256']['avg_model.pt']
    assert Path(old_real['output_dir']).as_posix().endswith('outputs/real_t_checkpoint_comparison_20261109/short16')
    for trial in old_real['trials']:
        assert sha(old_real_path.parent/'audio'/(trial['trial_id']+'.wav'))==trial['output_sha256']
    records={};configs=[];summaries={};synthetic_csv=[];real_reports={};raw_checkpoint_records={}
    for arm,alpha in [('clean',0.),('distilled',.25)]:
        directory=RUN/arm
        config=yaml.safe_load((ROOT/f'configs/distillation_pilot/{arm}_first.yaml').read_text())
        canonical=deepcopy(config);canonical.pop('exp_dir');canonical['distillation']['alpha']=0.;configs.append(canonical)
        stage_reports={stage:read(directory/(stage+'_metrics.json')) for stage in ['first','resume']}
        combined=[];checkpoint_rows=[]
        for stage,report in stage_reports.items():
            assert report['completed'] and report['gradient_checks']==256 and report['encoder_state_unchanged']
            assert report['teacher_targets_report_sha256']==sha(CACHE/'targets.json')
            assert report['distillation']['alpha']==alpha
            assert report['frontend']['analysis_window']==report['frontend']['synthesis_window']==256
            assert report['frontend']['fft_size']==512 and report['frontend']['hop_length']==128
            for name,digest in report['code_sha256'].items():assert sha(ROOT/'scripts'/name)==digest
            for name,digest in report['vendor_sha256'].items():assert sha(ROOT/'vendor/wesep-real-tse'/name)==digest
            path=directory/(stage+'_batches.jsonl');assert sha(path)==report['trace_sha256'];combined.extend(traces(path))
            for info in report['checkpoints']:
                file=ROOT/info['path'];assert sha(file)==info['sha256']
                checkpoint=torch.load(file,map_location='cpu',weights_only=True)
                assert checkpoint['models'][0].keys()==initial.keys()
                assert checkpoint['project_distillation']==dict(config['distillation'],teacher_targets_report_sha256=sha(CACHE/'targets.json'))
                for k,v in initial.items():
                    if k.startswith('spk_ft.encoder.'):assert torch.equal(v,checkpoint['models'][0][k]),k
                assert all(torch.isfinite(v).all() for v in checkpoint['models'][0].values())
                expected=256 if stage=='first' else 512
                steps={int(v['step']) for v in checkpoint['optimizers'][0]['state'].values() if 'step' in v}
                assert steps=={expected}
                checkpoint_rows.append(dict(stage=stage,path=info['path'],sha256=info['sha256'],optimizer_steps=expected,
                                            learning_rate=checkpoint['optimizers'][0]['param_groups'][0]['lr']))
                del checkpoint
        assert stage_reports['first']['strict_initial_state_equal']
        assert all(stage_reports['resume']['resume_checks'].values())
        assert stage_reports['resume']['restored_optimizer_steps']['min']==stage_reports['resume']['restored_optimizer_steps']['max']==256
        records[arm]=combined
        train=[r for r in combined if r['phase']=='train'];assert len(train)==512
        for r in train:
            cached=train_targets[(r['epoch'],r['step'])]
            assert r['key']==cached['key'] and r['tensor_sha256']==cached['tensor_sha256']
            assert r['encoder_input_sha256']==cached['encoder_input_sha256'] and r['teacher_sha256']==cached['teacher_sha256']
            assert r['alpha']==alpha
            assert np.allclose(r['losses'],np.array(r['clean_losses'])+alpha*np.array(r['teacher_losses']),atol=3e-6,rtol=1e-6)
        means={};max_metric_delta=0.
        for epoch in [0,1,2]:
            rows=[r for r in combined if r['phase'] in ['baseline_val','val'] and r['epoch']==epoch];assert len(rows)==500
            for row,old in zip(rows,val_rows):
                assert row['key']==old['key'] and row['tensor_sha256']==old['tensor_sha256']
                assert row['encoder_input_sha256']==old['encoder_input_sha256'] and row['scored_samples']==old['scored_samples']
                assert 'teacher_losses' not in row and 'alpha' not in row
                if epoch==0:assert np.max(np.abs(-np.array(row['losses'])-old['student_si_sdr_db']))<1e-4
                if epoch==2:
                    assert sha(ROOT/row['output_path'])==row['output_sha256']
                    file=ROOT/old['cache_path'];assert sha(file)==old['cache_sha256']
                    with np.load(file,allow_pickle=False) as arrays,np.load(ROOT/row['output_path'],allow_pickle=False) as predictions:
                        score=si_sdr(predictions['prediction'],arrays['target'][...,:row['scored_samples']])
                    max_metric_delta=max(max_metric_delta,float(np.max(np.abs(score+row['losses']))))
                    synthetic_csv.append(dict(arm=arm,mixture=row['key'][0],target1=-row['losses'][0],target2=-row['losses'][1]))
            means[epoch]=statistics.mean(-r['mean_loss'] for r in rows)
        assert max_metric_delta<1e-3
        for record in stage_reports['first']['validation']+stage_reports['resume']['validation']:
            assert abs(record['si_sdr_db']-means[record['epoch']])<1e-6
        summaries[arm]=dict(validation_si_sdr_db=means,final_si_sdr_db=means[2],
                            final_minus_initial_db=means[2]-means[0],independent_numpy_max_abs_difference=max_metric_delta,
                            train_clean_loss=statistics.mean(statistics.mean(r['clean_losses']) for r in train),
                            train_teacher_loss=statistics.mean(statistics.mean(r['teacher_losses']) for r in train),
                            train_combined_loss=statistics.mean(r['mean_loss'] for r in train),
                            frontend=stage_reports['first']['frontend'],checkpoints=checkpoint_rows)
        raw_checkpoint_records[arm]=checkpoint_rows
        real=read(CACHE/'real_t'/arm/'results.json');assert real['complete'] and real['completed_trials']==100
        assert Path(real['output_dir']).as_posix().endswith('outputs/distillation_pilot_20261109/real_t/'+arm)
        assert real['settings']['checkpoint']['avg_model.pt']==sha(directory/'avg_model.pt')
        assert real['data_manifest']==old_real['data_manifest']
        for key in ['asr_model_files','asr','decoding','precision','asr_device','threads','seed_per_trial','enrollment_device','tf32','output_normalization','vad','torch','sherpa_onnx']:
            assert real['settings'][key]==old_real['settings'][key],key
        for row,old in zip(real['trials'],old_real['trials']):
            assert row['row']==old['row'] and row['normalized_reference']==old['normalized_reference']
            assert row['output_samples']==old['output_samples'] and row['embedding_sha256']==old['embedding_sha256']
            assert row['conditions']['mixture']['reused_from_report_sha256']==sha(old_real_path)
            for field in ['raw_transcript','normalized_hypothesis','wer','errors','reference_words','substitutions','deletions','insertions']:
                assert row['conditions']['mixture'][field]==old['conditions']['mixture'][field]
            assert sha(CACHE/'real_t'/arm/'audio'/(row['trial_id']+'.wav'))==row['output_sha256']
            for condition in ['mixture','extracted']:
                value=row['conditions'][condition];_,errors=align_words(row['normalized_reference'],value['normalized_hypothesis'])
                assert errors==value['errors']==sum(value[k] for k in ['substitutions','deletions','insertions'])
                assert value['reference_words']==len(row['normalized_reference'].split())
                assert abs(errors/value['reference_words']-value['wer'])<1e-12
        real_reports[arm]=real;summaries[arm]['real_t']=aggregate(real['trials'],'extracted')
        for field,value in summaries[arm]['real_t'].items():
            assert abs(value-real['aggregate']['extracted'][field])<1e-12
        for condition in ['mixture','extracted']:
            with (CACHE/'real_t'/arm/condition/'TER.csv').open() as file:official=list(csv.DictReader(file))
            assert len(official)==100
            for row,checked in zip(real['trials'],official):
                assert abs(float(checked['wer_or_cer'])-row['conditions'][condition]['wer'])<1e-12
                assert int(checked['transcript_length'])==row['conditions'][condition]['reference_words']
    assert configs[0]==configs[1],'An unintended configuration difference exists'
    for a,b in zip(records['clean'],records['distilled']):
        for key in ['phase','epoch','step','key','tensor_sha256','encoder_input_sha256','shapes','scored_samples']:
            assert a[key]==b[key],key
        if a['phase']=='train':
            assert a['teacher_sha256']==b['teacher_sha256'] and a['learning_rate']==b['learning_rate']
    first_train={arm:next(r for r in records[arm] if r['phase']=='train') for arm in records}
    assert first_train['clean']['clean_losses']==first_train['distilled']['clean_losses']
    final={arm:[r for r in records[arm] if r['phase']=='val' and r['epoch']==2] for arm in records}
    improvements=[a-b for clean,kd in zip(final['clean'],final['distilled']) for a,b in zip(clean['losses'],kd['losses'])]
    by_family={};real_csv=[];diff=[]
    for clean,kd,old in zip(real_reports['clean']['trials'],real_reports['distilled']['trials'],old_real['trials']):
        assert clean['trial_id']==kd['trial_id']==old['trial_id']
        delta=kd['conditions']['extracted']['errors']-clean['conditions']['extracted']['errors'];diff.append(delta)
        family=clean['row']['mixture_utterance'].split('_mixture_')[0][:-1]
        by_family.setdefault(family,dict(trials=0,initial_errors=0,clean_errors=0,distilled_errors=0,reference_words=0))
        group=by_family[family];group['trials']+=1;group['reference_words']+=clean['conditions']['extracted']['reference_words']
        group['initial_errors']+=old['conditions']['extracted']['errors']
        group['clean_errors']+=clean['conditions']['extracted']['errors'];group['distilled_errors']+=kd['conditions']['extracted']['errors']
        real_csv.append(dict(trial_id=clean['trial_id'],meeting_family=family,
            reference_words=clean['conditions']['extracted']['reference_words'],initial_errors=old['conditions']['extracted']['errors'],
            clean_errors=clean['conditions']['extracted']['errors'],distilled_errors=kd['conditions']['extracted']['errors']))
    for group in by_family.values():
        for arm in ['initial','clean','distilled']:group[arm+'_wer']=group[arm+'_errors']/group['reference_words']
    inference=read(CACHE/'inference_checks.json');assert inference['passed'] and inference['complete']
    for arm in summaries:
        assert inference['models'][arm]['checkpoint_sha256']==sha(RUN/arm/'avg_model.pt')
        assert inference['models'][arm]['released_prefix_unchanged']
    report=dict(passed=True,complete=True,additional_updates_per_arm=512,
        distinct_training_mixtures=inputs['distinct_mixtures'],arms=summaries,
        initial_student=dict(synthetic_si_sdr_db=reference['mean_si_sdr_db'],real_t=aggregate(old_real['trials'],'extracted')),
        distilled_minus_clean_si_sdr_db=summaries['distilled']['final_si_sdr_db']-summaries['clean']['final_si_sdr_db'],
        synthetic_pairwise=dict(improved_targets=sum(v>0 for v in improvements),
                                tied_targets=sum(v==0 for v in improvements),worse_targets=sum(v<0 for v in improvements)),
        distilled_wer_reduction_percentage_points=100*(summaries['clean']['real_t']['corpus_wer']-summaries['distilled']['real_t']['corpus_wer']),
        real_t_pairwise=dict(improved=sum(d<0 for d in diff),tied=sum(d==0 for d in diff),worse=sum(d>0 for d in diff),fewer_errors=-sum(diff)),
        meeting_families=by_family,teacher_cache=dict(batches=512,teacher_mean_training_si_sdr_db=targets['teacher_mean_si_sdr_db'],
            initial_student_mean_training_si_sdr_db=targets['initial_student_mean_si_sdr_db'],independent_numpy_max_abs_difference=target_metric_delta),
        checks=dict(config_difference_only_teacher_weight_and_output_directory=True,all_actual_batches_features_and_lrs_match=True,
            final_raw_validation_scores_independently_recomputed=True,real_t_audio_and_edits_independently_verified=True,
            initial_state_exact=True,frozen_encoders_unchanged=True,resume_exact=True,final_optimizer_steps=512,
            teacher_weights_unchanged=True,teacher_gradients_absent=True,validation_teacher_loss_absent=True,
            student_state_layout_unchanged=True,trained_streaming_and_future_prefix_checks=True),
        protocol_sha256=sha(ROOT/'configs/distillation_pilot/protocol.json'),script_sha256=sha(Path(__file__)),
        independent_metric_sources_sha256={name:sha(ROOT/'scripts'/name) for name in ['score_local_example.py','summarize_voxceleb_teacher.py']},
        limitations=['Single seed, bounded512-update continued-training pilot, fixedalpha0.25; not convergence or a coefficient search.',
            'Teacher sees only the exact three-second training crop; future context within crop is unavailable to the causal student.',
            'DEV sets have already been inspected;100 related AMI mixtures cover only four meeting families.',
            'Offline peak normalization for WER; not a deployable streaming gain policy or end-to-end latency measurement.',
            'Adding teacher loss changes the total gradient; this tests the declared combined objective.'])
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'analysis.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    for label,rows in [('synthetic_scores',synthetic_csv),('real_t_scores',real_csv)]:
        with (OUT/(label+'.csv')).open('w',newline='') as file:
            writer=csv.DictWriter(file,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    for name in ['run_status.json','preflight_checks.json','allocator_preflight_checks.json','allocator_probe_comparison.json',
                 'launch_record.json','inputs.json','targets.json','inference_checks.json']:
        if (CACHE/name).exists():shutil.copy2(CACHE/name,OUT/name)
    if (CACHE/'failed_attempts').exists():shutil.copytree(CACHE/'failed_attempts',OUT/'failed_attempts',dirs_exist_ok=True)
    shutil.copy2(ROOT/'configs/distillation_pilot/protocol.json',OUT/'protocol.json')
    for source,name in [('provenance.json','teacher_checkpoint_provenance.json'),('config.yaml','teacher_config.yaml'),
                         ('source/source_provenance.json','teacher_legacy_source_provenance.json')]:
        shutil.copy2(ROOT/'pretrained/bsrnn_ecapa_vox1'/source,OUT/name)
    shutil.copytree(ROOT/'configs/distillation_pilot',OUT/'configs',dirs_exist_ok=True)
    for arm in ['clean','distilled']:
        destination=OUT/arm;destination.mkdir(exist_ok=True)
        for name in ['first_metrics.json','resume_metrics.json','first_batches.jsonl','resume_batches.jsonl','config.yaml']:
            shutil.copy2(RUN/arm/name,destination/name)
        shutil.copytree(CACHE/'real_t'/arm/'ground_truth',destination/'real_t/ground_truth',dirs_exist_ok=True)
        shutil.copy2(CACHE/'real_t'/arm/'results.json',destination/'real_t/results.json')
        for condition in ['mixture','extracted']:
            shutil.copytree(CACHE/'real_t'/arm/condition,destination/'real_t'/condition,dirs_exist_ok=True)
    source=OUT/'source';source.mkdir(exist_ok=True)
    for name in [*protocol['executed_sources_sha256'],*status.get('runtime_supplements',{}),'scripts/summarize_distillation_pilot.py',
                 'scripts/score_local_example.py','scripts/summarize_voxceleb_teacher.py']:
        shutil.copy2(ROOT/name,source/Path(name).name)
    print(json.dumps({k:report[k] for k in ['passed','additional_updates_per_arm','arms','distilled_minus_clean_si_sdr_db',
        'distilled_wer_reduction_percentage_points','real_t_pairwise','meeting_families']},indent=2),flush=True)


if __name__=='__main__':main()
