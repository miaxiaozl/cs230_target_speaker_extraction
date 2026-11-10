"""Audit all teacher/student predictions and save compact comparison evidence."""
import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path
import shutil
import statistics

import numpy as np
from score_local_example import align_words

ROOT=Path(__file__).resolve().parents[1]


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def si_sdr(prediction,target):
    a=prediction.astype('float64');b=target.astype('float64')
    a-=a.mean(-1,keepdims=True);b-=b.mean(-1,keepdims=True)
    scaled=(a*b).sum(-1,keepdims=True)/((b*b).sum(-1,keepdims=True)+1e-8)*b
    noise=a-scaled
    return (10*np.log10(((scaled*scaled).sum(-1)+1e-8)/((noise*noise).sum(-1)+1e-8))).reshape(-1)


def aggregate(trials,condition):
    counts={k:sum(t['conditions'][condition][k] for t in trials)
            for k in ['errors','reference_words','substitutions','deletions','insertions']}
    return dict(**counts,corpus_wer=counts['errors']/counts['reference_words'],
                mean_trial_wer=statistics.mean(t['conditions'][condition]['wer'] for t in trials))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',default='outputs/voxceleb_teacher_20261109')
    parser.add_argument('--output',default='results/2026-11-09-voxceleb-teacher')
    args=parser.parse_args();run=ROOT/args.run_dir;out=ROOT/args.output
    protocol_path=ROOT/'configs/voxceleb_teacher_comparison.json'
    protocol=json.loads(protocol_path.read_text())
    for name,digest in protocol['source_sha256'].items():assert sha(ROOT/'scripts'/name)==digest,name
    status=json.loads((run/'run_status.json').read_text());assert status['complete']
    assert all(s['returncode']==0 for s in status['stages'])
    assert status['protocol_sha256']==sha(protocol_path)
    student=json.loads((run/'student_synthetic.json').read_text())
    teacher=json.loads((run/'teacher_synthetic.json').read_text())
    real=json.loads((run/'teacher_real_t.json').read_text())
    assert student['complete'] and teacher['complete'] and real['complete']
    assert len(student['trials'])==len(teacher['trials'])==500 and len(real['trials'])==100
    assert teacher['student_report_sha256']==sha(run/'student_synthetic.json')
    assert teacher['checkpoint_sha256']==real['checkpoint_sha256']==protocol['teacher']['weights_sha256']
    assert student['checkpoint_sha256']==protocol['student']['weights_sha256']
    assert teacher['gradient_updates']==real['gradient_updates']==0
    max_teacher_error=0.;max_student_error=0.;syn_rows=[]
    for s,t in zip(student['trials'],teacher['trials']):
        assert s['index']==t['index'] and s['key']==t['key'] and s['speakers']==t['speakers']
        assert s['tensor_sha256']==t['input_sha256']
        assert s['encoder_input_sha256']==t['features_sha256']
        assert s['scored_samples']==t['scored_samples']
        cache=ROOT/s['cache_path'];prediction=ROOT/t['output_path']
        assert sha(cache)==s['cache_sha256'] and sha(prediction)==t['output_sha256']
        with np.load(cache,allow_pickle=False) as arrays,np.load(prediction,allow_pickle=False) as predictions:
            n=s['scored_samples'];target=arrays['target'][...,:n]
            left=si_sdr(arrays['student_output'],target)
            right=si_sdr(predictions['prediction'][...,:n],target)
        max_student_error=max(max_student_error,float(np.max(np.abs(left-s['student_si_sdr_db']))))
        max_teacher_error=max(max_teacher_error,float(np.max(np.abs(right-t['teacher_si_sdr_db']))))
        assert max_student_error<1e-3 and max_teacher_error<1e-3
        syn_rows.append(dict(mixture=s['key'][0],student_target1=s['student_si_sdr_db'][0],
                             student_target2=s['student_si_sdr_db'][1],teacher_target1=t['teacher_si_sdr_db'][0],
                             teacher_target2=t['teacher_si_sdr_db'][1],scored_samples=n,
                             gain_db=statistics.mean(t['teacher_si_sdr_db'])-statistics.mean(s['student_si_sdr_db'])))
    syn_student=statistics.mean(v for s in student['trials'] for v in s['student_si_sdr_db'])
    syn_teacher=statistics.mean(v for t in teacher['trials'] for v in t['teacher_si_sdr_db'])
    assert abs(syn_student-student['mean_si_sdr_db'])<1e-10
    assert abs(syn_teacher-teacher['teacher_mean_si_sdr_db'])<1e-10
    assert max(s['prior_loss_max_abs_difference'] for s in student['trials'])<1e-4
    old=json.loads((ROOT/protocol['real_t']['student_reference']).read_text())
    old_trials={t['trial_id']:t for t in old['trials']}
    groups=collections.defaultdict(list);real_rows=[]
    for t in real['trials']:
        p=old_trials[t['trial_id']]
        assert t['row']==p['row'] and t['normalized_reference']==p['normalized_reference']
        assert t['conditions']['student']==p['conditions']['extracted']
        assert t['conditions']['mixture']==p['conditions']['mixture']
        assert t['output_samples']==p['output_samples']
        assert sha(run/'real_t/audio'/(t['trial_id']+'.wav'))==t['output_sha256']
        for condition in ['mixture','student','teacher']:
            v=t['conditions'][condition]
            _,edits=align_words(t['normalized_reference'],v['normalized_hypothesis'])
            assert edits==v['errors']==v['substitutions']+v['deletions']+v['insertions']
            assert len(t['normalized_reference'].split())==v['reference_words']
            assert abs(edits/v['reference_words']-v['wer'])<1e-12
        group=t['row']['mixture_utterance'].split('_mixture_')[0][:-1]
        groups[group].append(t)
        real_rows.append(dict(trial_id=t['trial_id'],meeting_family=group,
                              reference_words=t['conditions']['teacher']['reference_words'],
                              student_errors=t['conditions']['student']['errors'],teacher_errors=t['conditions']['teacher']['errors'],
                              student_wer=t['conditions']['student']['wer'],teacher_wer=t['conditions']['teacher']['wer']))
    aggregate_scores={c:aggregate(real['trials'],c) for c in ['mixture','student','teacher']}
    for condition in aggregate_scores:
        for key,value in aggregate_scores[condition].items():
            assert abs(value-real['aggregate'][condition][key])<1e-12
    differences=[r['teacher_errors']-r['student_errors'] for r in real_rows]
    report=dict(passed=True,complete=True,
                synthetic=dict(mixtures=500,targets=1000,student_si_sdr_db=syn_student,teacher_si_sdr_db=syn_teacher,
                               gain_db=syn_teacher-syn_student,
                               teacher_full_length_si_sdr_db=teacher['teacher_full_length_mean_si_sdr_db'],
                               improved_mixtures=sum(r['gain_db']>0 for r in syn_rows),
                               improved_targets=sum(t>s for left,right in zip(student['trials'],teacher['trials'])
                                                    for s,t in zip(left['student_si_sdr_db'],right['teacher_si_sdr_db'])),
                               student_prior_max_abs_difference=max(s['prior_loss_max_abs_difference'] for s in student['trials']),
                               independent_numpy_student_max_abs_difference=max_student_error,
                               independent_numpy_teacher_max_abs_difference=max_teacher_error),
                real_t=dict(trials=100,aggregate=aggregate_scores,
                            teacher_wer_reduction_percentage_points=100*(aggregate_scores['student']['corpus_wer']-aggregate_scores['teacher']['corpus_wer']),
                            teacher_fewer_errors=-sum(differences),improved=sum(d<0 for d in differences),
                            tied=sum(d==0 for d in differences),worse=sum(d>0 for d in differences),
                            meeting_families={g:dict(trials=len(ts),**{c:aggregate(ts,c) for c in ['student','teacher']})
                                              for g,ts in sorted(groups.items())}),
                checks=dict(all500_synthetic_inputs_and_outputs_hashed=True,all1000_synthetic_scores_recomputed=True,
                            exact_student_inputs_and_features_reproduced=True,all100_real_t_audio_hashed=True,
                            all_real_t_edits_recomputed=True,same_trial_pairings_and_output_prefix=True,
                            strict_teacher_weights=True,no_gradient_updates=True),
                protocol_sha256=sha(protocol_path),script_sha256=sha(Path(__file__)),
                limitations=protocol['limitations']+['Teacher uses explicitly training-aligned preprocessing; native legacy CLI differs.',
                                                  'Upstream checkpoints may already have used Libri2Mix dev for selection; these are development-set comparisons, not a final independent test.'])
    out.mkdir(parents=True,exist_ok=True)
    (out/'analysis.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    for label,records in [('synthetic_scores',syn_rows),('real_t_scores',real_rows)]:
        with (out/(label+'.csv')).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    for name in ['student_synthetic.json','teacher_synthetic.json','teacher_real_t.json','run_status.json']:
        shutil.copy2(run/name,out/name)
    shutil.copy2(protocol_path,out/'protocol.json')
    shutil.copytree(run/'real_t/teacher',out/'teacher',dirs_exist_ok=True)
    shutil.copytree(run/'real_t/student',out/'student',dirs_exist_ok=True)
    shutil.copytree(run/'real_t/ground_truth',out/'ground_truth',dirs_exist_ok=True)
    provenance=ROOT/'pretrained/bsrnn_ecapa_vox1'
    shutil.copy2(provenance/'provenance.json',out/'checkpoint_provenance.json')
    shutil.copy2(provenance/'config.yaml',out/'teacher_config.yaml')
    shutil.copy2(provenance/'source/source_provenance.json',out/'legacy_source_provenance.json')
    source=out/'source';source.mkdir(exist_ok=True)
    for name in [*protocol['source_sha256'],'download_voxceleb_source.py',
                 'run_voxceleb_comparison.py','summarize_voxceleb_teacher.py']:
        shutil.copy2(ROOT/'scripts'/name,source/name)
    print(json.dumps({k:report[k] for k in ['passed','synthetic','real_t']},indent=2),flush=True)


if __name__=='__main__':main()
