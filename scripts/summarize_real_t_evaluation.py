"""Verify a completed evaluation and summarize retained/new trials and meeting families."""
import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path

from score_local_example import align_words

ROOT=Path(__file__).resolve().parents[1]


def summary(trials):
    result={'trials':len(trials)}
    for condition in ['mixture','extracted']:
        counts={k:sum(t['conditions'][condition][k] for t in trials)
            for k in ['errors','reference_words','insertions','deletions','substitutions']}
        result[condition]={**counts,'wer':counts['errors']/counts['reference_words']}
    deltas=[t['conditions']['extracted']['errors']-t['conditions']['mixture']['errors'] for t in trials]
    result.update(improved=sum(d<0 for d in deltas),tied=sum(d==0 for d in deltas),worse=sum(d>0 for d in deltas),
        improvement_percentage_points=100*(result['mixture']['wer']-result['extracted']['wer']))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',default='outputs/real_t_dev100_cuda')
    parser.add_argument('--output',default='results/2026-11-09-dev100')
    args=parser.parse_args()
    run=ROOT/args.run_dir;out=ROOT/args.output;out.mkdir(parents=True,exist_ok=True)
    report=json.loads((run/'results.json').read_text());trials=report['trials']
    assert report['complete'] and len(trials)==report['expected_trials']==100
    assert len({t['row']['mixture_utterance'] for t in trials})==100
    selection_path=ROOT/'configs/real_t_dev100_selection.json'
    assert hashlib.sha256(selection_path.read_bytes()).hexdigest()==report['settings']['selection_sha256']
    for t in trials:
        audio=run/'audio'/(t['trial_id']+'.wav')
        assert hashlib.sha256(audio.read_bytes()).hexdigest()==t['output_sha256']
        for condition in ['mixture','extracted']:
            v=t['conditions'][condition]
            _,edits=align_words(t['normalized_reference'],v['normalized_hypothesis'])
            assert edits==v['errors']==v['substitutions']+v['deletions']+v['insertions']
            assert len(t['normalized_reference'].split())==v['reference_words']
            assert abs(edits/v['reference_words']-v['wer'])<1e-12
    pilot=json.loads((ROOT/'results/2026-11-09-dev20/results.json').read_text())
    retained={t['pilot_trial_id']:t for t in trials if t['pilot_trial_id']}
    comparison=[]
    for p in pilot['trials']:
        t=retained[p['trial_id']];assert t['row']==p['row']
        comparison.append({'pilot_trial_id':p['trial_id'],'expanded_trial_id':t['trial_id'],
            'pairing_identical':True,
            'transcripts_identical':all(t['conditions'][c]['raw_transcript']==p['conditions'][c]['raw_transcript'] for c in ['mixture','extracted']),
            'error_counts_identical':all(t['conditions'][c]['errors']==p['conditions'][c]['errors'] for c in ['mixture','extracted'])})
    families=collections.defaultdict(list);recordings=collections.defaultdict(list)
    for t in trials:
        recording=t['row']['mixture_utterance'].split('_mixture_')[0]
        recordings[recording].append(t);families[recording[:-1]].append(t)
    analysis={'all_100_saved_audio_hashes_verified':True,'all_100_edit_counts_recomputed':True,
        'full':summary(trials),'retained20':summary([t for t in trials if t['pilot_trial_id']]),
        'additional80':summary([t for t in trials if not t['pilot_trial_id']]),
        'pilot_comparison':comparison,'meeting_families':{g:summary(v) for g,v in sorted(families.items())},
        'recordings':{g:summary(v) for g,v in sorted(recordings.items())},
        'scope':'Descriptive AMI DEV subset; only four related meeting families, not 100 independent meetings. No confidence interval or significance claim.',
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (out/'analysis.json').write_text(json.dumps(analysis,indent=2)+'\n')
    for group,values in [('meeting_families',analysis['meeting_families']),('recordings',analysis['recordings'])]:
        with (out/(group+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['group','trials','reference_words','mixture_wer','extracted_wer','improved','tied','worse'])
            w.writeheader()
            for name,v in values.items():
                w.writerow(dict(group=name,trials=v['trials'],reference_words=v['mixture']['reference_words'],
                    mixture_wer=v['mixture']['wer'],extracted_wer=v['extracted']['wer'],
                    **{k:v[k] for k in ['improved','tied','worse']}))
    print(json.dumps({k:analysis[k] for k in ['full','retained20','additional80']},indent=2))


if __name__=='__main__':main()
