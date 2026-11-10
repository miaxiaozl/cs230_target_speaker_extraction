"""Audit a completed full-DEV run and save a compact, reviewable result snapshot."""
import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path
import shutil
import statistics

from score_local_example import align_words

ROOT=Path(__file__).resolve().parents[1]


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',default='outputs/full_dev_official')
    parser.add_argument('--output',default='results/2026-11-09-full-dev')
    args=parser.parse_args();run=ROOT/args.run_dir;out=ROOT/args.output;out.mkdir(parents=True,exist_ok=True)
    report=json.loads((run/'results.json').read_text());trials=report['trials']
    assert report['complete'] and report['official_evaluator_verified'] and len(trials)==1991
    assert len({(t['row']['source'],t['row']['mixture_utterance'],t['row']['enrolment_speakers_utterance']) for t in trials})==1991
    assert report['settings']['protocol_sha256']==sha(ROOT/'configs/real_t_full_dev_selection.json')
    assert report['settings']['script_sha256']==sha(ROOT/'scripts/evaluate_full_dev.py')
    assert report['settings']['inference_function_sha256']==sha(ROOT/'vendor/real-tse-evaluation/tse_baseline/tse_inference.py')
    for t in trials:
        assert sha(ROOT/t['audio_path'])==t['audio_sha256']
        _,edits=align_words(t['normalized_reference'],t['normalized_hypothesis'])
        assert edits==t['errors']==t['substitutions']+t['deletions']+t['insertions']
        assert len(t['normalized_reference'].split())==t['reference_tokens']
        assert abs(edits/t['reference_tokens']-t['ter'])<1e-12
    mean=statistics.mean(t['ter'] for t in trials)
    assert abs(mean-report['overall']['macro_ter'])<1e-12
    full_lookup={(t['row']['mixture_utterance'],t['row']['enrolment_speakers_utterance']):t for t in trials}
    pilot=json.loads((ROOT/'results/2026-11-09-dev100/results.json').read_text())
    comparison=[]
    for p in pilot['trials']:
        t=full_lookup[(p['row']['mixture_utterance'],p['row']['enrolment_speakers_utterance'])]
        comparison.append(dict(pilot_trial_id=p['trial_id'],full_trial_id=t['trial_id'],
            pilot_errors=p['conditions']['extracted']['errors'],full_errors=t['errors'],
            errors_changed=t['errors']-p['conditions']['extracted']['errors'],
            transcript_identical=t['raw_transcript']==p['conditions']['extracted']['raw_transcript']))
    analysis=dict(all_1991_audio_hashes_verified=True,all_1991_edit_counts_recomputed=True,
        primary_macro_ter=mean,published_target=.705,primary_difference=mean-.705,
        matches_published_rounded3=f'{mean:.3f}'=='0.705',
        diagnostic_equal_corpus_mean=statistics.mean(v['macro_ter'] for v in report['per_corpus'].values()),
        diagnostic_equal_language_mean=statistics.mean(v['macro_ter'] for v in report['per_language'].values()),
        diagnostic_token_weighted_total=sum(t['errors'] for t in trials)/sum(t['reference_tokens'] for t in trials),
        diagnostic_note='Primary is the official unweighted trial mean. Other aggregations are diagnostics, not alternative criteria for declaring reproduction. Mixed-language token counts combine English words and Mandarin characters.',
        prior_100_pair_comparison=comparison,
        prior_100_comparison_note='Full reproduction uses native GPU enrollment, continuous corpus-wise RNG, deterministic inference flags and two ASR threads; the pilot fixed a CPU embedding draw per trial and used four ASR threads. This comparison does not isolate a single cause. Differences do not change the preserved pilot results.',
        full_runtime_report_sha256=sha(run/'results.json'),summary_script_sha256=sha(Path(__file__)))
    (out/'analysis.json').write_text(json.dumps(analysis,indent=2)+'\n')
    compact={k:v for k,v in report.items() if k not in ['trials','protocol']}
    compact['protocol']={k:v for k,v in report['protocol'].items() if k not in ['trials','audio_sha256']}
    compact['trials']=[{k:v for k,v in t.items() if k!='rng_after_inference'} for t in trials]
    compact['snapshot_note']='RNG byte blobs and duplicated protocol rows omitted; exact full runtime report and resumable records remain in the working run directory. Metric data are unchanged.'
    compact['full_runtime_report_sha256']=analysis['full_runtime_report_sha256']
    (out/'results.json').write_text(json.dumps(compact,indent=2)+'\n')
    shutil.copy2(run/'TER.csv',out/'TER.csv')
    for p in run.glob('*_predicted.csv'):shutil.copy2(p,out/p.name)
    shutil.copytree(run/'ground_truth',out/'ground_truth',dirs_exist_ok=True)
    shutil.copy2(ROOT/'configs/real_t_full_dev_selection.json',out/'protocol.json')
    with (out/'summary.csv').open('w',newline='') as f:
        columns=['trial_id','corpus','language','errors','reference_tokens','ter','insertions','deletions','substitutions']
        w=csv.DictWriter(f,fieldnames=columns);w.writeheader()
        for t in trials:w.writerow(dict(trial_id=t['trial_id'],corpus=t['row']['source'],language=t['row']['language'],**{k:t[k] for k in columns[3:]}))
    with (out/'corpus_summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['corpus','trials','macro_ter','errors','reference_tokens']);w.writeheader()
        for c,v in report['per_corpus'].items():w.writerow(dict(corpus=c,**v))
    print(json.dumps({k:analysis[k] for k in ['primary_macro_ter','published_target','primary_difference','matches_published_rounded3']},indent=2))


if __name__=='__main__':main()
