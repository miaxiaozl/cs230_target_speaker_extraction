"""Run and independently audit the four prespecified REAL-T checkpoint conditions."""
import argparse
import collections
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from score_local_example import align_words

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def aggregate(trials, condition='extracted'):
    counts = {k: sum(t['conditions'][condition][k] for t in trials)
              for k in ['errors', 'reference_words', 'substitutions', 'deletions', 'insertions']}
    return dict(**counts, corpus_wer=counts['errors']/counts['reference_words'],
                mean_trial_wer=sum(t['conditions'][condition]['wer'] for t in trials)/len(trials))


def compare(left, right):
    deltas = [a['conditions']['extracted']['errors']-b['conditions']['extracted']['errors']
              for a, b in zip(left, right)]
    return dict(improved=sum(d < 0 for d in deltas), tied=sum(d == 0 for d in deltas),
                worse=sum(d > 0 for d in deltas), net_additional_errors=sum(deltas))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', default='configs/real_t_checkpoint_comparison.json')
    parser.add_argument('--run-dir', default='outputs/real_t_checkpoint_comparison_20261109')
    parser.add_argument('--output', default='results/2026-11-09-real-t-checkpoints')
    parser.add_argument('--run', action='store_true', help='Execute missing evaluations before auditing')
    parser.add_argument('--limit', type=int, help='Explicit incomplete debugging probe')
    args = parser.parse_args()
    protocol_path = ROOT/args.protocol
    protocol = json.loads(protocol_path.read_text())
    assert sha(ROOT/protocol['selection']) == protocol['selection_sha256']
    run = ROOT/args.run_dir
    run.mkdir(parents=True, exist_ok=True)
    labels = [m['label'] for m in protocol['models']]
    assert len(labels) == len(set(labels)) == 4 and labels[0] == 'released32'
    if args.run:
        env = dict(os.environ, OMP_NUM_THREADS=str(protocol['threads']), MPLBACKEND='Agg')
        for model in protocol['models']:
            command = [sys.executable, str(ROOT/'scripts/evaluate_real_t.py'),
                       '--device', protocol['device'], '--threads', str(protocol['threads']),
                       '--selection', protocol['selection'], '--manifest', protocol['manifest'],
                       '--mixture-reference', protocol['mixture_reference'],
                       '--label', model['label'], '--checkpoint-dir', model['checkpoint_dir'],
                       '--checkpoint-sha256', model['checkpoint_sha256'],
                       '--expected-window', str(model['window_samples']),
                       '--output-dir', str(run/model['label'])]
            if args.limit is not None:
                command += ['--limit', str(args.limit)]
            with (run/(model['label']+'.log')).open('a') as log:
                print('Evaluating', model['label'], flush=True)
                subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    selection = json.loads((ROOT/protocol['selection']).read_text())['trials']
    selected = selection if args.limit is None else selection[:args.limit]
    reports = {label: json.loads((run/label/'results.json').read_text()) for label in labels}
    reference = json.loads((ROOT/protocol['mixture_reference']).read_text())
    old = {t['trial_id']: t for t in reference['trials']}
    baseline = reports['released32']['trials']
    output = ROOT/args.output
    output.mkdir(parents=True, exist_ok=True)
    summary = {}
    per_trial = []
    for model in protocol['models']:
        label = model['label']
        report = reports[label]
        assert report['completed_trials'] == len(selected)
        assert report['complete'] == (len(selected) == len(selection))
        assert report['settings']['checkpoint']['avg_model.pt'] == model['checkpoint_sha256']
        assert report['frontend']['analysis_window'] == report['frontend']['synthesis_window'] == model['window_samples']
        assert report['speaker_encoder_matches_released']
        for key in ['selection_sha256', 'asr_model_files', 'asr', 'decoding', 'asr_device', 'threads',
                    'precision', 'device', 'seed_per_trial', 'enrollment_device', 'tf32',
                    'output_normalization', 'vad', 'torch', 'sherpa_onnx', 'script_sha256',
                    'frontend_policy_sha256', 'inference_source_sha256', 'mixture_reference_sha256']:
            assert report['settings'][key] == reports['released32']['settings'][key], key
        for trial, control, frozen in zip(report['trials'], baseline, selected):
            assert trial['trial_id'] == control['trial_id'] == frozen['trial_id']
            assert trial['row'] == control['row'] == frozen['row']
            assert trial['normalized_reference'] == control['normalized_reference']
            assert trial['embedding_sha256'] == control['embedding_sha256']
            assert trial['output_samples'] == control['output_samples']
            assert trial['conditions']['mixture'] == control['conditions']['mixture']
            assert sha(run/label/'audio'/(trial['trial_id']+'.wav')) == trial['output_sha256']
            for condition in ['mixture', 'extracted']:
                value = trial['conditions'][condition]
                _, edits = align_words(trial['normalized_reference'], value['normalized_hypothesis'])
                assert edits == value['errors'] == sum(value[k] for k in ['substitutions', 'deletions', 'insertions'])
                assert len(trial['normalized_reference'].split()) == value['reference_words']
                assert abs(edits/value['reference_words']-value['wer']) < 1e-12
            per_trial.append(dict(model=label, trial_id=trial['trial_id'],
                                  reference_words=trial['conditions']['extracted']['reference_words'],
                                  mixture_errors=trial['conditions']['mixture']['errors'],
                                  extracted_errors=trial['conditions']['extracted']['errors'],
                                  released_errors=control['conditions']['extracted']['errors'],
                                  extracted_wer=trial['conditions']['extracted']['wer']))
        values = aggregate(report['trials'])
        for key in ['errors', 'reference_words', 'substitutions', 'deletions', 'insertions', 'corpus_wer', 'mean_trial_wer']:
            assert abs(values[key]-report['aggregate']['extracted'][key]) < 1e-12
        families = collections.defaultdict(list)
        for trial in report['trials']:
            families[trial['row']['mixture_utterance'].split('_mixture_')[0][:-1]].append(trial)
        summary[label] = dict(model=model, **values, versus_released=compare(report['trials'], baseline),
                              versus_mixture={k: report[k+'_trials'] for k in ['improved', 'tied', 'worse']},
                              meeting_families={k: aggregate(v) for k,v in sorted(families.items())},
                              additional80=aggregate([t for t in report['trials'] if not t['pilot_trial_id']]) if len(selected)>20 else None)
        destination = output/label
        destination.mkdir(exist_ok=True)
        for filename in ['results.json', 'summary.csv']:
            shutil.copy2(run/label/filename, destination/filename)
        for subdir in ['ground_truth', 'mixture', 'extracted']:
            shutil.copytree(run/label/subdir, destination/subdir, dirs_exist_ok=True)
    parity = dict(trials=len(baseline),
                  identical_audio=sum(t['output_sha256']==old[t['trial_id']]['output_sha256'] for t in baseline),
                  identical_transcripts=sum(t['conditions']['extracted']['raw_transcript']==old[t['trial_id']]['conditions']['extracted']['raw_transcript'] for t in baseline),
                  identical_errors=sum(t['conditions']['extracted']['errors']==old[t['trial_id']]['conditions']['extracted']['errors'] for t in baseline))
    analysis = dict(passed=True, complete=len(selected)==len(selection), trials=len(selected),
                    mixture=aggregate(baseline, 'mixture'), models=summary, prior_baseline_parity=parity,
                    checks=dict(all_audio_hashes=True, all_edit_counts=True, identical_pairings=True,
                                identical_embeddings=True, identical_asr_settings=True, correct_active_windows=True,
                                frozen_encoder_parameters_and_statistics=True),
                    protocol_sha256=sha(protocol_path),
                    code_sha256={name: sha(ROOT/'scripts'/name) for name in ['compare_real_t_checkpoints.py', 'evaluate_real_t.py', 'frontend_policy.py']},
                    limitations=['100 AMI DEV mixtures from four meeting families with shared speakers, not full DEV or test.',
                                 'One seed and 512-update adaptation; not converged or matched lower-LR short-window training.',
                                 'Whole-file normalized audio scoring, not a measurement of streaming system latency.',
                                 'Mixture ASR reused from the verified prior report; every extracted condition regenerated and rescored.'])
    (output/'analysis.json').write_text(json.dumps(analysis, indent=2, allow_nan=False)+'\n')
    shutil.copy2(protocol_path, output/'protocol.json')
    source = output/'source'
    source.mkdir(exist_ok=True)
    for name in analysis['code_sha256']:
        shutil.copy2(ROOT/'scripts'/name, source/name)
    with (output/'per_trial.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(per_trial[0]))
        writer.writeheader(); writer.writerows(per_trial)
    print(json.dumps(dict(complete=analysis['complete'], mixture=analysis['mixture'],
                          models={k:{key:v[key] for key in ['corpus_wer', 'mean_trial_wer', 'versus_released', 'versus_mixture']} for k,v in summary.items()},
                          prior_baseline_parity=parity), indent=2), flush=True)


if __name__ == '__main__':
    main()
