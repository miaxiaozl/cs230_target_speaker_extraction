"""Verify and compare the archived matched 8 ms held-out evaluations."""

import hashlib
import json
import math
import tarfile
from pathlib import Path
from statistics import mean


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]


def load(path):
    return json.loads(path.read_text())


def frontend_geometry(settings):
    return [settings[key] for key in
            ('window', 'analysis_window', 'synthesis_window', 'fft_size', 'hop_length')]


def archived_librimix_trials():
    trials = {}
    with tarfile.open(OUT / 'final_results.tar.gz', mode='r|gz') as archive:
        for member in archive:
            path = Path(member.name)
            if (member.isfile() and path.suffix == '.json' and len(path.parts) == 3
                    and path.parts[0].startswith('librimix_') and path.parts[1] == 'trials'):
                with archive.extractfile(member) as stream:
                    trials.setdefault(path.parts[0], []).append(json.load(stream))
    return trials


def compare_librimix(plan):
    archived_trials = archived_librimix_trials()
    target_sets = {}
    for model, checkpoint in plan['models'].items():
        directory = OUT / f'librimix_{model}'
        settings = load(directory / 'settings.json')
        summary = load(directory / 'summary.json')
        pinned = plan['splits']['librimix']
        assert settings['split'] == summary['split'] == 'test'
        assert settings['data'] == pinned['sha256']
        assert settings['fixed_enrollment'] == pinned['enrollment_sha256']
        assert settings['weights'] == checkpoint['weights_sha256']
        assert settings['config'] == checkpoint['config_sha256']
        assert frontend_geometry(settings['frontend']) == checkpoint['frontend']
        assert settings['device'] == 'cuda'
        scores = {}
        for record in archived_trials[directory.name]:
            assert record['signature'] == settings['signature']
            for target in record['targets']:
                key = (record['mixture'], target['speaker'])
                assert key not in scores
                scores[key] = target
        assert len(scores) == summary['targets'] == pinned['count']
        assert math.isclose(mean(row['si_sdr_db'] for row in scores.values()), summary['si_sdr_db'])
        target_sets[model] = scores

    sym, asym = target_sets['short16'], target_sets['asym16']
    assert sym.keys() == asym.keys()
    for key in sym:
        for field in ('scored_samples', 'mixture_si_sdr_db'):
            assert sym[key][field] == asym[key][field]
    a = mean(row['si_sdr_db'] for row in sym.values())
    b = mean(row['si_sdr_db'] for row in asym.values())
    return dict(targets=len(sym), short16_si_sdr_db=a, asym16_si_sdr_db=b, asymmetric_gain_db=b-a)


def compare_real_t(split, plan):
    pinned = plan['splits'][split]
    manifest_path = ROOT / pinned['manifest']
    assert hashlib.sha256(manifest_path.read_bytes()).hexdigest() == pinned['sha256']
    manifest = load(manifest_path)
    selection = manifest['selection']
    expected_rows = {trial['trial_id']: trial['row'] for trial in selection['trials']}
    assert len(expected_rows) == pinned['count']
    records = {}
    for model, checkpoint in plan['models'].items():
        report = load(OUT / f'{split}_{model}' / 'results.json')
        settings = report['settings']
        assert report['complete'] and report['official_evaluator_verified']
        assert report['protocol'] == selection and report['label'] == model
        assert report['completed_trials'] == len(expected_rows)
        assert settings['protocol_sha256'] == manifest['selection_sha256']
        assert settings['trained_checkpoint'] == {
            'avg_model.pt': checkpoint['weights_sha256'], 'config.yaml': checkpoint['config_sha256'],
        }
        assert frontend_geometry(settings['frontend']) == checkpoint['frontend']
        assert settings['device'] == 'cuda'
        rows = {row['trial_id']: row for row in report['trials']}
        assert len(report['trials']) == len(rows)
        assert {key: row['row'] for key, row in rows.items()} == expected_rows
        assert math.isclose(mean(row['ter'] for row in rows.values()), report['overall']['macro_ter'])
        records[model] = (settings, rows)

    sym_settings, sym = records['short16']
    asym_settings, asym = records['asym16']
    for key in ('asr_files', 'asr_threads', 'asr_precision', 'asr_decoding',
                'inference_function_sha256', 'script_sha256', 'device_name', 'seed', 'output_normalization'):
        assert sym_settings[key] == asym_settings[key]
    for key in expected_rows:
        for field in ('normalized_reference', 'reference_tokens', 'output_samples'):
            assert sym[key][field] == asym[key][field]

    def summarize(keys):
        left = mean(sym[k]['ter'] for k in keys)
        right = mean(asym[k]['ter'] for k in keys)
        return dict(trials=len(keys), short16_percent=left*100, asym16_percent=right*100,
                    asymmetric_reduction_points=(left-right)*100,
                    asym16_lower_error=sum(asym[k]['ter'] < sym[k]['ter'] for k in keys),
                    asym16_higher_error=sum(asym[k]['ter'] > sym[k]['ter'] for k in keys))

    languages = {lang: summarize([k for k,row in expected_rows.items() if row['language']==lang])
                 for lang in sorted({row['language'] for row in expected_rows.values()})}
    corpora = {corpus: summarize([k for k,row in expected_rows.items() if row['source']==corpus])
               for corpus in selection['corpus_counts']}
    return dict(overall=summarize(list(expected_rows)), per_language=languages, per_corpus=corpora)


def main():
    plan = load(OUT / 'plan.json')
    status = load(OUT / 'status.json')
    assert status['state'] == 'complete' and len(status['jobs']) == 6
    assert all(job['state'] == 'complete' for job in status['jobs'].values())
    assert hashlib.sha256((OUT / 'plan.json').read_bytes()).hexdigest() == status['plan_sha256']
    result = dict(librimix=compare_librimix(plan))
    for split in ('eval1', 'eval2'):
        result[split] = compare_real_t(split, plan)
    destination = OUT / 'paired_comparison.json'
    destination.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
