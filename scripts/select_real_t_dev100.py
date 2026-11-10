"""Freeze 100 English AMI DEV mixtures, retaining the original 20 trial pairings."""
import collections
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    pilot_path = ROOT/'configs/real_t_dev20_selection.json'
    pilot = json.loads(pilot_path.read_text())
    metadata = ROOT/'data/real_t_smoke/AMI_meta.csv'
    if digest(metadata) != pilot['metadata_sha256']:
        raise RuntimeError('Metadata differs from the original pilot')
    smoke = json.loads((ROOT/'data/real_t_smoke/selected_row.json').read_text())
    excluded = smoke['mixture_utterance']
    groups = collections.defaultdict(list)
    for row in csv.DictReader(metadata.open()):
        if (row['language']=='en' and row['mixture_utterance']!=excluded
            and 5 <= float(row['mixture_duration']) <= 30
            and 5 <= float(row['enrolment_speakers_duration']) <= 30
            and len(row['ground_truth_transcript'].split()) >= 5):
            groups[row['mixture_utterance']].append(row)
    rows = [t['row'] for t in pilot['trials']]
    used = {r['mixture_utterance'] for r in rows}
    counts = collections.Counter(r['mixture_utterance'].split('_mixture_')[0] for r in rows)
    def rank(value):
        return hashlib.sha256(('dev100:20261109:'+value).encode()).hexdigest()
    pools = collections.defaultdict(list)
    for mix in sorted(set(groups)-used):
        chosen = min(groups[mix],key=lambda r:rank(mix+'|'+r['enrolment_speakers_utterance']))
        pools[mix.split('_mixture_')[0]].append(chosen)
    for pool in pools.values():
        pool.sort(key=lambda r:rank(r['mixture_utterance']))
    while len(rows)<100:
        available = [g for g,p in pools.items() if p]
        group = min(available,key=lambda g:(counts[g],rank(g)))
        rows.append(pools[group].pop(0)); counts[group]+=1
    if len({r['mixture_utterance'] for r in rows})!=100:
        raise RuntimeError('Expected 100 distinct mixtures')
    trials = [dict(trial_id=f'dev100_{i+1:03d}',
        pilot_trial_id=pilot['trials'][i]['trial_id'] if i<20 else None,row=row)
        for i,row in enumerate(rows)]
    selection = {key:pilot[key] for key in ['dataset','revision','split','subset','language','metadata_source','metadata_sha256','license']}
    selection.update(seed=20261109,selection_rule='Retain the original 20 pairings and order exactly. Exclude the original smoke mixture. Use the original 5–30 s and >=5 whitespace reference-word eligibility filters. For every remaining unique mixture, choose one enrollment by SHA256 rank dev100:20261109:mixture|enrollment. Append from the least-represented available recording, using SHA256 recording/mix ranks for ties. Freeze before new scoring; never replace trials based on scores.',
        eligible_unique_mixtures=len(groups),pilot_selection_sha256=digest(pilot_path),
        retained_pilot_trials=20,new_trials=80,recording_counts=dict(sorted(counts.items())),
        excluded_smoke_mixture=excluded,trials=trials,
        scope='100 distinct short English AMI DEV mixtures, one target/enrollment per mixture; not full REAL-T English evaluation. Related meetings/speakers are not independent. No DEV training.')
    path=ROOT/'configs/real_t_dev100_selection.json'
    text=json.dumps(selection,indent=2)+'\n'
    if path.exists() and path.read_text()!=text:
        raise RuntimeError('Refusing to change an existing frozen selection')
    path.write_text(text)
    print(json.dumps(dict(path=str(path.relative_to(ROOT)),sha256=digest(path),
        mixtures=100,retained=20,added=80,seconds=sum(float(r['mixture_duration']) for r in rows),recordings=counts),indent=2))


if __name__=='__main__':
    main()
