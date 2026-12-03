"""Pin the published REAL-T EVAL1 and EVAL2 trials and their audio hashes."""

import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
REPO = 'REAL-TSE/REAL-T'
REVISION = '39ca3b88ffd4ce6078c1d045a3e8711fa2bd2f17'
SPLITS = {
    'EVAL1': ('AMI', 'AliMeeting', 'CHiME6', 'DipCo'),
    'EVAL2': ('unseen_CN', 'unseen_EN'),
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_release_file(path):
    return Path(hf_hub_download(REPO, path, repo_type='dataset', revision=REVISION)).read_bytes()


def pin(path, contents):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != contents:
            raise RuntimeError(f'Existing pinned file differs: {path}')
        return
    temporary = path.with_suffix('.tmp')
    temporary.write_bytes(contents)
    temporary.replace(path)


def pair(row):
    return row['mixture_utterance'], row['enrolment_speakers_utterance']


def prepare_split(api, split, exclusions, exclusion_sha):
    prefix = 'REAL-T-' + split.lower()
    destination = ROOT / 'data' / f'real_t_{split.lower()}'
    lfs = {}
    for role in ('mixtures', 'enrolment_speakers'):
        for file in api.list_repo_tree(REPO, path_in_repo=f'{prefix}/{role}', revision=REVISION, repo_type='dataset'):
            if file.path.endswith('.wav') and getattr(file, 'lfs', None):
                lfs[file.path] = (file.lfs.sha256, file.size)

    removed, seen = set(), set()
    metadata, original_metadata, trials, required_audio = {}, {}, [], set()
    for corpus in SPLITS[split]:
        name = corpus + '_meta.csv'
        source = read_release_file(f'{prefix}/{split}/{name}')
        original_metadata[name] = digest(source)
        reader = csv.DictReader(io.StringIO(source.decode('utf-8-sig'), newline=''))
        rows = []
        for row in reader:
            key = pair(row)
            if row['source'] != corpus or key in seen or not row['ground_truth_transcript'].strip():
                raise RuntimeError(f'Invalid or duplicate {split} metadata for {key}')
            seen.add(key)
            if corpus == 'AMI' and key in exclusions:
                removed.add(key)
                continue
            rows.append(row)
            trials.append(dict(trial_id=f'{corpus}_{len(rows):04d}', row=row))
            required_audio.update((f'{prefix}/mixtures/{key[0]}.wav', f'{prefix}/enrolment_speakers/{key[1]}.wav'))
        filtered = io.StringIO(newline='')
        writer = csv.DictWriter(filtered, fieldnames=reader.fieldnames, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
        contents = filtered.getvalue().encode()
        metadata[name] = digest(contents)
        pin(destination / split / name, contents)

    expected = 1930 if split == 'EVAL1' else 3000
    if len(trials) != expected or removed != exclusions:
        raise RuntimeError(f'{split} trial count or exclusions do not match the published protocol')
    audio = {path: lfs[path][0] for path in sorted(required_audio)}
    stats = dict(split=split, expected_trials=expected,
                 language_counts=dict(Counter(t['row']['language'] for t in trials)),
                 corpus_counts=dict(Counter(t['row']['source'] for t in trials)),
                 excluded_pairs=len(removed), audio_files=len(audio),
                 audio_bytes=sum(lfs[path][1] for path in audio))
    selection = dict(dataset=REPO, revision=REVISION, **stats, metadata_sha256=metadata,
                     original_metadata_sha256=original_metadata, exclusions_sha256=exclusion_sha,
                     audio_sha256=audio, trials=trials)
    pin(destination / 'selection.json', (json.dumps(selection, indent=2) + '\n').encode())
    return stats


def main():
    source = read_release_file('challenge_excluded_samples.csv')
    rows = list(csv.DictReader(io.StringIO(source.decode('utf-8-sig'))))
    exclusions = {pair(row) for row in rows}
    if len(rows) != 70 or len(exclusions) != 70 or any(
        row['split'] != 'EVAL1' or row['source'] != 'AMI' for row in rows
    ):
        raise RuntimeError('Unexpected release exclusion list')
    api = HfApi()
    for split in SPLITS:
        stats = prepare_split(api, split, exclusions if split == 'EVAL1' else set(), digest(source))
        print(json.dumps(stats), flush=True)


if __name__ == '__main__':
    main()
