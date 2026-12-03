"""Download a frozen REAL-T selection, optionally reusing verified pilot audio."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import shutil
import hashlib
import json
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selection',default='configs/real_t_full_dev_selection.json')
    parser.add_argument('--destination',default='data/real_t_full_dev')
    parser.add_argument('--reuse',default='data/real_t_dev100')
    parser.add_argument('--workers', type=int, default=4)
    args=parser.parse_args()
    if args.workers < 1: parser.error('--workers must be positive')
    selection_path=ROOT/args.selection
    selection = json.loads(selection_path.read_text())
    split = selection['split']
    if split not in {'DEV', 'EVAL1', 'EVAL2'}:
        parser.error(f'Unsupported REAL-T split: {split}')
    source_root = 'REAL-T-' + split.lower()
    base = 'https://huggingface.co/datasets/REAL-TSE/REAL-T/resolve/' + selection['revision'] + '/'
    destination = ROOT / args.destination
    destination.mkdir(parents=True, exist_ok=True)
    metadata_dir=destination/split
    metadata_dir.mkdir(exist_ok=True)
    for name,digest in selection['metadata_sha256'].items():
        path=metadata_dir/name
        if not path.exists():
            if split != 'DEV':
                raise RuntimeError('Prepare the pinned held-out metadata first: '+str(path))
            response=requests.get(base+source_root+'/'+split+'/'+name,timeout=(20,90))
            response.raise_for_status()
            if hashlib.sha256(response.content).hexdigest()!=digest:
                raise RuntimeError('Published metadata checksum mismatch: '+name)
            partial=path.with_suffix('.part')
            partial.write_bytes(response.content);partial.replace(path)
        if sha(path)!=digest:
            raise RuntimeError('Existing metadata checksum mismatch: '+name)
    manifest_path = destination / 'manifest.json'
    old = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    expected = {x['source_path']:x['sha256'] for x in old.get('files', [])}
    reuse_dir=ROOT/args.reuse
    reuse_manifest=reuse_dir/'manifest.json'
    reuse=json.loads(reuse_manifest.read_text()) if reuse_manifest.exists() else {}
    reuse_files={f['source_path']:f for f in reuse.get('files',[])}
    expected.update(selection.get('audio_sha256',{}))
    paths = set()
    for trial in selection['trials']:
        row = trial['row']
        paths.add(source_root+'/mixtures/' + row['mixture_utterance'] + '.wav')
        paths.add(source_root+'/enrolment_speakers/' + row['enrolment_speakers_utterance'] + '.wav')

    def fetch(source):
        path = destination / Path(source).parent.name / Path(source).name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists() and source in reuse_files:
            entry=reuse_files[source]
            source_path=ROOT/entry['path']
            if sha(source_path)!=entry['sha256']:
                raise RuntimeError('Pilot audio checksum mismatch: '+source)
            shutil.copy2(source_path,path)
            if source in expected and expected[source]!=entry['sha256']:
                raise RuntimeError('Reused audio differs from published LFS hash: '+source)
            expected.setdefault(source,entry['sha256'])
        if not path.exists() or (source in expected and sha(path) != expected[source]):
            session = requests.Session()
            session.mount('https://', HTTPAdapter(max_retries=Retry(total=4,
                backoff_factor=1, status_forcelist=[429,500,502,503,504])))
            response = session.get(base + source, timeout=(20, 90))
            response.raise_for_status()
            partial = path.with_suffix('.part')
            partial.write_bytes(response.content)
            partial.replace(path)
        info = sf.info(path)
        if info.samplerate != 16000 or info.channels != 1:
            raise RuntimeError('Expected original mono 16 kHz audio: ' + source)
        digest = sha(path)
        if source in expected and digest != expected[source]:
            raise RuntimeError('Pinned audio changed: ' + source)
        print('Verified', source, flush=True)
        return dict(source_path=source, path=str(path.relative_to(ROOT)),
            sha256=digest, samples=info.frames, sample_rate=info.samplerate)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        files = list(pool.map(fetch, sorted(paths)))
    manifest = dict(selection_sha256=sha(selection_path), selection=selection, files=files)
    manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
    print('Saved', manifest_path, flush=True)


if __name__ == '__main__':
    main()
