"""Download the prespecified English REAL-T DEV pilot without changing selection."""
from concurrent.futures import ThreadPoolExecutor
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
    selection_path = ROOT / 'configs/real_t_dev20_selection.json'
    selection = json.loads(selection_path.read_text())
    base = 'https://huggingface.co/datasets/REAL-TSE/REAL-T/resolve/' + selection['revision'] + '/'
    destination = ROOT / 'data/real_t_dev20'
    destination.mkdir(parents=True, exist_ok=True)
    manifest_path = destination / 'manifest.json'
    old = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    expected = {x['source_path']:x['sha256'] for x in old.get('files', [])}
    paths = set()
    for trial in selection['trials']:
        row = trial['row']
        paths.add('REAL-T-dev/mixtures/' + row['mixture_utterance'] + '.wav')
        paths.add('REAL-T-dev/enrolment_speakers/' + row['enrolment_speakers_utterance'] + '.wav')

    def fetch(source):
        path = destination / Path(source).parent.name / Path(source).name
        path.parent.mkdir(parents=True, exist_ok=True)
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

    with ThreadPoolExecutor(max_workers=4) as pool:
        files = list(pool.map(fetch, sorted(paths)))
    manifest = dict(selection_sha256=sha(selection_path), selection=selection, files=files)
    manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
    print('Saved', manifest_path, flush=True)


if __name__ == '__main__':
    main()
