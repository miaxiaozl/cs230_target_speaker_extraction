"""Prepare a small LibriSpeech-derived wiring test, not official LibriMix data."""
from pathlib import Path
import hashlib
import io
import json

import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import soundfile as sf
import yaml

ROOT = Path(__file__).resolve().parents[1]
REVISION = '71cacbfb7e2354c4226d01e70d77d5fca3d04ba1'
DATASET = 'openslr/librispeech_asr'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    out = ROOT / 'data/tiny_training'
    if (out / 'manifest.json').exists():
        manifest = json.loads((out / 'manifest.json').read_text())
        for entry in manifest['files']:
            if sha(ROOT / entry['path']) != entry['sha256']:
                raise RuntimeError('Existing data changed: ' + entry['path'])
        print('Verified existing tiny data:', out)
        return
    out.mkdir(parents=True, exist_ok=True)
    originals = out / 'originals'
    originals.mkdir(exist_ok=True)
    session = requests.Session()
    session.mount('https://', HTTPAdapter(max_retries=Retry(
        total=4, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])))
    groups, provenance = [], []
    for offset in (0, 1000, 2000, 3000):
        response = session.get('https://datasets-server.huggingface.co/rows',
            params=dict(dataset=DATASET, config='clean', split='train.100',
                        offset=offset, length=24), timeout=60)
        response.raise_for_status()
        if response.headers.get('x-revision') != REVISION:
            raise RuntimeError('Dataset revision changed; inspect before using')
        chosen, speaker = [], None
        for item in response.json()['rows']:
            row = item['row']
            if speaker is not None and row['speaker_id'] != speaker:
                continue
            url = row['audio'][0]['src']
            audio_response = session.get(url, timeout=60)
            audio_response.raise_for_status()
            audio, sr = sf.read(io.BytesIO(audio_response.content), dtype='float32')
            if sr != 16000 or audio.ndim != 1 or len(audio) < 56000:
                continue
            speaker = row['speaker_id']
            path = originals / (row['id'] + '.flac')
            path.write_bytes(audio_response.content)
            chosen.append((row['id'], audio))
            provenance.append(dict(id=row['id'], speaker_id=speaker,
                dataset_row=item['row_idx'], source_url=url.split('?')[0],
                source_sha256=sha(path), source_samples=len(audio)))
            if len(chosen) == 5:
                break
        if len(chosen) != 5:
            raise RuntimeError('Not enough suitable source utterances at offset ' + str(offset))
        groups.append((str(speaker), chosen))
        print('Selected speaker', speaker, [x[0] for x in chosen], flush=True)
    if len({speaker for speaker, _ in groups}) != 4:
        raise RuntimeError('Expected four distinct speakers')

    for split, pair, count in [('train', groups[:2], 16), ('val', groups[2:], 4)]:
        directory = out / split
        directory.mkdir(exist_ok=True)
        cues = {}
        for speaker, utterances in pair:
            path = directory / ('enroll_' + speaker + '.wav')
            sf.write(path, utterances[4][1][8000:56000], 16000, subtype='FLOAT')
            cues[speaker] = [{'path': str(path.relative_to(ROOT))}]
        (directory / 'audio.json').write_text(json.dumps(cues, indent=2) + '\n')
        cue_config = {'cues': {'audio': {'type': 'raw', 'guaranteed': True,
            'scope': 'speaker', 'policy': {'type': 'fixed', 'key': 'spk_id',
            'resource': str((directory / 'audio.json').relative_to(ROOT))}}}}
        (directory / 'cues.yaml').write_text(yaml.safe_dump(cue_config))
        rows = []
        for n in range(count):
            i, j = n // 4, n % 4
            sources = []
            for k, (_, utterances) in enumerate(pair):
                x = utterances[(i, j)[k]][1][8000:56000].copy()
                rms = float(np.sqrt(np.mean(x.astype('float64')**2)))
                if rms < 1e-5:
                    raise RuntimeError('Silent source crop')
                x *= 0.05 / rms
                if k:
                    x *= 10**(((-3, 0, 3)[n % 3]) / 20)
                sources.append(x)
            scale = 0.8 / max(float(np.max(np.abs(sum(sources)))), 0.8)
            sources = [x * scale for x in sources]
            key = f'{split}_{n:03d}'
            mix_path = directory / (key + '_mix.wav')
            sf.write(mix_path, sum(sources), 16000, subtype='FLOAT')
            source_paths = {}
            for k, (speaker, _) in enumerate(pair):
                path = directory / (key + '_s' + str(k+1) + '.wav')
                sf.write(path, sources[k], 16000, subtype='FLOAT')
                source_paths[speaker] = [str(path.relative_to(ROOT))]
            rows.append(dict(key=key, spk=[x[0] for x in pair],
                mix={'default': [str(mix_path.relative_to(ROOT))]}, src=source_paths))
        # 32 updates per epoch, with sixteen unique train mixtures repeated twice.
        if split == 'train':
            rows = rows * 2
        (directory / 'samples.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
        (directory / 'raw.list').write_text((directory / 'samples.jsonl').read_text())

    files = [dict(path=str(path.relative_to(ROOT)), sha256=sha(path))
             for path in sorted(out.rglob('*')) if path.is_file()]
    manifest = dict(dataset=DATASET, revision=REVISION, config='clean',
        split='train.100', license='CC-BY-4.0', sources=provenance,
        train_speakers=[x[0] for x in groups[:2]], val_speakers=[x[0] for x in groups[2:]],
        mixture_samples=48000, enrollment_samples=48000, sample_rate=16000,
        train_unique_mixtures=16, train_rows=32, val_rows=4,
        description='Custom clean two-speaker smoke mixtures, not official LibriMix; no REAL-T data.',
        mixing='Crop 0.5–3.5 s, RMS 0.05, interferer gain -3/0/3 dB, shared peak limit 0.8.',
        files=files)
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('Prepared', out, flush=True)


if __name__ == '__main__':
    main()
