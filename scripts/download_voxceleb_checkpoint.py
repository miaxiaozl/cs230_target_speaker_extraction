"""Download the public WeSep VoxCeleb1 BSRNN and record its exact provenance."""
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import tarfile

import requests

ROOT = Path(__file__).resolve().parents[1]
URL = ('https://www.modelscope.cn/datasets/wenet/wesep_pretrained_models/'
       'resolve/master/bsrnn_ecapa_vox1.tar.gz')
EXPECTED_BYTES = 261570027


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    destination = ROOT/'pretrained/bsrnn_ecapa_vox1'
    destination.mkdir(parents=True, exist_ok=True)
    archive = destination/'bsrnn_ecapa_vox1.tar.gz'
    provenance_path = destination/'provenance.json'
    previous = json.loads(provenance_path.read_text()) if provenance_path.exists() else None
    headers = {}
    if not archive.exists():
        partial = archive.with_suffix(archive.suffix+'.part')
        with requests.get(URL, stream=True, timeout=(20,60)) as response:
            response.raise_for_status()
            headers = {k: response.headers.get(k) for k in ['Content-Length','ETag','Last-Modified']}
            if response.status_code != 200:
                raise RuntimeError('Expected the complete public archive')
            with partial.open('wb') as stream:
                count = 0
                progress = 0
                for block in response.iter_content(1024*1024):
                    stream.write(block);count += len(block)
                    if count//(32*1024*1024) > progress:
                        progress = count//(32*1024*1024)
                        print('Downloaded',count//(1024*1024),'MiB',flush=True)
        if partial.stat().st_size != EXPECTED_BYTES:
            raise RuntimeError('Archive size changed or download is incomplete')
        partial.replace(archive)
    if archive.stat().st_size != EXPECTED_BYTES:
        raise RuntimeError('Unexpected cached archive size')
    archive_sha = sha(archive)
    if previous and previous['archive_sha256'] != archive_sha:
        raise RuntimeError('Archive differs from the recorded first download')
    # Consume through gzip EOF so its CRC and uncompressed-size trailer are checked.
    with gzip.open(archive, 'rb') as stream:
        for _ in iter(lambda: stream.read(1024*1024), b''):
            pass
    members = {}
    with tarfile.open(archive, 'r:gz') as source:
        for member in source:
            normalized = member.name.removeprefix('./')
            if normalized not in {'config.yaml','avg_model.pt'}:
                continue
            if not member.isfile() or normalized in members:
                raise RuntimeError('Unexpected checkpoint archive entry')
            target = destination/normalized
            temporary = target.with_suffix(target.suffix+'.part')
            with source.extractfile(member) as incoming, temporary.open('wb') as outgoing:
                shutil.copyfileobj(incoming,outgoing)
            if temporary.stat().st_size != member.size:
                raise RuntimeError('Truncated archive member')
            if previous and sha(temporary) != previous['sha256'][normalized]:
                raise RuntimeError('Checkpoint member differs from the recorded download')
            temporary.replace(target)
            members[normalized] = member.size
    if set(members) != {'config.yaml','avg_model.pt'}:
        raise RuntimeError('Archive lacks a complete model/config pair')
    provenance = dict(model='bsrnn_ecapa_vox1',download_url=URL,
                      source_repository='https://github.com/wenet-e2e/wesep',
                      upstream_loader='https://github.com/wenet-e2e/wesep/blob/wesep_2024/wesep/cli/hub.py',
                      archive_size_bytes=EXPECTED_BYTES,archive_sha256=archive_sha,
                      sha256={name:sha(destination/name) for name in members},
                      member_bytes=members,gzip_crc_verified=True,
                      integrity_note='SHA256 fingerprints record the first HTTPS download; no independently published upstream SHA256 was available. Gzip CRC and member lengths verified.',
                      download_headers=previous.get('download_headers',{}) if previous else headers)
    provenance_path.write_text(json.dumps(provenance,indent=2)+'\n')
    print(json.dumps(provenance,indent=2),flush=True)


if __name__ == '__main__':
    main()
