"""Retrieve the pinned official legacy code needed by the VoxCeleb checkpoint."""
import hashlib
import io
import json
from pathlib import Path
import zipfile

import requests

ROOT=Path(__file__).resolve().parents[1]
REVISION='4c899c49c300a83f9cfd0d06a4acde7894abae0c'
ARCHIVE_SHA='c8bc252bacec5e03d7651975610ee4ca0185cd9604b789b85c1677637e1f41bc'


def main():
    url='https://codeload.github.com/wenet-e2e/wesep/zip/'+REVISION
    response=requests.get(url,timeout=(20,60));response.raise_for_status()
    assert hashlib.sha256(response.content).hexdigest()==ARCHIVE_SHA
    destination=ROOT/'pretrained/bsrnn_ecapa_vox1/source';destination.mkdir(parents=True,exist_ok=True)
    written=[]
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        for member in archive.infolist():
            parts=Path(member.filename).parts[1:]
            if not parts or parts[0] not in {'wesep','LICENSE','README.md','requirements.txt'} or member.is_dir():continue
            relative=Path(*parts)
            if relative.is_absolute() or '..' in relative.parts:raise RuntimeError('Unsafe source path')
            path=destination/relative;path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(archive.read(member));written.append(path)
    record=dict(repository='https://github.com/wenet-e2e/wesep',branch='wesep_2024',commit=REVISION,
                archive_url=url,archive_sha256=ARCHIVE_SHA,
                source_files_sha256={str(p.relative_to(destination)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(written)})
    (destination/'source_provenance.json').write_text(json.dumps(record,indent=2)+'\n')
    print('Verified legacy source',REVISION,len(written),'files')


if __name__=='__main__':main()
