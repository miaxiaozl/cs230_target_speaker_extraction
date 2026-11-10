"""Fetch the exact official mixture CSVs named by the frozen data protocol."""
import hashlib
import json
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT=Path(__file__).resolve().parents[1]


def main():
    spec=json.loads((ROOT/'configs/librimix_subset5000.json').read_text())
    output=ROOT/'data/librimix_source_metadata';output.mkdir(parents=True,exist_ok=True)
    session=requests.Session()
    session.mount('https://',HTTPAdapter(max_retries=Retry(total=4,backoff_factor=1,
        status_forcelist=[429,500,502,503,504])))
    for conf in spec['splits'].values():
        path=output/conf['metadata_filename']
        if not path.exists():
            url=f"https://raw.githubusercontent.com/JorisCos/LibriMix/{spec['revision']}/metadata/Libri2Mix/{path.name}"
            response=session.get(url,timeout=(20,60));response.raise_for_status()
            if hashlib.sha256(response.content).hexdigest()!=conf['metadata_sha256']:
                raise RuntimeError('Downloaded metadata checksum mismatch: '+path.name)
            tmp=path.with_suffix('.part');tmp.write_bytes(response.content);tmp.replace(path)
        if hashlib.sha256(path.read_bytes()).hexdigest()!=conf['metadata_sha256']:
            raise RuntimeError('Existing metadata checksum mismatch: '+path.name)
        print('Verified',path.name,flush=True)
    (output/'revision.json').write_text(json.dumps(dict(repository=spec['source_repository'],revision=spec['revision']),indent=2)+'\n')


if __name__=='__main__':main()
