"""Download checksum-verified OpenSLR clean splits and extract without unsafe links."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import tarfile
import threading
import time

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT=Path(__file__).resolve().parents[1]
ARCHIVES={
    'train-clean-100':('2a93770f6d5c6c964bc36631d331a522',6387309499),
    'dev-clean':('42e2234ba48799c1f50f24a7926300a1',337926286),
    'test-clean':('32fa31d27d2e1cad72775fee3f4849a9',346663984),
}


def md5(path):
    h=hashlib.md5()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def parallel_download(url,archive,size,connections):
    """Resume verified byte ranges in one sparse file, avoiding a second archive copy."""
    partial=archive.with_suffix('.range.part')
    progress=archive.with_suffix('.ranges.json')
    chunk_size=16*1024*1024
    total=math.ceil(size/chunk_size)
    completed=set(json.loads(progress.read_text())['completed']) if progress.exists() else set()
    if completed and (not partial.exists() or partial.stat().st_size!=size):
        raise RuntimeError('Range progress file does not match partial archive')
    fd=os.open(partial,os.O_CREAT|os.O_RDWR,0o644)
    os.ftruncate(fd,size)
    lock=threading.Lock()
    def fetch(index):
        if index in completed:return
        start=index*chunk_size;end=min(size,start+chunk_size)-1
        for attempt in range(5):
            try:
                with requests.get(url,headers={'Range':f'bytes={start}-{end}'},stream=True,timeout=(20,90)) as response:
                    response.raise_for_status()
                    if response.status_code!=206 or not response.headers.get('Content-Range','').startswith(f'bytes {start}-{end}/'):
                        raise RuntimeError('Archive host did not honor the requested byte range')
                    position=start
                    for block in response.iter_content(1024*1024):
                        if position+len(block)>end+1:raise RuntimeError('Oversized byte range')
                        written=os.pwrite(fd,block,position)
                        if written!=len(block):raise RuntimeError('Incomplete disk write')
                        position+=written
                    if position!=end+1:raise RuntimeError('Incomplete byte range')
                os.fsync(fd)
                with lock:
                    completed.add(index)
                    temp=progress.with_suffix('.json.tmp')
                    temp.write_text(json.dumps(dict(size=size,chunk_size=chunk_size,completed=sorted(completed)))+'\n')
                    temp.replace(progress)
                    if len(completed)%16==0 or len(completed)==total:
                        print(archive.name,len(completed),'/',total,'ranges',flush=True)
                return
            except (requests.RequestException,RuntimeError):
                if attempt==4:raise
                time.sleep(min(2**attempt,10))
    try:
        with ThreadPoolExecutor(max_workers=connections) as pool:list(pool.map(fetch,range(total)))
    finally:os.close(fd)
    partial.replace(archive)
    progress.unlink(missing_ok=True)


def fetch_split(name,archives,output,remove_archive,connections):
    expected,size=ARCHIVES[name]
    stamp=output/f'{name}.verified.json'
    if stamp.exists():
        info=json.loads(stamp.read_text())
        if info['md5']==expected and (output/'LibriSpeech'/name).is_dir():
            print('Reused extracted',name,flush=True)
            return info
    archive=archives/(name+'.tar.gz')
    url=f'https://www.openslr.org/resources/12/{name}.tar.gz'
    if not archive.exists() and size>1024**3 and connections>1:
        parallel_download(url,archive,size,connections)
    if not archive.exists():
        partial=archive.with_suffix('.gz.part')
        session=requests.Session()
        session.mount('https://',HTTPAdapter(max_retries=Retry(total=5,backoff_factor=1,
            status_forcelist=[429,500,502,503,504])))
        for attempt in range(5):
            position=partial.stat().st_size if partial.exists() else 0
            try:
                response=session.get(url,headers={'Range':f'bytes={position}-'} if position else {},
                                     stream=True,timeout=(20,90))
                response.raise_for_status()
                append=position>0 and response.status_code==206
                if append and not response.headers.get('Content-Range','').startswith(f'bytes {position}-'):
                    raise RuntimeError('Server returned an unexpected byte range')
                with partial.open('ab' if append else 'wb') as f:
                    last=time.monotonic()
                    for chunk in response.iter_content(4*1024*1024):
                        if chunk:f.write(chunk)
                        if time.monotonic()-last>20:
                            print(name,round(f.tell()/1e9,2),'GB downloaded',flush=True);last=time.monotonic()
                if partial.stat().st_size!=size:raise RuntimeError('Archive download is incomplete')
                partial.replace(archive)
                break
            except (requests.RequestException,RuntimeError):
                if attempt==4:raise
                time.sleep(min(2**attempt,10))
    actual=md5(archive)
    if actual!=expected:raise RuntimeError('OpenSLR MD5 mismatch: '+name)
    print('Verified archive; extracting',name,flush=True)
    with tarfile.open(archive,'r:gz') as source:
        members=source.getmembers()
        for member in members:
            path=Path(member.name)
            if path.is_absolute() or '..' in path.parts or member.issym() or member.islnk():
                raise RuntimeError('Unsafe archive member: '+member.name)
        source.extractall(output,members=members)
    files=list((output/'LibriSpeech'/name).rglob('*.flac'))
    if not files:raise RuntimeError('No speech extracted')
    info=dict(split=name,url=url,md5=actual,archive_bytes=size,flac_files=len(files),
        checksum_source='https://www.openslr.org/resources/12/md5sum.txt')
    stamp.write_text(json.dumps(info,indent=2)+'\n')
    if remove_archive:archive.unlink()
    print('READY',name,len(files),'utterances',flush=True)
    return info


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--splits',nargs='+',choices=list(ARCHIVES),default=list(ARCHIVES))
    parser.add_argument('--remove-archives',action='store_true',help='Delete only verified downloaded archives after extraction')
    parser.add_argument('--connections',type=int,default=8,help='Parallel byte-range connections for the large training archive')
    args=parser.parse_args()
    if args.connections<1:parser.error('--connections must be positive')
    archives=ROOT/'data/librispeech_archives';archives.mkdir(parents=True,exist_ok=True)
    output=ROOT/'data/librispeech_originals';output.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(lambda name:fetch_split(name,archives,output,args.remove_archives,args.connections),args.splits))


if __name__=='__main__':main()
