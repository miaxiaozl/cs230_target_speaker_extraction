"""Restore each pilot with its real window, then check raw streaming parity."""
import hashlib
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'vendor/wesep-real-tse'))
import torch
import soundfile as sf
from frontend_policy import load_project_extractor,frontend_settings
from probe_fixed_fft import stream
from validate_streaming import compare


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--label',choices=['original32','short16'],help='Check one completed arm and merge its evidence')
    args=parser.parse_args()
    torch.set_num_threads(4)
    manifest=json.loads((ROOT/'data/real_t_smoke/manifest.json').read_text())
    audio={}
    for role,meta in manifest['files'].items():
        path=ROOT/meta['path'];assert sha(path)==meta['sha256']
        values,sr=sf.read(path,dtype='float32');assert sr==16000
        audio[role]=torch.from_numpy(values)
    out=ROOT/'results/2026-11-09-matched-windows';out.mkdir(parents=True,exist_ok=True)
    previous=out/'inference_checks.json'
    result=json.loads(previous.read_text())['models'] if previous.exists() else {}
    for label,window in [('original32',512),('short16',256)]:
        if args.label and label!=args.label:continue
        directory=ROOT/'runs/matched_windows_20261109'/label
        weights=directory/'models/checkpoint_2.pt'
        alias=directory/'avg_model.pt'
        if not alias.exists():alias.symlink_to('models/checkpoint_2.pt')
        extractor=load_project_extractor(directory)
        core=extractor.model.cpu().eval()
        settings=frontend_settings(core)
        assert settings['analysis_window']==window
        torch.manual_seed(42)
        with torch.no_grad():embedding=core.spk_ft.spkemb.compute(audio['enrollment'].unsqueeze(0))
        core.spk_ft.spkemb.compute=lambda *a,**kw:embedding
        with torch.no_grad():reference=core(audio['mixture'].reshape(1,1,-1),audio['enrollment'].reshape(1,1,-1))[0,0]
        prediction,available=stream(core,embedding,audio['mixture'],[128])
        parity=compare(prediction,reference);assert parity['passed']
        positions=torch.arange(len(available));keep=(available>=0)&(positions>=window)
        delay=(available[keep]-(positions[keep]+1))/16
        base=audio['mixture'][:16384]
        cut=8192
        altered=base.clone();generator=torch.Generator().manual_seed(42)
        altered[cut:]+=.5*torch.randn(len(base)-cut,generator=generator)
        left,times=stream(core,embedding,base,[128]);right,_=stream(core,embedding,altered,[128])
        released=(times>=0)&(times<=cut)
        unchanged=torch.equal(left[released],right[released]);assert unchanged
        result[label]=dict(frontend=settings,checkpoint_sha256=sha(weights),parity=parity,
            sample_wait_ms=dict(min=float(delay.min()),max=float(delay.max())),
            released_prefix_unchanged=True,
            scope='Raw CPU output with cached enrollment; illustrative REAL-T example, no ASR quality score or realtime guarantee')
        print(label,'passed',flush=True)
        del extractor,core
    report=dict(passed=True,complete=set(result)=={'original32','short16'},models=result,input_manifest=manifest,
        code_sha256={p:sha(ROOT/'scripts'/p) for p in ['check_trained_window_inference.py','frontend_policy.py','probe_fixed_fft.py','streaming_tse.py']})
    (out/'inference_checks.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
