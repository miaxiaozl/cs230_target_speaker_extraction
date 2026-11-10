"""Run the three evaluation-only stages sequentially on the shared GPU."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime,timezone

ROOT=Path(__file__).resolve().parents[1]


def main():
    out=ROOT/'outputs/voxceleb_teacher_20261109';out.mkdir(parents=True,exist_ok=True)
    protocol_path=ROOT/'configs/voxceleb_teacher_comparison.json'
    protocol=json.loads(protocol_path.read_text())
    for name,expected in protocol['source_sha256'].items():
        assert hashlib.sha256((ROOT/'scripts'/name).read_bytes()).hexdigest()==expected,name
    stages=[('student_synthetic',['scripts/export_student_validation.py']),
            ('teacher_synthetic',['scripts/evaluate_voxceleb_teacher.py','--task','synthetic']),
            ('teacher_real_t',['scripts/evaluate_voxceleb_teacher.py','--task','real_t'])]
    record=dict(started_utc=datetime.now(timezone.utc).isoformat(),complete=False,stages=[],
                protocol_sha256=hashlib.sha256(protocol_path.read_bytes()).hexdigest())
    env=dict(os.environ,OMP_NUM_THREADS='4',CUBLAS_WORKSPACE_CONFIG=':4096:8',MPLBACKEND='Agg')
    for label,arguments in stages:
        print('Starting',label,flush=True)
        with (out/(label+'.log')).open('w') as log:
            result=subprocess.run([sys.executable,*arguments],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        record['stages'].append(dict(stage=label,returncode=result.returncode,finished_utc=datetime.now(timezone.utc).isoformat()))
        (out/'run_status.json').write_text(json.dumps(record,indent=2)+'\n')
        if result.returncode:
            raise RuntimeError(f'{label} failed; inspect its preserved log')
    record['complete']=True
    (out/'run_status.json').write_text(json.dumps(record,indent=2)+'\n')
    print('All evaluation stages completed; no training performed.',flush=True)


if __name__=='__main__':main()
