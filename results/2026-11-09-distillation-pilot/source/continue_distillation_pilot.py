"""Continue unchanged pilot after an archived GPU memory failure; keep other jobs."""
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/distillation_pilot_20261109'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    protocol_path=ROOT/'configs/distillation_pilot/protocol.json'
    protocol=json.loads(protocol_path.read_text())
    for name,digest in {**protocol['executed_sources_sha256'],**protocol['config_sha256']}.items():
        assert sha(ROOT/name)==digest,name
    assert json.loads((OUT/'allocator_preflight_checks.json').read_text())['passed']
    assert json.loads((OUT/'preflight_checks.json').read_text())['passed']
    status=json.loads((OUT/'run_status.json').read_text());assert not status['complete']
    failed=[s for s in status['stages'] if s['returncode']]
    assert len(failed)<=1
    status.setdefault('failed_attempts',[]).extend(failed)
    status['stages']=[s for s in status['stages'] if not s['returncode']]
    status['runtime_supplements']={'scripts/continue_distillation_pilot.py':sha(Path(__file__))}
    status['runtime_environment']={'PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True'}
    status['continuation_started_utc']=datetime.now(timezone.utc).isoformat()
    finished={s['stage'] for s in status['stages']}
    def execute(label,args):
        if label in finished:return
        print('Starting',label,flush=True)
        with (OUT/(label+'.log')).open('w') as log:
            result=subprocess.run([sys.executable,*args],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                env=dict(os.environ,OMP_NUM_THREADS='4',CUBLAS_WORKSPACE_CONFIG=':4096:8',MPLBACKEND='Agg',
                         PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'))
        status['stages'].append(dict(stage=label,returncode=result.returncode,finished_utc=datetime.now(timezone.utc).isoformat()))
        (OUT/'run_status.json').write_text(json.dumps(status,indent=2)+'\n')
        if result.returncode:raise RuntimeError(label+' failed; preserve the partial run before retrying')
    for arm in ['clean','distilled']:
        directory=ROOT/'runs/distillation_pilot_20261109'/arm
        if arm+'_first' not in finished:assert not directory.exists(),'Preserve any partial run first'
        for stage in ['first','resume']:
            execute(arm+'_'+stage,['-m','torch.distributed.run','--standalone','--nproc_per_node=1',
                'scripts/distillation_training_worker.py','--config',f'configs/distillation_pilot/{arm}_{stage}.yaml','--stage',stage])
        alias=directory/'avg_model.pt'
        if not alias.exists():alias.symlink_to('models/checkpoint_2.pt')
        execute(arm+'_real_t',['scripts/evaluate_real_t.py','--device','cuda','--threads','4',
            '--checkpoint-dir',str(directory.relative_to(ROOT)),'--checkpoint-sha256',sha(alias),
            '--expected-window','256','--label','distillation_'+arm,
            '--mixture-reference','outputs/real_t_checkpoint_comparison_20261109/short16/results.json',
            '--output-dir','outputs/distillation_pilot_20261109/real_t/'+arm])
    execute('inference_checks',['scripts/check_distilled_inference.py'])
    status['complete']=True;(OUT/'run_status.json').write_text(json.dumps(status,indent=2)+'\n')
    print('Matched pilot completed under the recorded allocator policy.',flush=True)


if __name__=='__main__':main()
