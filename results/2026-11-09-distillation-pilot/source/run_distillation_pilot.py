"""Run preflights, matched native training and fixed REAL-T scoring sequentially."""
from copy import deepcopy
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import yaml

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/distillation_pilot_20261109'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    OUT.mkdir(exist_ok=True)
    protocol_path=ROOT/'configs/distillation_pilot/protocol.json'
    protocol=json.loads(protocol_path.read_text())
    for name,digest in protocol['executed_sources_sha256'].items():assert sha(ROOT/name)==digest,name
    assert json.loads((OUT/'inputs.json').read_text())['complete']
    status=dict(started_utc=datetime.now(timezone.utc).isoformat(),complete=False,stages=[],protocol_sha256=sha(protocol_path))
    def execute(label,args):
        print('Starting',label,flush=True)
        with (OUT/(label+'.log')).open('w') as log:
            result=subprocess.run([sys.executable,*args],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                env=dict(os.environ,OMP_NUM_THREADS='4',CUBLAS_WORKSPACE_CONFIG=':4096:8',MPLBACKEND='Agg'))
        status['stages'].append(dict(stage=label,returncode=result.returncode,finished_utc=datetime.now(timezone.utc).isoformat()))
        (OUT/'run_status.json').write_text(json.dumps(status,indent=2)+'\n')
        if result.returncode:raise RuntimeError(label+' failed; inspect the preserved log')
    execute('teacher_targets',['scripts/cache_distillation_training.py','--task','targets'])
    # Excluded four-update probes exercise both objectives and fresh-process resume.
    for arm in ['clean','distilled']:
        config=yaml.safe_load((ROOT/f'configs/distillation_pilot/{arm}_first.yaml').read_text())
        config['exp_dir']='runs/distillation_probe_20261109/'+arm
        assert not (ROOT/config['exp_dir']).exists(),'Preserve any prior probe evidence'
        config['dataset_args']['sample_num_per_epoch']=2
        config['pilot_protocol']=deepcopy(config['pilot_protocol'])
        config['pilot_protocol'].update(id='excluded-distillation-probe',updates_per_epoch=2,total_updates=4,validation_mixtures=2)
        first=OUT/(arm+'_probe_first.yaml');first.write_text(yaml.safe_dump(config,sort_keys=False))
        resume=deepcopy(config);resume['model_init']['tse_model']=None
        resume['checkpoint']=config['exp_dir']+'/models/checkpoint_1.pt'
        second=OUT/(arm+'_probe_resume.yaml');second.write_text(yaml.safe_dump(resume,sort_keys=False))
        for stage,path in [('first',first),('resume',second)]:
            execute(arm+'_probe_'+stage,['-m','torch.distributed.run','--standalone','--nproc_per_node=1',
                    'scripts/distillation_training_worker.py','--config',str(path.relative_to(ROOT)),'--stage',stage])
    probes={}
    for arm in ['clean','distilled']:
        directory=ROOT/'runs/distillation_probe_20261109'/arm
        first=json.loads((directory/'first_metrics.json').read_text())
        resume=json.loads((directory/'resume_metrics.json').read_text())
        assert first['completed'] and resume['completed'] and all(resume['resume_checks'].values())
        assert first['strict_initial_state_equal'] and first['encoder_state_unchanged'] and resume['encoder_state_unchanged']
        assert first['gradient_checks']==resume['gradient_checks']==2
        rows=[json.loads(l) for stage in ['first','resume'] for l in (directory/(stage+'_batches.jsonl')).read_text().splitlines()]
        probes[arm]=[r for r in rows if r['phase']=='train']
    for a,b in zip(probes['clean'],probes['distilled']):
        for field in ['epoch','step','key','tensor_sha256','encoder_input_sha256','teacher_sha256','learning_rate']:
            assert a[field]==b[field],field
    assert probes['clean'][0]['clean_losses']==probes['distilled'][0]['clean_losses']
    (OUT/'preflight_checks.json').write_text(json.dumps(dict(passed=True,updates_per_arm=4,
        identical_batches_features_targets_and_lr=True,identical_first_step_clean_losses=True,
        exact_fresh_process_resume=True,scope='Excluded preflight; full pilots restart from original student with fresh Adam.'),indent=2)+'\n')
    for arm in ['clean','distilled']:
        directory=ROOT/'runs/distillation_pilot_20261109'/arm
        assert not directory.exists(),'Preserve prior pilot evidence'
        for stage in ['first','resume']:
            execute(arm+'_'+stage,['-m','torch.distributed.run','--standalone','--nproc_per_node=1',
                'scripts/distillation_training_worker.py','--config',f'configs/distillation_pilot/{arm}_{stage}.yaml','--stage',stage])
        (directory/'avg_model.pt').symlink_to('models/checkpoint_2.pt')
        execute(arm+'_real_t',['scripts/evaluate_real_t.py','--device','cuda','--threads','4',
            '--checkpoint-dir',str(directory.relative_to(ROOT)),'--checkpoint-sha256',sha(directory/'avg_model.pt'),
            '--expected-window','256','--label','distillation_'+arm,
            '--mixture-reference','outputs/real_t_checkpoint_comparison_20261109/short16/results.json',
            '--output-dir','outputs/distillation_pilot_20261109/real_t/'+arm])
    execute('inference_checks',['scripts/check_distilled_inference.py'])
    status['complete']=True;(OUT/'run_status.json').write_text(json.dumps(status,indent=2)+'\n')
    print('Matched distillation pilot completed. No commits or pushes.',flush=True)


if __name__=='__main__':main()
