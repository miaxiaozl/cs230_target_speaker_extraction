"""Run two separate trainer processes and verify checkpoint restoration."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', help='New empty run directory relative to the repo')
    args = parser.parse_args()
    os.chdir(ROOT)
    run = Path(args.run_dir or ('runs/tiny_training_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')))
    if run.exists():
        raise RuntimeError('Choose a new run directory; refusing to overwrite ' + str(run))
    run.mkdir(parents=True)
    manifest = json.loads((ROOT / 'data/tiny_training/manifest.json').read_text())
    for entry in manifest['files']:
        if hashlib.sha256((ROOT / entry['path']).read_bytes()).hexdigest() != entry['sha256']:
            raise RuntimeError('Data checksum mismatch: ' + entry['path'])
    config = yaml.safe_load((ROOT / 'vendor/wesep-real-tse/examples/audio/librimix/confs/tse_bsrnn_spk.yaml').read_text())
    pretrained = yaml.safe_load((ROOT / 'pretrained/spk_emb_causal_100/config.yaml').read_text())
    config['model_args'] = deepcopy(pretrained['model_args'])
    encoder = config['model_args']['tse_model']['speaker']['speaker_model']['speaker_encoder']
    encoder.update(pretrained=None, freeze=True)
    config['dataloader_args'].update(batch_size=1, num_workers=2, prefetch_factor=2)
    config['dataset_args'].update(shuffle=False, sample_num_per_epoch=32, chunk_len=48000)
    config.update(exp_dir=str(run), data_type='raw', gpus=[0], num_epochs=2, num_avg=1,
                  save_epoch_interval=1, log_batch_interval=1, enable_amp=False,
                  train_data='data/tiny_training/train/raw.list',
                  train_samples='data/tiny_training/train/samples.jsonl',
                  train_cues='data/tiny_training/train/cues.yaml',
                  val_data='data/tiny_training/val/raw.list',
                  val_samples='data/tiny_training/val/samples.jsonl',
                  val_cues='data/tiny_training/val/cues.yaml')
    config['model_init']['tse_model'] = 'pretrained/spk_emb_causal_100/avg_model.pt'
    config['speaker_encoder_policy'] = 'frozen_parameters_and_eval_statistics'
    config['scheduler_args']['tse_model'].update(initial_lr=1e-4, final_lr=2.5e-5)
    first_config = run / 'first.yaml'
    first_config.write_text(yaml.safe_dump(config))
    worker = ROOT / 'scripts/tiny_training_worker.py'
    environment = dict(os.environ, OMP_NUM_THREADS='4', MPLBACKEND='Agg')
    command = [sys.executable, '-m', 'torch.distributed.run', '--standalone',
               '--nproc_per_node=1', str(worker)]
    with (run / 'first.log').open('w') as log:
        subprocess.run(command + ['--config', str(first_config), '--stage', 'first'],
                       env=environment, stdout=log, stderr=subprocess.STDOUT, check=True)
    print('First epoch saved; starting a new trainer process to resume', flush=True)
    config['checkpoint'] = str(run / 'models/checkpoint_1.pt')
    config['model_init']['tse_model'] = None
    resume_config = run / 'resume.yaml'
    resume_config.write_text(yaml.safe_dump(config))
    with (run / 'resume.log').open('w') as log:
        subprocess.run(command + ['--config', str(resume_config), '--stage', 'resume'],
                       env=environment, stdout=log, stderr=subprocess.STDOUT, check=True)
    first = json.loads((run / 'first_metrics.json').read_text())
    resumed = json.loads((run / 'resume_metrics.json').read_text())
    checks = dict(first_completed=first.get('completed', False),
        resume_completed=resumed.get('completed', False),
        first_updates=first['gradient_checks']==32,
        resumed_updates=resumed['gradient_checks']==32,
        checkpoint1_optimizer_step=first['checkpoints'][0]['optimizer_steps']['max']==32,
        restored_optimizer_step=resumed['restored_optimizer_steps']['max']==32,
        checkpoint2_optimizer_step=resumed['checkpoints'][0]['optimizer_steps']['max']==64,
        resumed_epoch=resumed['epochs'][0]['epoch']==2,
        encoder_frozen_first=first['encoder_state_unchanged'],
        encoder_frozen_resume=resumed['encoder_state_unchanged'],
        **resumed['resume_checks'])
    train_losses = first['losses']['train'] + resumed['losses']['train']
    report = dict(passed=all(checks.values()), checks=checks,
        run_dir=str(run), source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        train_updates=len(train_losses), first_8_loss_mean=statistics.mean(train_losses[:8]),
        last_8_loss_mean=statistics.mean(train_losses[-8:]),
        first=first, resumed=resumed,
        data_description=manifest['description'],
        limitations=['Warm-started checkpoint on custom tiny mixtures, not official LibriMix reproduction.',
                     'No representative quality claim or lower-delay model.',
                     'Upstream checkpoint does not restore RNG or data-loader position; exact trajectory equivalence is not tested.'])
    (run / 'results.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps({k:report[k] for k in ('passed','checks','run_dir','train_updates','first_8_loss_mean','last_8_loss_mean')},indent=2))
    if not report['passed']:
        raise RuntimeError('Tiny training/save/resume check failed')


if __name__ == '__main__':
    main()
