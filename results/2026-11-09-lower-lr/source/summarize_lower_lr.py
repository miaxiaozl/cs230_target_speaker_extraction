"""Audit one lower-LR original-window pilot against the prior matched run."""
import argparse
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parents[1]


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--new-run',default='runs/lower_lr_original32_20261109')
    parser.add_argument('--comparison',default='runs/matched_windows_20261109/original32')
    parser.add_argument('--output',default='results/2026-11-09-lower-lr')
    args=parser.parse_args()
    import numpy as np
    import torch
    import yaml
    old_config=yaml.safe_load((ROOT/'configs/matched_windows_pilot/original32_first.yaml').read_text())
    new_config=yaml.safe_load((ROOT/'configs/lower_lr_original32/first.yaml').read_text())
    canonical=[]
    for config in [old_config,new_config]:
        config=deepcopy(config)
        config.pop('exp_dir');config.pop('pilot_protocol')
        config['optimizer_args']['tse_model']['lr']=0
        config['scheduler_args']['tse_model'].update(initial_lr=0,final_lr=0)
        canonical.append(config)
    assert canonical[0]==canonical[1]
    assert new_config['scheduler_args']['tse_model']['initial_lr']==1e-5
    assert new_config['scheduler_args']['tse_model']['final_lr']==5e-6
    data={};summary={}
    metadata=ROOT/'results/2026-11-09-librimix-data'
    dev_keys={json.loads(l)['key'] for l in (metadata/'dev/samples.jsonl').read_text().splitlines()}
    train_keys={json.loads(l)['key'] for l in (metadata/'train/samples.jsonl').read_text().splitlines()}
    for label,directory in [('prior_lr',ROOT/args.comparison),('lower_lr',ROOT/args.new_run)]:
        records=[];reports=[];checkpoint_lrs=[]
        for stage,expected_step in [('first',256),('resume',512)]:
            report=json.loads((directory/(stage+'_metrics.json')).read_text())
            assert report['completed'] and report['gradient_checks']==256
            assert report['encoder_state_unchanged']
            if stage=='first':assert report['strict_initial_state_equal']
            else:
                assert all(report['resume_checks'].values())
                assert report['restored_optimizer_steps']['min']==report['restored_optimizer_steps']['max']==256
            assert report['frontend']['analysis_window']==report['frontend']['synthesis_window']==512
            assert report['frontend']['fft_size']==512 and report['frontend']['hop_length']==128
            checkpoint=report['checkpoints'][0]
            assert checkpoint['optimizer_steps']['min']==checkpoint['optimizer_steps']['max']==expected_step
            path=ROOT/checkpoint['path'];assert sha(path)==checkpoint['sha256']
            state=torch.load(path,map_location='cpu',weights_only=True)
            checkpoint_lrs.append(state['optimizers'][0]['param_groups'][0]['lr'])
            expected_initial=1e-4 if label=='prior_lr' else 1e-5
            assert state['schedulers'][0]['initial_lr']==expected_initial
            assert state['schedulers'][0]['final_lr']==expected_initial/2
            assert state['project_frontend']==[report['frontend']]
            del state
            for name,digest in report['code_sha256'].items():assert sha(ROOT/'scripts'/name)==digest,name
            for name,digest in report['vendor_sha256'].items():assert sha(ROOT/'vendor/wesep-real-tse'/name)==digest,name
            trace=directory/(stage+'_batches.jsonl');assert sha(trace)==report['trace_sha256']
            records.extend(json.loads(line) for line in trace.read_text().splitlines())
            reports.append(report)
        train=[r for r in records if r['phase']=='train'];assert len(train)==512
        assert all(r['shapes']['wav_mix']==[2,1,48000] and r['key'][0] in train_keys for r in train)
        val={epoch:[r for r in records if r['phase'] in ['baseline_val','val'] and r['epoch']==epoch] for epoch in [0,1,2]}
        for epoch,rows in val.items():
            assert len(rows)==500 and {r['key'][0] for r in rows}==dev_keys
            assert all(len(r['losses'])==2 and 0<=r['omitted_tail_samples']<128 for r in rows)
            for a,b in zip(val[0],rows):
                assert all(a[k]==b[k] for k in ['key','tensor_sha256','encoder_input_sha256','shapes','scored_samples','omitted_tail_samples'])
        means={str(epoch*256):statistics.mean(-r['mean_loss'] for r in rows) for epoch,rows in val.items()}
        for report in reports:
            for entry in report['validation']:assert abs(means[str(entry['epoch']*256)]-entry['si_sdr_db'])<1e-5
        summary[label]=dict(validation_si_sdr_db=means,change_from_initial_db=means['512']-means['0'],
            updates=512,distinct_training_mixtures=len({r['key'][0] for r in train}),
            checkpoint_actual_lrs=checkpoint_lrs,final_checkpoint=reports[1]['checkpoints'][0],
            training_seconds=sum(r['epochs'][0]['seconds'] for r in reports),
            validation_seconds=sum(e['seconds'] for r in reports for e in r['validation']),
            peak_training_allocated_mib=max(r['epochs'][0]['peak_allocated_mib'] for r in reports))
        data[label]=dict(records=records,validation=val,reports=reports)
    old=data['prior_lr'];new=data['lower_lr'];assert len(old['records'])==len(new['records'])==2012
    for a,b in zip(old['records'],new['records']):
        assert all(a[k]==b[k] for k in ['phase','epoch','step','key','tensor_sha256','encoder_input_sha256','shapes','scored_samples','omitted_tail_samples']), (a['phase'],a['epoch'],a['step'])
    initial_difference=max(abs(x-y) for a,b in zip(old['validation'][0],new['validation'][0]) for x,y in zip(a['losses'],b['losses']))
    assert initial_difference<1e-5
    ratios=[b/a for a,b in zip(summary['prior_lr']['checkpoint_actual_lrs'],summary['lower_lr']['checkpoint_actual_lrs'])]
    assert all(abs(r-.1)<1e-12 for r in ratios)
    rng=np.random.default_rng(20261109)
    comparisons={}
    for label,reference in [('lower_minus_prior_final',old['validation'][2]),('lower_minus_unchanged',new['validation'][0])]:
        delta=np.array([-b['mean_loss']+a['mean_loss'] for a,b in zip(reference,new['validation'][2])])
        bootstrap=np.array([rng.choice(delta,len(delta),replace=True).mean() for _ in range(10000)])
        comparisons[label]=dict(mean_db=float(delta.mean()),paired_mixture_bootstrap_95_percent=[float(v) for v in np.quantile(bootstrap,[.025,.975])])
    report=dict(passed=True,summary=summary,comparisons=comparisons,
        checks=dict(configs_only_learning_rate_and_run_metadata_differ=True,all2012_batches_and_encoder_features_match=True,
                    fixed_validation_all500=True,strict_same_initial_weights=True,encoder_parameters_statistics_unchanged=True,
                    exact_fresh_process_resume=True,optimizer_steps_256_to512=True,actual_checkpoint_lr_ratio_0_1=ratios,
                    initial_per_target_score_max_abs_difference=initial_difference),
        limitations=['Single training seed and 512 updates; not convergence or full 5,000-mixture training.',
                     'Synthetic custom-validation protocol, not REAL-T WER or official full Libri2Mix benchmark.',
                     'Mixture-bootstrap intervals condition on fixed models/pool; repeated speakers and training-seed uncertainty are not fully represented.'],
        source_script_sha256=sha(Path(__file__)))
    out=ROOT/args.output;out.mkdir(parents=True,exist_ok=True)
    (out/'analysis.json').write_text(json.dumps(report,indent=2)+'\n')
    with (out/'validation_scores.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['learning_rate_condition','updates','mixture','target1_si_sdr_db','target2_si_sdr_db','mean_si_sdr_db'])
        for label,values in data.items():
            for epoch,rows in values['validation'].items():
                for r in rows:w.writerow([label,epoch*256,r['key'][0],*[-v for v in r['losses']],-r['mean_loss']])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,3.6))
    fig.suptitle('Original 32 ms window: learning-rate comparison')
    for label,color,display in [('prior_lr','#2166ac','Prior LR: 1e-4 → 5e-5'),('lower_lr','#d95f02','Lower LR: 1e-5 → 5e-6')]:
        train=np.array([-r['mean_loss'] for r in data[label]['records'] if r['phase']=='train'])
        axes[0].plot(np.arange(32,513),np.convolve(train,np.ones(32)/32,mode='valid'),color=color,label=display)
        axes[1].plot([0,256,512],[summary[label]['validation_si_sdr_db'][str(s)] for s in [0,256,512]],'o-',color=color,label=display)
    axes[1].axhline(summary['prior_lr']['validation_si_sdr_db']['0'],color='gray',linestyle=':',label='Unchanged checkpoint')
    axes[0].set_title('Training: 32-update moving mean');axes[1].set_title('Validation: all 500 mixtures')
    for ax in axes:
        ax.set_xlabel('Optimizer updates');ax.set_ylabel('SI-SDR (dB, higher is better)');ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.tight_layout(rect=(0,0,1,.94));fig.savefig(out/'learning_curves.png',dpi=180);plt.close(fig)
    print(json.dumps(dict(summary=summary,comparisons=comparisons),indent=2))


if __name__=='__main__':main()
