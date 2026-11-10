"""Audit paired training data, frontend/resume state and held-out SI-SDR."""
import argparse
from copy import deepcopy
import hashlib
import csv
import json
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parents[1]


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_trace(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',default='runs/matched_windows_20261109')
    parser.add_argument('--output',default='results/2026-11-09-matched-windows')
    args=parser.parse_args();run=ROOT/args.run_dir;out=ROOT/args.output
    import numpy as np
    import yaml
    configs={label:yaml.safe_load((ROOT/f'configs/matched_windows_pilot/{label}_first.yaml').read_text())
             for label in ['original32','short16']}
    canonical=[]
    for label in configs:
        c=deepcopy(configs[label]);c.pop('exp_dir');c['model_args']['tse_model']['frontend'].update(analysis_window=0,synthesis_window=0)
        canonical.append(c)
    assert canonical[0]==canonical[1],'Unexpected configuration difference'
    metadata=ROOT/'results/2026-11-09-librimix-data'
    manifest=json.loads((metadata/'manifest.json').read_text())
    for split in ['train','dev']:
        assert sha(metadata/split/'samples.jsonl')==manifest['splits'][split]['samples_sha256']
    dev_keys={json.loads(l)['key'] for l in (metadata/'dev/samples.jsonl').read_text().splitlines()}
    train_keys={json.loads(l)['key'] for l in (metadata/'train/samples.jsonl').read_text().splitlines()}
    data={};checks={};summary={}
    for label,window in [('original32',512),('short16',256)]:
        directory=run/label
        first=json.loads((directory/'first_metrics.json').read_text())
        resumed=json.loads((directory/'resume_metrics.json').read_text())
        assert first['completed'] and resumed['completed']
        assert first['strict_initial_state_equal']
        assert first['encoder_state_unchanged'] and resumed['encoder_state_unchanged']
        assert all(resumed['resume_checks'].values())
        assert first['gradient_checks']==resumed['gradient_checks']==256
        assert first['checkpoints'][0]['optimizer_steps']['min']==256
        assert first['checkpoints'][0]['optimizer_steps']['max']==256
        assert resumed['restored_optimizer_steps']['min']==256
        assert resumed['restored_optimizer_steps']['max']==256
        assert resumed['checkpoints'][0]['optimizer_steps']['min']==512
        assert resumed['checkpoints'][0]['optimizer_steps']['max']==512
        assert first['frontend']==resumed['frontend']
        assert first['frontend']['analysis_window']==window and first['frontend']['fft_size']==512
        for checkpoint in first['checkpoints']+resumed['checkpoints']:
            assert sha(ROOT/checkpoint['path'])==checkpoint['sha256']
        for stage,report in [('first',first),('resume',resumed)]:
            assert sha(directory/(stage+'_batches.jsonl'))==report['trace_sha256']
            for file,digest in report['code_sha256'].items():assert sha(ROOT/'scripts'/file)==digest,file
            for file,digest in report['vendor_sha256'].items():assert sha(ROOT/'vendor/wesep-real-tse'/file)==digest,file
        rows=read_trace(directory/'first_batches.jsonl')+read_trace(directory/'resume_batches.jsonl')
        phases={name:[r for r in rows if r['phase']==name] for name in ['baseline_val','train','val']}
        assert len(phases['baseline_val'])==500 and len(phases['train'])==512 and len(phases['val'])==1000
        for phase,epoch in [('baseline_val',0),('val',1),('val',2)]:
            group=[r for r in phases[phase] if r['epoch']==epoch]
            assert len(group)==500 and {r['key'][0] for r in group}==dev_keys
            assert all(len(r['losses'])==2 and r['shapes']['wav_mix'][0]==2 and 0<=r['omitted_tail_samples']<128 for r in group)
        train=phases['train'];assert all(r['shapes']['wav_mix']==[2,1,48000] and r['key'][0] in train_keys for r in train)
        validations={epoch:[r for r in rows if r['phase'] in ['val','baseline_val'] and r['epoch']==epoch] for epoch in [0,1,2]}
        for epoch in [1,2]:
            for a,b in zip(validations[0],validations[epoch]):
                assert a['key']==b['key'] and a['tensor_sha256']==b['tensor_sha256'] and a['encoder_input_sha256']==b['encoder_input_sha256']
        means={epoch:statistics.mean(-r['mean_loss'] for r in validations[epoch]) for epoch in validations}
        for item in first['validation']+resumed['validation']:
            assert abs(means[item['epoch']]-item['si_sdr_db'])<1e-5
        data[label]=dict(rows=rows,validation=validations,first=first,resume=resumed)
        summary[label]=dict(frontend=first['frontend'],updates=512,
            unique_training_mixtures=len({r['key'][0] for r in train}),
            train_first64_si_sdr_db=statistics.mean(-r['mean_loss'] for r in train[:64]),
            train_last64_si_sdr_db=statistics.mean(-r['mean_loss'] for r in train[-64:]),
            validation_si_sdr_db={str(k*256):v for k,v in means.items()},
            validation_change_db=means[2]-means[0],
            training_seconds=sum(e['seconds'] for report in [first,resumed] for e in report['epochs']),
            validation_seconds=sum(v['seconds'] for report in [first,resumed] for v in report['validation']),
            peak_training_allocated_mib=max(e['peak_allocated_mib'] for report in [first,resumed] for e in report['epochs']),
            checkpoint=resumed['checkpoints'][0])
        checks[label]=dict(strict_initial_state=True,encoder_state_unchanged=True,fresh_process_resume_exact=True,
                           optimizer_steps_256_to_512=True,validation_all_500=True,validation_inputs_features_fixed=True)
    left=data['original32']['rows'];right=data['short16']['rows']
    assert len(left)==len(right)
    for a,b in zip(left,right):
        assert all(a[k]==b[k] for k in ['phase','epoch','step','key','tensor_sha256','shapes','encoder_input_sha256','scored_samples','omitted_tail_samples']), (a['phase'],a['epoch'],a['step'])
    checks['cross_window']=dict(configs_only_window_and_directory_differ=True,
        all_actual_batches_match=True,all_encoder_input_features_match=True,
        paired_mixture_batches=len(left),target_examples=len(left)*2)
    paired=np.array([-b['mean_loss']+a['mean_loss'] for a,b in zip(data['original32']['validation'][2],data['short16']['validation'][2])])
    rng=np.random.default_rng(20261109)
    bootstrap=np.array([rng.choice(paired,len(paired),replace=True).mean() for _ in range(10000)])
    comparison=dict(final_short_minus_original_si_sdr_db=float(paired.mean()),
        initial_short_minus_original_si_sdr_db=summary['short16']['validation_si_sdr_db']['0']-summary['original32']['validation_si_sdr_db']['0'],
        paired_mixture_bootstrap_95_percent=[float(v) for v in np.quantile(bootstrap,[.025,.975])],
        bootstrap_note='Resample 500 mixture means, preserving paired targets; conditional on these checkpoints/data, not training-seed uncertainty')
    report=dict(passed=True,checks=checks,summary=summary,comparison=comparison,
        scope='Single-seed bounded adaptation pilot on prepared Libri2Mix; no REAL-T WER or reserved-test scoring, no convergence claim',
        source_script_sha256=sha(Path(__file__)))
    out.mkdir(parents=True,exist_ok=True)
    (out/'analysis.json').write_text(json.dumps(report,indent=2)+'\n')
    with (out/'validation_scores.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['window','updates','mixture','target1_si_sdr_db','target2_si_sdr_db','mean_si_sdr_db','scored_samples','omitted_tail_samples'])
        for label in data:
            for epoch,rows in data[label]['validation'].items():
                for r in rows:writer.writerow([label,epoch*256,r['key'][0],*[-v for v in r['losses']],-r['mean_loss'],r['scored_samples'],r['omitted_tail_samples']])
    with (out/'training_curve.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['window','update','mixture','mean_si_sdr_db'])
        for label in data:
            for i,r in enumerate([r for r in data[label]['rows'] if r['phase']=='train'],1):
                writer.writerow([label,i,r['key'][0],-r['mean_loss']])
    print(json.dumps(dict(summary=summary,comparison=comparison),indent=2))
    # Scientific plot of observed objectives; no realtime/physical-latency claim.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,3.6))
    for label,color in [('original32','#2166ac'),('short16','#d95f02')]:
        display={'original32':'32 ms active window','short16':'16 ms active window'}[label]
        train=[r for r in data[label]['rows'] if r['phase']=='train']
        values=np.array([-r['mean_loss'] for r in train]);smooth=np.convolve(values,np.ones(32)/32,mode='valid')
        axes[0].plot(np.arange(32,513),smooth,label=display,color=color)
        axes[1].plot([0,256,512],[summary[label]['validation_si_sdr_db'][str(s)] for s in [0,256,512]],'o-',label=display,color=color)
    axes[0].set_title('Training: 32-update moving mean');axes[1].set_title('Validation: all 500 mixtures')
    for ax in axes:
        ax.set_xlabel('Optimizer updates');ax.set_ylabel('SI-SDR (dB, higher is better)');ax.grid(alpha=.2);ax.legend()
    fig.tight_layout();fig.savefig(out/'learning_curves.png',dpi=180);plt.close(fig)


if __name__=='__main__':main()
