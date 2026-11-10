"""Plot the audited matched teacher/student comparison; no scoring or selection."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/2026-11-09-voxceleb-teacher'


def main():
    report=json.loads((OUT/'analysis.json').read_text())
    assert report['passed'] and report['complete']
    synthetic=report['synthetic'];real=report['real_t']
    colors=['#4477AA','#228833']
    names=['8 ms student','VoxCeleb teacher']
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,3,figsize=(13,4.5),gridspec_kw={'width_ratios':[1,1,1.6]})
    for ax,values,title,ylabel in [
        (axes[0],[synthetic['student_si_sdr_db'],synthetic['teacher_si_sdr_db']],
         'Synthetic validation: higher is better','Mean SI-SDR (dB)'),
        (axes[1],[100*real['aggregate'][c]['corpus_wer'] for c in ['student','teacher']],
         'REAL-T / AMI: lower is better','Word-weighted WER (%)')]:
        bars=ax.bar(names,values,color=colors,width=.65)
        ax.bar_label(bars,labels=[f'{v:.2f}' for v in values],padding=4)
        ax.set_ylim(0,max(values)*1.23);ax.set_title(title,fontsize=11,pad=14)
        ax.set_ylabel(ylabel);ax.tick_params(axis='x',labelrotation=12)
        ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    families=real['meeting_families'];x=np.arange(len(families));width=.36
    for i,condition in enumerate(['student','teacher']):
        values=[100*f[condition]['corpus_wer'] for f in families.values()]
        axes[2].bar(x+(i-.5)*width,values,width,color=colors[i],label=names[i])
    axes[2].set_xticks(x,[f'{g}\n(n={v["trials"]})' for g,v in families.items()])
    axes[2].set_ylabel('Word-weighted WER (%)');axes[2].set_title('Same 100 trials, four meeting families',fontsize=11,pad=14)
    axes[2].legend(frameon=False,fontsize=9);axes[2].grid(axis='y',alpha=.2);axes[2].set_axisbelow(True)
    fig.suptitle('Teacher qualification: unchanged checkpoints, matched inputs',fontsize=14,y=.99)
    fig.text(.02,.02,'500 synthetic mixtures / 1,000 targets; 100 English AMI DEV trials. '
             'Teacher is noncausal; training histories differ. No distillation.',fontsize=9)
    fig.tight_layout(rect=(0,.07,1,.94))
    for extension in ['png','pdf']:fig.savefig(OUT/('comparison.'+extension),dpi=180)
    plt.close(fig)
    (OUT/'plot_provenance.json').write_text(json.dumps(dict(
        analysis_sha256=hashlib.sha256((OUT/'analysis.json').read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        matplotlib=matplotlib.__version__,numpy=np.__version__),indent=2)+'\n')


if __name__=='__main__':main()
