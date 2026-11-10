"""Plot audited SI-SDR and WER for the matched distillation pilot."""
import hashlib
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/2026-11-09-distillation-pilot'


def main():
    report=json.loads((OUT/'analysis.json').read_text());assert report['passed'] and report['complete']
    colors=['#4477AA','#228833'];labels=['Clean target only','Clean + teacher loss']
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,3,figsize=(13,4.5),gridspec_kw={'width_ratios':[1.15,1,1.4]})
    for arm,color,label in zip(['clean','distilled'],colors,labels):
        values=report['arms'][arm]['validation_si_sdr_db']
        axes[0].plot([0,256,512],[values[str(e)] for e in [0,1,2]],'-o',color=color,label=label)
    axes[0].set(xlabel='Additional optimizer updates',ylabel='Mean SI-SDR (dB)',title='500 synthetic validation mixtures')
    axes[0].legend(frameon=False,fontsize=9)
    names=['Starting\nstudent','Clean only','Distilled']
    values=[100*report['initial_student']['real_t']['corpus_wer']]+[100*report['arms'][a]['real_t']['corpus_wer'] for a in ['clean','distilled']]
    bars=axes[1].bar(names,values,color=['#999999',*colors],width=.65)
    axes[1].bar_label(bars,labels=[f'{v:.2f}%' for v in values],padding=4)
    axes[1].set(ylabel='Word-weighted WER (%)',title='Same 100 English AMI DEV trials',ylim=(0,max(values)*1.22))
    groups=report['meeting_families'];x=np.arange(len(groups));width=.25
    for i,(arm,color,label) in enumerate(zip(['initial','clean','distilled'],['#999999',*colors],['Starting student',*labels])):
        axes[2].bar(x+(i-1)*width,[100*v[arm+'_wer'] for v in groups.values()],width,color=color,label=label)
    axes[2].set_xticks(x,[f'{k}\n(n={v["trials"]})' for k,v in groups.items()])
    axes[2].set(ylabel='Word-weighted WER (%)',title='Distillation effect by meeting family')
    axes[2].legend(frameon=False,fontsize=9)
    for ax in axes:ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.suptitle('Matched continued-training pilot: identical student, batches, learning rates and 512-update budget',fontsize=12,y=.99)
    fig.text(.02,.02,'Higher SI-SDR and lower WER are better. Fixed teacher weight 0.25; one seed. Student frontend and streaming delay unchanged.',fontsize=9)
    fig.tight_layout(rect=(0,.07,1,.94))
    for extension in ['png','pdf']:fig.savefig(OUT/('comparison.'+extension),dpi=180)
    plt.close(fig)
    shutil.copy2(Path(__file__),OUT/'source'/Path(__file__).name)
    (OUT/'plot_provenance.json').write_text(json.dumps(dict(analysis_sha256=hashlib.sha256((OUT/'analysis.json').read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),matplotlib=matplotlib.__version__,numpy=np.__version__),indent=2)+'\n')


if __name__=='__main__':main()
