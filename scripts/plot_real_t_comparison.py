"""Plot audited four-checkpoint WER and error composition without rerunning inference."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', default='results/2026-11-09-real-t-checkpoints')
    args = parser.parse_args()
    directory = ROOT/args.results
    report = json.loads((directory/'analysis.json').read_text())
    assert report['passed'] and report['complete'] and report['trials'] == 100
    labels = ['Mixture', 'Released\n32 ms', 'Adapted\n32 ms', 'Adapted\n16 ms', 'Lower LR\n32 ms']
    keys = ['released32', 'original32', 'short16', 'original32_lower_lr']
    values = [report['mixture']]+[report['models'][k] for k in keys]
    colors = ['#8895a7', '#304b68', '#3990b5', '#d78a39', '#459b70']
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), layout='constrained')
    x = np.arange(len(labels))
    wer = [100*v['corpus_wer'] for v in values]
    axes[0].bar(x, wer, color=colors, width=.68)
    axes[0].set(xticks=x, xticklabels=labels, ylabel='Word-weighted WER (%) — lower is better',
                title='Same 100 English REAL-T DEV/AMI mixtures', ylim=(0, max(wer)*1.16))
    for i, value in enumerate(wer):
        axes[0].text(i, value+.6, f'{value:.2f}%', ha='center', fontsize=10)
    bottom = np.zeros(len(values))
    for field, label, color in [('substitutions','Substitutions','#5982ac'),
                                ('deletions','Deletions','#d9a157'),
                                ('insertions','Insertions','#8da78b')]:
        height = np.array([v[field] for v in values])
        axes[1].bar(x, height, bottom=bottom, label=label, color=color, width=.68)
        bottom += height
    axes[1].set(xticks=x, xticklabels=labels, ylabel='Recognized word errors',
                title=f"Error composition ({report['mixture']['reference_words']:,} reference words)")
    axes[1].set_ylim(0, bottom.max()*1.16)
    axes[1].legend(loc='upper center', ncol=3, frameon=False, fontsize=8)
    for ax in axes:
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y', alpha=.16)
        ax.set_axisbelow(True)
    fig.suptitle('Released checkpoint versus three 512-update adaptation pilots', fontsize=14)
    fig.savefig(directory/'wer_comparison.png', dpi=180)
    plt.close(fig)
    source = directory/'source'
    source.mkdir(exist_ok=True)
    shutil.copy2(Path(__file__), source/Path(__file__).name)
    (directory/'plot_provenance.json').write_text(json.dumps(dict(
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        analysis_sha256=hashlib.sha256((directory/'analysis.json').read_bytes()).hexdigest(),
        matplotlib=matplotlib.__version__), indent=2)+'\n')
    print(directory/'wer_comparison.png')


if __name__ == '__main__':
    main()
