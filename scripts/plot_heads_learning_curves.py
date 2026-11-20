"""Plot recorded heads-only losses and checkpoint WER; run from the project root."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

out = Path('results/mask_heads_distilled')
summary = json.loads((out / 'summary.json').read_text())
clean_summary = json.loads(Path('results/mask_heads_continuation/summary.json').read_text())
fig, axes = plt.subplots(2, 2, figsize=(11, 7.8), layout='constrained')
for name, directory, color, marker in [
    ('Clean only', 'mask_heads_continuation', '#136593', 'o'),
    ('Distilled', 'mask_heads_distilled', '#be5227', 'x'),
]:
    run = Path('runs') / directory
    batches, dev = [], []
    for stage in ['first', 'resume']:
        rows = map(json.loads, (run / f'{stage}_batches.jsonl').read_text().splitlines())
        batches.extend(r for r in rows if r['phase'] == 'train')
        dev.extend(json.loads((run / f'{stage}_metrics.json').read_text())['validation'])
    assert len(batches) == 512 and [v['epoch'] for v in dev] == [0,1,2]
    for ax, key in zip(axes[0], ['losses', 'clean_losses']):
        values = np.array([np.mean(b[key]) for b in batches])
        ax.plot(np.arange(16.5,513,32), values.reshape(16,32).mean(axis=1),
                color=color, marker=marker, ms=5, fillstyle='none', label=name)
    axes[1,0].plot([0,256,512], [v['loss'] for v in dev], color=color, marker=marker, fillstyle='none')
    x = [0,256,512] if name == 'Clean only' else [0,512]
    y = ([clean_summary[k]['wer'] for k in ['starting','heads_256','heads_512']]
         if name == 'Clean only' else [summary[k]['wer_pct'] for k in ['starting','distilled']])
    axes[1,1].plot(x,y,color=color,marker=marker,ms=8,linestyle='none',fillstyle='none')
for ax,title,unit in zip(axes.flat,
    ['Training objective','Training loss against clean speech','Synthetic development loss','AMI development word error'],
    ['Loss (lower is better)','Negative SI-SDR (dB)','Negative SI-SDR (dB)','Corpus WER (%)']):
    ax.set(title=title,ylabel=unit,xlabel='Additional training updates',xticks=[0,128,256,384,512],xlim=(-16,528))
    ax.grid(alpha=.18)
    ax.spines[['top','right']].set_visible(False)
axes[0,0].legend(frameon=False,ncol=2)
fig.suptitle('8 ms student · output heads trained, backbone frozen',fontsize=17)
fig.savefig(out/'learning_curves.png',dpi=170)
