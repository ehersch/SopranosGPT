"""Render CPT console-log training loss and held-out validation BPB."""
import json
from pathlib import Path
import re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parent
text=(root/'training.md').read_text()
train=[];validation=[];epoch=None;previous=None;offset=0;run=1
for line in text.splitlines():
    match=re.search(r'Epoch (\d+), step (\d+)/(\d+): loss=([\d.]+)',line)
    if match:
        e,step,n,loss=int(match[1]),int(match[2]),int(match[3]),float(match[4])
        if previous is not None and (e,step)<previous:
            offset=epoch;run+=1
        epoch=offset+e
        train.append({'epoch':epoch,'run':run,'local_epoch':e,'step':step,'steps_per_epoch':n,
                      'global_step':(epoch-1)*n+step,'loss':loss})
        previous=(e,step)
    match=re.search(r'Validation BPB: ([\d.]+)',line)
    if match:validation.append({'epoch':epoch,'run':run,'bpb':float(match[1])})
if not train or not validation:raise ValueError('Missing training/validation records')
(root/'metrics.json').write_text(json.dumps({'training':train,'validation':validation},indent=2)+'\n')
fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
axes[0].plot([r['global_step'] for r in train],[r['loss'] for r in train],lw=1,marker='.',ms=3)
axes[0].set(title='Sopranos CPT training loss',xlabel='Optimizer update',ylabel='Cross-entropy (nats/token)')
for epoch in range(1,max(r['epoch'] for r in train)):
    axes[0].axvline(epoch*train[0]['steps_per_epoch'],color='gray',ls='--',alpha=.4)
axes[1].plot([r['epoch'] for r in validation],[r['bpb'] for r in validation],marker='o')
axes[1].set(title='Sopranos validation BPB',xlabel='Completed epoch',ylabel='Bits / byte',xticks=[r['epoch'] for r in validation])
for r in validation:axes[1].annotate(f"{r['bpb']:.4f}",(r['epoch'],r['bpb']),xytext=(0,9),textcoords='offset points',ha='center')
axes[1].margins(y=.25)
for ax in axes:ax.grid(alpha=.25)
fig.savefig(root/'training_curves.png',dpi=180);fig.savefig(root/'training_curves.svg')
print(f'Plotted {len(train)} logged training batches and {len(validation)} validation epochs.')
