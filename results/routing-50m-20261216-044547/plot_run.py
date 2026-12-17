"""Render learning curves and cross-loop routing overlap from local exported metrics."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root=Path(__file__).resolve().parent
rows=[json.loads(line) for line in (root/'metrics.jsonl').read_text().splitlines()]
train=[r for r in rows if 'train/loss' in r]
validation=[r for r in rows if 'validation/bpb' in r]
routing=json.loads((root/'routing.json').read_text())
fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
axes[0].plot([r['tokens_seen']/1e6 for r in train],[r['train/loss'] for r in train],lw=1)
axes[0].set(title='Training loss: raw logged batches',xlabel='Million training tokens',ylabel='Cross-entropy (nats/token)')
for domain in routing['domains']:
    axes[1].plot([r['tokens_seen']/1e6 for r in validation],[r[f'validation/{domain}/bpb'] for r in validation],marker='.',label=domain)
axes[1].plot([r['tokens_seen']/1e6 for r in validation],[r['validation/bpb'] for r in validation],color='black',ls='--',label='Overall')
axes[1].set(title='Held-out validation by domain',xlabel='Million training tokens',ylabel='Bits / byte');axes[1].legend()
for ax in axes:ax.grid(alpha=.25)
for ext in ('png','svg'):fig.savefig(root/f'learning_curves.{ext}',dpi=160)
plt.close(fig)
overlap=np.array(routing['previous_loop_expert_overlap'])
fig,axes=plt.subplots(1,overlap.shape[1],figsize=(12,4.5),squeeze=False,layout='constrained')
for loop,ax in enumerate(axes.flat):
    im=ax.imshow(overlap[:,loop,:],vmin=0,vmax=1,aspect='auto',cmap='viridis')
    ax.set(title=f'Loop {loop+2} versus loop {loop+1}',xlabel='Physical layer (zero based)',yticks=range(len(routing['domains'])),yticklabels=routing['domains'])
fig.colorbar(im,ax=list(axes.flat),label='Fraction of top-4 experts retained')
fig.suptitle('Same-token expert overlap across consecutive loops (random baseline = 0.25)')
for ext in ('png','svg'):fig.savefig(root/f'loop_overlap.{ext}',dpi=160)
plt.close(fig)
summary={'first_logged_train_loss':train[0]['train/loss'],'last_logged_train_loss':train[-1]['train/loss'],
 'last_validation':{k:v for k,v in validation[-1].items() if k.startswith('validation/')},
 'mean_previous_loop_overlap':overlap.mean(axis=(0,2)).tolist()}
(root/'analysis.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
