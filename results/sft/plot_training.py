"""Plot the complete SFT log, preserving raw batches and response-only metric definitions."""
import json
from pathlib import Path
import shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch

root=Path(__file__).resolve().parents[2]
out=Path(__file__).resolve().parent
source=root/'checkpoints/sopranos_sft/metrics.jsonl'
rows=[json.loads(line) for line in source.read_text().splitlines()]
train=[r for r in rows if 'train_response_loss' in r]
validation=[r for r in rows if 'validation' in r]
epochs=[r for r in rows if 'epoch_train_response_loss' in r]
state=torch.load(root/'checkpoints/sopranos_sft/best.pt',map_location='cpu',weights_only=True)
best_epoch=state['epoch'];best_step=state['step']
shutil.copyfile(source,out/'metrics.jsonl')
fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
ax=axes[0,0]
ax.plot([r['step'] for r in train],[r['train_response_loss'] for r in train],alpha=.45,lw=.8,label='Logged minibatch')
ax.plot([r['step'] for r in epochs],[r['epoch_train_response_loss'] for r in epochs],marker='o',label='Training epoch mean')
ax.plot([r['step'] for r in validation],[r['validation']['response_loss'] for r in validation],marker='o',label='Validation')
ax.set(title='Response-only cross-entropy',xlabel='Optimizer update',ylabel='Nats / supervised token');ax.legend()
for ax,key,title,ylabel in [(axes[0,1],'response_bpb','Validation response BPB','Bits / byte'),
                            (axes[1,0],'response_token_accuracy','Validation next-token accuracy','Accuracy (%)')]:
    scale=100 if key=='response_token_accuracy' else 1
    points=[r['validation'][key]*scale for r in validation]
    ax.plot([r['epoch'] for r in validation],points,marker='o')
    for r,value in zip(validation,points):
        ax.annotate(f'{value:.2f}',(r['epoch'],value),xytext=(0,9),textcoords='offset points',ha='center')
    ax.set(title=title,xlabel='Completed epoch (0 = initialization)',ylabel=ylabel,xticks=[r['epoch'] for r in validation]);ax.margins(y=.25)
    ax.axvline(best_epoch,color='green',ls='--',alpha=.5,label=f'Best checkpoint: epoch {best_epoch}');ax.legend()
ax=axes[1,1]
ax.plot([r['step'] for r in train],[r['grad_norm'] for r in train],lw=1)
ax.axhline(1.,color='red',ls='--',label='Clipping threshold: 1.0')
ax.set(title='Global gradient norm before clipping',xlabel='Optimizer update',ylabel='L2 norm');ax.legend()
for ax in axes.flat:ax.grid(alpha=.25)
fig.suptitle(f'Sopranos SFT — stopped after epoch {validation[-1]["epoch"]}; best epoch {best_epoch}')
fig.savefig(out/'training_curves.png',dpi=180);fig.savefig(out/'training_curves.svg')
summary={'best_epoch':best_epoch,'best_step':best_step,'best_validation':state['validation'],
         'last_validation':validation[-1]['validation'],'epochs_completed':validation[-1]['epoch']}
(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
(out/'README.md').write_text(f'''# Sopranos SFT curves

[Training and validation curves](training_curves.png), exported from
`checkpoints/sopranos_sft/metrics.jsonl`. Raw minibatch points are unsmoothed;
training epoch means are token-weighted. Epoch 0 is the initial CPT model.

Training stopped after epoch {summary['epochs_completed']}. The saved best
checkpoint is epoch {best_epoch}, step {best_step}. Use
`checkpoints/sopranos_sft/best.pt` for generation.

All response metrics include the supervised end-of-reply delimiter; high token
accuracy does not establish conversational quality. BPB here is response-only
and is not directly comparable to whole-transcript CPT BPB. Gradient norms
are measured before clipping, so values above 1 are expected.

Reproduce with `uv run --extra study python results/sft/plot_training.py`.
''')
print(json.dumps(summary,indent=2))
