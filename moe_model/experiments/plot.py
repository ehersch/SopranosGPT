"""Render portable PNG figures from measurements.jsonl; no training dependency."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def render(directory):
    root=Path(directory);rows=[json.loads(x) for x in (root/'measurements.jsonl').read_text().splitlines()]
    probes=[r for r in rows if r['kind']=='probe'];final=probes[-1]
    domains=[r['domain'] for r in final['domains']];layers=len(final['domains'][0]['selection_probability'])
    def panel(values,title,filename,labels,center=False):
        fig,axes=plt.subplots(2,(len(values)+1)//2,figsize=(17,9),squeeze=False,layout='constrained')
        low,high=float(np.min(values)),float(np.max(values))
        if center:high=max(abs(low),abs(high),1e-8);low=-high
        for ax,data,label in zip(axes.flat,values,labels):
            im=ax.imshow(data,aspect='auto',vmin=low,vmax=high,cmap='coolwarm' if center else 'viridis')
            ax.set_title(label);ax.set_xlabel('Expert (zero based)')
            ax.set_xticks(np.arange(0,data.shape[1],3))
            if len(data)!=len(domains):ax.set_ylabel('Effective depth')
            ax.set_yticks(range(len(data)))
            ax.set_yticklabels(domains if len(data)==len(domains) else range(len(data)))
        for ax in list(axes.flat)[len(values):]:ax.set_visible(False)
        fig.suptitle(title);fig.colorbar(im,ax=list(axes.flat),shrink=.7)
        fig.savefig(root/filename,dpi=160,bbox_inches='tight');plt.close(fig)
    route=np.array([d['selection_probability'] for d in final['domains']])
    panel(route,'Final selection probability by domain; uniform baseline 0.25','routing.png',domains)
    initial=np.array([d['selection_probability'] for d in probes[0]['domains']])
    panel(route-initial,'Selection probability change: final minus initialization','routing_change.png',domains,True)
    for key,label in [('gradient_norm','LM-only probe gradient norm'),('relative_gradient_norm','Gradient norm / parameter norm'),
                      ('output_rms','Expert output RMS before gating'),('gated_output_rms','Gated expert output RMS'),
                      ('selected_gate_mean','Mean gate weight conditional on selection')]:
        data=np.array([d[key] for d in final['domains']]).transpose(1,0,2)
        panel(data,label,f'{key}.png',[f'{"Physical layer" if key in ("gradient_norm", "relative_gradient_norm") else "Effective depth"} {i}' for i in range(len(data))])
    if 'ablation_delta_bpb' in final:
        data=np.array(final['ablation_delta_bpb']).transpose(0,2,1)
        panel(data,'BPB increase when expert contribution is zeroed (positive = harmful)','ablation.png',[f'Physical layer {i}' for i in range(len(data))],True)
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    train=[r for r in rows if r['kind']=='training']
    for layer in range(len(train[0]['gradient_norm']) if train else 0):
        axes[0].plot([r['step'] for r in train],[np.mean(r['gradient_norm'][layer]) for r in train],marker='.',label=f'L{layer}')
    axes[0].set(xlabel='Optimizer update',ylabel='Mean expert gradient norm before clipping',title='Training gradients (LM + auxiliary losses)');axes[0].legend(ncol=2)
    for i,domain in enumerate(domains):
        axes[1].plot([r['step'] for r in probes],[r['domains'][i]['bpb'] for r in probes],marker='o',label=domain)
    axes[1].set(xlabel='Optimizer update',ylabel='Fixed-probe BPB',title='Identical held-out prefixes');axes[1].legend()
    fig.tight_layout();fig.savefig(root/'trajectories.png',dpi=160);plt.close(fig)
    summary={'steps':[r['step'] for r in probes],'domains':domains,'final_probe_bpb':{d['domain']:d['bpb'] for d in final['domains']},
             'ablation_available':'ablation_delta_bpb' in final,
             'max_ablation_delta_bpb':float(np.max(final['ablation_delta_bpb'])) if 'ablation_delta_bpb' in final else None,
             'min_ablation_delta_bpb':float(np.min(final['ablation_delta_bpb'])) if 'ablation_delta_bpb' in final else None,
             'interpretation':'Fixed held-out probe measurements; read protocol.json for document coverage and sampling. Routing frequency alone does not establish functional specialization.'}
    (root/'summary.json').write_text(json.dumps(summary,indent=2))
    return summary

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('directory');args=parser.parse_args();print(json.dumps(render(args.directory),indent=2))
