"""Small fixed-domain probes, aggregate activations, pre-clip gradients and causal ablations."""
import json
import math
import random
from pathlib import Path
import torch
import torch.nn.functional as F


def gradient_stats(model):
    norms=[];relative=[]
    for layer in model.layers:
        row=[];ratios=[]
        for expert in layer.experts:
            device=next(expert.parameters()).device
            g=sum((p.grad.detach().float().square().sum() for p in expert.parameters() if p.grad is not None),torch.zeros((),device=device)).sqrt()
            w=sum(p.detach().float().square().sum() for p in expert.parameters()).sqrt()
            row.append(float(g));ratios.append(float(g/w.clamp_min(1e-12)))
        norms.append(row);relative.append(ratios)
    return {'gradient_norm':norms,'relative_gradient_norm':relative}


class Collectors:
    def __init__(self, model, dataset, tokenizer, lengths, domains, directory, settings, amp, device):
        self.model,self.tokenizer,self.lengths=model,tokenizer,lengths
        self.domains,self.settings,self.amp,self.device=domains,settings,amp,device
        self.path=Path(directory)/'experiments';self.path.mkdir(exist_ok=True)
        self.probes=[]
        documents_per_domain=settings.get('probe_documents_per_domain',1)
        if type(documents_per_domain) is not int or documents_per_domain < 1:
            raise ValueError('probe_documents_per_domain must be a positive integer')
        self.document_ids=[]
        if documents_per_domain > 1:
            heldout_path=Path(settings['heldout_path'])
            heldouts=json.loads(heldout_path.read_text())
            n=min(settings.get('probe_tokens',128),dataset.context)
            for domain in domains:
                candidates=list(heldouts[domain])
                random.Random(settings.get('seed',42)).shuffle(candidates)
                rows=[];identities=[]
                for digest,text in candidates:
                    ids=tokenizer.encode(text,add_special_tokens=False).ids
                    if len(ids) < n+1:continue
                    rows.append(ids[:n+1]);identities.append(digest)
                    if len(rows)==documents_per_domain:break
                if len(rows)!=documents_per_domain:
                    raise ValueError(f'{domain}: insufficient held-out documents for probes')
                tokens=torch.tensor(rows,device=device)
                self.probes.append({'input_ids':tokens[:,:-1], 'labels':tokens[:,1:]})
                self.document_ids.append(identities)
        else:
            for i in range(len(domains)):
                index=0 if i==0 else int(dataset.ends[i-1])
                row=dataset[index];n=min(settings.get('probe_tokens',128),int((row['labels']!=-100).sum()))
                self.probes.append({k:row[k][:n].unsqueeze(0).to(device) for k in ('input_ids','labels')})
        (self.path/'protocol.json').write_text(json.dumps({'domains':domains,'settings':settings,
            'probe_policy':('Seeded held-out document sample, fixed prefixes; documents shorter than prefix skipped'
                            if documents_per_domain > 1 else 'First held-out block per domain; fixed prefix'),
            'document_sha256':self.document_ids,
            'documents_per_domain':documents_per_domain,
            'probe_tokens':[p['labels'].numel() for p in self.probes],
            'gradient_objective':'probe: mean LM loss only; training: accumulated LM + auxiliary losses before clipping',
            'ablation':'zero expert contribution in one layer; preserve routing rule and original selected gate weights; downstream routing may change',
            'rms':'conditional on selection; measured before residual addition and dropout',
            'num_loops':model.num_loops,'layers_per_loop':len(model.layers),
            'routing_axes':'effective depth (loop-major), expert',
            'gradient_axes':'physical shared layer, expert; accumulated across loops',
            'ablation_scope':'shared expert removed in every loop',
            'seed':settings.get('seed')},indent=2))
        if len({p['labels'].numel() for p in self.probes})!=1:raise ValueError('Probe lengths must match')

    def training(self,step):
        self.append({'kind':'training','step':step,**gradient_stats(self.model)})

    def append(self,row):
        with (self.path/'measurements.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')

    def snapshot(self,step,ablate=False):
        model=self.model;was_training=model.training;model.eval();model.zero_grad(set_to_none=True)
        snapshots=[]
        # Probe passes consume no optimizer updates and preserve the training RNG stream.
        devices=[torch.cuda.current_device()] if str(self.device).startswith('cuda') else []
        try:
            with torch.random.fork_rng(devices=devices):
                for domain,probe in zip(self.domains,self.probes):
                    x,y=probe['input_ids'],probe['labels'];valid=(y!=-100).flatten()
                    layers=model.effective_depth;experts=model.layers[0].num_experts
                    sums=torch.zeros(layers,experts,4,device=self.device,dtype=torch.float64)
                    examples={}
                    def observer(physical_layer, module):
                        def record(expert,tokens,gates,raw,weighted):
                            layer = module.current_loop * len(model.layers) + physical_layer
                            mask=valid[tokens];tokens=tokens[mask]
                            if not tokens.numel():return
                            gate=gates.detach()[mask];r=raw.detach()[mask].float();w=weighted.detach()[mask].float()
                            sums[layer,expert,0]+=tokens.numel();sums[layer,expert,1]+=gate.sum()
                            sums[layer,expert,2]+=r.square().mean(-1).sum();sums[layer,expert,3]+=w.square().mean(-1).sum()
                            best=int(gate.argmax());position=int(tokens[best]);ids=x.flatten()
                            examples[f'{layer}:{expert}']={'position':position,'gate':float(gate[best]),
                                'document_index':position//x.size(1),
                                'token_id':int(ids[position]),'context':self.tokenizer.decode(ids[max((position//x.size(1))*x.size(1),position-8):min(((position//x.size(1))+1)*x.size(1),position+9)].tolist())}
                        return record
                    for i,layer in enumerate(model.layers):layer.experiment_observer=observer(i,layer)
                    with self.amp():out=model(x,valid_mask=y!=-100,return_router=True)
                    loss=F.cross_entropy(out.logits.float().flatten(0,1),y.flatten());loss.backward()
                    gradients=gradient_stats(model)
                    n=valid.sum();counts=sums[:,:,0];denom=counts.clamp_min(1)
                    snapshots.append({'domain':domain,'lm_loss':float(loss.detach()),
                        'bpb':float(loss.detach()*n/self.lengths[y[y!=-100]].sum()/math.log(2)),
                        'selection_probability':(counts/n).tolist(),'selected_gate_mean':(sums[:,:,1]/denom).tolist(),
                        'output_rms':(sums[:,:,2]/denom).sqrt().tolist(),
                        'gated_output_rms':(sums[:,:,3]/denom).sqrt().tolist(),
                        'selection_count':counts.tolist(),'examples':examples,**gradients})
                    for layer in model.layers:layer.experiment_observer=None
                    model.zero_grad(set_to_none=True)
                row={'kind':'probe','step':step,'domains':snapshots}
                if ablate:row['ablation_delta_bpb']=self.ablation(snapshots)
                self.append(row)
        finally:
            for layer in model.layers:layer.experiment_observer=None;layer.ablated_expert=None
            model.zero_grad(set_to_none=True);model.train(was_training)
        print(f'Expert probes saved: step {step}, ablation={ablate}',flush=True)

    @torch.no_grad()
    def ablation(self,baselines):
        # Concatenate equal-length domain probes to evaluate all domains in each forward.
        x=torch.cat([p['input_ids'] for p in self.probes]);y=torch.cat([p['labels'] for p in self.probes])
        domains=len(self.probes);documents=self.probes[0]['labels'].size(0)
        bytes_=self.lengths[y].sum(-1).reshape(domains,documents).sum(-1);results=[]
        with self.amp():baseline_logits=self.model(x)
        baseline_loss=F.cross_entropy(baseline_logits.float().flatten(0,1),y.flatten(),reduction='none').reshape_as(y).sum(-1)
        baseline=baseline_loss.reshape(domains,documents).sum(-1)/bytes_/math.log(2)
        for i,layer in enumerate(self.model.layers):
            per_expert=[]
            for expert in range(layer.num_experts):
                layer.ablated_expert=expert
                with self.amp():out=self.model(x)
                losses=F.cross_entropy(out.float().flatten(0,1),y.flatten(),reduction='none').reshape_as(y).sum(-1)
                per_expert.append((losses.reshape(domains,documents).sum(-1)/bytes_/math.log(2)-baseline).tolist())
            layer.ablated_expert=None;results.append(per_expert)
        return results  # [layer, expert, domain]; positive means expert removal hurts.
