"""One-pass, token-balanced MoE pretraining with native PyTorch training primitives."""
import argparse
import contextlib
import json
import math
from pathlib import Path
import random
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tokenizers import Tokenizer

from .data import DomainBlocks, EOS, PAD, byte_lengths, prepare, read_config
from .model import SopranosGPT
from training.tracking import experiment, log_metrics


def build_model(settings):
    options = dict(settings)
    std = options.pop('initializer_std', None)
    model = SopranosGPT(**options, seq_len=options['context_len'])
    if std is not None:
        for name, parameter in model.named_parameters():
            if parameter.ndim > 1:
                torch.nn.init.normal_(parameter, std=std)
            elif name.endswith('bias'):
                torch.nn.init.zeros_(parameter)
    return model


def schedule(step, total, settings):
    warmup=max(1,math.ceil(total*settings['warmup_fraction']))
    if step<=warmup:return settings['lr']*step/warmup
    progress=min(1.,(step-warmup)/max(1,total-warmup))
    return settings['min_lr']+.5*(settings['lr']-settings['min_lr'])*(1+math.cos(math.pi*progress))


def run(config, device='cuda', max_steps=None, resume=None, max_runtime_seconds=None):
    invocation_started=time.monotonic()
    if max_runtime_seconds is None:
        max_runtime_seconds=config['training'].get('max_runtime_seconds')
    if max_runtime_seconds is not None and max_runtime_seconds <= 0:
        raise ValueError('max_runtime_seconds must be positive')
    c=config;t=c['training'];opt=c['optimizer'];root=Path(c['data']['root'])
    corpus=root/f'tokens-{t["token_budget"]}'
    metadata=json.loads((corpus/'manifest.json').read_text())
    tokenizer=Tokenizer.from_file(str(root/'tokenizer.json'))
    output=Path(c['output_dir']);output.mkdir(parents=True,exist_ok=True)
    (output/'config.json').write_text(json.dumps(c,indent=2))
    torch.set_num_threads(t['threads']);random.seed(t['seed']);torch.manual_seed(t['seed'])
    cuda=device.startswith('cuda')
    if cuda and not torch.cuda.is_bf16_supported():raise RuntimeError('BF16 CUDA support required')
    amp=lambda:torch.autocast('cuda',dtype=torch.bfloat16) if cuda else contextlib.nullcontext()
    model=build_model(c['model']).to(device)
    counts=model.parameter_counts();print(json.dumps(counts),flush=True)
    optimizer=torch.optim.AdamW(model.parameters(),lr=opt['lr'],betas=tuple(opt['betas']),
                               eps=opt['eps'],weight_decay=opt['weight_decay'])
    def loader(split,shuffle):
        dataset=DomainBlocks(corpus,metadata,split,c['model']['context_len'],tokenizer.token_to_id(EOS),tokenizer.token_to_id(PAD))
        return DataLoader(dataset,batch_size=t['batch_size'],shuffle=shuffle,
                          generator=torch.Generator().manual_seed(t['seed']),num_workers=t['num_workers'],pin_memory=cuda)
    train=loader('train',True);validation=loader('validation',False)
    total=math.ceil(len(train)/t['accumulation_steps']);step=0;seen=0;cursor=0;best=float('inf')
    if resume:
        state=torch.load(resume,map_location='cpu',weights_only=True)
        if state['config']!=c or state['data_identity']!=metadata:raise ValueError('Resume config/data differs')
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
        step,seen,cursor,best=state['step'],state['tokens_seen'],state['batches_seen'],state['best_bpb']
        torch.set_rng_state(state['rng']);
        if cuda:torch.cuda.set_rng_state_all(state['cuda_rng'])
    lengths=byte_lengths(tokenizer).to(device)
    @torch.no_grad()
    def evaluate():
        model.eval();n=len(metadata['domains']);losses=torch.zeros(n,device=device,dtype=torch.float64)
        bytes_=torch.zeros_like(losses);tokens=torch.zeros_like(losses)
        routes=torch.zeros(n,model.effective_depth,c['model']['num_experts'],device=device)
        overlap=torch.zeros(n,max(0,model.num_loops-1),len(model.layers),device=device)
        for batch in validation:
            x=batch['input_ids'].to(device);y=batch['labels'].to(device);valid=y!=-100
            with amp():out=model(x,valid_mask=valid,return_router=True)
            loss=F.cross_entropy(out.logits.float().reshape(-1,out.logits.size(-1)),y.reshape(-1),reduction='none').reshape_as(y)
            for domain in batch['domain'].unique().tolist():
                mask=(batch['domain'].to(device)==domain)[:,None]&valid
                losses[domain]+=loss[mask].sum();tokens[domain]+=mask.sum();bytes_[domain]+=lengths[y[mask]].sum()
                for layer,selected in enumerate(out.selections):
                    routes[domain,layer]+=torch.bincount(selected[mask].flatten(),minlength=routes.size(-1))
                    if layer >= len(model.layers):
                        previous=out.selections[layer-len(model.layers)]
                        shared=(selected.unsqueeze(-1)==previous.unsqueeze(-2)).any(-1).sum(-1)
                        loop,physical=divmod(layer,len(model.layers))
                        overlap[domain,loop-1,physical]+=shared[mask].sum()
        metrics={'validation/bpb':(losses.sum()/bytes_.sum()/math.log(2)).item()}
        for i,d in enumerate(metadata['domains']):
            name=d['domain'];metrics[f'validation/{name}/bpb']=(losses[i]/bytes_[i]/math.log(2)).item()
            metrics[f'validation/{name}/loss']=(losses[i]/tokens[i]).item()
        (output/'routing.json').write_text(json.dumps({'domains':[d['domain'] for d in metadata['domains']],
                'num_loops':model.num_loops,'layers_per_loop':len(model.layers),
                'depth_order':'loop-major: depth = loop * layers_per_loop + layer',
                'selection_probability':(routes/tokens[:,None,None]).cpu().tolist(),
                'previous_loop_expert_overlap':(overlap/tokens[:,None,None]/c['model']['active_experts']).cpu().tolist()},indent=2))
        model.train();return metrics
    def save(name):
        state={'model':model.state_dict(),'optimizer':optimizer.state_dict(),'config':c,'data_identity':metadata,
               'step':step,'tokens_seen':seen,'batches_seen':cursor,'best_bpb':best,
               'rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if cuda else []}
        temporary=output/(name+'.tmp');torch.save(state,temporary);temporary.replace(output/name)
        print(f'Checkpoint saved: {output/name}',flush=True)
    collectors=None
    settings=c.get('experiments',{})
    if settings.get('enabled',False):
        from .experiments.collect import Collectors
        collectors=Collectors(model,validation.dataset,tokenizer,lengths,
                              [d['domain'] for d in metadata['domains']],output,{**settings,'seed':t['seed'],'heldout_path':str(root/'heldout.json')},amp,device)
    started=time.monotonic();initial_seen=seen
    with experiment(c,output) as tracking:
        log_metrics(tracking,output/'metrics.jsonl',step,seen,**{f'parameters/{k}':v for k,v in counts.items()},
                    **{'architecture/num_loops':model.num_loops,'architecture/effective_depth':model.effective_depth})
        if collectors:collectors.snapshot(step)
        iterator=iter(train)
        for _ in range(cursor):next(iterator)
        while cursor<len(train) and (max_steps is None or step<max_steps):
            group=[]
            for _ in range(min(t['accumulation_steps'],len(train)-cursor)):group.append(next(iterator))
            denominator=sum(int((b['labels']!=-100).sum()) for b in group)
            optimizer.zero_grad(set_to_none=True);lm=balance=z=0.
            for batch in group:
                x=batch['input_ids'].to(device);y=batch['labels'].to(device);valid=y!=-100;weight=valid.sum()/denominator
                with amp():
                    out=model(x,valid_mask=valid,return_router=True)
                    loss=F.cross_entropy(out.logits.reshape(-1,out.logits.size(-1)),y.reshape(-1))
                    objective=loss+t['balance_coefficient']*out.balance_loss+t['z_coefficient']*out.z_loss
                if not torch.isfinite(objective):raise FloatingPointError('Nonfinite training objective')
                (objective*weight).backward()
                lm+=float(loss.detach()*weight);balance+=float(out.balance_loss.detach()*weight);z+=float(out.z_loss.detach()*weight)
            if collectors:collectors.training(step+1)
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),opt['grad_clip'],error_if_nonfinite=True)
            step+=1;lr=schedule(step,total,opt)
            for group_ in optimizer.param_groups:group_['lr']=lr
            optimizer.step();cursor+=len(group);seen+=denominator
            if step%t['log_interval']==0 or step==1:
                metrics={'train/loss':lm,'train/balance_loss':balance,'train/z_loss':z,'train/lr':lr,
                         'train/grad_norm':float(norm),'train/tokens_per_second':(seen-initial_seen)/(time.monotonic()-started)}
                log_metrics(tracking,output/'metrics.jsonl',step,seen,**metrics)
                print(f'Step {step}/{total}: tokens={seen:,}, loss={lm:.4f}, lr={lr:.3g}',flush=True)
            complete=cursor==len(train)
            timed_out=max_runtime_seconds is not None and time.monotonic()-invocation_started >= max_runtime_seconds
            final=complete or (max_steps is not None and step==max_steps) or timed_out
            ablation_due=settings.get('ablation_interval',0)>0 and step%settings['ablation_interval']==0
            if collectors and (step%settings.get('probe_interval',100)==0 or final or ablation_due):
                collectors.snapshot(step,ablate=(complete or ablation_due or (max_steps is not None and step==max_steps)) and settings.get('ablation',True))
            if step%t['eval_interval']==0 or final:
                metrics=evaluate();log_metrics(tracking,output/'metrics.jsonl',step,seen,**metrics)
                print(json.dumps(metrics),flush=True)
                if metrics['validation/bpb']<best:best=metrics['validation/bpb'];save('best.pt')
            if step==1 or step%t['save_interval']==0 or final:
                save('last.pt');save(f'step_{step:08d}.pt')
            if timed_out:break
    result={'complete':cursor==len(train),'steps':step,'tokens_seen':seen,'parameters':counts,'best_bpb':best,'output':str(output)}
    (output/'progress.json').write_text(json.dumps(result,indent=2))
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',default='configs/expertogenesis.json')
    parser.add_argument('--prepare-only',action='store_true');parser.add_argument('--device',default='cuda')
    parser.add_argument('--max-steps',type=int);parser.add_argument('--resume')
    parser.add_argument('--max-runtime-seconds',type=float)
    args=parser.parse_args();c=read_config(args.config)
    if args.prepare_only:prepare(c)
    else:print(json.dumps(run(c,args.device,args.max_steps,args.resume,args.max_runtime_seconds)),flush=True)

if __name__=='__main__':main()
