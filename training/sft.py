"""Response-only dialogue SFT using PyTorch AdamW and DataLoader."""
import argparse
import contextlib
import hashlib
import json
import math
from pathlib import Path
import pickle
import random

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from config import load_config, get_device, build_model, load_weights


class DialogueDataset(Dataset):
    def __init__(self,path,context,vocab_size):
        self.rows=[]
        with Path(path).open() as f:
            for line in f:
                row=json.loads(line);ids=row['input_ids'];labels=row['labels'];prefix=row['prompt_tokens']
                if not 1<=prefix<len(ids)<=context or len(ids)!=len(labels):
                    raise ValueError(f'Invalid lengths in {row.get("id")}')
                if labels[:prefix]!=[-100]*prefix or labels[prefix:]!=ids[prefix:]:
                    raise ValueError('Expected contiguous response-only, unshifted labels')
                if any(type(i) is not int or not 0<=i<vocab_size for i in ids):raise ValueError('Invalid token ID')
                self.rows.append((ids,labels))
        if not self.rows:raise ValueError(f'Empty dataset: {path}')

    def __len__(self):return len(self.rows)
    def __getitem__(self,index):return self.rows[index]


def collate(rows):
    length=max(len(ids) for ids,_ in rows)
    x=torch.zeros(len(rows),length,dtype=torch.long)
    y=torch.full_like(x,-100)
    for i,(ids,labels) in enumerate(rows):
        x[i,:len(ids)]=torch.tensor(ids);y[i,:len(labels)]=torch.tensor(labels)
    # Right padding cannot affect earlier valid tokens under causal attention.
    return x,y


def response_loss(logits,labels):
    # Dataset labels are unshifted. Shift exactly once here.
    return F.cross_entropy(logits[:,:-1].float().reshape(-1,logits.size(-1)),
                           labels[:,1:].reshape(-1),ignore_index=-100,reduction='sum')


def run(config):
    c=config;t=c['training'];o=c['optimizer'];device=get_device(c['device'])
    random.seed(t['seed']);torch.manual_seed(t['seed']);torch.set_num_threads(t.get('threads',4))
    checkpoint=c['paths']['checkpoint'];directory=checkpoint.parent
    if checkpoint.exists() or checkpoint.with_name('best.pt').exists():
        raise ValueError('SFT output already has checkpoints; choose a fresh checkpoint directory')
    directory.mkdir(parents=True,exist_ok=True)
    tokenizer_path=c['paths']['tokenizer'];tokenizer_hash=hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    manifest=json.loads((c['paths']['data_dir']/'manifest.json').read_text())
    if manifest['tokenizer_sha256']!=tokenizer_hash:raise ValueError('SFT dataset tokenizer mismatch')
    with tokenizer_path.open('rb') as f:vocab=pickle.load(f)['vocab']
    if len(vocab)!=c['model']['vocab_size']:raise ValueError('Tokenizer vocabulary size differs')
    lengths=torch.tensor([len(vocab[i]) for i in range(len(vocab))],device=device)
    datasets={s:DialogueDataset(c['paths']['data_dir']/f'{s}.jsonl',c['model']['context_len'],len(vocab)) for s in ('train','val')}
    loaders={s:DataLoader(ds,batch_size=t['batch_size'],shuffle=s=='train',collate_fn=collate,
                         generator=torch.Generator().manual_seed(t['seed'])) for s,ds in datasets.items()}
    model=build_model(c,device)
    load_weights(model,c['paths']['pretrained_checkpoint'],device,tokenizer_path=tokenizer_path)
    precision=t.get('precision','auto')
    bf16=device.type=='cuda' and precision in ('auto','bf16') and torch.cuda.is_bf16_supported()
    if precision=='bf16' and not bf16:raise ValueError('Requested BF16 requires a supported CUDA GPU')
    if precision not in ('auto','fp32','bf16'):raise ValueError('Unsupported precision')
    amp=lambda:torch.autocast('cuda',dtype=torch.bfloat16) if bf16 else contextlib.nullcontext()
    optimizer=torch.optim.AdamW(model.parameters(),lr=o['lr'],betas=tuple(o['betas']),eps=o['eps'],weight_decay=o['weight_decay'])
    step=0;seen=0;best=float('inf');bad_epochs=0
    config_export=json.loads(json.dumps(c,default=str))
    (directory/'training_config.json').write_text(json.dumps(config_export,indent=2)+'\n')
    def save(name,epoch,metrics):
        state={'model':model.state_dict(),'optimizer':optimizer.state_dict(),'architecture':c['model'],
               'tokenizer_sha256':tokenizer_hash,'epoch':epoch,'step':step,'supervised_tokens_seen':seen,
               'validation':metrics,'config':config_export,'sft_manifest':manifest,
               'rng':torch.get_rng_state()}
        path=directory/name;temp=path.with_suffix('.tmp');torch.save(state,temp);temp.replace(path)
        print(f'Checkpoint saved: {path}',flush=True)
    def log(row):
        with (directory/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)
    @torch.no_grad()
    def evaluate():
        model.eval();loss=tokens=bytes_=correct=0
        for x,y in loaders['val']:
            x,y=x.to(device),y.to(device)
            with amp():logits=model(x)
            loss+=float(response_loss(logits,y));labels=y[:,1:];valid=labels!=-100
            tokens+=int(valid.sum());bytes_+=int(lengths[labels[valid]].sum())
            correct+=int((logits[:,:-1].argmax(-1)[valid]==labels[valid]).sum())
        return {'response_loss':loss/tokens,'response_bpb':loss/bytes_/math.log(2),
                'response_token_accuracy':correct/tokens,'supervised_tokens':tokens}
    initial=evaluate();best=initial['response_loss'];log({'epoch':0,'step':0,'validation':initial});save('best.pt',0,initial)
    accumulation=t.get('gradient_accumulation_steps',1)
    print(f'SFT device={device}, BF16={bf16}; train={len(datasets["train"])}, val={len(datasets["val"])}',flush=True)
    for epoch in range(1,t['epochs']+1):
        model.train();iterator=iter(loaders['train']);consumed=0;epoch_loss=0.;epoch_tokens=0
        while consumed<len(loaders['train']):
            group=[next(iterator) for _ in range(min(accumulation,len(loaders['train'])-consumed))]
            denominator=sum(int((y[:,1:]!=-100).sum()) for _,y in group)
            optimizer.zero_grad(set_to_none=True);summed=0.
            for x,y in group:
                x,y=x.to(device),y.to(device)
                with amp():loss=response_loss(model(x),y)
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite SFT loss')
                (loss/denominator).backward();summed+=float(loss.detach())
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),o['grad_clip'],error_if_nonfinite=True)
            optimizer.step();step+=1;seen+=denominator;consumed+=len(group)
            epoch_loss+=summed;epoch_tokens+=denominator
            if step%t['log_interval']==0 or consumed==len(loaders['train']):
                log({'epoch':epoch,'step':step,'train_response_loss':summed/denominator,'grad_norm':float(norm),'supervised_tokens_seen':seen})
        metrics=evaluate();log({'epoch':epoch,'step':step,'epoch_train_response_loss':epoch_loss/epoch_tokens,'validation':metrics})
        improved=metrics['response_loss']<best-t['early_stopping']['min_delta']
        if metrics['response_loss']<best:
            best=metrics['response_loss'];save('best.pt',epoch,metrics)
        bad_epochs=0 if improved else bad_epochs+1
        save('last.pt',epoch,metrics)
        if bad_epochs>=t['early_stopping']['patience']:
            print('Early stopping',flush=True);break
    return metrics


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',default='configs/sft.json');parser.add_argument('--device',choices=['cpu','cuda','mps'])
    args=parser.parse_args();c=load_config(args.config)
    if args.device:c['device']=args.device
    run(c)

if __name__=='__main__':main()
