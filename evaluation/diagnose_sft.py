"""Local, read-only SFT audit: content/marker metrics and context interventions."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import pickle
import random

import torch
import torch.nn.functional as F
from config import load_config, build_model, load_weights
from generation.inference import generate
from tokenizer.tokenizer import encode, decode, pre_tokenizer
from training.sft import collate


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',default='configs/sft.json')
    parser.add_argument('--examples',type=int,default=128);parser.add_argument('--output',default='results/sft_diagnosis')
    args=parser.parse_args();torch.set_num_threads(4);torch.manual_seed(42)
    c=load_config(args.config);root=c['paths']['data_dir'];output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((root/'manifest.json').read_text());end=manifest['end_reply']
    tokenizer_path=c['paths']['tokenizer']
    if hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()!=manifest['tokenizer_sha256']:raise ValueError('Tokenizer mismatch')
    with tokenizer_path.open('rb') as f:tok=pickle.load(f)
    enc=lambda text:encode(pre_tokenizer(text),tok['merges'])
    marker=enc(end)
    def read(split):return [json.loads(line) for line in (root/f'{split}.jsonl').read_text().splitlines()]
    train=read('train');validation=read('val');counter=Counter();lens=[];markers=total=0
    for row in train:
        if not row['completion'].endswith(end):raise ValueError('Missing end marker')
        content=row['completion'][:-len(end)];counter[content.casefold().strip()]+=1
        target=row['input_ids'][row['prompt_tokens']:]
        if target[-len(marker):]!=marker:raise ValueError('Marker token boundary differs')
        lens.append(len(target)-len(marker));markers+=len(marker);total+=len(target)
    audit={'training_examples':len(train),'unique_normalized_responses':len(counter),
           'marker_tokens':markers,'all_supervised_tokens':total,'marker_fraction':markers/total,
           'mean_content_tokens':sum(lens)/len(lens),'responses_at_most_5_content_tokens':sum(n<=5 for n in lens),
           'most_common_responses':counter.most_common(20)}
    random.Random(42).shuffle(validation);selected=validation[:args.examples]
    if not selected:raise ValueError('No validation examples')
    donors=[]
    for row in selected:
        donor=next(d for d in validation if d['episode']!=row['episode'] and d['prompt']!=row['prompt'])
        donors.append(donor['prompt'])
    def examples(mode):
        result=[]
        for row,donor in zip(selected,donors):
            prefix=enc(row['prompt'] if mode=='correct' else donor if mode=='shuffled' else 'Continue the dialogue with one reply.\nDialogue:\nReply:\n')
            target=row['input_ids'][row['prompt_tokens']:]
            if len(prefix)+len(target)>c['model']['context_len']:raise ValueError('Intervention exceeds context')
            result.append((prefix+target,[-100]*len(prefix)+target))
        return result
    data={mode:examples(mode) for mode in ('correct','shuffled','no_context')}
    prompts=['How are you?','What happened to the money?','Hey Ton, where did Carm go?',
             'I lost my keys.','Do you want some coffee?','I think somebody is following me.']
    results={}
    for name,path in [('cpt',c['paths']['pretrained_checkpoint']),('sft',c['paths']['checkpoint'].with_name('best.pt'))]:
        model=build_model(c,'cpu');load_weights(model,path,'cpu',tokenizer_path);model.eval()
        stats={}
        with torch.inference_mode():
            for mode,records in data.items():
                sums={kind:{'loss':0.,'correct':0,'tokens':0} for kind in ('content','marker')}
                for start in range(0,len(records),8):
                    batch=records[start:start+8];x,y=collate(batch);logits=model(x)[:,:-1].float();labels=y[:,1:]
                    losses=F.cross_entropy(logits.flatten(0,1),labels.flatten(),ignore_index=-100,reduction='none').reshape_as(labels)
                    content_mask=torch.zeros_like(labels,dtype=torch.bool);marker_mask=torch.zeros_like(labels,dtype=torch.bool)
                    for i,(ids,labs) in enumerate(batch):
                        prefix=next(j for j,v in enumerate(labs) if v!=-100)
                        content_mask[i,prefix-1:len(ids)-len(marker)-1]=True
                        marker_mask[i,len(ids)-len(marker)-1:len(ids)-1]=True
                    for kind,mask in [('content',content_mask),('marker',marker_mask)]:
                        sums[kind]['loss']+=float(losses[mask].sum());sums[kind]['correct']+=int((logits.argmax(-1)[mask]==labels[mask]).sum());sums[kind]['tokens']+=int(mask.sum())
                stats[mode]={kind:{'loss_nats':d['loss']/d['tokens'],'accuracy':d['correct']/d['tokens'],'tokens':d['tokens']} for kind,d in sums.items()}
                print(name,mode,json.dumps(stats[mode]),flush=True)
            generated=[]
            for prompt in prompts:
                template=f'Continue the dialogue with one reply.\nDialogue:\n- {prompt}\nReply:\n'
                ids=enc(template);torch.manual_seed(42)
                sequence=generate(model,torch.tensor([ids]),60,.6,50,marker)
                text=decode(sequence[0,len(ids):].tolist(),tok['vocab']).split(end,1)[0]
                generated.append({'prompt':prompt,'response':text})
        results[name]={'metrics':stats,'context_gain_nats':stats['shuffled']['content']['loss_nats']-stats['correct']['content']['loss_nats'],
                       'samples':generated,'checkpoint':str(path)}
        del model
    report={'validation_examples':len(selected),'seed':42,'example_ids':[r['id'] for r in selected],
            'intervention':'Deterministic unrelated prompt from a different validation episode; targets unchanged. This is not a causal proof of semantic understanding.',
            'dataset_audit':audit,'models':results}
    (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    text='# SFT diagnostic report\n\nLocal CPU evaluation; no training; test split untouched.\n\n'
    text+=f"Evaluated {len(selected)} fixed validation examples. End-marker tokens are {audit['marker_fraction']:.1%} of training supervision.\n\n"
    text+='| Model | Context | Content loss | Content accuracy | Marker accuracy |\n|---|---|---:|---:|---:|\n'
    for name,result in results.items():
        for mode,d in result['metrics'].items():text+=f"| {name} | {mode} | {d['content']['loss_nats']:.4f} | {d['content']['accuracy']:.1%} | {d['marker']['accuracy']:.1%} |\n"
    for name,result in results.items():
        text+=f"\n{name} shuffled-minus-correct content loss: **{result['context_gain_nats']:.4f} nats/token**. Positive means correct context helps.\n\n"
    text+='\n## Most common training responses\n\n'
    for response,count in audit['most_common_responses'][:10]:text+=f'- {count}×: {response!r}\n'
    text+='\n## Fixed-prompt generations\n\n'
    for i,prompt in enumerate(prompts):
        text+=f'### {prompt}\n\n'
        for name,result in results.items():text+=f"{name}:\n```text\n{result['samples'][i]['response']}\n```\n\n"
    text+='Content/marker metrics are teacher-forced and token-weighted. Marker accuracy includes predictable later delimiter tokens; neither metric alone measures free-generation quality. There is no pre-SFT checkpoint distinct from CPT: initialization is the CPT model.\n'
    (output/'README.md').write_text(text)
    print(f'Report saved: {output}',flush=True)

if __name__=='__main__':main()
