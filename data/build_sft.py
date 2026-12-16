"""Build conservative, weakly labeled dialogue SFT examples from explicit turn separators."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import pickle
import re
import unicodedata
from tokenizer.tokenizer import clean_text, encode, decode, pre_tokenizer

END='\n<END_REPLY>'


def canonical(text):
    text=unicodedata.normalize('NFC',text).replace('\r\n','\n').replace('\u200b','')
    text=re.sub(r'[ \t]+',' ',text);text=re.sub(r'\n{2,}','\n',text)
    return '\n'.join(line.strip() for line in text.splitlines() if line.strip())


def episode_splits(root):
    lookup={}
    for path in sorted((root/'raw').glob('*.txt')):
        key=canonical(path.read_text())
        if key in lookup:raise ValueError('Duplicate raw episode content')
        lookup[key]=path
    splits={};used=set()
    for split in ('train','val','test'):
        paths=[]
        for document in (root/f'{split}.txt').read_text().split('<|endoftext|>'):
            document=canonical(document)
            if not document:continue
            if document not in lookup:raise ValueError(f'{split} contains an episode not matching raw text')
            path=lookup[document]
            if path in used:raise ValueError('Episode appears in multiple split positions')
            used.add(path);paths.append(path)
        splits[split]=paths
    return splits


def exchanges(text):
    """Unmarked lines terminate a group; do not guess speakers or join broken lines."""
    group=[]
    for line_number,line in enumerate(text.splitlines(),1):
        if re.match(r'^\s*-\s+',line):
            parts=re.split(r'\s+-\s+',re.sub(r'^\s*-\s+','',line))
            for part in parts:
                turn=clean_text(part)
                if not re.search(r'[A-Za-z]',turn) or turn.endswith('-'):
                    if len(group)>1:yield group
                    group=[];continue
                group.append({'text':turn,'line':line_number})
        else:
            if len(group)>1:yield group
            group=[]
    if len(group)>1:yield group


def encode_example(context,response,tokenizer,max_tokens):
    completion=response+END
    target=encode(pre_tokenizer(completion),tokenizer['merges'])
    if len(target)>max_tokens//2:return None
    while context:
        prompt='Continue the dialogue with one reply.\nDialogue:\n'+'\n'.join('- '+t for t in context)+'\nReply:\n'
        prefix=encode(pre_tokenizer(prompt),tokenizer['merges'])
        if len(prefix)+len(target)<=max_tokens:
            ids=prefix+target
            assert decode(ids,tokenizer['vocab'])==prompt+completion
            return {'prompt':prompt,'completion':completion,'input_ids':ids,
                    'labels':[-100]*len(prefix)+target,'prompt_tokens':len(prefix),'response_tokens':len(target)}
        context=context[1:]
    return None


def build(root,output,tokenizer_path,max_tokens=512,context_turns=3):
    root,output,tokenizer_path=Path(root),Path(output),Path(tokenizer_path)
    output.mkdir(parents=True,exist_ok=True)
    if any((output/f'{s}.jsonl').exists() for s in ('train','val','test')):raise ValueError('Output already exists; choose a fresh output directory')
    with tokenizer_path.open('rb') as f:tokenizer=pickle.load(f)
    splits=episode_splits(root);seen=set();summary={};preview=[]
    # Preserve held-out examples in cross-split exact-pair deduplication.
    for split in ('test','val','train'):
        counts=Counter();episodes={}
        with (output/f'{split}.jsonl').open('w') as out:
            for path in splits[split]:
                count=0
                for group in exchanges(path.read_text()):
                    for i in range(1,len(group)):
                        context=group[max(0,i-context_turns):i];response=group[i]['text']
                        fingerprint=hashlib.sha256(json.dumps(([r['text'] for r in context],response)).encode()).hexdigest()
                        if fingerprint in seen:counts['duplicate_pairs_removed']+=1;continue
                        record=encode_example([r['text'] for r in context],response,tokenizer,max_tokens)
                        if record is None:counts['overlong_examples_removed']+=1;continue
                        seen.add(fingerprint)
                        record.update(id=f'{path.stem}:{group[i]["line"]}:{i}',episode=path.stem,
                                      source_lines=[r['line'] for r in context]+[group[i]['line']],
                                      quality='weak_labels_explicit_dash_boundaries',speaker_identity=None,
                                      target_sha256=hashlib.sha256(response.encode()).hexdigest())
                        out.write(json.dumps(record,ensure_ascii=False)+'\n')
                        counts['examples']+=1;counts['target_tokens']+=record['response_tokens'];counts['total_tokens']+=len(record['input_ids']);count+=1
                        if split=='train' and len(preview)<12:preview.append({k:v for k,v in record.items() if k not in ('input_ids','labels')})
                episodes[path.stem]=count
        summary[split]={**dict(counts),'episode_count':len(episodes),'examples_per_episode':episodes}
    manifest={'version':1,'tokenizer_sha256':hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(),
              'tokenizer_path':str(tokenizer_path),'vocab_size':len(tokenizer['vocab']),'max_tokens':max_tokens,
              'context_turns':context_turns,'end_reply':END,'label_policy':'Unshifted causal-LM labels; prompt=-100; response plus end marker supervised. Trainer shifts labels exactly once.',
              'split_policy':'Exact match to existing CPT train/val/test episode texts; never regenerate splits.',
              'boundary_policy':'Only explicitly dash-marked exchanges; unmarked lines end groups; no speaker inference or scene guarantees.',
              'raw_episode_sha256':{p.stem:hashlib.sha256(p.read_bytes()).hexdigest() for paths in splits.values() for p in paths},'splits':summary}
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (output/'preview.json').write_text(json.dumps(preview,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({s:{k:v for k,v in d.items() if k!='examples_per_episode'} for s,d in summary.items()},indent=2))
    return manifest

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--data-root',default='data');parser.add_argument('--output',default='data/sopranos_sft')
    parser.add_argument('--tokenizer',default='data/sopranos_cpt/vocab_4096/tokenizer.pkl');args=parser.parse_args()
    build(args.data_root,args.output,args.tokenizer)
