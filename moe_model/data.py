"""HF byte-BPE, domain-balanced token caches, and standard PyTorch DataLoader inputs."""
import hashlib
import json
from pathlib import Path
import sqlite3

import numpy as np
import torch
from torch.utils.data import Dataset

PAD, EOS = '<|pad|>', '<|end_of_document|>'


def read_config(path):
    path=Path(path).resolve();c=json.loads(path.read_text())
    c['data']['root']=str((path.parent/c['data']['root']).resolve())
    c['output_dir']=str((path.parent/c['output_dir']).resolve())
    sources=c['data']['sources']
    if len({s['domain'] for s in sources})!=len(sources):raise ValueError('Duplicate domain names')
    if c['training']['token_budget'] % len(sources):raise ValueError('Token budget must divide equally across domains')
    for s in sources:
        for key in ('local_train','local_validation'):
            if s.get(key):s[key]=str((path.parent/s[key]).resolve())
    return c


def raw_records(source, split):
    local=source.get('local_train' if split=='train' else 'local_validation')
    if local:
        with open(local,encoding='utf-8') as f:
            for line in f:
                if line.strip():yield json.loads(line)
        return
    from datasets import load_dataset
    kwargs={key:source[key] for key in ('name','data_dir','revision') if key in source}
    selected=source.get('validation_split',source['split']) if split=='validation' else source['split']
    yield from load_dataset(source['dataset'],split=selected,streaming=True,**kwargs)


def documents(source, split, config):
    explicit=bool(source.get('validation_split') or source.get('local_validation'))
    for row in raw_records(source,split):
        text=row[source['text_column']]
        if not isinstance(text,str) or not text.strip():continue
        if PAD in text or EOS in text:continue  # Keep reserved markers unambiguous.
        digest=hashlib.sha256(text.encode()).hexdigest()
        if not explicit:
            bucket=int(hashlib.sha256((str(config['training']['seed'])+digest).encode()).hexdigest()[:16],16)
            heldout=bucket % config['data']['validation_modulus']==0
            if heldout != (split=='validation'):continue
        yield digest,text


def preflight(config):
    """Resolve immutable revisions and verify readable schemas/access, never accept gates."""
    from huggingface_hub import HfApi
    for source in config['data']['sources']:
        if source.get('local_train'):
            source['local_sha256']={key:hashlib.sha256(Path(source[key]).read_bytes()).hexdigest()
                                    for key in ('local_train','local_validation') if source.get(key)}
        else:
            source['revision']=HfApi().dataset_info(source['dataset'],revision=source.get('revision','main')).sha
        try:
            record=next(iter(raw_records(source,'train')))
            if source['text_column'] not in record:raise KeyError(source['text_column'])
        except Exception as error:
            raise RuntimeError(f'Cannot read {source["domain"]} ({source["dataset"]}); verify access, subset and text column') from error
    return config


def train_tokenizer(config, root, heldout):
    from tokenizers import Tokenizer,models,pre_tokenizers,decoders,trainers
    path=root/'tokenizer.json'
    if path.exists():return Tokenizer.from_file(str(path))
    tokenizer=Tokenizer(models.BPE())
    tokenizer.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder=decoders.ByteLevel()
    def samples():
        for source in config['data']['sources']:
            used=0;limit=config['data']['tokenizer_bytes_per_domain']
            for digest,text in documents(source,'train',config):
                if digest in heldout:continue
                remaining=limit-used
                if remaining<=0:break
                sample=text.encode()[:remaining].decode('utf-8',errors='ignore')
                used+=len(sample.encode());yield sample
            if not used:raise ValueError(f'No tokenizer training text for {source["domain"]}')
    trainer=trainers.BpeTrainer(vocab_size=config['model']['vocab_size'],special_tokens=[PAD,EOS],
                               initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),show_progress=True)
    tokenizer.train_from_iterator(samples(),trainer=trainer)
    if tokenizer.get_vocab_size()!=config['model']['vocab_size']:
        raise ValueError('Tokenizer sample is too small for requested vocabulary size')
    temporary=path.with_suffix('.tmp');tokenizer.save(str(temporary));temporary.replace(path)
    return tokenizer


def prepare(config):
    root=Path(config['data']['root']);root.mkdir(parents=True,exist_ok=True)
    preflight(config)
    identity={'sources':config['data']['sources'],'vocab':config['model']['vocab_size'],
              'sample_bytes':config['data']['tokenizer_bytes_per_domain'],
              'validation_modulus':config['data']['validation_modulus'],'seed':config['training']['seed']}
    identity_file=root/'sources.json'
    if identity_file.exists() and json.loads(identity_file.read_text())!=identity:
        raise ValueError('Corpus/tokenizer settings changed; choose a new data.root')
    identity_file.write_text(json.dumps(identity,indent=2))
    holdout_file=root/'heldout.json'
    if holdout_file.exists():
        holdouts=json.loads(holdout_file.read_text())
    else:
        holdouts={};reserved=set()
        for source in config['data']['sources']:
            rows=[]
            for digest,text in documents(source,'validation',config):
                if digest in reserved:continue
                rows.append([digest,text]);reserved.add(digest)
                if len(rows)>=config['data'].get('validation_documents_per_domain',256):break
            holdouts[source['domain']]=rows
        holdout_file.write_text(json.dumps(holdouts))
    heldout={digest for rows in holdouts.values() for digest,_ in rows}
    tokenizer=train_tokenizer(config,root,heldout)
    tokenizer_hash=hashlib.sha256((root/'tokenizer.json').read_bytes()).hexdigest()
    corpus=root/f'tokens-{config["training"]["token_budget"]}';corpus.mkdir(exist_ok=True)
    manifest=corpus/'manifest.json'
    expected={'tokenizer_sha256':tokenizer_hash,'validation_tokens':config['data']['validation_tokens_per_domain']}
    if manifest.exists():
        metadata=json.loads(manifest.read_text())
        if metadata['identity']!=expected:raise ValueError('Cache identity mismatch')
        for domain in metadata['domains']:
            for split,count in domain['tokens'].items():
                if (corpus/f'{domain["domain"]}-{split}.bin').stat().st_size!=count*2:
                    raise ValueError('Truncated token cache')
        return tokenizer,corpus,metadata
    database=corpus/'dedup.sqlite'
    if database.exists():database.unlink()  # Incomplete preparation restarts deterministically.
    connection=sqlite3.connect(database)
    connection.execute('CREATE TABLE docs (hash TEXT PRIMARY KEY)')
    metadata={'identity':expected,'domains':[]}
    quota=config['training']['token_budget']//len(config['data']['sources'])
    for source in config['data']['sources']:
        domain=source['domain'];entry={'domain':domain,'tokens':{},'documents':{}}
        for split,limit in [('validation',config['data']['validation_tokens_per_domain']),('train',quota)]:
            count=0;accepted=0;buffer=[]
            path=corpus/f'{domain}-{split}.bin';temporary=path.with_suffix('.tmp')
            with temporary.open('wb') as f:
                rows=holdouts[domain] if split=='validation' else documents(source,split,config)
                for digest,text in rows:
                    if split=='train' and digest in heldout:continue
                    if connection.execute('INSERT OR IGNORE INTO docs VALUES (?)',(digest,)).rowcount==0:continue
                    ids=tokenizer.encode(text,add_special_tokens=False).ids+[tokenizer.token_to_id(EOS)]
                    ids=ids[:limit-count];buffer.extend(ids);count+=len(ids);accepted+=1
                    if len(buffer)>=1000000:
                        np.asarray(buffer,dtype=np.uint16).tofile(f);buffer.clear()
                        print(f'{domain}/{split}: {count:,}/{limit:,} tokens',flush=True)
                    if count==limit:break
                np.asarray(buffer,dtype=np.uint16).tofile(f)
            if count!=limit:raise ValueError(f'{domain}/{split} exhausted at {count:,}, needs {limit:,}; no automatic repeats/substitution')
            temporary.replace(path);entry['tokens'][split]=count;entry['documents'][split]=accepted
            connection.commit()
        metadata['domains'].append(entry)
    connection.close();manifest.write_text(json.dumps(metadata,indent=2))
    return tokenizer,corpus,metadata


class DomainBlocks(Dataset):
    """Domain IDs are returned for metrics and are never passed to the model."""
    def __init__(self,corpus,metadata,split,context,eos,pad):
        self.context,self.eos,self.pad=context,eos,pad
        self.arrays=[np.memmap(Path(corpus)/f'{d["domain"]}-{split}.bin',dtype=np.uint16,mode='r') for d in metadata['domains']]
        self.counts=[(len(a)+context-1)//context for a in self.arrays]
        self.ends=np.cumsum(self.counts)

    def __len__(self):return int(self.ends[-1])

    def __getitem__(self,index):
        domain=int(np.searchsorted(self.ends,index,side='right'))
        local=index-(int(self.ends[domain-1]) if domain else 0);start=local*self.context
        ids=self.arrays[domain];targets=np.array(ids[start:start+self.context],dtype=np.int64)
        count=len(targets)
        y=np.full(self.context,-100,dtype=np.int64);y[:count]=targets
        x=np.full(self.context,self.pad,dtype=np.int64)
        x[0]=self.eos if start==0 else int(ids[start-1]);x[1:count]=targets[:-1]
        return {'input_ids':torch.from_numpy(x),'labels':torch.from_numpy(y),'domain':domain}


def byte_lengths(tokenizer):
    # ByteLevel BPE maps each original byte to one alphabet character.
    # Merged token string length therefore equals exact UTF-8 byte count.
    special={tokenizer.token_to_id(PAD),tokenizer.token_to_id(EOS)}
    return torch.tensor([0 if i in special else len(tokenizer.id_to_token(i))
                         for i in range(tokenizer.get_vocab_size())],dtype=torch.long)
