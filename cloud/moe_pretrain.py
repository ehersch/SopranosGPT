"""Detached five-domain pilot: CPU preparation, full-model GPU smoke, then fresh pilot."""
import json
from pathlib import Path
import sys
import modal

ROOT=Path(__file__).resolve().parents[1] if modal.is_local() else Path('/app')
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
app=modal.App('expertogenesis-pilot')
volume=modal.Volume.from_name('sopranosgpt-training',create_if_missing=True)
hf=modal.Secret.from_name('sopranosgpt-huggingface',required_keys=['HF_TOKEN'])
wandb=modal.Secret.from_name('sopranosgpt-wandb',required_keys=['WANDB_API_KEY'])
image=(modal.Image.debian_slim(python_version='3.12')
       .uv_pip_install('torch==2.15.0','numpy==2.5.5','datasets==5.2.0','tokenizers==0.22.2','wandb==0.31.3','einops==0.8.2')
       .env({'PYTHONPATH':'/app','HF_HOME':'/artifacts/huggingface','OMP_NUM_THREADS':'4'})
       .add_local_dir(ROOT/'moe_model','/app/moe_model',ignore=['__pycache__'])
       .add_local_dir(ROOT/'training','/app/training',ignore=['__pycache__'])
       .add_local_file(ROOT/'configs/expertogenesis.json','/app/configs/expertogenesis.json')
       .add_local_file(ROOT/'configs/expertogenesis_looped.json','/app/configs/expertogenesis_looped.json')
       .add_local_file(ROOT/'configs/expertogenesis_routing_1b.json','/app/configs/expertogenesis_routing_1b.json')
       .add_local_file(ROOT/'configs/expertogenesis_routing_50m.json','/app/configs/expertogenesis_routing_50m.json'))


def configuration(run_id,smoke=False,looped=False,token_budget=0,routing_study=False):
    filename=('expertogenesis_routing_50m.json' if routing_study and token_budget == 50000000 else
              'expertogenesis_routing_1b.json' if routing_study else
              'expertogenesis_looped.json' if looped else 'expertogenesis.json')
    c=json.loads((Path('/app/configs')/filename).read_text())
    if type(token_budget) is not int or token_budget < 0:
        raise ValueError('token_budget must be a nonnegative integer; 0 uses the config default')
    if token_budget:
        if token_budget % len(c['data']['sources']):
            raise ValueError('token_budget must divide equally across domains')
        c['training']['token_budget']=token_budget
    c['data']['root']='/artifacts/expertogenesis/'+('routing-data-v2' if routing_study else 'data-v1')
    if token_budget:
        c['data']['root']+=f'-tokens-{token_budget}'
    if routing_study and token_budget == 50000000:
        c['data']['root']='/artifacts/expertogenesis/data-v1'
        c['data']['validation_tokens_per_domain']=16384
        c['data']['validation_documents_per_domain']=256
        c['training'].update(save_interval=100,eval_interval=250,max_runtime_seconds=4500)
        c['experiments'].update(probe_interval=250,ablation_interval=0)
    c['output_dir']=f'/artifacts/expertogenesis/{run_id}'+('/smoke' if smoke else '/pilot')
    c['wandb']['name']=run_id+('-smoke' if smoke else '-pilot')
    return c


@app.function(image=image,cpu=8,memory=32768,timeout=86400,volumes={'/artifacts':volume},secrets=[hf])
def prepare(run_id:str,looped:bool=False,token_budget:int=0,routing_study:bool=False):
    from moe_model.data import prepare as prepare_data
    volume.reload();c=configuration(run_id,looped=looped,token_budget=token_budget,routing_study=routing_study)
    identity=Path(c['data']['root'])/'sources.json'
    if identity.exists():c['data']['sources']=json.loads(identity.read_text())['sources']
    try:
        _,corpus,metadata=prepare_data(c)
        root=Path(c['data']['root']);(root/'resolved-config.json').write_text(json.dumps(c,indent=2))
        print(json.dumps(metadata),flush=True)
        return str(corpus)
    finally:volume.commit()


@app.function(image=image,gpu='A100-80GB',cpu=4,memory=32768,timeout=86400,
              volumes={'/artifacts':volume},secrets=[wandb])
def train(run_id:str,smoke:bool=False,smoke_steps:int=3,looped:bool=False,token_budget:int=0,
          routing_study:bool=False,resume:bool=False):
    import subprocess
    volume.reload();c=configuration(run_id,smoke,looped,token_budget,routing_study)
    # Use the immutable source revisions resolved during CPU preparation.
    resolved=json.loads(Path(c['data']['root'],'resolved-config.json').read_text())
    c['data']=resolved['data']
    output=Path(c['output_dir']);output.mkdir(parents=True,exist_ok=True)
    if (output/'last.pt').exists() and not resume:raise ValueError('Run already exists; resume explicitly instead')
    if resume and not (output/'last.pt').exists():raise ValueError('No checkpoint to resume')
    path=output/'input.json';path.write_text(json.dumps(c,indent=2))
    command=[sys.executable,'-u','-m','moe_model.train','--config',str(path)]
    if smoke:
        c['training']['log_interval']=1
        c['experiments'].update(enabled=True,probe_interval=3,probe_tokens=128,ablation=True)
        path.write_text(json.dumps(c,indent=2))
        command+=['--max-steps',str(smoke_steps)]
    if routing_study and not smoke:command+=['--max-runtime-seconds',str(c['training'].get('max_runtime_seconds',21600))]
    if resume:command+=['--resume',str(output/'last.pt')]
    import os
    environment=os.environ.copy()
    if resume and (output/'wandb_run.json').exists():
        environment.update(WANDB_RUN_ID=json.loads((output/'wandb_run.json').read_text())['id'],WANDB_RESUME='allow')
    try:
        process=subprocess.Popen(command,cwd='/app',env=environment,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        for line in process.stdout:
            print(line,end='',flush=True)
            if line.startswith('Checkpoint saved: '):volume.commit()
        if process.wait()!=0:raise RuntimeError(f'Training failed: {process.returncode}')
        volume.commit()
        progress=json.loads((output/'progress.json').read_text())
        if routing_study and token_budget != 50000000 and not smoke and not progress['complete']:
            call=train.spawn(run_id,looped=looped,token_budget=token_budget,routing_study=True,resume=True)
            print(f'Checkpoint committed; continuation queued: {call.object_id}',flush=True)
        return str(output/'last.pt')
    finally:volume.commit()


@app.function(image=image,timeout=86400)
def pilot(run_id:str='',looped:bool=False,token_budget:int=0,routing_study:bool=False):
    import datetime
    if not run_id:run_id=('routing-1b-' if routing_study else 'moe-looped-' if looped else 'moe-')+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d-%H%M%S')
    print(f'Preparing {run_id}',flush=True)
    prepare.remote(run_id,looped,token_budget,routing_study)
    print('Running three-update full-architecture smoke test',flush=True)
    train.remote(run_id,True,looped=looped,token_budget=token_budget,routing_study=routing_study)
    print('Smoke passed; starting fresh configured pilot',flush=True)
    if routing_study:
        call=train.spawn(run_id,looped=looped,token_budget=token_budget,routing_study=True)
        print(f'Routing study queued: {run_id}, call {call.object_id}',flush=True)
        return call.object_id
    result=train.remote(run_id,False,looped=looped,token_budget=token_budget)
    print(f'Pilot complete: {result}',flush=True)
    return result


@app.function(image=image,timeout=86400)
def smoke_test(looped:bool=False):
    """Exactly five updates, with no transition to pilot training."""
    import datetime
    run_id='moe-smoke-'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d-%H%M%S')
    prepare.remote(run_id,looped)
    result=train.remote(run_id,True,5,looped=looped)
    print(f'Five-update smoke complete: {result}',flush=True)
    return result


@app.function(image=image,cpu=8,memory=32768,timeout=1800,
              volumes={'/artifacts':volume},secrets=[hf])
def budget_prepare(run_id:str):
    """Reuse the pilot tokenizer and holdouts; bound CPU preparation to 30 minutes."""
    return prepare.local(run_id,looped=True,token_budget=50000000,routing_study=True)


@app.function(image=image,gpu='A100-80GB',cpu=4,memory=32768,timeout=5400,
              volumes={'/artifacts':volume},secrets=[wandb])
def budget_train(run_id:str):
    """One bounded invocation: cooperative stop at 75 minutes, hard limit at 90."""
    return train.local(run_id,looped=True,token_budget=50000000,routing_study=True)


@app.function(image=image,timeout=7500)
def budget_study():
    """50M-token routing study with bounded preparation and GPU execution."""
    import datetime
    run_id='routing-50m-'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d-%H%M%S')
    print(f'Preparing budget study {run_id}',flush=True)
    budget_prepare.remote(run_id)
    print('Preparation passed; starting bounded 50M-token training (no automatic continuation)',flush=True)
    result=budget_train.remote(run_id)
    print(f'Budget invocation finished; check progress.json for completion: {result}',flush=True)
    return result
