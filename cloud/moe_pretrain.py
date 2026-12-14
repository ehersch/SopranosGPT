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
       .add_local_file(ROOT/'configs/expertogenesis.json','/app/configs/expertogenesis.json'))


def configuration(run_id,smoke=False):
    c=json.loads(Path('/app/configs/expertogenesis.json').read_text())
    c['data']['root']='/artifacts/expertogenesis/data-v1'
    c['output_dir']=f'/artifacts/expertogenesis/{run_id}'+('/smoke' if smoke else '/pilot')
    c['wandb']['name']=run_id+('-smoke' if smoke else '-pilot')
    return c


@app.function(image=image,cpu=8,memory=32768,timeout=86400,volumes={'/artifacts':volume},secrets=[hf])
def prepare(run_id:str):
    from moe_model.data import prepare as prepare_data
    volume.reload();c=configuration(run_id)
    try:
        _,corpus,metadata=prepare_data(c)
        root=Path(c['data']['root']);(root/'resolved-config.json').write_text(json.dumps(c,indent=2))
        print(json.dumps(metadata),flush=True)
        return str(corpus)
    finally:volume.commit()


@app.function(image=image,gpu='A100-80GB',cpu=4,memory=32768,timeout=86400,
              volumes={'/artifacts':volume},secrets=[wandb])
def train(run_id:str,smoke:bool=False,smoke_steps:int=3):
    import subprocess
    volume.reload();c=configuration(run_id,smoke)
    # Use the immutable source revisions resolved during CPU preparation.
    resolved=json.loads(Path(c['data']['root'],'resolved-config.json').read_text())
    c['data']=resolved['data']
    output=Path(c['output_dir']);output.mkdir(parents=True,exist_ok=True)
    if (output/'last.pt').exists():raise ValueError('Run already exists; resume explicitly instead')
    path=output/'input.json';path.write_text(json.dumps(c,indent=2))
    command=[sys.executable,'-u','-m','moe_model.train','--config',str(path)]
    if smoke:
        c['training']['log_interval']=1
        c['experiments']={'enabled':True,'probe_interval':3,'probe_tokens':128,'ablation':True}
        path.write_text(json.dumps(c,indent=2))
        command+=['--max-steps',str(smoke_steps)]
    try:
        process=subprocess.Popen(command,cwd='/app',stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        for line in process.stdout:
            print(line,end='',flush=True)
            if line.startswith('Checkpoint saved: '):volume.commit()
        if process.wait()!=0:raise RuntimeError(f'Training failed: {process.returncode}')
        return str(output/'last.pt')
    finally:volume.commit()


@app.function(image=image,timeout=86400)
def pilot(run_id:str=''):
    import datetime
    if not run_id:run_id='moe-'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d-%H%M%S')
    print(f'Preparing {run_id}',flush=True)
    prepare.remote(run_id)
    print('Running three-update full-architecture smoke test',flush=True)
    train.remote(run_id,True)
    print('Smoke passed; starting fresh configured pilot',flush=True)
    result=train.remote(run_id,False)
    print(f'Pilot complete: {result}',flush=True)
    return result


@app.function(image=image,timeout=86400)
def smoke_test():
    """Exactly five updates, with no transition to pilot training."""
    import datetime
    run_id='moe-smoke-'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d-%H%M%S')
    prepare.remote(run_id)
    result=train.remote(run_id,True,5)
    print(f'Five-update smoke complete: {result}',flush=True)
    return result
