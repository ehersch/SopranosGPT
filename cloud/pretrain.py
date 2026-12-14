"""Full, detached TinyStories pretraining. Launch with ./scripts/run_full_pretrain.sh."""
import json
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1] if modal.is_local() else Path('/app')
# Modal loads this entrypoint from /root; helpers are mounted separately in /app.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
CLOUD = json.loads((ROOT / 'configs/modal_pretrain.json').read_text())
TRAINING_CONFIG = Path(CLOUD.get('training_config', 'configs/tinystories.json'))
if TRAINING_CONFIG.is_absolute() or '..' in TRAINING_CONFIG.parts:
    raise ValueError('training_config must be a path within this repository')
app = modal.App('sopranosgpt-pretraining')
volume = modal.Volume.from_name(CLOUD['volume'], create_if_missing=True)
image = (modal.Image.debian_slim(python_version='3.12')
         .uv_pip_install('torch==2.15.0', 'numpy==2.5.5', 'einops==0.8.2', 'tqdm==4.70.1',
                         'datasets==5.2.0', 'wandb==0.31.3')
         .env({'HF_HOME': '/artifacts/huggingface', 'PYTHONPATH': '/app'})
         .add_local_dir(ROOT / 'model', '/app/model', ignore=['__pycache__'])
         .add_local_dir(ROOT / 'moe_model', '/app/moe_model', ignore=['__pycache__'])
         .add_local_dir(ROOT / 'optim', '/app/optim', ignore=['__pycache__'])
         .add_local_dir(ROOT / 'tokenizer', '/app/tokenizer', ignore=['__pycache__']))
image = image.add_local_dir(ROOT / 'training', '/app/training', ignore=['__pycache__'])
image = image.add_local_dir(ROOT / 'cloud', '/app/cloud', ignore=['__pycache__'])
image = image.add_local_file(ROOT / 'config.py', '/app/config.py')
image = image.add_local_file(ROOT / TRAINING_CONFIG, '/app/' + TRAINING_CONFIG.as_posix())
image = image.add_local_file(ROOT / 'configs/modal_pretrain.json', '/app/configs/modal_pretrain.json')
image = image.add_local_file(ROOT / 'study/data.py', '/app/study/data.py')


def write_input(run_id):
    from cloud.pretrain_config import full_config
    config = full_config(json.loads((Path('/app') / TRAINING_CONFIG).read_text()), CLOUD, run_id)
    output = Path(config['paths']['checkpoint']).parent
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'last.pt').exists():
        raise ValueError('This run_id already has a checkpoint; use a new run_id. Exact resume is not implemented.')
    path = output / 'input.json'
    path.write_text(json.dumps(config, indent=2))
    return config, path


@app.function(image=image, cpu=CLOUD['prepare_cpus'], memory=CLOUD['prepare_memory_mb'],
              timeout=CLOUD['timeout_seconds'], max_containers=1, retries=0,
              volumes={'/artifacts': volume})
def prepare(run_id: str):
    """Fit BPE and cache every training story using CPU resources only."""
    import subprocess
    import sys
    volume.reload()
    config, path = write_input(run_id)
    try:
        subprocess.run([sys.executable, '-u', '-m', 'training.pretrain', '--config', str(path),
                        '--prepare-only'], check=True, cwd='/app')
        size = config['tokenizer']['vocab_size']
        token_dir = Path(config['tokenizer']['output_dir'].format(vocab_size=size))
        metadata = json.loads((token_dir / 'tinystories_train.json').read_text())
        return {'stories': metadata['stories'], 'tokens': metadata['tokens']}
    finally:
        volume.commit()


@app.function(image=image, gpu=CLOUD['gpu'], cpu=CLOUD['training_cpus'],
              memory=CLOUD['training_memory_mb'], timeout=CLOUD['timeout_seconds'],
              max_containers=1, retries=0, volumes={'/artifacts': volume},
              secrets=[modal.Secret.from_name(CLOUD['wandb_secret'], required_keys=['WANDB_API_KEY'])])
def train(run_id: str):
    """Ordinary remote function: no local metric relay or generator dependency."""
    import os
    import subprocess
    import sys
    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('A BF16-capable CUDA GPU is required')
    volume.reload()
    config, path = write_input(run_id)
    os.environ.pop('SOPRANOS_STREAM_METRICS', None)
    output = path.parent
    try:
        process = subprocess.Popen([sys.executable, '-u', '-m', 'training.pretrain', '--config', str(path),
            '--device', 'cuda', '--precision', 'bf16'], cwd='/app',
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in process.stdout:
            print(line, end='', flush=True)
            if line.startswith('Checkpoint saved: '):
                volume.commit()
        if process.wait() != 0:
            raise RuntimeError(f'Training process exited with code {process.returncode}')
        state = torch.load(output / 'last.pt', weights_only=True, map_location='cpu')
        run = json.loads((output / 'wandb_run.json').read_text())
        result = {'run_id': run_id, 'gpu': torch.cuda.get_device_name(0),
                  'checkpoint': str(output / 'last.pt'), 'volume': CLOUD['volume'],
                  'steps': state['step'], 'tokens_seen': state['tokens_seen'],
                  'validation_bpb': state['validation_bpb'], 'wandb_url': run['url']}
        (output / 'result.json').write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2), flush=True)
        return result
    finally:
        volume.commit()


@app.function(image=image, cpu=0.25, memory=256, timeout=CLOUD['timeout_seconds'], retries=0)
def full_run(run_id: str = ''):
    """Remote orchestration survives local disconnects when launched detached."""
    from datetime import datetime, timezone
    from uuid import uuid4
    from cloud.pretrain_config import full_config
    if not run_id:
        run_id = 'tinystories-' + datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S') + '-' + uuid4().hex[:6]
    full_config(json.loads((Path('/app') / TRAINING_CONFIG).read_text()), CLOUD, run_id)
    print(f'Full pretraining run: {run_id}', flush=True)
    metadata = prepare.remote(run_id)
    print(f'Prepared complete training split: {metadata}', flush=True)
    return train.remote(run_id)
