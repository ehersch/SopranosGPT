"""One-GPU integration smoke test: modal run cloud/smoke.py."""
import json
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1] if modal.is_local() else Path('/app')
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SETTINGS = json.loads((ROOT / 'configs/modal_smoke.json').read_text())
TRAINING_CONFIG = Path(SETTINGS.get('training_config', 'configs/tinystories.json'))
if TRAINING_CONFIG.is_absolute() or '..' in TRAINING_CONFIG.parts:
    raise ValueError('training_config must be a path within this repository')
app = modal.App('sopranosgpt-smoke')
volume = modal.Volume.from_name(SETTINGS['volume'], create_if_missing=True)
image = (modal.Image.debian_slim(python_version='3.12')
         .uv_pip_install('torch==2.15.0', 'numpy>=2', 'einops>=0.8.2', 'tqdm>=4.70.1',
                         'datasets>=3.0')
         .env({'PYTHONPATH': '/app'})
         .add_local_dir(ROOT / 'model', '/app/model', ignore=['__pycache__'])
         .add_local_dir(ROOT / 'moe_model', '/app/moe_model', ignore=['__pycache__'])
         .add_local_dir(ROOT / 'optim', '/app/optim', ignore=['__pycache__'])
         .add_local_dir(ROOT / 'tokenizer', '/app/tokenizer', ignore=['__pycache__'])
         .add_local_dir(ROOT / 'training', '/app/training', ignore=['__pycache__'])
         .add_local_dir(ROOT / 'cloud', '/app/cloud', ignore=['__pycache__'])
         .add_local_file(ROOT / 'config.py', '/app/config.py')
         .add_local_file(ROOT / 'study/data.py', '/app/study/data.py')
         .add_local_file(ROOT / TRAINING_CONFIG, '/app/' + TRAINING_CONFIG.as_posix())
         .add_local_file(ROOT / 'configs/modal_smoke.json', '/app/configs/modal_smoke.json'))



@app.function(image=image, gpu=SETTINGS['gpu'], cpu=4, memory=8192,
              timeout=SETTINGS['timeout_seconds'], max_containers=1,
              volumes={'/artifacts': volume})
def smoke(steps: int, identifier: str):
    import os
    import subprocess
    import sys

    import torch

    if not 1 <= steps <= 50:
        raise ValueError('Smoke tests are limited to 1–50 optimizer updates')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Smoke test requires a CUDA GPU with BF16 support')
    output = Path('/artifacts/smoke') / identifier
    output.mkdir(parents=True)
    config = json.loads((Path('/app') / TRAINING_CONFIG).read_text())
    size = config['tokenizer']['vocab_size']
    config['paths'].update(data_dir='/artifacts/data', checkpoint=str(output / 'last.pt'))
    config['tokenizer']['output_dir'] = f'/artifacts/tokenizers/tinystories-v{size}-smoke-fit{SETTINGS["tokenizer_train_stories"]}'
    config['training'].update(epochs=1, log_interval=1, precision='bf16')
    config['pretraining'].update(max_steps=steps, save_interval=steps,
        eval_interval=max(1, steps // 2), tokenizer_train_stories=SETTINGS['tokenizer_train_stories'],
        validation_stories=SETTINGS['validation_stories'], shuffle_buffer=SETTINGS['shuffle_buffer'])
    config['pretraining'].pop('full_dataset', None)
    # Authentication stays on the local client; only metrics cross this boundary.
    config['wandb'] = {'enabled': False}
    config_file = output / 'input.json'
    config_file.write_text(json.dumps(config, indent=2))
    os.environ['HF_HOME'] = '/artifacts/huggingface'
    os.environ['SOPRANOS_STREAM_METRICS'] = '1'
    print(f'Smoke test: {steps} updates on {torch.cuda.get_device_name(0)}', flush=True)
    try:
        process = subprocess.Popen([sys.executable, '-u', '-m', 'training.pretrain', '--config', str(config_file),
                        '--device', 'cuda', '--precision', 'bf16'], cwd='/app',
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in process.stdout:
            if line.startswith('METRIC_JSON '):
                yield {'kind': 'metric', 'metrics': json.loads(line.removeprefix('METRIC_JSON '))}
            else:
                print(line, end='', flush=True)
        if process.wait() != 0:
            raise RuntimeError(f'Training process exited with code {process.returncode}')
        state = torch.load(output / 'last.pt', map_location='cpu', weights_only=True)
        if state['step'] != steps or state['precision'] != 'bf16':
            raise RuntimeError('Checkpoint does not match the requested smoke test')
        assert all(value.dtype == torch.float32 for value in state['model'].values())
        assert all(value.dtype == torch.float32 for value in state['optimizer']['m'] + state['optimizer']['v'])
        result = {'gpu': torch.cuda.get_device_name(0), 'steps': state['step'],
                  'tokens_seen': state['tokens_seen'], 'precision': state['precision'],
                  'volume': SETTINGS['volume'],
                  'checkpoint': str(output / 'last.pt'), 'validation_bpb': state['validation_bpb']}
        (output / 'smoke_result.json').write_text(json.dumps(result, indent=2))
        yield {'kind': 'result', 'result': result}
    finally:
        volume.commit()


@app.local_entrypoint()
def main(steps: int = SETTINGS['steps'], project: str = SETTINGS['wandb_project'], entity: str = ''):
    from datetime import datetime, timezone
    from uuid import uuid4
    from training.tracking import experiment

    if not 1 <= steps <= 50:
        raise ValueError('Smoke tests are limited to 1–50 optimizer updates')
    identifier = datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S') + '-' + uuid4().hex[:6]
    output = ROOT / 'artifacts/smoke-runs' / identifier
    output.mkdir(parents=True)
    config = json.loads((ROOT / TRAINING_CONFIG).read_text())
    config['pretraining'].update(max_steps=steps, save_interval=steps, eval_interval=max(1, steps // 2),
        tokenizer_train_stories=SETTINGS['tokenizer_train_stories'],
        validation_stories=SETTINGS['validation_stories'], shuffle_buffer=SETTINGS['shuffle_buffer'])
    config['training'].update(epochs=1, log_interval=1, precision='bf16')
    config['wandb'] = {'enabled': True, 'project': project, 'entity': entity or None,
                       'mode': 'online', 'name': 'smoke-' + identifier, 'job_type': 'smoke'}
    result = None
    with experiment(config, output) as run:
        print(f'Live W&B run: {run.url}', flush=True)
        for event in smoke.remote_gen(steps, identifier):
            if event['kind'] == 'metric':
                row = event['metrics']
                run.log(row)
                with (output / 'metrics.jsonl').open('a') as file:
                    file.write(json.dumps(row) + '\n')
            elif event['kind'] == 'result':
                result = event['result']
        if result is None:
            raise RuntimeError('Remote smoke test did not return a result')
        result['wandb_url'] = run.url
        run.summary.update(result)
    for path in (output / 'smoke_result.json', ROOT / 'artifacts/smoke-result.json'):
        path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
