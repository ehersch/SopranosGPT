"""Pure configuration builder shared by the CPU preparation and GPU training jobs."""
from copy import deepcopy
from pathlib import Path
import re


def full_config(base, cloud, run_id):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,99}', run_id):
        raise ValueError('run_id must be 1–100 letters, digits, underscores, or hyphens')
    config = deepcopy(base)
    output = Path('/artifacts/pretraining') / run_id
    size = config['tokenizer']['vocab_size']
    fit_stories = config['pretraining']['tokenizer_train_stories']
    config['paths'].update(data_dir='/artifacts/data', checkpoint=str(output / 'last.pt'))
    config['tokenizer']['output_dir'] = f'/artifacts/tokenizers/tinystories-v{size}-full-fit{fit_stories}'
    config['pretraining']['max_steps'] = None
    config['pretraining'].pop('full_dataset', None)
    for key in ('train_file', 'validation_file'):
        if config['pretraining'].get(key):
            raise ValueError('Full cloud pretraining uses the official TinyStories splits, not local fixtures')
    config['device'] = 'cuda'
    config['training']['precision'] = 'bf16'
    config['wandb'] = {'enabled': True, 'mode': 'online', 'project': cloud['wandb_project'],
                       'entity': cloud.get('wandb_entity'), 'name': run_id, 'job_type': 'pretrain'}
    return config
