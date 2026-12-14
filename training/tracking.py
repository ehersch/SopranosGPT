"""Optional W&B tracking; credentials remain in the SDK environment/netrc."""
from contextlib import contextmanager
import json
import os


@contextmanager
def experiment(config, directory):
    settings = config.get('wandb', {})
    if not settings.get('enabled', False):
        yield None
        return
    import wandb
    with wandb.init(project=settings.get('project', 'sopranosgpt'),
                    entity=settings.get('entity'), name=settings.get('name'),
                    mode=settings.get('mode', 'online'), dir=str(directory),
                    job_type=settings.get('job_type', 'pretrain'),
                    config={key: config[key] for key in ('model', 'training', 'optimizer', 'pretraining', 'data', 'experiments') if key in config},
                    save_code=False) as run:
        run.define_metric('optimizer_step')
        run.define_metric('*', step_metric='optimizer_step')
        (directory / 'wandb_run.json').write_text(json.dumps(
            {'url': run.url, 'id': run.id, 'project': run.project}, indent=2))
        yield run


def log_metrics(run, path, step, tokens_seen, **metrics):
    row = {'optimizer_step': step, 'tokens_seen': tokens_seen, **metrics}
    with path.open('a') as file:
        file.write(json.dumps(row) + '\n')
    if os.environ.get("SOPRANOS_STREAM_METRICS") == "1":
        print("METRIC_JSON " + json.dumps(row), flush=True)
    if run is not None:
        run.log(row)
