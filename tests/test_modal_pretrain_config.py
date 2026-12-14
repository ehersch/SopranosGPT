import json
from pathlib import Path
import unittest
import shutil
import subprocess
import sys
import tempfile

from config import build_model, load_config
from cloud.pretrain_config import full_config


class FullModalConfigTests(unittest.TestCase):
    def test_full_model_and_complete_dataset(self):
        base = json.loads(Path('configs/tinystories.json').read_text())
        cloud = json.loads(Path('configs/modal_pretrain.json').read_text())
        config = full_config(base, cloud, 'test-run')
        self.assertEqual(config['model'], base['model'])
        self.assertEqual(config['training']['batch_size'] * config['model']['context_len'] *
                         config['training']['gradient_accumulation_steps'], 32768)
        self.assertIsNone(config['pretraining']['max_steps'])
        self.assertEqual(config['training']['epochs'], 1)
        self.assertEqual(config['training']['precision'], 'bf16')
        self.assertTrue(config['wandb']['enabled'])
        self.assertEqual(config['wandb']['mode'], 'online')
        self.assertEqual(config['paths']['checkpoint'], '/artifacts/pretraining/test-run/last.pt')
        self.assertNotIn('smoke', config['tokenizer']['output_dir'])
        self.assertEqual(base['paths']['checkpoint'], '../checkpoints/tinystories/last.pt')
        self.assertEqual(cloud['modal_profile'], 'flappy')
        self.assertEqual(cloud['gpu'], 'L4')

    def test_invalid_run_id(self):
        base = json.loads(Path('configs/tinystories.json').read_text())
        cloud = json.loads(Path('configs/modal_pretrain.json').read_text())
        for run_id in ('../other', '', '/absolute', 'spaces not allowed'):
            with self.assertRaises(ValueError):
                full_config(base, cloud, run_id)

    def test_remote_entrypoint_finds_separately_mounted_helper(self):
        # Reproduce Modal's /root entrypoint and separate /app helper directory.
        startup = Path('cloud/pretrain.py').read_text().split('CLOUD = ', 1)[0]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / 'root'
            app = Path(temp) / 'app'
            root.mkdir()
            app.mkdir()
            (app / 'cloud').mkdir()
            shutil.copy2('cloud/__init__.py', app / 'cloud/__init__.py')
            shutil.copy2('cloud/pretrain_config.py', app / 'cloud/pretrain_config.py')
            startup = startup.replace("Path('/app')", f"Path({str(app)!r})")
            program = (
                "import sys, types\n"
                "sys.modules['modal'] = types.SimpleNamespace(is_local=lambda: False)\n"
                + startup
                + "\nfrom cloud.pretrain_config import full_config\n"
                + f"assert __import__('cloud.pretrain_config', fromlist=['full_config']).__file__ == {str(app / 'cloud/pretrain_config.py')!r}\n"
            )
            result = subprocess.run([sys.executable, '-c', program], cwd=root, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_modal_package_copy_shares_mounted_helper_path(self):
        with tempfile.TemporaryDirectory() as temp:
            root, app = Path(temp) / 'root', Path(temp) / 'app'
            for directory in (root, app):
                (directory / 'cloud').mkdir(parents=True)
                shutil.copy2('cloud/__init__.py', directory / 'cloud/__init__.py')
            shutil.copy2('cloud/pretrain_config.py', app / 'cloud/pretrain_config.py')
            program = (
                f"import sys; sys.path[:0] = [{str(root)!r}, {str(app)!r}]\n"
                "import cloud.pretrain_config as helper\n"
                f"assert helper.__file__ == {str(app / 'cloud/pretrain_config.py')!r}\n"
            )
            result = subprocess.run([sys.executable, '-c', program], cwd=root, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_exact_parameter_count(self):
        model = build_model(load_config('configs/tinystories.json'), 'cpu')
        self.assertEqual(sum(p.numel() for p in model.parameters()), 10654976)
        self.assertIs(model.lm_head.weight, model.embedding.embedding_layer.weight)
