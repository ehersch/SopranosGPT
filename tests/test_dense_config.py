"""Dense model scope and migration failures for legacy expert configurations."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from config import build_model, load_config


class DenseConfigTests(unittest.TestCase):
    def test_legacy_dense_parameter_count(self):
        model = build_model(load_config('configs/default.json'), 'cpu')
        self.assertEqual(type(model).__module__, 'model.model')
        self.assertEqual(sum(p.numel() for p in model.parameters()), 448704)

    def test_expert_configs_fail_with_migration_message(self):
        source = json.loads(Path('configs/default.json').read_text())
        for settings in ({'num_experts': 4}, {'active_experts': 2}):
            with self.subTest(settings=settings), tempfile.TemporaryDirectory() as directory:
                config = copy.deepcopy(source)
                config['model'].update(settings)
                path = Path(directory) / 'config.json'
                path.write_text(json.dumps(config))
                with self.assertRaisesRegex(ValueError, 'LoopedMoE'):
                    load_config(path)
                with self.assertRaisesRegex(ValueError, 'LoopedMoE'):
                    build_model(config, 'cpu')
