import json
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np
import torch

from config import build_model, load_config, load_weights
from training.pretrain import training_batches, cached_batches, full_training_steps, accumulation_groups


class TinyStoriesTests(unittest.TestCase):
    def test_packing(self):
        tokenizer = {'merges': {}}
        batches = list(training_batches(['abcdef', 'ghijkl'], tokenizer, 4, 2, '', 'cpu'))
        inputs = [row for x, _ in batches for row in x.tolist()]
        targets = [row for _, y in batches for row in y.tolist()]
        self.assertEqual(inputs, [list(b'abcd'), list(b'efgh')])
        self.assertEqual(targets, [list(b'bcde'), list(b'fghi')])

    def test_full_cached_dataset_covers_final_partial_window(self):
        for token_count in (2, 9, 10, 17, 19, 33, 100):
            ids = np.arange(token_count, dtype=np.uint16)
            batches = list(cached_batches(ids, 8, 2, 'cpu'))
            targets = [token for _, y in batches for token in y.reshape(-1).tolist()]
            self.assertEqual(targets, list(range(1, token_count)))
            updates = len(list(accumulation_groups(batches, 4)))
            self.assertEqual(full_training_steps(token_count, 8, 2, 4, 1), updates)

    def test_pretrain_checkpoint_and_cpt(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for split in ('train', 'validation'):
                text = json.dumps({'text': 'Once upon a time a girl found a friendly dog.'})
                (root / f'{split}.jsonl').write_text((text + '\n') * 8)
            config = json.loads(Path('configs/tinystories.json').read_text())
            config['model'].update(context_len=8, num_layers=1, d=8, num_heads=2, mlp_dim=32)
            config['tokenizer'].update(vocab_size=256, output_dir='tokens')
            config['paths'].update(checkpoint='checkpoints/last.pt', data_dir='.')
            config['training'].update(batch_size=2, log_interval=1)
            config['pretraining'].update(train_file='train.jsonl', validation_file='validation.jsonl',
                tokenizer_train_stories=4, validation_stories=2, max_steps=2, save_interval=1, eval_interval=1)
            config['device'] = 'cpu'
            path = root / 'config.json'
            path.write_text(json.dumps(config))
            import sys
            command = [sys.executable, '-m', 'training.pretrain', '--config', str(path)]
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            exported = load_config(root / 'checkpoints/config.json')
            model = build_model(exported, 'cpu')
            checkpoint = exported['paths']['checkpoint']
            load_weights(model, checkpoint, 'cpu', tokenizer_path=exported['paths']['tokenizer'])
            state = torch.load(checkpoint, weights_only=True, map_location='cpu')
            self.assertEqual(state['step'], 2)
            self.assertEqual(state['optimizer']['total_steps'], 2)
            self.assertEqual(state['optimizer']['grad_clip'], 1.0)
            self.assertEqual(state['optimizer']['alpha'], 0.0)
            self.assertTrue(state['optimizer']['cosine'])
            self.assertEqual(state['optimizer']['t'], 2)
            self.assertEqual(state['tokens_seen'], 128)
            self.assertEqual(state['gradient_accumulation_steps'], 4)
            self.assertEqual(state['precision'], 'fp32')
            self.assertTrue((root / 'checkpoints/best.pt').exists())
            self.assertTrue((root / 'checkpoints/step_00000001.pt').exists())
            wrong = root / 'wrong.pkl'
            wrong.write_bytes(b'wrong tokenizer')
            with self.assertRaisesRegex(ValueError, 'Tokenizer differs'):
                load_weights(model, checkpoint, 'cpu', tokenizer_path=wrong)
            for split in ('train', 'val', 'test'):
                np.arange(33, dtype=np.uint16).tofile(root / f'tokens/{split}.bin')
            config['paths']['checkpoint'] = 'cpt.pt'
            config['training']['epochs'] = 1
            path.write_text(json.dumps(config))
            result = subprocess.run([sys.executable, '-m', 'training.cpt', '--config', str(path),
                                     '--init-from', str(checkpoint)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue((root / 'cpt.pt').exists())
            config['pretraining']['max_steps'] = None
            config['paths']['checkpoint'] = 'full/last.pt'
            path.write_text(json.dumps(config))
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            full = torch.load(root / 'full/last.pt', weights_only=True, map_location='cpu')
            cached_tokens = (root / 'tokens/tinystories_train.bin').stat().st_size // 2
            self.assertEqual(full['tokens_seen'], cached_tokens - 1)
            self.assertEqual(full['step'], full_training_steps(cached_tokens, 8, 2, 4, 1))
            self.assertEqual(full['optimizer']['total_steps'], full['step'])
            config['paths']['checkpoint'] = 'stopped.pt'
            config['training'].update(epochs=10, early_stopping={'patience': 1, 'min_delta': 1e9})
            path.write_text(json.dumps(config))
            result = subprocess.run([sys.executable, '-m', 'training.cpt', '--config', str(path),
                                     '--init-from', str(checkpoint)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('Early stopping after epoch 2', result.stdout)
            self.assertTrue((root / 'best.pt').exists())


if __name__ == '__main__':
    unittest.main()
