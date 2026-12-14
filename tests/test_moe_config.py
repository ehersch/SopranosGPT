import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch

from config import build_model, load_config, load_weights
from generation.inference import generate


class MoEConfigTests(unittest.TestCase):
    def tiny(self):
        config = json.loads(Path('configs/tinystories_moe.json').read_text())
        config['model'].update(d=8, num_heads=2, num_layers=2, context_len=8, mlp_dim=32, dropout=0.)
        config['tokenizer'].update(vocab_size=256, output_dir='tokens')
        config['paths'].update(data_dir='.', checkpoint='checkpoints/last.pt')
        config['training'].update(batch_size=2, log_interval=1, precision='fp32')
        config['pretraining'].update(max_steps=2, tokenizer_train_stories=4, validation_stories=2,
            save_interval=1, eval_interval=1, train_file='train.jsonl', validation_file='validation.jsonl')
        config['device'] = 'cpu'
        return config

    def test_config_forward_backward_checkpoint_and_generation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = self.tiny()
            path = root/'config.json'
            path.write_text(json.dumps(config))
            loaded = load_config(path)
            model = build_model(loaded, 'cpu')
            self.assertEqual(type(model).__module__, 'moe_model.model')
            for layer in model.layers:
                self.assertEqual(len(layer.experts), 4)
                self.assertEqual(layer.active_experts, 2)
            model(torch.randint(256, (2,8))).square().mean().backward()
            for layer in model.layers:
                self.assertGreater(layer.expert_router[0].weight.grad.abs().sum().item(), 0)
            checkpoint = root/'model.pt'
            torch.save({'model': model.state_dict(), 'architecture': loaded['model']},checkpoint)
            restored = build_model(loaded, 'cpu')
            load_weights(restored, checkpoint, 'cpu')
            self.assertEqual(generate(restored,torch.tensor([[1,2]]),2,0).shape,(1,4))
            wrong = copy.deepcopy(loaded)
            wrong['model']['active_experts'] = 1
            with self.assertRaisesRegex(ValueError, 'active_experts'):
                load_weights(build_model(wrong,'cpu'),checkpoint,'cpu')

    def test_invalid_expert_settings(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'config.json'
            for changes in ({'num_experts':0},{'num_experts':True},{'active_experts':0},
                            {'active_experts':5},{'num_experts':3}):
                config=self.tiny();config['model'].update(changes)
                path.write_text(json.dumps(config))
                with self.assertRaises(ValueError):load_config(path)

    def test_dense_configs_still_build_dense(self):
        model=build_model(load_config('configs/default.json'),'cpu')
        self.assertEqual(type(model).__module__,'model.model')
        self.assertEqual(sum(p.numel() for p in model.parameters()),448704)

    def test_pretraining_cli_passes_experts_and_exports_them(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            config=self.tiny()
            path=root/'config.json';path.write_text(json.dumps(config))
            for split in ('train','validation'):
                (root/f'{split}.jsonl').write_text((json.dumps({'text':'Once upon a time a little girl found a friendly dog.'})+'\n')*20)
            result=subprocess.run([sys.executable,'-m','training.pretrain','--config',str(path)],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            state=torch.load(root/'checkpoints/last.pt',weights_only=True,map_location='cpu')
            self.assertEqual(state['architecture']['num_experts'],4)
            self.assertEqual(state['architecture']['active_experts'],2)
            exported=load_config(root/'checkpoints/config.json')
            restored=build_model(exported,'cpu')
            load_weights(restored,exported['paths']['checkpoint'],'cpu',tokenizer_path=exported['paths']['tokenizer'])
            self.assertEqual(restored.layers[0].active_experts,2)


if __name__ == '__main__':unittest.main()
