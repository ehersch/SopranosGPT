import hashlib
import json
from pathlib import Path
import pickle
import tempfile
import unittest
import torch
import torch.nn.functional as F
from config import build_model,load_weights
from training.sft import response_loss,collate,run

class SFTTrainingTests(unittest.TestCase):
    def test_shift_and_prompt_padding_mask(self):
        x,y=collate([([1,2,3,4],[-100,-100,3,4]),([5,6],[-100,6])])
        logits=torch.randn(2,4,10,requires_grad=True)
        loss=response_loss(logits,y)
        expected=F.cross_entropy(torch.stack([logits[0,1],logits[0,2],logits[1,0]]),torch.tensor([3,4,6]),reduction='sum')
        torch.testing.assert_close(loss,expected);loss.backward()
        self.assertEqual(float(logits.grad[0,0].abs().sum()),0.)
        self.assertEqual(float(logits.grad[1,1:].abs().sum()),0.)

    def test_tiny_training_checkpoint_and_inference_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);tokenizer=root/'tokenizer.pkl'
            tokenizer.write_bytes(pickle.dumps({'vocab':{i:bytes([i]) for i in range(256)},'merges':{}}))
            digest=hashlib.sha256(tokenizer.read_bytes()).hexdigest()
            (root/'manifest.json').write_text(json.dumps({'tokenizer_sha256':digest}))
            record={'id':'fixture','input_ids':[1,2,3,4],'labels':[-100,-100,3,4],'prompt_tokens':2}
            for split in ('train','val'):(root/f'{split}.jsonl').write_text(json.dumps(record)+'\n')
            c={'device':'cpu','model':{'vocab_size':256,'context_len':8,'num_layers':1,'d':8,'num_heads':2,'dropout':0.,'mlp_dim':16},
               'training':{'seed':42,'epochs':1,'batch_size':1,'log_interval':1,'early_stopping':{'patience':1,'min_delta':0.}},
               'optimizer':{'lr':1e-4,'betas':[.9,.95],'eps':1e-8,'weight_decay':.1,'grad_clip':1.},
               'paths':{'data_dir':root,'tokenizer':tokenizer,'checkpoint':root/'out/last.pt','pretrained_checkpoint':root/'init.pt'}}
            torch.save(build_model(c,'cpu').state_dict(),root/'init.pt')
            metrics=run(c);self.assertEqual(metrics['supervised_tokens'],2)
            state=torch.load(root/'out/last.pt',weights_only=True)
            self.assertEqual(state['step'],1);self.assertEqual(state['supervised_tokens_seen'],2)
            model=build_model(c,'cpu');load_weights(model,root/'out/best.pt','cpu',tokenizer)
            self.assertEqual(model(torch.tensor([[1,2]])).shape,(1,2,256))

if __name__=='__main__':unittest.main()
