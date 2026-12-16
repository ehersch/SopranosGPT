import json
from pathlib import Path
import tempfile
import unittest
import torch
from moe_model.train import build_model
from moe_model.data import prepare, DomainBlocks, EOS, PAD
from moe_model.train import run, schedule


class MoETest(unittest.TestCase):
    def config(self):
        c=json.loads(Path('configs/expertogenesis.json').read_text())
        c['model'].update(d=16,num_heads=2,num_layers=1,num_experts=4,active_experts=2,mlp_dim=128,vocab_size=300,context_len=8)
        return c

    def test_causality_and_gradients(self):
        torch.manual_seed(1);model=build_model(self.config()['model']);x=torch.randint(0,300,(2,8))
        out=model(x,return_router=True);changed=x.clone();changed[:,4:]=0
        torch.testing.assert_close(out.logits[:,:4],model(changed,return_router=True).logits[:,:4])
        (out.logits.square().mean()+.01*out.balance_loss+.001*out.z_loss).backward()
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))
        self.assertIs(model.embedding.embedding_layer.weight,model.lm_head.weight)

    def test_data_train_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);c=self.config();c['data']['root']=str(root/'data');c['output_dir']=str(root/'out')
            c['experiments']={'enabled':True,'probe_interval':3,'probe_tokens':8,'ablation':True}
            c['wandb']['enabled']=False;c['training'].update(token_budget=160,batch_size=2,accumulation_steps=2,threads=1,eval_interval=1,save_interval=1)
            c['data'].update(tokenizer_bytes_per_domain=10000,validation_tokens_per_domain=16,validation_documents_per_domain=2)
            c['data']['sources']=[]
            for i in range(2):
                train=root/f'train{i}.jsonl';val=root/f'val{i}.jsonl'
                train.write_text('\n'.join(json.dumps({'text':f'Domain {i} training story {j}: Alice and Bob play happily in the garden. '+str(j*j)}) for j in range(60)))
                val.write_text(json.dumps({'text':f'Validation domain {i} once upon a time there was a curious little rabbit who went exploring.'}))
                c['data']['sources'].append({'domain':str(i),'dataset':'fixture','split':'train','local_train':str(train),'local_validation':str(val),'text_column':'text'})
            tok,corpus,metadata=prepare(c)
            dataset=DomainBlocks(corpus,metadata,'train',8,tok.token_to_id(EOS),tok.token_to_id(PAD))
            self.assertEqual(sum(int((dataset[i]['labels']!=-100).sum()) for i in range(len(dataset))),160)
            result=run(c,'cpu');self.assertEqual(result['tokens_seen'],160)
            state=torch.load(root/'out/last.pt',weights_only=True)
            self.assertEqual(state['tokens_seen'],160)
            routing=json.loads((root/'out/routing.json').read_text())
            loops=c['model'].get('num_loops',1)
            self.assertEqual(routing['num_loops'],loops)
            self.assertEqual(len(routing['selection_probability'][0]),loops*c['model']['num_layers'])
            self.assertEqual(len(routing['previous_loop_expert_overlap'][0]),loops-1)
            for depth in routing['selection_probability'][0]:
                self.assertAlmostEqual(sum(depth),c['model']['active_experts'],places=5)
            rows=[json.loads(row) for row in (root/'out/experiments/measurements.jsonl').read_text().splitlines()]
            self.assertEqual([r['step'] for r in rows if r['kind']=='training'],[1,2,3,4,5])
            probes=[r for r in rows if r['kind']=='probe']
            self.assertEqual([r['step'] for r in probes],[0,3,5])
            for domain in probes[-1]['domains']:
                self.assertAlmostEqual(sum(domain['selection_probability'][0]),2.)
            self.assertIn('ablation_delta_bpb',probes[-1])
            self.assertEqual(run(c,'cpu',resume=root/'out/last.pt')['tokens_seen'],160)

    def test_schedule(self):
        c=self.config()['optimizer']
        self.assertAlmostEqual(schedule(2,100,c),c['lr'])
        self.assertAlmostEqual(schedule(100,100,c),c['min_lr'])

if __name__=='__main__':unittest.main()
