"""Multi-document diagnostics and exact continuation on a small offline corpus."""
import ast
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from moe_model.data import prepare, DomainBlocks, EOS, PAD
from moe_model.train import run


class RoutingStudyTest(unittest.TestCase):
    def fixture(self, root):
        c=json.loads(Path('configs/expertogenesis_routing_1b.json').read_text())
        c['model'].update(d=16,num_heads=2,num_layers=1,num_loops=2,num_experts=4,
                          active_experts=2,mlp_dim=128,vocab_size=300,context_len=8)
        c['data'].update(root=str(root/'data'),tokenizer_bytes_per_domain=10000,
                         validation_tokens_per_domain=32,validation_documents_per_domain=8)
        c['training'].update(token_budget=160,batch_size=2,accumulation_steps=2,
                             threads=1,eval_interval=2,save_interval=2)
        c['experiments'].update(probe_documents_per_domain=2,probe_tokens=8,probe_interval=2)
        c['wandb']['enabled']=False;c['output_dir']=str(root/'chunked')
        c['data']['sources']=[]
        for domain in range(2):
            train=root/f'train{domain}.jsonl';val=root/f'val{domain}.jsonl'
            train.write_text('\n'.join(json.dumps({'text':f'Training domain {domain} document {i}: Alice plays in the green garden. {i*i}'}) for i in range(60)))
            val.write_text('\n'.join(json.dumps({'text':f'Held out domain {domain} document {i}: A curious rabbit explores the beautiful forest and meets many friends.'}) for i in range(8)))
            c['data']['sources'].append(dict(domain=str(domain),dataset='fixture',split='train',
                text_column='text',local_train=str(train),local_validation=str(val)))
        return c

    def test_multidocument_probes_and_chunk_resume_match(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);c=self.fixture(root)
            prepare(c)
            partial=run(c,'cpu',max_runtime_seconds=1e-9)
            self.assertFalse(partial['complete']);self.assertEqual(partial['steps'],1)
            result=run(c,'cpu',resume=root/'chunked/last.pt')
            self.assertTrue(result['complete']);self.assertEqual(result['tokens_seen'],160)
            protocol=json.loads((root/'chunked/experiments/protocol.json').read_text())
            self.assertEqual(protocol['probe_tokens'],[16,16])
            self.assertTrue(all(len(set(ids))==2 for ids in protocol['document_sha256']))
            rows=[json.loads(line) for line in (root/'chunked/experiments/measurements.jsonl').read_text().splitlines()]
            final=[r for r in rows if r['kind']=='probe'][-1]
            self.assertEqual(len(final['ablation_delta_bpb'][0][0]),2)
            for domain in final['domains']:
                for selections in domain['selection_probability']:
                    self.assertAlmostEqual(sum(selections),2.,places=5)
            split=torch.load(root/'chunked/last.pt',weights_only=True)
            c['output_dir']=str(root/'uninterrupted')
            run(c,'cpu')
            full=torch.load(root/'uninterrupted/last.pt',weights_only=True)
            for key in full['model']:
                torch.testing.assert_close(split['model'][key],full['model'][key],rtol=0,atol=0)
            self.assertEqual(split['step'],full['step'])

    def test_cloud_study_config_and_budget_validation(self):
        tree=ast.parse(Path('cloud/moe_pretrain.py').read_text())
        function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='configuration')
        namespace={'json':json,'Path':Path}
        exec(compile(ast.Module(body=[function],type_ignores=[]),'configuration','exec'),namespace)
        original=Path.read_text
        with patch.object(Path,'read_text',lambda path,*a,**kw: original(Path('configs')/path.name,*a,**kw)):
            c=namespace['configuration']('test',routing_study=True)
            self.assertEqual(c['training']['token_budget'],1000000000)
            self.assertEqual(c['experiments']['probe_documents_per_domain'],8)
            self.assertEqual(c['model']['num_loops'],3)
            self.assertIn('routing-data-v2',c['data']['root'])
            small=namespace['configuration']('test',routing_study=True,token_budget=50000000)
            self.assertEqual(small['training']['token_budget'],50000000)
            self.assertEqual(small['training']['save_interval'],100)
            self.assertEqual(small['training']['max_runtime_seconds'],4500)
            self.assertEqual(small['data']['root'],'/artifacts/expertogenesis/data-v1')
            self.assertEqual(small['experiments']['probe_documents_per_domain'],8)
            self.assertEqual(namespace['configuration']('test')['training']['token_budget'],10000000)
            with self.assertRaises(ValueError):namespace['configuration']('test',token_budget=7)


if __name__=='__main__':unittest.main()
