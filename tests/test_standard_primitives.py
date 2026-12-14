import copy
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from config import build_model, load_weights
from model.attention import Attention as DenseAttention
from moe_model.attention import Attention as MoEAttention


def manual_attention(module, x):
    batch, length, _ = x.shape
    def project(layer):
        return layer(x).reshape(batch, length, module.num_heads, module.head_dim).transpose(1, 2)
    q, k, v = project(module.Q), project(module.K), project(module.V)
    scores = q @ k.transpose(-2, -1) / module.head_dim**.5
    mask = torch.ones(length, length, dtype=torch.bool, device=x.device).triu(1)
    weights = torch.softmax(scores.masked_fill(mask, float('-inf')), dim=-1)
    out = (weights @ v).transpose(1, 2).reshape(batch, length, -1)
    return module.out(out)


def tiny_config(experts=1):
    return {'model':dict(vocab_size=256,context_len=8,num_layers=2,d=8,num_heads=2,
                         mlp_dim=32,dropout=0.,num_experts=experts,active_experts=min(2,experts))}


class StandardPrimitiveTests(unittest.TestCase):
    def test_rmsnorm_matches_legacy_formula_and_gradients(self):
        torch.manual_seed(42)
        norm = torch.nn.RMSNorm(8, eps=1e-6).double()
        with torch.no_grad(): norm.weight.copy_(torch.randn(8, dtype=torch.float64))
        x = torch.randn(2,4,8,dtype=torch.float64,requires_grad=True)
        reference_x = x.detach().clone().requires_grad_()
        reference_weight = norm.weight.detach().clone().requires_grad_()
        output = norm(x)
        expected = reference_x / torch.sqrt(1e-6 + reference_x.square().mean(-1,keepdim=True)) * reference_weight
        torch.testing.assert_close(output, expected, rtol=1e-10, atol=1e-10)
        output.square().sum().backward(); expected.square().sum().backward()
        torch.testing.assert_close(x.grad, reference_x.grad, rtol=1e-9, atol=1e-9)
        torch.testing.assert_close(norm.weight.grad, reference_weight.grad, rtol=1e-9, atol=1e-9)

    def test_sdpa_matches_manual_attention_and_gradients(self):
        for cls in (DenseAttention,MoEAttention):
            with self.subTest(model=cls.__module__):
                torch.manual_seed(42)
                module = cls(8,2,6,dropout=0).double()
                reference = copy.deepcopy(module)
                x = torch.randn(2,6,8,dtype=torch.float64,requires_grad=True)
                reference_x = x.detach().clone().requires_grad_()
                output, expected = module(x), manual_attention(reference, reference_x)
                torch.testing.assert_close(output,expected,rtol=1e-10,atol=1e-10)
                output.square().sum().backward();expected.square().sum().backward()
                torch.testing.assert_close(x.grad,reference_x.grad,rtol=1e-9,atol=1e-9)
                for parameter,wanted in zip(module.parameters(),reference.parameters()):
                    torch.testing.assert_close(parameter.grad,wanted.grad,rtol=1e-9,atol=1e-9)

    def test_causality_and_dropout_mode(self):
        for cls in (DenseAttention,MoEAttention):
            module=cls(8,2,6,dropout=.4).eval()
            x=torch.randn(2,6,8)
            changed=x.clone();changed[:,3:]+=100
            torch.testing.assert_close(module(x)[:,:3],module(changed)[:,:3])
            torch.testing.assert_close(module(x),module(x),rtol=0,atol=0)
            original=F.scaled_dot_product_attention
            with patch(f'{cls.__module__}.F.scaled_dot_product_attention',wraps=original) as sdpa:
                module(x)
                self.assertEqual(sdpa.call_args.kwargs['dropout_p'],0.)
                self.assertTrue(sdpa.call_args.kwargs['is_causal'])
                module.train();module(x)
                self.assertEqual(sdpa.call_args.kwargs['dropout_p'],.4)

    def test_legacy_gamma_checkpoint_migration_dense_and_moe(self):
        for experts in (1,4):
            model=build_model(tiny_config(experts),'cpu')
            norm_names={name for name,module in model.named_modules() if isinstance(module,torch.nn.RMSNorm)}
            self.assertTrue(norm_names)
            state={}
            for name,value in model.state_dict().items():
                parent,_,leaf=name.rpartition('.')
                state[parent+'.gamma' if parent in norm_names and leaf=='weight' else name]=value
            with tempfile.TemporaryDirectory() as temp:
                for wrapped in (False,True):
                    path=Path(temp)/'legacy.pt'
                    payload={'model':state,'architecture':tiny_config(experts)['model']} if wrapped else state
                    torch.save(payload,path)
                    restored=build_model(tiny_config(experts),'cpu')
                    load_weights(restored,path,'cpu')
                    for actual,wanted in zip(restored.parameters(),model.parameters()):
                        torch.testing.assert_close(actual,wanted,rtol=0,atol=0)
                    x=torch.randint(256,(2,6))
                    restored(x).mean().backward()
                    self.assertTrue(all(torch.isfinite(p.grad).all() for p in restored.parameters() if p.grad is not None))

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),'BF16 CUDA GPU required')
    def test_bf16_model_backward(self):
        for experts in (1,4):
            model=build_model(tiny_config(experts),'cuda')
            with torch.autocast('cuda',dtype=torch.bfloat16):
                logits=model(torch.randint(256,(2,8),device='cuda'))
                loss=F.cross_entropy(logits.reshape(-1,256),torch.randint(256,(16,),device='cuda'))
            self.assertEqual(logits.dtype,torch.bfloat16)
            loss.backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))


if __name__ == '__main__':unittest.main()
