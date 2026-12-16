"""Recurrent-depth semantics, gradients, checkpoint metadata and routing integration."""
import copy
import json
from pathlib import Path
import unittest

import torch
from moe_model.train import build_model
import test_expertogenesis


class LoopedMoETest(unittest.TestCase):
    def settings(self):
        return dict(vocab_size=300, context_len=8, num_layers=2, d=16,
                    num_heads=2, mlp_dim=128, num_experts=4, active_experts=2,
                    dropout=0., num_loops=3)

    def test_matches_explicit_unrolling_and_gradients(self):
        torch.manual_seed(7)
        model=build_model(self.settings())
        reference=copy.deepcopy(model)
        x=torch.randint(300,(2,8))
        hidden=reference.embedding(x)
        for _ in range(3):
            for layer in reference.layers:
                hidden=layer(hidden)
        expected=reference.lm_head(reference.final_norm(hidden))
        actual=model(x)
        torch.testing.assert_close(actual,expected)
        actual.square().mean().backward();expected.square().mean().backward()
        for p,q in zip(model.parameters(),reference.parameters()):
            torch.testing.assert_close(p.grad,q.grad)
        routed=model(x,return_router=True)
        torch.testing.assert_close(routed.logits,actual)
        self.assertEqual(len(routed.selections),6)
        changed=x.clone();changed[:,4:]=0
        torch.testing.assert_close(actual[:,:4],model(changed)[:,:4])
        self.assertTrue(torch.isfinite(routed.balance_loss))
        self.assertTrue(torch.isfinite(routed.z_loss))

    def test_shared_parameter_count_and_default_compatibility(self):
        settings=self.settings();looped=build_model(settings)
        settings.pop('num_loops');baseline=build_model(settings)
        self.assertEqual(looped.parameter_counts(),baseline.parameter_counts())
        self.assertEqual(looped.effective_depth,6)
        baseline.load_state_dict(looped.state_dict())
        one=build_model(dict(settings,num_loops=1))
        one.load_state_dict(baseline.state_dict())
        x=torch.randint(300,(1,8))
        torch.testing.assert_close(one(x),baseline(x))
        for invalid in (0,-1,True,1.5):
            with self.assertRaises(ValueError):build_model(dict(settings,num_loops=invalid))


class LoopedTrainingTest(test_expertogenesis.MoETest):
    def config(self):
        c=super().config();c['model']['num_loops']=3
        return c


if __name__=='__main__':unittest.main()
