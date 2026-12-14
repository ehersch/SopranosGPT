import io
import unittest
from unittest.mock import patch

import torch

from optim.adamw import AdamW


class AdamWTests(unittest.TestCase):
    def test_warmup_and_cosine_endpoints(self):
        parameter = torch.nn.Parameter(torch.ones(1))
        optimizer = AdamW([parameter], peak_lr=3e-4, cosine=0., warmup=.02, total_steps=100)
        rates = []
        for _ in range(100):
            parameter.grad = torch.ones_like(parameter)
            optimizer.step()
            rates.append(optimizer.alpha)
        self.assertAlmostEqual(rates[0], 1.5e-4)
        self.assertAlmostEqual(rates[1], 3e-4)
        self.assertAlmostEqual(rates[50], 1.5e-4)
        self.assertAlmostEqual(rates[-1], 0.)
        self.assertTrue(all(a >= b for a, b in zip(rates[1:], rates[2:])))

    def test_global_clipping_once_across_all_parameters(self):
        first = torch.nn.Parameter(torch.ones(1))
        second = torch.nn.Parameter(torch.ones(1))
        first.grad, second.grad = torch.tensor([3.]), torch.tensor([4.])
        optimizer = AdamW([first, second], grad_clip=1.)
        with patch('optim.adamw.torch.nn.utils.clip_grad_norm_', wraps=torch.nn.utils.clip_grad_norm_) as clip:
            optimizer.step()
        self.assertEqual(clip.call_count, 1)
        self.assertAlmostEqual(first.grad.item(), .6, places=6)
        self.assertAlmostEqual(second.grad.item(), .8, places=6)
        self.assertAlmostEqual(optimizer.m[0].item(), .06, places=6)
        self.assertAlmostEqual(optimizer.m[1].item(), .08, places=6)

    def test_checkpoint_restores_schedule_and_moments(self):
        first = torch.nn.Parameter(torch.ones(2))
        optimizer = AdamW([first], peak_lr=.001, warmup=.02, cosine=0., total_steps=100, grad_clip=1.)
        for _ in range(3):
            first.grad = torch.tensor([3.,4.])
            optimizer.step()
        buffer = io.BytesIO()
        torch.save(optimizer.state_dict(), buffer)
        buffer.seek(0)
        second = torch.nn.Parameter(first.detach().clone())
        restored = AdamW([second])
        restored.load_state_dict(torch.load(buffer, weights_only=True))
        first.grad = torch.tensor([2.,1.])
        second.grad = first.grad.clone()
        optimizer.step()
        restored.step()
        self.assertEqual(restored.alpha, optimizer.alpha)
        self.assertTrue(torch.equal(first, second))

    def test_legacy_alpha(self):
        optimizer = AdamW([torch.nn.Parameter(torch.ones(1))], alpha=1e-4)
        self.assertEqual(optimizer.lr_max, 1e-4)


if __name__ == '__main__':
    unittest.main()
