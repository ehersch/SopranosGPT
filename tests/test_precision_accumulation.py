import copy
import unittest
from unittest.mock import patch

import torch

from optim.adamw import AdamW
from training.pretrain import accumulation_groups, select_precision, train_update


class AccumulationTests(unittest.TestCase):
    def test_matches_full_batch_with_uneven_microbatches(self):
        torch.manual_seed(42)
        model = torch.nn.Sequential(torch.nn.Embedding(16, 8), torch.nn.Linear(8, 16))
        reference = copy.deepcopy(model)
        optimizer = AdamW(model.parameters(), grad_clip=1.)
        reference_optimizer = AdamW(reference.parameters(), grad_clip=1.)
        x, y = torch.randint(16, (3, 5)), torch.randint(16, (3, 5))
        loss, tokens = train_update(model, optimizer, [(x[:2], y[:2]), (x[2:], y[2:])], 'cpu', 'fp32')
        expected, _ = train_update(reference, reference_optimizer, [(x, y)], 'cpu', 'fp32')
        self.assertEqual(tokens, 15)
        self.assertEqual(optimizer.t, 1)
        self.assertAlmostEqual(loss, expected, places=6)
        for actual, wanted in zip(model.parameters(), reference.parameters()):
            torch.testing.assert_close(actual, wanted, atol=1e-6, rtol=1e-6)
        for actual, wanted in zip(optimizer.m, reference_optimizer.m):
            torch.testing.assert_close(actual, wanted, atol=1e-7, rtol=1e-6)

    def test_final_partial_accumulation_group_is_kept(self):
        self.assertEqual(list(accumulation_groups(iter(range(5)), 4)), [[0, 1, 2, 3], [4]])

    def test_precision_selection(self):
        self.assertEqual(select_precision('auto', torch.device('cpu')), 'fp32')
        with self.assertRaisesRegex(ValueError, 'supported CUDA'):
            select_precision('bf16', torch.device('cpu'))
        with patch('torch.cuda.is_bf16_supported', return_value=True):
            self.assertEqual(select_precision('auto', torch.device('cuda')), 'bf16')
        with patch('torch.cuda.is_bf16_supported', return_value=False):
            self.assertEqual(select_precision('auto', torch.device('cuda')), 'fp32')
        with self.assertRaises(ValueError):
            select_precision('fp16', torch.device('cpu'))

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), 'BF16 CUDA GPU required')
    def test_cuda_bf16_uses_fp32_weights_and_moments(self):
        model = torch.nn.Sequential(torch.nn.Embedding(16, 8), torch.nn.Linear(8, 16)).cuda()
        optimizer = AdamW(model.parameters(), grad_clip=1.)
        dtypes = []
        handle = model[1].register_forward_hook(lambda module, inputs, output: dtypes.append(output.dtype))
        x, y = torch.randint(16, (2, 5), device='cuda'), torch.randint(16, (2, 5), device='cuda')
        train_update(model, optimizer, [(x, y)], torch.device('cuda'), 'bf16')
        handle.remove()
        self.assertEqual(dtypes, [torch.bfloat16])
        self.assertTrue(all(p.dtype == torch.float32 for p in model.parameters()))
        self.assertTrue(all(v.dtype == torch.float32 for v in optimizer.m + optimizer.v))


if __name__ == '__main__':
    unittest.main()
