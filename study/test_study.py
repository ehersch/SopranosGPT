"""Focused correctness checks: python -m unittest study.test_study."""
from collections import Counter
import math
import unittest

import numpy as np
import torch
from torch import nn

from model.model import SopranosGPT
from study.data import evaluate, windows
from study.metrics import parameter_counts, training_flops
from tokenizer.tokenizer import train, merge, encode, decode, pre_tokenizer


class StudyTests(unittest.TestCase):
    def test_incremental_bpe_matches_naive_weighted_counts(self):
        chunks = pre_tokenizer('hello hello hello! café café world. ababab aaa aaaa')
        actual_vocab, actual_merges = train(chunks, 280)
        sequences = [list(chunk.encode()) for chunk in chunks]
        expected_vocab = {i: bytes([i]) for i in range(256)}
        expected_merges = {}
        for new_id in range(256, 280):
            counts = Counter()
            for ids in sequences:
                counts.update(zip(ids, ids[1:]))
            if not counts:
                break
            pair = min(counts, key=lambda pair: (-counts[pair], pair))
            sequences = [merge(ids, pair, new_id) for ids in sequences]
            expected_merges[pair] = new_id
            expected_vocab[new_id] = expected_vocab[pair[0]] + expected_vocab[pair[1]]
        self.assertEqual(actual_merges, expected_merges)
        self.assertEqual(actual_vocab, expected_vocab)
        self.assertEqual(decode(encode(chunks, actual_merges), actual_vocab), ''.join(chunks))

    def test_bpb_counts_every_target_byte_and_partial_window(self):
        class Uniform(nn.Module):
            def forward(self, x):
                return torch.zeros((*x.shape, 4))
        ids = np.array([0, 1, 2, 3, 0, 1, 2], dtype=np.uint16)
        vocab = {0:b'a', 1:b'bc', 2:'é'.encode(), 3:b'def'}
        for batch_size in [1, 2, 4]:
            result = evaluate(Uniform(), ids, vocab, 3, batch_size, 'cpu')
            byte_count = sum(len(vocab[int(i)]) for i in ids)
            self.assertEqual(result['tokens'], len(ids))
            self.assertEqual(result['bytes'], byte_count)
            self.assertAlmostEqual(result['bpb'], len(ids)*2/byte_count, places=6)
        x, y = windows(ids, [0, 3], 3, 'cpu')
        self.assertEqual(x.tolist(), [[10,0,1], [2,3,0]])
        self.assertEqual(y.tolist(), [[0,1,2], [3,0,1]])

    def test_counts_and_flops(self):
        run = dict(vocab_size=2048, num_layers=6, d=64, num_heads=4, mlp_dim=256)
        model = SopranosGPT(**run, context_len=256, seq_len=256)
        self.assertEqual(parameter_counts(model)['total'], 448704)
        self.assertEqual(training_flops(run,256,4), 3825205248)
        self.assertEqual(training_flops(run,256,8), 2*training_flops(run,256,4))
        self.assertIs(model.lm_head.weight, model.embedding.embedding_layer.weight)

    def test_explicit_mlp_dimension(self):
        model = SopranosGPT(512,16,1,20,5,16,mlp_dim=53)
        self.assertEqual(model.layers[0].mlp[0].out_features,53)
        self.assertEqual(model(torch.zeros((1,8),dtype=torch.long)).shape,(1,8,512))


if __name__ == '__main__':
    unittest.main()
