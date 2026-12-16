# Copyright (c) ModelScope Contributors. All rights reserved.
import os
import torch
import unittest
from transformers.utils import is_torch_musa_available
from unittest.mock import Mock, patch

from swift.callbacks.musa_attn_offload import _active, _AttentionCache, _checkpoint


class TestAttentionOffload(unittest.TestCase):

    def test_invalid_options_raise(self):
        for name, value in [('LAYERS', '0'), ('LAYERS', '3'), ('LAYERS', 'auto'), ('D2H_DEPTH', '0'),
                            ('PREFETCH', '-1'), ('PREFETCH', '3'), ('BUDGET_GIB', '0'), ('BUDGET_GIB', 'nan')]:
            option = f'MUSA_ATTN_OFFLOAD_{name}'
            with self.subTest(option=option, value=value), patch.dict(os.environ, {option: value}, clear=True):
                with self.assertRaisesRegex(ValueError, option):
                    _AttentionCache(2)

    def test_missing_mate_call_raises_and_resets_context(self):
        with self.assertRaisesRegex(RuntimeError, 'layer 3 did not call MATE'):
            _checkpoint(None, 3, lambda run: run(), lambda: None)
        self.assertIsNone(_active.get())

    def test_expert_copy_timing(self):
        stream = Mock(device=torch.device('cpu'))
        with patch.object(torch, 'musa', create=True) as musa, patch.dict(os.environ, clear=True):
            musa.current_stream.return_value = stream
            cache = _AttentionCache(3)
            cache._copy = Mock()
            cache._slot = Mock()
            x = torch.zeros(4, dtype=torch.bfloat16)
            cache.store(0, object(), x, x.float())
            self.assertEqual(cache._copy.call_count, 1)

            def attention():
                _active.get()(lambda **kw: (x, x.float()), q=x, k=x, v=x)

            experts = torch.nn.Identity()
            cache.defer_to_experts(1, experts)

            def layer():
                attention()
                self.assertEqual(cache._copy.call_count, 1)
                experts(x)

            _checkpoint(cache, 1, lambda run: run(), layer)
            self.assertEqual(cache._copy.call_count, 2)
            experts(x)
            self.assertEqual(cache._copy.call_count, 2)

            cache.defer_to_experts(2, torch.nn.Identity())
            with self.assertRaisesRegex(RuntimeError, 'missed the expert pre-hook'):
                _checkpoint(cache, 2, lambda run: run(), attention)

    @unittest.skipUnless(is_torch_musa_available(), 'requires a MUSA device')
    def test_replay_and_errors(self):
        for depth in ['0', '2']:
            with self.subTest(prefetch=depth), patch.dict(
                    os.environ,
                    MUSA_ATTN_OFFLOAD_LAYERS='2',
                    MUSA_ATTN_OFFLOAD_PREFETCH=depth,
                    MUSA_ATTN_OFFLOAD_D2H_DEPTH='1',
                    MUSA_ATTN_OFFLOAD_BUDGET_GIB='1'):
                cache = _AttentionCache(3)
                self.assertEqual(cache.layers, 2)
                for size in (16, 7):
                    keys = [object(), object()]
                    for i, key in enumerate(keys):
                        output = torch.full((size, 4), i + 1, dtype=torch.bfloat16, device='musa')
                        cache.store(i, key, output, output[:, 0].float().contiguous())
                    with self.assertRaisesRegex(RuntimeError, 'cache miss'):
                        cache.load(1, object())
                    with self.assertRaisesRegex(RuntimeError, 'out-of-order'):
                        cache.load(0, keys[0])
                    for i in (1, 0):
                        out, lse = cache.load(i, keys[i])
                        self.assertEqual(out.shape, (size, 4))
                        self.assertTrue((out == i + 1).all().item())
                        self.assertTrue((lse == i + 1).all().item())
                self.assertEqual(cache.completed, 2)
                self.assertFalse(cache.incoming or cache.outgoing or cache.pending)
                cache.budget = 1
                with self.assertRaisesRegex(RuntimeError, 'MUSA_ATTN_OFFLOAD_BUDGET_GIB'):
                    cache.store(0, object(), out[:1], lse[:1])
