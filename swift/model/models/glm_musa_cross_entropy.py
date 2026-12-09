# Copyright (c) ModelScope Contributors. All rights reserved.
import torch
import torch.nn.functional as F

_CHUNK_ROWS = 256


class _ChunkedCrossEntropySum(torch.autograd.Function):

    @staticmethod
    def forward(ctx, logits, targets, ignore_index):
        ctx.save_for_backward(logits, targets)
        ctx.ignore_index = ignore_index
        losses = torch.empty_like(targets, dtype=torch.float32)
        for start in range(0, targets.numel(), _CHUNK_ROWS):
            rows = slice(start, start + _CHUNK_ROWS)
            losses[rows] = F.cross_entropy(
                logits[rows].float(), targets[rows], ignore_index=ignore_index, reduction='none')
        return losses.sum()

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, upstream):
        logits, targets = ctx.saved_tensors
        dlogits = torch.empty_like(logits)
        for start in range(0, targets.numel(), _CHUNK_ROWS):
            rows = slice(start, start + _CHUNK_ROWS)
            with torch.enable_grad():
                values = logits[rows].detach().float().requires_grad_()
                loss = F.cross_entropy(values, targets[rows], ignore_index=ctx.ignore_index, reduction='sum')
                delta, = torch.autograd.grad(loss, values, grad_outputs=upstream)
            dlogits[rows].copy_(delta)
            del values, loss, delta
        return dlogits, None, None


def glm_chunked_causal_lm_loss(logits,
                               labels,
                               vocab_size,
                               num_items_in_batch=None,
                               ignore_index=-100,
                               shift_labels=None,
                               **kwargs):
    if shift_labels is None:
        shift_labels = F.pad(labels, (0, 1), value=ignore_index)[..., 1:]
    targets = shift_labels.reshape(-1).to(logits.device)
    total = _ChunkedCrossEntropySum.apply(logits.reshape(-1, vocab_size), targets, ignore_index)
    count = (targets != ignore_index).sum() if num_items_in_batch is None else num_items_in_batch
    if isinstance(count, torch.Tensor):
        count = count.to(logits.device)
    return total / count
