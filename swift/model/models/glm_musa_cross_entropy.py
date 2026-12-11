# Copyright (c) ModelScope Contributors. All rights reserved.
import torch
import torch.nn.functional as F
from functools import wraps
from transformers.modeling_outputs import CausalLMOutputWithPast

from ..patcher import get_original_forward, patch_module_forward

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


class _ChunkedLinearCrossEntropy(torch.autograd.Function):
    """Compute LM-head gradients while each chunk of vocabulary logits is resident."""

    @staticmethod
    def forward(ctx, hidden, weight, targets, chunk_size):
        flat = hidden.reshape(-1, hidden.size(-1))
        labels = targets.reshape(-1)
        count = labels.ne(-100).sum().float()
        scale = count.clamp_min(1).reciprocal()
        total = count.new_zeros(())
        predictions = torch.empty_like(labels)
        grad_hidden = torch.empty_like(flat)
        grad_weight = torch.empty_like(weight) if labels.numel() else torch.zeros_like(weight)
        ce = torch.ops.aten._fused_cross_entropy_loss_2d_forward.default
        ce_backward = torch.ops.aten._fused_cross_entropy_loss_2d_backward.default
        for start in range(0, labels.numel(), chunk_size):
            rows = slice(start, start + chunk_size)
            inputs, target = flat[rows], labels[rows]
            logits = F.linear(inputs, weight)
            torch.argmax(logits, dim=-1, out=predictions[rows])
            scores = logits.float()
            del logits
            # muDNN reduction=2 sums the valid rows. Normalize over the whole local batch.
            total.add_(ce(scores, target, None, 2, -100, 0.))
            delta = ce_backward(scale, scores, target, None, 2, -100, 0.).to(weight.dtype)
            del scores
            torch.mm(delta, weight, out=grad_hidden[rows])
            if start == 0:
                torch.mm(delta.T, inputs, out=grad_weight)
            else:
                grad_weight.addmm_(delta.T, inputs)
            del delta
        predictions = predictions.reshape_as(targets)
        ctx.mark_non_differentiable(predictions)
        ctx.save_for_backward(grad_hidden.reshape_as(hidden), grad_weight)
        return total / count, predictions

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, upstream, unused):
        grad_hidden, grad_weight = ctx.saved_tensors
        if upstream.item() != 1:
            grad_hidden = grad_hidden * upstream
            grad_weight = grad_weight * upstream
        return grad_hidden, grad_weight, None, None


def register_chunked_linear_ce(model, chunk_size):
    head = model.lm_head
    if type(head) is not torch.nn.Linear or head.bias is not None or head.weight.dtype != torch.bfloat16:
        return
    original_forward = get_original_forward(model)
    original_head = get_original_forward(head)

    def head_forward(self, hidden, targets=None):
        if targets is None:
            return original_head(hidden)
        return _ChunkedLinearCrossEntropy.apply(hidden, self.weight, targets, chunk_size)

    @wraps(type(model).forward)
    def forward(self, *args, **kwargs):
        if not kwargs.pop('return_token_predictions', False):
            return original_forward(*args, **kwargs)
        labels = kwargs.pop('labels')
        keep = kwargs.pop('logits_to_keep', 0)
        outputs = self.model(*args, **kwargs)
        positions = slice(-keep, None) if isinstance(keep, int) else keep
        hidden = outputs.last_hidden_state[:, positions, :]
        targets = F.pad(labels, (0, 1), value=-100)[..., 1:]
        # Enter the head as a module so ZeRO-3 gathers its weight before the first chunk.
        loss, predictions = self.lm_head(hidden, targets)
        result = CausalLMOutputWithPast(
            loss=loss,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions)
        result['token_predictions'] = predictions
        return result

    patch_module_forward(head, head_forward)
    patch_module_forward(model, forward)
    model._musa_linear_ce_chunk_size = chunk_size
