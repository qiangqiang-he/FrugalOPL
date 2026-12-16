"""No-grad directional coordinates on a frozen, conditioned Top-K union."""
from __future__ import annotations

import torch

POSITION_KEYS = ('opts_position_numerator', 'opts_position_denominator', 'opts_position_support_size')


@torch.no_grad()
def prepare_position_reference(base_logits, teacher_logits, *, top_k):
    if base_logits.shape != teacher_logits.shape or type(top_k) is not int or top_k < 1:
        raise ValueError('Directional position needs aligned logits and a positive integer Top-K.')
    k = min(top_k, base_logits.shape[-1])
    indices = torch.cat((base_logits.topk(k, dim=-1).indices,
                         teacher_logits.topk(k, dim=-1).indices), dim=-1).sort(-1).values
    valid = torch.ones_like(indices, dtype=torch.bool)
    valid[..., 1:] = indices[..., 1:] != indices[..., :-1]
    dtype = torch.float64 if base_logits.dtype == torch.float64 else torch.float32
    def selected(logits):
        return logits.gather(-1, indices).to(dtype).masked_fill(~valid, -torch.inf).log_softmax(-1)
    return dict(indices=indices, valid=valid, log_base=selected(base_logits), log_teacher=selected(teacher_logits))


@torch.no_grad()
def position_token_terms(student_logits, *, indices, valid, log_base, log_teacher):
    current = student_logits.detach().gather(-1, indices).to(log_base.dtype)
    log_current = current.masked_fill(~valid, -torch.inf).log_softmax(-1)
    delta = (log_teacher.exp() - log_base.exp()).masked_fill(~valid, 0)
    # Clear duplicate slots first: zero times (-inf - -inf) is NaN.
    numerator = (delta * (log_current - log_base).masked_fill(~valid, 0)).sum(-1)
    denominator = (delta * (log_teacher - log_base).masked_fill(~valid, 0)).sum(-1)
    return dict(zip(POSITION_KEYS, (numerator, denominator, valid.sum(-1).to(log_base.dtype)), strict=True))


@torch.no_grad()
def position_metric_means(values, mask):
    count = mask.sum().clamp_min(1)
    # Python doubles survive Learner's scalar conversion. Only these tiny reductions use FP64.
    return {key: (values[key].masked_fill(~mask, 0).sum(dtype=torch.float64) / count).item()
            for key in POSITION_KEYS}
