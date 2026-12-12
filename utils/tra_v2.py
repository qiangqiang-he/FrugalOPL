"""Frozen-base TRA_v2 targets, without probability floors or token exceptions."""
from __future__ import annotations

import math

import torch

TRA_V2_KEYS = (
    "tra_v2_loss", "tra_v2_target_base_tv", "tra_v2_target_student_tv",
    "tra_v2_base_entropy", "tra_v2_target_entropy", "tra_v2_student_entropy",
    "tra_v2_support_mass", "tra_v2_direction_clip_fraction",
)


@torch.no_grad()
def teacher_student_forward_kl(student_logits, teacher_logits):
    """Exact full-vocabulary KL(Teacher || Student), in nats per token.

    This detached diagnostic uses the raw frozen privileged Teacher, never
    the moving TRA target or a renormalized top-k approximation.
    """
    if student_logits.shape != teacher_logits.shape:
        raise ValueError('Teacher and Student logits must have identical shapes.')
    dtype = torch.float64 if student_logits.dtype == torch.float64 else torch.float32
    log_teacher = teacher_logits.to(dtype).log_softmax(-1)
    log_student = student_logits.detach().to(dtype).log_softmax(-1)
    return (log_teacher.exp() * (log_teacher - log_student)).sum(-1)


def positive_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive finite number.")
    try:
        number = float(value)
    except OverflowError as error:
        raise ValueError(f"{name} must be a positive finite number.") from error
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a positive finite number.")
    return number


def ray_amplitude(step: int, *, gain: float = 20., tau: float = 100.) -> float:
    if type(step) is not int or step < 0:
        raise ValueError("TRA_v2 step must be a nonnegative integer.")
    return positive_number(gain, 'tra_v2_gain') * math.log1p(step / positive_number(tau, 'tra_v2_tau'))


def vocabulary_partition(logits, indices, valid):
    """Selected logits and S/OTHER log masses, without subtracting from one.

    The temporary chunks only compute the vocabulary reduction; the response
    is scored in full. No probability epsilon or numerical probability floor.
    """
    dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
    selected = logits.gather(-1, indices).to(dtype).masked_fill(~valid, -torch.inf)
    selected_norm = selected.logsumexp(-1)
    outside_norms, outside_flags = [], []
    for start in range(0, logits.shape[-1], 4096):
        chunk = logits[..., start:start + 4096].to(dtype)
        local = indices - start
        inside = valid & (local >= 0) & (local < chunk.shape[-1])
        counts = torch.zeros_like(chunk, dtype=torch.int32)
        counts.scatter_add_(-1, local.clamp(0, chunk.shape[-1] - 1), inside.to(torch.int32))
        keep = counts == 0
        any_out = keep.any(-1)
        scores = chunk.masked_fill(~keep, -torch.inf)
        safe = torch.where(any_out.unsqueeze(-1), scores, torch.zeros_like(scores))
        outside_norms.append(safe.logsumexp(-1).masked_fill(~any_out, -torch.inf))
        outside_flags.append(any_out)
    any_outside = torch.stack(outside_flags).any(0)
    stacked = torch.stack(outside_norms)
    safe_stacked = torch.where(any_outside.unsqueeze(0), stacked, torch.zeros_like(stacked))
    outside_norm = safe_stacked.logsumexp(0).masked_fill(~any_outside, -torch.inf)
    full_norm = torch.logaddexp(selected_norm, outside_norm)
    return selected, selected_norm - full_norm, outside_norm - full_norm


@torch.no_grad()
def prepare_reference(base_logits, teacher_logits, *, top_k: int):
    """Union support comes exclusively from the two frozen base forwards."""
    if base_logits.shape != teacher_logits.shape or type(top_k) is not int or top_k < 1:
        raise ValueError("TRA_v2 needs aligned base/Teacher logits and positive integer top_k.")
    k = min(top_k, base_logits.shape[-1])
    indices = torch.cat((base_logits.topk(k, dim=-1).indices,
                         teacher_logits.topk(k, dim=-1).indices), -1).sort(-1).values
    valid = torch.ones_like(indices, dtype=torch.bool)
    valid[..., 1:] = indices[..., 1:] != indices[..., :-1]
    reference_scores, log_mass, log_other = vocabulary_partition(base_logits.detach(), indices, valid)
    teacher_scores = teacher_logits.detach().gather(-1, indices).to(reference_scores.dtype).masked_fill(~valid, -torch.inf)
    return dict(indices=indices, valid=valid, reference_scores=reference_scores,
                teacher_scores=teacher_scores, reference_log_mass=log_mass,
                reference_log_other=log_other)


@torch.no_grad()
def target_distribution(reference_scores, teacher_scores, *, amplitude: float, clip: float = 4.):
    """u = softmax(log(p0) + a * clip(log(p0)-log(q), -C, C)).

    p0 and q normalize on the frozen union support, as in the research
    prototype. Work directly from logits in log space: exp/log round trips,
    probability clamping and low-probability exemptions are unnecessary.
    """
    clip = positive_number(clip, 'tra_v2_clip')
    if not math.isfinite(amplitude) or amplitude < 0:
        raise ValueError("TRA_v2 amplitude must be finite and nonnegative.")
    dtype = torch.float64 if reference_scores.dtype == torch.float64 else torch.float32
    log_p = reference_scores.detach().to(dtype).log_softmax(-1)
    log_q = teacher_scores.detach().to(dtype).log_softmax(-1)
    valid = torch.isfinite(log_p)
    contrast = log_p.masked_fill(~valid, 0) - log_q.masked_fill(~valid, 0)
    direction = contrast.clamp(-clip, clip)
    log_target = (log_p + amplitude * direction).log_softmax(-1)
    return log_target.exp(), log_target, log_p, direction, (contrast.abs() > clip) & valid


def token_values(student_logits, *, amplitude: float, clip: float, indices, valid,
                 reference_scores, teacher_scores, reference_log_mass, reference_log_other):
    selected, log_mass, log_other = vocabulary_partition(student_logits, indices, valid)
    log_student = selected.log_softmax(-1).masked_fill(~valid, 0)
    target, log_target, log_p, _, clipped = target_distribution(
        reference_scores, teacher_scores, amplitude=amplitude, clip=clip)
    log_target = log_target.masked_fill(~valid, 0)
    log_p = log_p.masked_fill(~valid, 0)
    mass = reference_log_mass.detach().exp()
    other = reference_log_other.detach().exp()
    loss = mass * (target * (log_target - log_student)).sum(-1)
    loss = loss + mass * (reference_log_mass.detach() - log_mass)
    has_other = other > 0
    loss = loss + other * (reference_log_other.detach().masked_fill(~has_other, 0)
                          - log_other.masked_fill(~has_other, 0))
    with torch.no_grad():
        base = log_p.exp().masked_fill(~valid, 0)
        current = log_student.detach().exp().masked_fill(~valid, 0)
        target_student_tv = .5 * ((mass.unsqueeze(-1) * target
                                  - log_mass.detach().exp().unsqueeze(-1) * current).abs().sum(-1)
                                 + (other - log_other.detach().exp()).abs())
        metrics = (
            mass * .5 * (target - base).abs().sum(-1), target_student_tv,
            -(base * log_p).sum(-1), -(target * log_target).sum(-1),
            -(current * log_student.detach()).sum(-1), mass,
            clipped.sum(-1).to(mass.dtype) / valid.sum(-1),
        )
    return dict(zip(TRA_V2_KEYS, (loss, *metrics), strict=True))
