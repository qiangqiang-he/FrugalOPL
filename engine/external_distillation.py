"""Response-aligned Forward KL from an independent frozen co-located Teacher."""
import math

import torch
from torch.utils.checkpoint import checkpoint

from utils.external_teacher import validate_teacher_messages
from utils.forward_kl import forward_kl_token_values


def external_forward_kl(learner, batch, *, teacher_messages, temperature=1.):
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('External Forward KL temperature must be positive and finite.')
    if not torch.is_grad_enabled():
        raise RuntimeError('External Forward KL requires Student gradients.')
    if not isinstance(teacher_messages, (list, tuple)) or len(teacher_messages) != 1:
        raise ValueError('External Forward KL scores exactly one rollout at a time.')
    validate_teacher_messages(teacher_messages[0])
    teacher = learner.external_teacher
    if teacher is None or teacher.model is None:
        raise RuntimeError('External Forward KL requires an initialized independent Teacher.')
    if any(p.requires_grad for p in teacher.model.parameters()) or teacher.model.training:
        raise RuntimeError('External Teacher must remain frozen and in eval mode.')
    if next(teacher.model.parameters()).device != learner.device:
        raise RuntimeError('External Teacher and Student must use the same Learner device.')
    student = learner._module()
    student_batch = learner._prepare_forward_batch(batch, prompts=None, prompt_ids=None)
    _prompt, teacher_ids = teacher.prompt_ids(teacher_messages[0])
    teacher_batch = learner._prepare_forward_batch(batch, prompts=None, prompt_ids=[teacher_ids])
    teacher_limit = getattr(teacher.model.config, 'max_position_embeddings', None)
    if teacher_limit is not None and teacher_batch['input_ids'].shape[1] > teacher_limit:
        raise ValueError('External Teacher sequence exceeds its model context limit.')
    length = student_batch['response_ids'].shape[1]
    student_start = student_batch['prompt_ids'].shape[1]-1
    teacher_start = teacher_batch['prompt_ids'].shape[1]-1
    prior_training = bool(student.training)
    teacher_head, student_head = learner._lm_head(teacher.model), learner._lm_head(student)
    with torch.no_grad():
        teacher_hidden = learner._forward_hidden(teacher.model, input_ids=teacher_batch['input_ids'],
            attention_mask=teacher_batch['attention_mask'], position_ids=teacher_batch['position_ids'])
        teacher_hidden = teacher_hidden[:, teacher_start:teacher_start+length].detach()
    keys = ('response_forward_kl', 'response_forward_kl_unclipped',
            'response_forward_kl_clipped_fraction', 'response_student_entropy_nats', 'response_teacher_entropy_nats')

    def score(student_hidden, frozen_hidden):
        student_logits = student_head(student_hidden)
        with torch.no_grad():
            teacher_logits = teacher_head(frozen_hidden)
        values = forward_kl_token_values(student_logits, teacher_logits,
                                        temperature=temperature, token_clip=None, top_k=learner.kl_top_k)
        return tuple(values[key] for key in keys)

    try:
        student.train()
        hidden = learner._forward_hidden(student, input_ids=student_batch['input_ids'],
            attention_mask=student_batch['attention_mask'], position_ids=student_batch['position_ids'])
        student_hidden = hidden[:, student_start:student_start+length]
        values = checkpoint(score, student_hidden, teacher_hidden, use_reentrant=False)
        return {key: value if i == 0 else value.detach() for i, (key, value) in enumerate(zip(keys, values, strict=True))}
    finally:
        student.train(prior_training)


def external_opts(learner, batch, *, teacher_messages, amplitude, clip, position_top_k=None):
    """Exactly the signed OPTS target with p0 from Student and q from Teacher."""
    from utils.tra_v2 import TRA_V2_KEYS, prepare_reference, token_values
    from utils.directional_position import POSITION_KEYS, prepare_position_reference, position_token_terms
    keys = TRA_V2_KEYS + (POSITION_KEYS if position_top_k is not None else ())
    if not learner.lora_enabled or learner.teacher_sync_interval != -1 or not torch.is_grad_enabled():
        raise ValueError('External OPTS requires LoRA gradients and frozen references.')
    if not isinstance(teacher_messages, (list, tuple)) or len(teacher_messages) != 1:
        raise ValueError('External OPTS scores one response-aligned rollout at a time.')
    messages = validate_teacher_messages(teacher_messages[0])
    if len(messages) != 1:
        raise ValueError('External OPTS requires a question-only Teacher without privileged context.')
    teacher = learner.external_teacher
    if teacher is None or teacher.model is None:
        raise RuntimeError('External OPTS requires an initialized independent Teacher.')
    if teacher.model.training or any(p.requires_grad for p in teacher.model.parameters()):
        raise RuntimeError('External OPTS Teacher must stay frozen and in eval mode.')
    if next(teacher.model.parameters()).device != learner.device:
        raise RuntimeError('External OPTS Teacher must use the Learner device.')
    student = learner._module()
    ordinary = learner._prepare_forward_batch(batch, prompts=None, prompt_ids=None)
    _, teacher_ids = teacher.prompt_ids(messages)
    prepared_q = learner._prepare_forward_batch(batch, prompts=None, prompt_ids=[teacher_ids])
    config_q = getattr(teacher.model.config, 'text_config', teacher.model.config)
    limit = getattr(config_q, 'max_position_embeddings', None)
    if limit is not None and prepared_q['input_ids'].shape[1] > limit:
        raise ValueError('External OPTS Teacher context exceeded.')
    length = ordinary['response_ids'].shape[1]
    chunk = learner.execution_cfg.get('tra_v2_head_token_chunk_size', length)
    if type(chunk) is not int or chunk < 1:
        raise ValueError('tra_v2_head_token_chunk_size must be positive.')
    student_head = learner._lm_head(student)
    teacher_head = learner._lm_head(teacher.model)
    excluded = getattr(teacher, 'excluded_token_ids', ())
    from utils.external_teacher import validate_excluded_token_ids
    expected_exclusions = validate_excluded_token_ids(learner.config.get('algorithm', {}).get('opts_excluded_token_ids', ()))
    if tuple(excluded) != expected_exclusions:
        raise ValueError('External OPTS Teacher and objective token exclusions must match.')
    kept_ids = None
    if excluded:
        vocabulary = student_head.out_features
        all_ids = torch.arange(vocabulary, device=learner.device)
        kept_ids = all_ids[~torch.isin(all_ids, torch.tensor(excluded, device=learner.device))]
        if kept_ids.numel() == 0:
            raise ValueError('External OPTS cannot exclude the entire vocabulary.')
    def output_logits(head, states):
        logits = head(states)
        return logits if kept_ids is None else logits.index_select(-1, kept_ids)
    prior = bool(student.training)
    def hidden(model, prepared):
        first = prepared['prompt_ids'].shape[1]-1
        return learner._forward_hidden(model, input_ids=prepared['input_ids'],
            attention_mask=prepared['attention_mask'], position_ids=prepared['position_ids'])[:, first:first+length]
    def score(current, initial, q):
        before = bool(student.training)
        try:
            student.eval()
            with learner._disable_lora(student), torch.no_grad():
                base_logits = output_logits(student_head, initial)
                teacher_logits = output_logits(teacher_head, q)
                fixed = prepare_reference(base_logits, teacher_logits, top_k=learner.kl_top_k)
                position = (prepare_position_reference(base_logits, teacher_logits, top_k=position_top_k)
                            if position_top_k is not None else None)
                del base_logits, teacher_logits
            student.train()
            logits = output_logits(student_head, current)
            values = token_values(logits, amplitude=amplitude, clip=clip, direction=-1, **fixed)
            if position is not None:
                values.update(position_token_terms(logits, **position))
            return tuple(values[key] for key in keys)
        finally:
            student.train(before)
    try:
        student.eval()
        with learner._disable_lora(student), torch.no_grad():
            initial = hidden(student, ordinary).detach()
        with torch.no_grad():
            q = hidden(teacher.model, prepared_q).detach()
        student.train()
        current = hidden(student, ordinary)
        chunks = [checkpoint(score, current[:, start:start+chunk], initial[:, start:start+chunk],
                             q[:, start:start+chunk], use_reentrant=False)
                  for start in range(0, length, chunk)]
        values = [torch.cat([part[index] for part in chunks], dim=1) for index in range(len(keys))]
        return {key: value if index == 0 else value.detach()
                for index, (key, value) in enumerate(zip(keys, values, strict=True))}
    finally:
        student.train(prior)
