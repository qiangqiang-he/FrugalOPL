"""OPTS: a logarithmically advancing target toward and beyond frozen Teacher."""
from dataclasses import replace
from collections.abc import Mapping
import math

import torch

from utils.algorithm_runtime import apply_generation_chat_template, controller_questions_and_answers
from utils.prompts import render_prompt_from_record
from utils.tensor_signals import masked_token_mean
from utils.external_teacher import validate_excluded_token_ids
from utils.directional_position import POSITION_KEYS, position_metric_means
from utils.tra_v2 import positive_number

from .algorithm_base import ObjectiveResult
from .plugin_registry import register_plugin_class
from .kl_opsd_plugin import KLOPSDPlugin
from .opts_match_answer import ENCOURAGE_PROMPT, MATCH_ANSWER_PROMPT, matched_prompts
from .tra_v2_plugin import TRAV2Plugin


MINIMAL_THINKING_PREFILL = (
    "Okay, I'll keep my thinking to a minimum while ensuring the answer is correct. "
    "I'll focus on the most direct approach, work through only the essential reasoning steps, "
    "and avoid unnecessary exploration, repeated verification, and redundant calculations.\n\n"
)


def _opts_metrics(metrics):
    return {key.replace('tra_v2_', 'opts_', 1): value for key, value in metrics.items()}


@register_plugin_class
class OPTSPlugin(TRAV2Plugin):
    """Reuse the signed-ray S+OTHER KL backend with OPTS-owned configuration."""

    def __init__(self, *, tokenizer, runtime):
        cfg = dict(runtime.algorithm)
        if any(key.startswith('tra_') for key in cfg):
            raise ValueError('OPTS uses opts_clip, opts_gain and opts_tau; TRA parameters are not accepted.')
        unknown = {key for key in cfg if key.startswith('opts_')} - {
            'opts_clip', 'opts_gain', 'opts_tau', 'opts_teacher_context', 'opts_teacher_enable_thinking',
            'opts_excluded_token_ids', 'opts_position_top_k', 'opts_position_min_denominator',
            'opts_teacher_reasoning_effort'}
        if unknown:
            raise ValueError(f'Unknown OPTS parameters: {sorted(unknown)}')
        self._position_top_k = cfg.pop('opts_position_top_k', 1024)
        if type(self._position_top_k) is not int or self._position_top_k < 1:
            raise ValueError('opts_position_top_k must be a positive integer.')
        self._position_min_denominator = positive_number(
            cfg.pop('opts_position_min_denominator', 1e-8), 'opts_position_min_denominator')
        self._excluded_token_ids = validate_excluded_token_ids(cfg.pop('opts_excluded_token_ids', ()))
        if self._excluded_token_ids and not self.requires_external_teacher:
            raise ValueError('OPTS token exclusions require an independent external Teacher.')
        self._teacher_context = cfg.pop('opts_teacher_context', 'question' if self.requires_external_teacher else 'privileged')
        self._teacher_enable_thinking = cfg.pop('opts_teacher_enable_thinking',
            False if self.requires_external_teacher else runtime.enable_thinking)
        self._teacher_reasoning_effort = cfg.pop('opts_teacher_reasoning_effort', None)
        if self._teacher_context not in {'privileged', 'question', 'match_answer', 'minimal_prefill'}:
            raise ValueError('Unknown opts_teacher_context.')
        if self._teacher_context == 'minimal_prefill' and (
                not runtime.enable_thinking or not self._teacher_enable_thinking
                or self._teacher_reasoning_effort is not None):
            raise ValueError('minimal_prefill requires the same thinking template for Student and Teacher.')
        if type(self._teacher_enable_thinking) is not bool:
            raise ValueError('opts_teacher_enable_thinking must be boolean.')
        if self.requires_external_teacher and (self._teacher_context != 'question' or self._teacher_enable_thinking):
            raise ValueError('External OPTS requires a question-only, No-thinking frozen Teacher.')
        parameters = {key: cfg.pop(key, default) for key, default in
                      [('opts_clip', 4.), ('opts_gain', 20.), ('opts_tau', 50.)]}
        cfg.update(tra_v2_clip=parameters['opts_clip'], tra_v2_gain=parameters['opts_gain'],
                   tra_v2_tau=parameters['opts_tau'], tra_v2_direction=-1)
        super().__init__(tokenizer=tokenizer, runtime=replace(runtime, algorithm=cfg))

    def collect_actor_signals(self, signals):
        if self._teacher_context != 'match_answer':
            return super().collect_actor_signals(signals)
        # No teacher context exists until the student has generated the answer.
        request = KLOPSDPlugin.collect_actor_signals(self, signals)
        request['return_signals'] = {**request['return_signals'], 'responses': True}
        return request

    def collect_learner_signals(self, signals):
        if self._teacher_context != 'match_answer':
            return super().collect_learner_signals(signals)
        prompts, self._match_stats = matched_prompts(
            signals['traj'], self._training_records(signals), self._render_teacher_record,
            self._prompt_token_count, self._max_prompt_length)
        return {'teacher_prompts': prompts}

    def _training_records(self, signals):
        if self._teacher_context == 'privileged':
            return super()._training_records(signals)
        questions, _ = controller_questions_and_answers(signals)
        records = signals.get('records')
        if (not isinstance(records, list) or len(records) != len(questions)
                or not all(isinstance(r, Mapping) and isinstance(r.get('question'), str)
                           and r['question'].strip() for r in records)):
            raise ValueError('Question-only OPTS requires aligned question records.')
        return records

    def _render_student_prompt(self, record):
        if self._teacher_context != 'minimal_prefill':
            return super()._render_student_prompt(record)
        # Match the assistant boundary used in the AMC23 experiment. Olmo's
        # template ends in <think> without a newline. No answer data is passed.
        prompt = super()._render_student_prompt({'question': record['question']})
        if prompt.endswith('<think>'):
            prompt += '\n'
        if not prompt.endswith('<think>\n'):
            raise ValueError('minimal_prefill requires an open assistant <think> tag.')
        self._assert_prompt_within_limit(prompt, kind='student')
        return prompt

    def _teacher_messages(self, record):
        if self._teacher_context == 'match_answer':
            template = MATCH_ANSWER_PROMPT if record['matched_answer'] else ENCOURAGE_PROMPT
            return [{'role': 'user', 'content': render_prompt_from_record(template, record)}]
        return [{'role': 'user', 'content': render_prompt_from_record(self._train_template, record)}]

    def _render_teacher_record(self, record):
        if self._teacher_context == 'minimal_prefill':
            return self._render_student_prompt(record) + MINIMAL_THINKING_PREFILL
        if self._teacher_context == 'privileged':
            return super()._render_teacher_record(record)
        return apply_generation_chat_template(self._tokenizer, self._teacher_messages(record),
                                              enable_thinking=self._teacher_enable_thinking,
                                              reasoning_effort=self._teacher_reasoning_effort)

    def _render_privileged_prompt(self, record):
        if self._teacher_context == 'privileged':
            return super()._render_privileged_prompt(record)
        prompt = self._render_teacher_record(record)
        self._assert_prompt_within_limit(prompt, kind='question-only Teacher')
        return prompt

    def compute_objective(self, batch):
        values = self.compute_tra_v2(batch, teacher_prompts=batch.get('teacher_prompts'),
            amplitude=self.amplitude, clip=self.clip, direction=self.direction,
            position_top_k=self._position_top_k)
        return self._objective_from_values(values, batch['response_mask'].bool())

    def _objective_from_values(self, values, mask, *, extra_metrics=None):
        position = position_metric_means(values, mask)
        metrics = _opts_metrics({key: masked_token_mean(value, mask).detach()
                                for key, value in values.items() if key not in POSITION_KEYS})
        loss = masked_token_mean(values['tra_v2_loss'], mask)
        metrics.update(position)
        metrics['opts_amplitude'] = loss.detach().new_tensor(self.amplitude)
        metrics['opts_direction'] = loss.detach().new_tensor(-1)
        weighted = frozenset(metrics)
        metrics.update(extra_metrics or {})
        return ObjectiveResult(-loss, metrics, mask.sum().detach(), weighted,
                               requires_optimizer_step=bool(mask.any()))

    def on_training_step_completed(self, *, step, metrics):
        policy_step = self.completed
        result = _opts_metrics(super().on_training_step_completed(step=step, metrics=metrics))
        if self._teacher_context == 'match_answer':
            result.update(self._match_stats)
        numerator, denominator = (metrics.get(key) for key in POSITION_KEYS[:2])
        valid = (isinstance(numerator, (int, float)) and isinstance(denominator, (int, float))
                 and math.isfinite(numerator) and math.isfinite(denominator)
                 and denominator > self._position_min_denominator)
        result.update(opts_position_valid=int(valid), opts_position_top_k=self._position_top_k,
                      opts_position_policy_step=policy_step)
        if valid:
            value = numerator / denominator
            if math.isfinite(value):
                result['opts_directional_position'] = value
            else:
                result['opts_position_valid'] = 0
        return result

    def training_state_dict(self):
        state = {**super().training_state_dict(), 'algorithm': 'opts', 'schedule': 'logarithmic'}
        if self._teacher_context == 'minimal_prefill':
            state['teacher_prefill'] = MINIMAL_THINKING_PREFILL
        if self._teacher_context == 'match_answer':
            state.update(match_answer_version=2, match_answer_fallback='encourage')
        # Preserve the checkpoint schema of experiments 01–09 exactly.
        if self._teacher_context != 'privileged' or self._teacher_enable_thinking != self._enable_thinking:
            state.update(teacher_context=self._teacher_context,
                         teacher_enable_thinking=self._teacher_enable_thinking)
        return state


@register_plugin_class
class ExternalOPTSPlugin(OPTSPlugin):
    """The OPTS ray still starts at frozen Student p0; q is an external model."""
    requires_external_teacher = True

    def __init__(self, *, tokenizer, runtime):
        super().__init__(tokenizer=tokenizer, runtime=runtime)
        self._teacher_model_name = runtime.algorithm.get('teacher_model_name')
        if not isinstance(self._teacher_model_name, str) or not self._teacher_model_name.strip():
            raise ValueError('External OPTS requires teacher_model_name.')

    def collect_learner_signals(self, signals):
        records = self._training_records(signals)
        indices = signals.get('traj', {}).get('prompt_indices')
        if (not isinstance(indices, torch.Tensor) or indices.ndim != 1
                or indices.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)):
            raise ValueError('External OPTS requires integer prompt_indices.')
        order = indices.tolist()
        if any(i < 0 or i >= len(records) for i in order):
            raise ValueError('External OPTS prompt index is out of range.')
        return {'teacher_messages': [self._teacher_messages(records[i]) for i in order]}

    def compute_objective(self, batch):
        values = self.compute_external_opts(batch, teacher_messages=batch.get('teacher_messages'),
                                            amplitude=self.amplitude, clip=self.clip,
                                            position_top_k=self._position_top_k)
        mask = batch['response_mask'].bool()
        if self._excluded_token_ids:
            original = mask
            excluded = torch.tensor(self._excluded_token_ids, device=mask.device)
            # A different token meaning would also invalidate all subsequent Teacher prefixes.
            matched = ~torch.isin(batch['response_ids'], excluded)
            mask = mask & matched.to(torch.int64).cumprod(dim=-1).bool()
        extra_metrics = {}
        if self._excluded_token_ids:
            extra_metrics['opts_excluded_response_fraction'] = 1 - mask.sum().float() / original.sum().clamp_min(1)
        return self._objective_from_values(values, mask, extra_metrics=extra_metrics)

    def training_state_dict(self):
        state = {**super().training_state_dict(), 'teacher_source': 'external_frozen_model',
                 'teacher_model_name': self._teacher_model_name}
        if self._excluded_token_ids:
            state.update(excluded_token_ids=list(self._excluded_token_ids), exclusion_policy='valid_prefix_v1')
        return state


__all__ = ['OPTSPlugin', 'ExternalOPTSPlugin']
