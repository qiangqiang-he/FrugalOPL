"""TRA_v2: frozen-base repulsion with a logarithmically moving KL target."""
from __future__ import annotations

from collections.abc import Mapping

from utils.tensor_signals import masked_token_mean
from utils.tra_v2 import positive_number, ray_amplitude

from .algorithm_base import ObjectiveResult
from .plugin_registry import register_plugin_class
from .self_shot_opsd_plugin import SelfShotOPSDPlugin


@register_plugin_class
class TRAV2Plugin(SelfShotOPSDPlugin):
    """Same objective for every response; no reward or EOS-specific routing."""

    def __init__(self, *, tokenizer, runtime):
        super().__init__(tokenizer=tokenizer, runtime=runtime)
        cfg = runtime.algorithm
        if cfg.get('teacher_sync_interval', -1) != -1 or self._kl_temperature != 1 or self._kl_token_clip is not None:
            raise ValueError('TRA_v2 requires a frozen base/Teacher, temperature1 and kl_token_clip:null.')
        if any(k.startswith(('fixed_', 'growth_', 'budget_', 'tra_')) and not k.startswith('tra_v2_') for k in cfg):
            raise ValueError('TRA_v2 does not accept legacy TRA or experimental controller parameters.')
        unknown = {k for k in cfg if k.startswith('tra_v2_')} - {'tra_v2_clip', 'tra_v2_gain', 'tra_v2_tau'}
        if unknown:
            raise ValueError(f'Unknown TRA_v2 parameters: {sorted(unknown)}')
        self.clip = positive_number(cfg.get('tra_v2_clip', 4.), 'tra_v2_clip')
        self.gain = positive_number(cfg.get('tra_v2_gain', 20.), 'tra_v2_gain')
        self.tau = positive_number(cfg.get('tra_v2_tau', 100.), 'tra_v2_tau')
        self.completed = 0

    @property
    def amplitude(self):
        return ray_amplitude(self.completed + 1, gain=self.gain, tau=self.tau)

    def compute_objective(self, batch):
        values = self.compute_tra_v2(batch, teacher_prompts=batch.get('teacher_prompts'),
                                     amplitude=self.amplitude, clip=self.clip)
        mask = batch['response_mask'].bool()
        metrics = {key: masked_token_mean(value, mask).detach() for key, value in values.items()}
        loss = masked_token_mean(values['tra_v2_loss'], mask)
        metrics['tra_v2_amplitude'] = loss.detach().new_tensor(self.amplitude)
        return ObjectiveResult(-loss, metrics, mask.sum().detach(), frozenset(metrics))

    def on_training_step_completed(self, *, step, metrics):
        if type(step) is not int or step != self.completed + 1:
            raise ValueError('TRA_v2 schedule must advance exactly once per completed training step.')
        self.completed = step
        return {'tra_v2_completed_steps': step,
                'tra_v2_next_amplitude': self.amplitude,
                'tra_v2_clip': self.clip, 'tra_v2_gain': self.gain, 'tra_v2_tau': self.tau}

    def training_state_dict(self):
        return {**super().training_state_dict(), 'algorithm': 'tra_v2', 'version': 1,
                'distribution_support': 'frozen_base_teacher_topk_union_plus_OTHER',
                'reference': 'frozen_original_base', 'enable_thinking': self._enable_thinking,
                'clip': self.clip, 'gain': self.gain, 'tau': self.tau, 'completed': self.completed}

    def load_training_state_dict(self, state, *, step):
        if type(step) is not int or step < 0 or not isinstance(state, Mapping):
            raise ValueError('Invalid TRA_v2 checkpoint state or step.')
        if not state and step == 0:
            return
        expected = {**self.training_state_dict(), 'completed': step}
        if set(state) != set(expected) or any(type(state[k]) is not type(v) or state[k] != v for k, v in expected.items()):
            raise ValueError('TRA_v2 checkpoint objective, mode or completed step does not match this run.')
        self.completed = step


__all__ = ['TRAV2Plugin']
