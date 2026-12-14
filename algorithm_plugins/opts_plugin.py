"""OPTS: a logarithmically advancing target toward and beyond frozen Teacher."""
from dataclasses import replace

from .algorithm_base import ObjectiveResult
from .plugin_registry import register_plugin_class
from .tra_v2_plugin import TRAV2Plugin


def _opts_metrics(metrics):
    return {key.replace('tra_v2_', 'opts_', 1): value for key, value in metrics.items()}


@register_plugin_class
class OPTSPlugin(TRAV2Plugin):
    """Reuse the signed-ray S+OTHER KL backend with OPTS-owned configuration."""

    def __init__(self, *, tokenizer, runtime):
        cfg = dict(runtime.algorithm)
        if any(key.startswith('tra_') for key in cfg):
            raise ValueError('OPTS uses opts_clip, opts_gain and opts_tau; TRA parameters are not accepted.')
        unknown = {key for key in cfg if key.startswith('opts_')} - {'opts_clip', 'opts_gain', 'opts_tau'}
        if unknown:
            raise ValueError(f'Unknown OPTS parameters: {sorted(unknown)}')
        parameters = {key: cfg.pop(key, default) for key, default in
                      [('opts_clip', 4.), ('opts_gain', 20.), ('opts_tau', 50.)]}
        cfg.update(tra_v2_clip=parameters['opts_clip'], tra_v2_gain=parameters['opts_gain'],
                   tra_v2_tau=parameters['opts_tau'], tra_v2_direction=-1)
        super().__init__(tokenizer=tokenizer, runtime=replace(runtime, algorithm=cfg))

    def compute_objective(self, batch):
        result = super().compute_objective(batch)
        metrics = _opts_metrics(result.metrics)
        return ObjectiveResult(result.objective, metrics, result.valid_token_count, frozenset(metrics))

    def on_training_step_completed(self, *, step, metrics):
        return _opts_metrics(super().on_training_step_completed(step=step, metrics=metrics))

    def training_state_dict(self):
        return {**super().training_state_dict(), 'algorithm': 'opts', 'schedule': 'logarithmic'}


__all__ = ['OPTSPlugin']
