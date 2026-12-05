"""Exact full-batch LoRA gradient comparison using the native Learner backward.

Each alternate objective gets its own Teacher context and top-k settings, at
the same Student weights and on exactly the same trajectories. Only the chosen
training objective steps the optimizer. No per-reply cosine averaging, gradient
projection, or optimizer-state approximation is used.
"""
from __future__ import annotations

import copy
import hashlib
import itertools
import json
from pathlib import Path

import torch
import torch.distributed as dist

from algorithm_plugins.algorithm_base import _learner_plugin_scope
from algorithm_plugins.plugin_registry import plugin_class_from_name
from utils.algorithm_runtime import resolve_algorithm_runtime_config


def gradient_snapshot(worker, objective_sum, objective_weight):
    """Copy the optimizer's actual pre-clip FP32 accumulation, not model.grad.

    The stage-zero DeepSpeed buffers are replicated and already all-reduced.
    Averaging a detached copy is idempotent there and also supports plain Torch
    distributed fixtures. Never modify the gradients used for the real update.
    """
    named = [(name, p) for name, p in worker._module().named_parameters() if p.requires_grad]
    if not named or any('lora_' not in name for name, _ in named):
        raise ValueError('Gradient comparison requires exclusively trainable LoRA parameters.')
    gradients, scale = worker._optimizer_gradient_state(strict=True)
    expected = sum(p.numel() for _, p in named)
    if sum(g.numel() for g in gradients) != expected:
        raise RuntimeError('Incomplete optimizer gradient layout; cannot compare all LoRA parameters.')
    vector = torch.cat([g.detach().reshape(-1).float() for g in gradients]) / scale
    totals = torch.tensor([objective_sum, objective_weight], dtype=torch.float64, device=worker.device)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(vector)
        vector.div_(dist.get_world_size())
        dist.all_reduce(totals)
    if not torch.isfinite(vector).all() or not torch.isfinite(totals).all():
        raise FloatingPointError('Nonfinite diagnostic gradient or objective.')
    return vector.cpu(), (-float(totals[0] / totals[1]) if totals[1] else 0.)


def pairwise_metrics(vectors):
    """Double-precision dot products of full vectors; zero norms are undefined."""
    names = list(vectors)
    if len({v.numel() for v in vectors.values()}) != 1:
        raise ValueError('All diagnostic objectives must use the same gradient layout.')
    gram = torch.zeros((len(names), len(names)), dtype=torch.float64)
    for start in range(0, vectors[names[0]].numel(), 1_000_000):
        chunk = torch.stack([vectors[name][start:start + 1_000_000].double() for name in names])
        gram.add_(chunk @ chunk.T)
    if not torch.isfinite(gram).all():
        raise FloatingPointError('Nonfinite gradient Gram matrix.')
    norms = gram.diag().sqrt()
    metrics = {f'gradient_norm_{name}': float(norms[i]) for i, name in enumerate(names)}
    for i, j in itertools.combinations(range(len(names)), 2):
        pair = f'{names[i]}__{names[j]}'
        defined = bool(norms[i] > 0 and norms[j] > 0)
        metrics[f'gradient_cos_defined_{pair}'] = int(defined)
        if defined:
            metrics[f'gradient_cos_{pair}'] = float((gram[i, j] / (norms[i] * norms[j])).clamp(-1, 1))
    return metrics


def train_with_gradient_comparison(worker, logical, training_micro_batches):
    settings = worker.learner_cfg['gradient_comparison']
    targets = settings['targets']
    if list(targets) not in (['fkl', 'standard_opsd'],
                            ['fkl', 'tra_v1', 'standard_opsd'],
                            ['fkl', 'tra_v1', 'standard_opsd', 'clip_opsd'],
                            ['fkl', 'tra_v2', 'standard_opsd', 'clip_opsd']):
        raise ValueError('Unsupported ordered gradient-comparison targets.')
    original_plugin = worker.plugin
    original_algorithm = worker.config['algorithm']
    selected = settings['training_target']
    if selected not in targets or original_algorithm['plugin'] != targets[selected]['plugin']:
        raise ValueError('Training target does not match the active plugin.')
    for key, value in targets[selected].items():
        if original_algorithm.get(key) != value:
            raise ValueError(f'Training and diagnostic objective disagree on {key}.')
    vectors, losses = {}, {}

    def observer(name):
        def capture(current, objective_sum, objective_weight):
            vectors[name], losses[name] = gradient_snapshot(current, objective_sum, objective_weight)
        return capture

    # Fork/restore RNG state so extra forwards cannot perturb the chosen
    # training path, even if a future model uses stochastic layers.
    devices = [worker.device.index] if worker.device.type == 'cuda' else []
    try:
        for name, overrides in targets.items():
            if name == selected:
                continue
            with torch.random.fork_rng(devices=devices):
                cfg = copy.deepcopy(worker.config)
                cfg['algorithm'] = {k: v for k, v in original_algorithm.items()
                                    if not k.startswith(('tra_', 'fixed_', 'growth_', 'budget_'))}
                cfg['algorithm'].update(overrides)
                worker.config['algorithm'] = cfg['algorithm']
                plugin = plugin_class_from_name(overrides['plugin']).from_runtime_config(
                    worker.tokenizer, resolve_algorithm_runtime_config(cfg))
                if name == 'tra_v2':
                    plugin.completed = worker.global_step
                worker.plugin = plugin
                with _learner_plugin_scope(worker, phase='collect'):
                    additions = plugin.collect_learner_signals(copy.deepcopy(logical))
                batches = worker.build_micro_batches({**logical, **additions})
                worker._train_micro_batches(batches, gradient_observer=observer(name), probe_only=True)
    finally:
        worker.plugin = original_plugin
        worker.config['algorithm'] = original_algorithm
        worker._zero_grad()
    metrics, framework = worker._train_micro_batches(
        training_micro_batches, gradient_observer=observer(selected))
    vectors = {name: vectors[name] for name in targets}
    diagnostics = pairwise_metrics(vectors)
    diagnostics.update({f'gradient_probe_loss_{name}': losses[name] for name in targets})
    diagnostics['gradient_comparison_step'] = worker.global_step
    if 'tra_v2' in targets:
        from utils.tra_v2 import ray_amplitude
        diagnostics['gradient_probe_tra_v2_amplitude'] = ray_amplitude(
            worker.global_step, gain=targets['tra_v2']['tra_v2_gain'], tau=targets['tra_v2']['tra_v2_tau'])
    metrics.update(diagnostics)
    if worker.rank == 0:
        output = Path(worker.run_cfg['storage']['output_root']) / worker.run_cfg['name']
        output.mkdir(parents=True, exist_ok=True)
        layout = [(name, list(p.shape)) for name, p in worker._module().named_parameters() if p.requires_grad]
        trajectories = [batch['response_ids'].cpu().tolist() for batch in training_micro_batches]
        row = {'step': worker.global_step, 'training_target': selected,
               'rollouts': len(training_micro_batches),
               'trainable_parameters': next(iter(vectors.values())).numel(),
               'layout_sha256': hashlib.sha256(json.dumps(layout).encode()).hexdigest(),
               'response_sha256': hashlib.sha256(json.dumps(trajectories).encode()).hexdigest(),
               'targets': targets, 'metrics': diagnostics}
        with (output / 'gradient_comparison.jsonl').open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(row, allow_nan=False) + '\n')
        print(f'[Gradient comparison] step={worker.global_step} target={selected} '
              f'rollouts={len(training_micro_batches)} '
              + ' '.join(f'{key}={value:.6f}' for key, value in diagnostics.items()
                         if key.startswith('gradient_cos_') and not key.startswith('gradient_cos_defined_')),
              flush=True)
    return metrics, framework
