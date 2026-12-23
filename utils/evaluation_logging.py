"""Scalar-only SwanLab reporting for standalone base/LoRA evaluation."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from utils.swanlab_privacy import init_public_run, private_project_options, public_metric_key


class EvaluationLogger:
    def __init__(self, config, output_dir: Path, policy):
        self.config, self.output_dir, self.policy = config, output_dir, policy
        self.settings = private_project_options(config['run'].get('swanlab', {}))
        self.enabled = self.settings.get('enabled', False)
        self.run = None
        self.identity = None

    def start(self):
        if not self.enabled:
            return
        mode = self.settings.get('mode', 'online')
        if mode == 'online' and not os.environ.get('SWANLAB_API_KEY'):
            raise RuntimeError('SwanLab evaluation logging requires SWANLAB_API_KEY; load the private environment file before starting.')
        import swanlab
        run_cfg = self.config['run']
        project = self.settings.get('project', 'TCDO')
        workspace = self.settings['workspace']
        signature = hashlib.sha256(json.dumps(dict(config=self.config, policy=self.policy),
                                               sort_keys=True, default=str).encode()).hexdigest()
        identity_path = self.output_dir / 'swanlab_run.json'
        options = dict(mode=mode, public=self.settings['public'],
                       log_dir=str(self.output_dir / 'swanlab'), job_type='evaluation')
        if mode == 'online':
            options.update(resume='never', parallel='none')
        if identity_path.exists():
            saved = json.loads(identity_path.read_text())
            if any(saved.get(key) != value for key, value in
                   dict(project=project, workspace=workspace, signature=signature).items()):
                raise ValueError('Evaluation output directory belongs to another configuration or adapter; choose a new run.output_dir.')
            if mode == 'online':
                options.update(id=saved['run_id'], resume='must')
        elif mode == 'online' and os.environ.get('SWANLAB_RUN_ID'):
            raise ValueError('A new evaluation must not inherit SWANLAB_RUN_ID.')
        self.run = init_public_run(swanlab, config=self.config, project=project, workspace=workspace,
                                   name=run_cfg['name'], group=run_cfg.get('group'), **options)
        self.identity = dict(run_id=str(self.run.id), project=project, workspace=workspace, signature=signature)
        from utils.eval import write_json
        write_json(identity_path, self.identity)

    def log_summary(self, summary):
        if not self.enabled:
            return
        payload = {}
        for name, dataset in summary['datasets'].items():
            if not public_metric_key(name) or '/' in name:
                raise ValueError('Evaluation dataset names must be safe single-component metric labels.')
            metrics = dataset['metrics']
            k = int(metrics['rollouts_per_prompt'])
            for key in (f'avg_at_{k}', f'pass_at_{k}', 'average_response_length', 'truncation_rate',
                        'question_count', 'response_count'):
                payload[f'evaluation/{name}/{key}'] = metrics[key]
        for key, value in summary['overall'].items():
            if isinstance(value, (int, float)):
                payload['evaluation/overall/' + key] = value
        payload['evaluation/using_lora'] = int(self.policy['mode'] == 'lora')
        source = self.config['run'].get('evaluation_source', {})
        if source:
            payload['evaluation/source_training_step'] = source['checkpoint_step']
            payload['evaluation/source_aime24_avg_at_16'] = source['selection_score']
        from utils.eval import write_json
        write_json(self.output_dir / 'swanlab_metrics.json', payload)
        # Do not silently declare an evaluation successful if metric upload fails.
        self.run.log(payload, step=1)

    def finish(self, *, failed=False):
        if self.run is not None:
            self.run.finish(state='crashed' if failed else 'success',
                            error='Standalone evaluation failed; details are retained in local logs.' if failed else None)
