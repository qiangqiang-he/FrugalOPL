"""Shared SwanLab setup for the private team workspace.

Keep the historical import path and helper names for existing launchers.
The SDK receives the complete experiment configuration and diagnostics.
"""
from __future__ import annotations

from collections.abc import Mapping
import copy
import traceback


SWANLAB_WORKSPACE = "Post_Training"


def private_project_options(settings: Mapping) -> dict:
    """Use the same destination for saved run identities and SDK calls."""
    return dict(settings, workspace=SWANLAB_WORKSPACE, public=False)


def _get(config: Mapping, path: tuple[str, ...]) -> Mapping:
    value = config
    for key in path:
        value = value.get(key)
        if not isinstance(value, Mapping):
            return {}
    return value


def thinking_mode(config: Mapping) -> str:
    run = _get(config, ('run',))
    model = f"{run.get('group', '')} {_get(run, ('policy',)).get('model_name_or_path', '')}".lower()
    if 'deepseek' in model and ('distill' in model or 'r1' in model):
        return 'native'
    evaluation = _get(config, ('actor', 'evaluation'))
    enabled = _get(config, ('algorithm',)).get('enable_thinking', evaluation.get('enable_thinking', True))
    return 'thinking' if enabled else 'no-thinking'


def public_config(config: Mapping, *, evaluation: bool = False) -> dict:
    """Keep all resolved fields and the summary columns used by existing dashboards."""
    result = copy.deepcopy(dict(config))
    run = result.get('run')
    if isinstance(run, dict):
        if run.get('group'):
            run.setdefault('model_name', run['group'])
        run.setdefault('thinking_mode', thinking_mode(result))
    for component in ('actor', 'learner'):
        worker = result.get(component)
        if isinstance(worker, dict) and isinstance(worker.get('gpu_ids'), (list, tuple)):
            worker.setdefault('gpu_count', len(worker['gpu_ids']))

    datasets = _get(result, ('controller', 'data')).get('eval')
    if evaluation or datasets is None:
        datasets = _get(result, ('actor', 'evaluation')).get('datasets')
    if isinstance(datasets, Mapping):
        datasets = list(datasets)
    if isinstance(datasets, (list, tuple)):
        names = [entry.get('name', entry) if isinstance(entry, Mapping) else entry for entry in datasets]
        result.setdefault('evaluation_datasets', names)
    return result


def format_run_error(error: BaseException | str | None) -> str | None:
    """Include chained exceptions when the launcher finishes a run before re-raising."""
    if isinstance(error, BaseException):
        return ''.join(traceback.format_exception(error))
    return error


def init_public_run(swanlab, *, config: Mapping, **options):
    """Start a fully instrumented run without changing the configured name or group."""
    options = private_project_options(options)
    run = _get(config, ('run',))
    options.setdefault('name', run.get('name', config.get('run_name')))
    options.setdefault('group', run.get('group'))
    settings = swanlab.Settings(
        project={'workspace': SWANLAB_WORKSPACE, 'public': False},
        interactive=False,
        terminal={'proxy_type': 'all', 'max_length': 4096},
        probe={'hardware': True, 'runtime': True, 'requirements': True,
               'conda': True, 'git': True, 'swanlab': True, 'monitor': True},
    )
    return swanlab.init(
        config=public_config(config, evaluation=options.get('job_type') == 'evaluation'),
        settings=settings,
        **options,
    )
