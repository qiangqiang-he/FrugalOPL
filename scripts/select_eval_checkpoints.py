"""Read SwanLab API data, select checkpoints, and freeze a reviewable manifest."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import yaml
from utils.checkpoint_selection import best_checkpoint


def unwrap(value):
    if isinstance(value, dict):
        if 'value' in value and set(value) <= {'value', 'desc', 'sort'}:
            return unwrap(value['value'])
        return {key: unwrap(item) for key, item in value.items()}
    if isinstance(value, list):
        return [unwrap(item) for item in value]
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/eval/checkpoint_candidates.yaml')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    settings = yaml.safe_load(Path(args.config).read_text())
    from swanlab.api import Api
    api = Api(api_key=os.environ['SWANLAB_API_KEY'])
    explicit = settings['explicit_runs']
    runs = {}
    for run in api.runs(settings['project']):
        if run.group == settings['group']:
            data = run.json()
            slug = str(data.get('slug') or data.get('run_id') or data.get('cuid'))
            runs[slug] = run
    for slug in explicit:
        runs[slug] = api.run(settings['project'] + '/' + slug)
    entries = []
    for slug, run in runs.items():
        config = unwrap(run.profile.get('config', {}))
        canonical_url = run.url
        slug = canonical_url.split('/runs/', 1)[1].split('/', 1)[0]
        if slug in settings.get('excluded_runs', []):
            continue
        if isinstance(config, str):
            config = unwrap(json.loads(config))
        algorithm = config.get('algorithm', {})
        policy = config.get('run', {}).get('policy', {})
        response = run.metrics(keys=[settings['metric'], 'evaluation/adapter_snapshot_step',
                                     'evaluation/step', 'controller/optimizer_step'], all=True)
        curves = {row['key']: row.get('metrics', []) for row in response.get('list', [])}
        selected = best_checkpoint(curves, event_steps=config.get('run', {}).get('swanlab', {}).get('event_steps', False))
        expected = explicit.get(slug, {})
        model = expected.get('model', run.group)
        if slug not in explicit:
            normalized = run.name.lower().replace('_', '-').replace('1p7b', '1.7b')
            model = next((label for label in ('Qwen3-8B', 'Qwen3-4B', 'Qwen3-1.7B') if label.lower() in normalized), model)
        thinking = algorithm.get('enable_thinking', expected.get('enable_thinking'))
        if expected and thinking != expected['enable_thinking']:
            raise ValueError('Training thinking mode conflicts with the requested mode: ' + slug)
        entry = dict(run_id=slug, name=run.name, group=run.group, state=run.state,
                     url=canonical_url, model=model,
                     enable_thinking=thinking, plugin=algorithm.get('plugin'),
                     lora=policy.get('lora', {}), selected=selected,
                     selection_reason='best_noninitial_aime24_avg16' if selected else 'no_noninitial_aime24_avg16')
        entries.append(entry)
        print('SELECTED ' + json.dumps(entry, ensure_ascii=False), flush=True)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result = dict(project=settings['project'], source_group=settings['group'], metric=settings['metric'],
                  as_of=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'),
                  tie_break=settings['tie_break'], excluded_step_zero=True, runs=entries)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print('COLLECTION_FINISHED', len(entries), sum(row['selected'] is not None for row in entries), flush=True)


if __name__ == '__main__':
    main()
