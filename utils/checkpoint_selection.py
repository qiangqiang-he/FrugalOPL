"""Select a noninitial checkpoint from complete SwanLab scalar curves."""
import math


def numeric_points(series):
    values = {}
    for point in series:
        step = point.get('step', point.get('index'))
        value = point.get('value', point.get('data'))
        if isinstance(step, (int, float)) and isinstance(value, (int, float)) and math.isfinite(value):
            values[int(step)] = float(value)
    return values


def best_checkpoint(curves, *, event_steps=False):
    metric = 'evaluation/aime24/avg_at_16'
    points = numeric_points(curves.get(metric, []))
    mappings = [numeric_points(curves.get(key, [])) for key in
                ('evaluation/adapter_snapshot_step', 'evaluation/step', 'controller/optimizer_step')]
    candidates = {}
    for logged_step, score in points.items():
        mapped = next((mapping[logged_step] for mapping in mappings if logged_step in mapping), None)
        if mapped is None and event_steps:
            raise ValueError(f'Cannot map evaluation event {logged_step} to a training step.')
        step = logged_step if mapped is None else mapped
        if step != int(step) or step < 0:
            raise ValueError('Checkpoint step must be a nonnegative integer.')
        if step > 0:
            candidates[int(step)] = score
    if not candidates:
        return None
    score = max(candidates.values())
    tied = sorted(step for step, value in candidates.items() if math.isclose(value, score, rel_tol=0, abs_tol=1e-12))
    return dict(step=tied[0], score=score, tied_steps=tied,
                latest_evaluated_step=max(candidates), eligible_evaluations=len(candidates))
