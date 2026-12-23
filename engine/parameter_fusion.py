"""Replace the weights of a single dense TP=1 vLLM model between drained phases."""

from __future__ import annotations

import math

import torch
from vllm.model_executor.model_loader import register_model_loader
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.v1.worker.gpu_worker import Worker


def register_sources(sources):
    """Use the same immutable tensors for native loading and every interpolation."""
    @register_model_loader("parameter_sweep")
    class StudentLoader(DefaultModelLoader):
        def get_all_weights(self, model_config, model):
            import time
            self.counter_before_loading_weights = time.perf_counter()
            yield from sorted(sources[0].items())

    return "parameter_sweep"


def parameter_views(model, student, teacher):
    """Resolve vLLM's fused projections, tied embeddings and padded vocabulary rows."""
    if student.keys() != teacher.keys():
        raise ValueError("Parameter names differ between the two checkpoints")
    views = {}
    for name, param in model.named_parameters():
        prefix, _, module = name.removesuffix(".weight").rpartition(".")
        parts = model.packed_modules_mapping.get(module)
        names = [f"{prefix}.{part}.weight" for part in parts] if parts else [name]
        offset = 0
        for key in names:
            if key in views or key not in student:
                raise ValueError(f"Missing or duplicate parameter {key}")
            a, b = student[key], teacher[key]
            dst = param.narrow(0, offset, a.shape[0])
            if a.shape != b.shape or a.shape != dst.shape or not dst.is_contiguous():
                raise ValueError(f"Incompatible parameter shape for {key}")
            if dst.dtype != torch.bfloat16 or a.dtype != dst.dtype or b.dtype != dst.dtype:
                raise ValueError(f"Expected dense BF16 weights for {key}")
            views[key] = (dst.view(-1), a.view(-1), b.view(-1))
            offset += a.shape[0]
        # Only vLLM's vocabulary padding may extend beyond the source weights.
        if name in ("model.embed_tokens.weight", "lm_head.weight"):
            if offset != model.config.vocab_size:
                raise ValueError(f"Vocabulary size mismatch for {name}")
        elif offset != param.shape[0]:
            raise ValueError(f"Incomplete packed projection {name}")
    if views.keys() != student.keys():
        raise ValueError(f"Unmapped source weights: {student.keys() - views.keys()}")
    return views


@torch.inference_mode()
def interpolate(views, coefficient, *, check_initial=False, chunk_size=8 << 20):
    """Recompute each tensor from A and B, never from a previous BF16 mixture."""
    if not math.isfinite(coefficient):
        raise ValueError("Coefficient must be finite")
    checks, labels = [], []
    for name, (dst, student, teacher) in views.items():
        for start in range(0, dst.numel(), chunk_size):
            block = slice(start, start + chunk_size)
            target = dst[block]
            if check_initial or coefficient != 1:
                a = student[block].to(dst.device, non_blocking=True)
                if check_initial:
                    # Validate the entire unpacking against vLLM's native A loader.
                    checks.append((target == a).all())
                    labels.append((name, start, "initial"))
            if coefficient != 0:
                b = teacher[block].to(dst.device, non_blocking=True)
            if coefficient in (0, 1):
                source = a if coefficient == 0 else b
                target.copy_(source)
                checks.append((target == source).all())
                labels.append((name, start, "endpoint"))
            else:
                left = a.float()
                target.copy_(b.float().sub_(left).mul_(coefficient).add_(left))
    if checks:
        failed = [k for k, ok in zip(labels, torch.stack(checks).tolist(), strict=True) if not ok]
        if failed:
            raise RuntimeError(f"Mismatch in {len(failed)} parameter blocks: {failed[:5]}")


class ParameterWorker(Worker):
    """One native model and one set of captured graphs per GPU for the entire sweep."""

    @torch.inference_mode()
    def install_parameters(self, coefficient, sources=None):
        runner = self.model_runner
        model = runner.get_model()
        graphs = sum(entry.cudagraph is not None
                     for entry in runner.model.concrete_cudagraph_entries.values())
        graph_mode = runner.compilation_config.cudagraph_mode.name
        if runner.model_config.enforce_eager or graph_mode != "FULL_DECODE_ONLY" or not graphs:
            raise RuntimeError("Parameter sweeps require captured CUDA decode graphs")
        initial = not hasattr(self, "_parameter_views")
        if initial:
            self._parameter_views = parameter_views(model, *sources)
            self._addresses = [p.data_ptr() for p in model.parameters()]
        torch.cuda.synchronize()
        interpolate(self._parameter_views, coefficient, check_initial=initial)
        torch.cuda.synchronize()
        if self._addresses != [p.data_ptr() for p in model.parameters()]:
            raise RuntimeError("Parameter addresses changed after graph capture")
        return dict(graph_mode=graph_mode, graph_count=graphs, enforce_eager=False,
                    kv_groups=len(runner.kv_cache_config.kv_cache_groups),
                    tensors=len(self._parameter_views), checked_native=initial,
                    checked_endpoint=coefficient in (0, 1))
