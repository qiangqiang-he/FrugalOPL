"""The generic Transformers + DeepSpeed Learner worker.

The Learner owns model residency, LoRA switching, model forwards, answer
probes, micro-batching, distributed placement, backward passes, optimizer
steps, and adapter publication.  Algorithm plugins only see ordinary signal
dictionaries and call worker-local helpers inherited from
``AlgorithmPlugin``:

``self.answer_probe(batch, probability_difference_threshold=...)``
    Runs over a complete logical rollout batch.  Internally the Learner may
    shard no-grad probe work across ranks and small physical chunks.

``self.compute_logits(batch, mode=...)``
    Scores a complete logical batch without gradients in the signal hook,
    or the current single-rollout micro-batch inside ``compute_objective``.
    It returns token-aligned signals, never full-vocabulary logits.

``self.compute_forward_kl(batch, teacher_prompts=...)``
    Computes Student-top-k frozen-Teacher-to-Student KL inside the objective.
    The whole response is recomputed during backward; only tokenwise KL leaves the
    Worker, and Teacher logits are never cached across the logical batch.

No algorithm code receives a Learner, Redis client, rank, CUDA device, or
DeepSpeed engine.
"""

from __future__ import annotations

import argparse
import copy
import datetime
import gc
import inspect
import json
import math
import multiprocessing as mp
import os
import pickle
import random
import re
import shutil
import signal
import subprocess
import sys
import time
import traceback
import uuid
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch
import torch.distributed as dist

from algorithm_plugins import plugin_factory_from_config
from algorithm_plugins.algorithm_base import (
    AlgorithmPlugin,
    Metrics,
    ObjectiveResult,
    Signals,
    _learner_plugin_scope,
    _validate_forward_kl_request,
)
from engine.gpu_gate import GpuGate, GpuGateRegistry, RoundManifest, SharedRoundGate
from engine.pipeline import resolve_training_pipeline
from engine.scheduling import resolve_scheduling
from utils.algorithm_runtime import resolve_teacher_sync_interval
from utils.answer_verifier import verify_response_answer


ComputeMode = Literal["reference", "policy_no_grad", "policy_grad"]

DEFAULT_LOGIT_SIGNALS: dict[str, object] = {
    "response_logprobs": True,
    "response_entropy": False,
    "entropy_requires_grad": True,
    "topk": {"enabled": False, "top_k": 0},
}

_ROLLOUT_CORE_FIELDS = frozenset(
    {
        "responses",
        "prompt_ids",
        "response_ids",
        "prompt_indices",
        "response_truncated",
        "response_logprobs",
        "topk_token_ids",
        "topk_logprobs",
    }
)

_LOGIT_SIGNAL_KEYS = frozenset(DEFAULT_LOGIT_SIGNALS)
_TOPK_SIGNAL_KEYS = frozenset({"enabled", "top_k", "k"})
_TEACHER_ADAPTER = "forward_kl_teacher"

# On a shared physical GPU, a normal Learner shutdown may be waiting for
# Actor's vLLM or Teacher's model teardown to release the execution gate
# before it can destroy NCCL and free its own CUDA allocations.  This explicit
# lifecycle grace avoids killing a Worker that is doing precisely that normal
# cleanup.  It is intentionally not a user-facing training hyperparameter.
_EXCLUSIVE_GPU_SHUTDOWN_GRACE_SEC = 5.0
_SHARED_GPU_SHUTDOWN_GRACE_SEC = 30.0
_TERMINATE_SHUTDOWN_GRACE_SEC = 5.0
_KILL_SHUTDOWN_JOIN_SEC = 5.0


def _mapping(value: object, path: str) -> dict[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{path} must be a mapping.")
    return dict(value)


def _run_name_and_redis(config: Mapping[str, object]) -> tuple[str, str]:
    run = _mapping(config.get("run"), "run")
    name = run.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("run.name must be a non-empty string.")
    redis_cfg = _mapping(run.get("redis"), "run.redis")
    prefix = redis_cfg.get("key_prefix", "frugalopl")
    if not isinstance(prefix, str) or not prefix.strip():
        raise ValueError("run.redis.key_prefix must be a non-empty string.")
    return name.strip(), prefix.strip()


def _lora_adapter_root(config: Mapping[str, object]) -> Path:
    run = _mapping(config.get("run"), "run")
    storage = _mapping(run.get("storage", {}), "run.storage")
    configured = storage.get("lora_adapter_root")
    if configured is not None:
        return Path(str(configured)).expanduser()
    output_root = Path(str(storage.get("output_root", "outputs"))).expanduser()
    name, _prefix = _run_name_and_redis(config)
    return output_root / name / "tmp" / "_tmp_lora"


def _latest_lora_adapter(config: Mapping[str, object]) -> tuple[int, Path | None]:
    """Return the newest fully published adapter path, if one exists."""

    root = _lora_adapter_root(config)
    if not root.is_dir():
        return -1, None
    best_step = -1
    best_path: Path | None = None
    for child in root.iterdir():
        if not child.is_dir() or child.name.endswith("_tmp"):
            continue
        match = re.fullmatch(r"step_(\d+)", child.name)
        if match is None:
            continue
        adapter = child / "adapter_lora"
        step = int(match.group(1))
        if adapter.is_dir() and step > best_step:
            best_step = step
            best_path = adapter
    return best_step, best_path


def _deep_cpu_detach(value: object) -> object:
    """Detach nested tensors for Redis or result serialization."""

    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, Mapping):
        return {key: _deep_cpu_detach(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_deep_cpu_detach(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_deep_cpu_detach(item) for item in value)
    return value


def _move_tensors_to_device(value: object, device: torch.device) -> object:
    """Recursively move a collated plugin batch onto the Learner device.

    Actor and no-grad Learner signals deliberately travel as CPU tensors over
    Redis.  A training plugin, however, must be able to combine them directly
    with ``policy_grad`` logits without learning about device placement.  This
    helper is applied only to the short-lived micro-batch passed to
    ``compute_objective``; the logical Redis payload remains CPU-resident.
    """

    if isinstance(value, torch.Tensor):
        return value.to(device=device, non_blocking=device.type == "cuda")
    if isinstance(value, Mapping):
        return {key: _move_tensors_to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [_move_tensors_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(_move_tensors_to_device(item, device) for item in value)
    return value


def _as_1d_long(value: object, path: str) -> torch.Tensor:
    """Coerce one ragged token sequence to a CPU ``long`` vector."""

    if isinstance(value, torch.Tensor):
        tensor = value.detach().cpu().to(dtype=torch.long)
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        tensor = torch.tensor(list(value), dtype=torch.long)
    else:
        raise TypeError(f"{path} must be a one-dimensional token tensor or sequence.")
    if tensor.ndim != 1:
        raise ValueError(f"{path} must be one-dimensional; got shape {tuple(tensor.shape)}.")
    return tensor.contiguous()


def _as_ragged_token_list(value: object, path: str) -> list[torch.Tensor]:
    """Normalize a logical rollout batch into CPU one-dimensional token tensors.

    A rank-two tensor is accepted only as a convenient representation of
    already uniform, complete rollout sequences.  It is never interpreted as
    padded data: every row is retained verbatim and later becomes its own
    physical ``[1, L]`` forward.
    """

    if isinstance(value, torch.Tensor):
        tensor = value.detach().cpu()
        if tensor.ndim == 1:
            return [tensor.to(dtype=torch.long).contiguous()]
        if tensor.ndim == 2:
            return [row.to(dtype=torch.long).contiguous() for row in tensor]
        raise ValueError(f"{path} tensor must be rank 1 or 2; got rank {tensor.ndim}.")
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [_as_1d_long(item, f"{path}[{index}]") for index, item in enumerate(value)]
    raise TypeError(f"{path} must be a tensor or sequence of token sequences.")


def _tensor_to_python_bool_list(value: object, *, length: int, path: str) -> list[bool]:
    if isinstance(value, torch.Tensor):
        values = value.detach().cpu().reshape(-1).tolist()
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        values = list(value)
    else:
        raise TypeError(f"{path} must be a boolean tensor or sequence.")
    if len(values) != length:
        raise ValueError(f"{path} must have length {length}; got {len(values)}.")
    return [bool(item) for item in values]


def _tensor_to_python_int_list(value: object, *, length: int, path: str) -> list[int]:
    if isinstance(value, torch.Tensor):
        values = value.detach().cpu().reshape(-1).tolist()
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        values = list(value)
    else:
        raise TypeError(f"{path} must be an integer tensor or sequence.")
    if len(values) != length:
        raise ValueError(f"{path} must have length {length}; got {len(values)}.")
    return [int(item) for item in values]


def _normalize_logit_signals(value: Mapping[str, object] | None) -> dict[str, object]:
    """Merge a partial token-signal request with the Learner defaults."""

    required = copy.deepcopy(DEFAULT_LOGIT_SIGNALS)
    if value is None:
        return required
    if not isinstance(value, Mapping):
        raise TypeError("return_signals must be a mapping when provided.")
    unknown = set(value).difference(_LOGIT_SIGNAL_KEYS)
    if unknown:
        raise ValueError(
            "compute_logits return_signals supports only "
            f"{sorted(_LOGIT_SIGNAL_KEYS)}; got unsupported fields {sorted(map(str, unknown))}."
        )
    for key, item in value.items():
        if key == "topk":
            if not isinstance(item, Mapping):
                raise TypeError("return_signals['topk'] must be a mapping.")
            unknown_topk = set(item).difference(_TOPK_SIGNAL_KEYS)
            if unknown_topk:
                raise ValueError(
                    "return_signals.topk supports only "
                    f"{sorted(_TOPK_SIGNAL_KEYS)}; got unsupported fields "
                    f"{sorted(map(str, unknown_topk))}."
                )
            nested = dict(required["topk"])
            nested.update(copy.deepcopy(dict(item)))
            required["topk"] = nested
        else:
            required[str(key)] = copy.deepcopy(item)

    topk = _mapping(required.get("topk", {}), "return_signals.topk")
    enabled = bool(topk.get("enabled", False))
    top_k = int(topk.get("top_k", topk.get("k", 0)) or 0)
    if enabled and top_k <= 0:
        raise ValueError("return_signals.topk.top_k must be positive when topk is enabled.")
    required["topk"] = {"enabled": enabled, "top_k": top_k}
    return required


def _torch_dtype(value: object) -> torch.dtype:
    name = str(value or "bfloat16").strip().lower()
    aliases: dict[str, torch.dtype] = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "half": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if name not in aliases:
        raise ValueError(f"Unsupported run.policy.dtype: {value!r}.")
    return aliases[name]


def _metric_number(value: object) -> float | None:
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            return None
        value = value.detach().float().cpu().item()
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        result = float(value)
        return result if math.isfinite(result) else None
    return None


def _distributed_active() -> bool:
    return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1


def _balanced_indices(total: int, world_size: int, rank: int) -> list[int]:
    if total < 0 or world_size < 1 or not 0 <= rank < world_size:
        raise ValueError("Invalid distributed index partition.")
    return list(range(rank, total, world_size))


@dataclass(frozen=True)
class _AnswerProbe:
    """One fully tokenized gold-answer suffix and its scored local offsets."""

    token_ids: tuple[int, ...]
    answer_token_positions: tuple[int, ...]


@dataclass(frozen=True)
class _ProbePlan:
    """One truncated rollout prepared for a packed head/tail probe forward."""

    rollout_index: int
    prompt_ids: torch.Tensor
    response_ids: torch.Tensor
    probe: _AnswerProbe


def _tokenizer_result_ids(value: object, path: str) -> list[int]:
    if isinstance(value, torch.Tensor):
        values = value.detach().cpu().tolist()
    else:
        values = value
    if isinstance(values, Sequence) and values and isinstance(values[0], Sequence) and not isinstance(
        values[0], (str, bytes)
    ):
        if len(values) != 1:
            raise ValueError(f"{path} must contain exactly one token sequence.")
        values = values[0]
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise TypeError(f"{path} must be a token sequence.")
    return [int(token_id) for token_id in values]


def _decode_ids(tokenizer: object, token_ids: Sequence[int]) -> str:
    decode = getattr(tokenizer, "decode", None)
    if not callable(decode):
        raise TypeError("Learner tokenizer must provide decode().")
    return str(
        decode(
            list(token_ids),
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
    )


def _probe_offsets_fallback(
    tokenizer: object,
    probe_ids: Sequence[int],
    probe_text: str,
) -> list[tuple[int, int]]:
    """Recover token character spans when a tokenizer has no offset mapping."""

    boundaries = [0]
    for end in range(1, len(probe_ids) + 1):
        decoded = _decode_ids(tokenizer, probe_ids[:end])
        boundaries.append(len(decoded) if probe_text.startswith(decoded) else boundaries[-1])
    if boundaries[-1] != len(probe_text):
        raise ValueError("The answer probe cannot be aligned to tokenizer output.")
    return list(zip(boundaries[:-1], boundaries[1:], strict=True))


def _build_answer_probe(tokenizer: object, answer: object) -> _AnswerProbe:
    """Tokenize the fixed answer suffix with minimum-overlap target coverage."""

    answer_text = str(answer)
    if not answer_text:
        raise ValueError("Cannot build an answer probe for an empty gold answer.")
    prefix = "Therefore, the answer is \\boxed{"
    probe_text = f"{prefix}{answer_text}}}"
    answer_start = len(prefix)
    answer_end = answer_start + len(answer_text)

    tokenizer_call = getattr(tokenizer, "__call__", None)
    if not callable(tokenizer_call):
        raise TypeError("Learner tokenizer must be callable to build an answer probe.")
    encoded = tokenizer_call(
        probe_text,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    if not isinstance(encoded, Mapping):
        raise TypeError("Tokenizer answer-probe output must be a mapping.")
    probe_ids = _tokenizer_result_ids(encoded.get("input_ids"), "tokenizer input_ids")
    if not probe_ids:
        raise ValueError("Answer-probe tokenization produced no tokens.")
    offsets = encoded.get("offset_mapping")
    if offsets is None:
        offset_pairs = _probe_offsets_fallback(tokenizer, probe_ids, probe_text)
    else:
        if isinstance(offsets, torch.Tensor):
            offsets = offsets.detach().cpu().tolist()
        if isinstance(offsets, Sequence) and offsets and isinstance(offsets[0], Sequence):
            first = offsets[0]
            if isinstance(first, Sequence) and first and isinstance(first[0], Sequence):
                if len(offsets) != 1:
                    raise ValueError("Tokenizer returned multiple answer-probe offset rows.")
                offsets = first
        if not isinstance(offsets, Sequence) or isinstance(offsets, (str, bytes)):
            raise TypeError("Tokenizer offset_mapping must be a sequence.")
        offset_pairs = [(int(pair[0]), int(pair[1])) for pair in offsets]
    if len(offset_pairs) != len(probe_ids):
        raise ValueError("Answer-probe token IDs and offsets have different lengths.")
    if _decode_ids(tokenizer, probe_ids) != probe_text:
        raise ValueError("Answer-probe tokens do not round-trip through the tokenizer.")

    # An overlap test is intentional: a BPE token such as ``{42`` contains
    # part of the box marker and part of the answer, so it is the minimum
    # valid token coverage for answer ``42``.
    positions = tuple(
        index
        for index, (start, end) in enumerate(offset_pairs)
        if end > answer_start and start < answer_end
    )
    if not positions or positions[0] <= 0:
        raise ValueError("Answer-probe answer tokens need an in-branch causal predecessor.")
    return _AnswerProbe(token_ids=tuple(probe_ids), answer_token_positions=positions)


class Learner:
    """One rank of the generic policy-training Worker.

    ``LearnerManager`` constructs one instance per configured GPU.  Rank zero
    receives Redis payloads and broadcasts them; all ranks execute the same
    Learner hook over the complete logical batch, then receive independent
    training micro-batches for ``compute_objective``.

    The optional ``device`` and pre-populated ``model``/``tokenizer`` fields
    make CPU-only contract tests possible without loading a real model.
    """

    teacher_sync_interval = -1

    def __init__(
        self,
        config: Mapping[str, object],
        plugin: AlgorithmPlugin | None = None,
        *,
        rank: int = 0,
        world_size: int = 1,
        device: torch.device | str | None = None,
        gpu_id: int | None = None,
        gpu_gate: GpuGate | None = None,
        round_gate: SharedRoundGate | None = None,
        node_id: str = "learner",
    ) -> None:
        if not isinstance(config, Mapping):
            raise TypeError("config must be a mapping.")
        if world_size < 1 or not 0 <= rank < world_size:
            raise ValueError("rank must be in [0, world_size).")
        self.config: dict[str, object] = copy.deepcopy(dict(config))
        self.save_question_accuracy = self.config.get("save_question_accuracy", False)
        if not isinstance(self.save_question_accuracy, bool):
            raise ValueError("save_question_accuracy must be a boolean.")
        self.run_cfg = _mapping(self.config.get("run"), "run")
        self.policy_cfg = _mapping(self.run_cfg.get("policy"), "run.policy")
        self.learner_cfg = _mapping(self.config.get("learner"), "learner")
        algorithm_cfg = _mapping(self.config.get("algorithm", {}), "algorithm")
        from utils.topk_kl import validate_kl_top_k
        validate_kl_top_k(algorithm_cfg.get("kl_top_k", 512))
        self.teacher_sync_interval = resolve_teacher_sync_interval(algorithm_cfg)
        self._teacher_adapter_step = 0
        self.loss_aggregation = algorithm_cfg.get("loss_aggregation", "sequence")
        if not isinstance(self.loss_aggregation, str) or self.loss_aggregation not in ("sequence", "token"):
            raise ValueError("algorithm.loss_aggregation must be 'sequence' or 'token'.")
        self.pipeline = resolve_training_pipeline(self.config)
        self.pipeline_node = self.pipeline.node(node_id)
        self.node_id = self.pipeline_node.node_id
        self.upstream_node_id = self.pipeline.predecessor_of(self.node_id)
        self.plugin_hook = self.pipeline_node.plugin_hook
        self.objective_fn = self.pipeline_node.objective_fn
        self.cpu_offload = self.pipeline_node.cpu_offload
        self.execution_cfg = _mapping(self.learner_cfg.get("execution", {}), "learner.execution")
        if "loss_aggregation" in self.execution_cfg:
            raise ValueError("learner.execution.loss_aggregation is unsupported; use algorithm.loss_aggregation.")
        self.distributed_cfg = _mapping(self.learner_cfg.get("distributed", {}), "learner.distributed")
        self.checkpoint_cfg = _mapping(self.learner_cfg.get("checkpoint", {}), "learner.checkpoint")
        self.save_initial_checkpoint = self.checkpoint_cfg.get("save_initial", False)
        if not isinstance(self.save_initial_checkpoint, bool):
            raise ValueError("learner.checkpoint.save_initial must be a boolean.")
        if "interval_steps" in self.checkpoint_cfg:
            raise ValueError("learner.checkpoint.interval_steps is unsupported; use top-level save_ckpt_interval.")
        self.save_ckpt_interval = self.config.get("save_ckpt_interval", 0)
        if (
            isinstance(self.save_ckpt_interval, bool)
            or not isinstance(self.save_ckpt_interval, int)
            or self.save_ckpt_interval < 0
        ):
            raise ValueError("save_ckpt_interval must be a non-negative integer.")
        self.runtime_cfg = _mapping(self.run_cfg.get("runtime", {}), "run.runtime")
        self.pause_on_cuda_oom_only = bool(self.runtime_cfg.get("pause_on_cuda_oom_only", True))
        if "micro_batch_size" in self.execution_cfg:
            raise ValueError(
                "learner.execution.micro_batch_size has been removed; "
                "FrugalOPL trains exactly one rollout per micro-batch."
            )

        self.rank = int(rank)
        self.world_size = int(world_size)
        configured_gpu_ids = self.learner_cfg.get("gpu_ids", [])
        if not isinstance(configured_gpu_ids, list):
            raise ValueError("learner.gpu_ids must be a list of GPU ids.")
        if gpu_id is None:
            gpu_id = int(configured_gpu_ids[rank]) if rank < len(configured_gpu_ids) else rank
        if isinstance(gpu_id, bool) or not isinstance(gpu_id, int) or gpu_id < 0:
            raise ValueError("gpu_id must be a non-negative integer.")
        if configured_gpu_ids and gpu_id not in configured_gpu_ids:
            raise ValueError("gpu_id must be one of learner.gpu_ids.")
        if gpu_gate is not None and gpu_gate.physical_gpu_id != gpu_id:
            raise ValueError("Learner GPU gate must match the Learner physical gpu_id.")
        self.gpu_id = gpu_id
        self.gpu_gate = gpu_gate if gpu_gate is not None else GpuGate(physical_gpu_id=gpu_id)
        self.round_gate = round_gate
        self._control_group: object | None = None
        self.scheduling_plan = resolve_scheduling(self.config)
        self.device = torch.device(device) if device is not None else self._default_device()
        self.plugin: AlgorithmPlugin | None = None
        self.tokenizer: object | None = None
        self.model: torch.nn.Module | None = None
        self.model_engine: object | None = None
        self.optimizer: object | None = None
        self.lr_scheduler: object | None = None
        from utils.external_teacher import FrozenExternalTeacher, external_teacher_config
        external_cfg = external_teacher_config(self.config)
        controller_data = self.config.get('controller', {}).get('data', {})
        self.external_teacher = (FrozenExternalTeacher(external_cfg, self.device,
                                 controller_data.get('max_prompt_length')) if external_cfg else None)
        self.lora_enabled = bool(_mapping(self.policy_cfg.get("lora", {}), "run.policy.lora").get("enabled", False))
        self.offload_frozen_base_between_turns = self.execution_cfg.get("offload_frozen_base_between_turns", False)
        self.tp_size = self.scheduling_plan.learner_tp
        self.tp_group = None
        if self.tp_size > 1:
            lora = self.policy_cfg.get("lora", {})
            if (self.world_size != len(configured_gpu_ids)
                    or self.config.get("algorithm", {}).get("plugin") != "OPTSPlugin"
                    or self.external_teacher is not None or self.teacher_sync_interval != -1
                    or not self.lora_enabled or lora.get("dropout", 0) != 0
                    or self.cpu_offload or self.offload_frozen_base_between_turns
                    or self.deepspeed_config()["zero_optimization"]["stage"] != 0):
                raise ValueError("Learner TP requires dedicated ZeRO-0 OPTS ranks and frozen self-teaching with dropout-free LoRA.")
        if not isinstance(self.offload_frozen_base_between_turns, bool):
            raise ValueError("learner.execution.offload_frozen_base_between_turns must be boolean.")
        if self.offload_frozen_base_between_turns and (not self.lora_enabled or self.cpu_offload):
            raise ValueError("Frozen-base offload requires LoRA and cpu_offload=false; optimizer buffers stay on GPU.")
        if self.teacher_sync_interval >= 0 and not self.lora_enabled:
            raise ValueError("Teacher synchronization requires run.policy.lora.enabled=true.")
        if self.save_ckpt_interval and not self.lora_enabled:
            raise ValueError("save_ckpt_interval requires run.policy.lora.enabled=true.")
        self.global_step = 0
        # Model/optimizer restoration normally precedes plugin construction.
        # Keep the checkpoint payload until set_plugin can restore its exact
        # logical-step state; None inside the tuple denotes a legacy checkpoint.
        self._pending_algorithm_state: tuple[int, Mapping[str, object] | None] | None = None
        if plugin is not None:
            self.set_plugin(plugin)
        self._restored_state_path: Path | None = None
        self._initialized = False
        self._model_on_gpu = False
        # A stage-zero DeepSpeed low-precision optimizer owns FP32 LoRA
        # masters plus Adam moments independently of ``model.parameters()``.
        # Keeping only the module on CPU would therefore leave several GiB
        # allocated while the Actor needs the card.  Track that second
        # residency domain explicitly rather than assuming ``module.to``
        # covers it.
        self._optimizer_on_gpu = False
        self._model_load_count = 0
        self._model_offload_count = 0
        self._optimizer_load_count = 0
        self._optimizer_offload_count = 0
        # Some PyTorch optimizers deliberately keep scalar bookkeeping (for
        # example Adam's ``step`` counter) on CPU even while their moments are
        # on CUDA.  Remember exactly which persistent tensors originated on
        # CUDA so reactivation does not migrate that valid CPU metadata.
        self._optimizer_cuda_tensor_ids: set[int] = set()

        self.max_batches_per_turn = self.scheduling_plan.learner_batches_per_turn
        self.clip_grad_norm = float(self.execution_cfg.get("clip_grad_norm", 0.0) or 0.0)
        if not math.isfinite(self.clip_grad_norm) or self.clip_grad_norm < 0:
            raise ValueError("learner.execution.clip_grad_norm must be a finite non-negative number.")
        self.max_sequence_length = int(self.learner_cfg.get("max_sequence_length", 0))
        if self.max_sequence_length <= 0:
            raise ValueError("learner.max_sequence_length must be positive.")
        if self.cpu_offload and self.world_size != 1:
            raise ValueError("Learner cpu_offload currently supports exactly one Learner rank.")
        if self.cpu_offload:
            zero = self.deepspeed_config().get("zero_optimization", {})
            if not isinstance(zero, Mapping) or int(zero.get("stage", 0)) != 0:
                raise ValueError("Learner cpu_offload currently requires DeepSpeed ZeRO stage 0.")
        if self.offload_frozen_base_between_turns and int(self.deepspeed_config().get("zero_optimization", {}).get("stage", 0)) != 0:
            raise ValueError("Frozen-base offload currently requires DeepSpeed ZeRO stage 0.")

    def _default_device(self) -> torch.device:
        if torch.cuda.is_available():
            return torch.device("cuda", 0)
        return torch.device("cpu")

    @property
    def kl_top_k(self) -> int:
        from utils.topk_kl import validate_kl_top_k
        return validate_kl_top_k(self.config.get("algorithm", {}).get("kl_top_k", 512))

    def set_plugin(self, plugin: AlgorithmPlugin) -> None:
        if not isinstance(plugin, AlgorithmPlugin):
            raise TypeError("plugin must inherit AlgorithmPlugin.")
        if plugin.requires_frozen_reference and not self.lora_enabled:
            raise ValueError(f"{type(plugin).__name__} requires LoRA to keep its reference Teacher fixed.")
        if plugin.requires_external_teacher and self.external_teacher is None:
            raise ValueError('An external-Teacher plugin requires learner.external_teacher.')
        self.plugin = plugin
        self._restore_plugin_training_state()

    def _restore_plugin_training_state(self) -> None:
        """Apply a queued checkpoint once, after both model and plugin exist."""

        pending = getattr(self, "_pending_algorithm_state", None)
        plugin = getattr(self, "plugin", None)
        if pending is None or plugin is None:
            return
        step, envelope = pending
        if step != self.global_step:
            raise RuntimeError("Pending algorithm checkpoint does not match the current Learner step.")
        state: Mapping[str, object] = {}
        if envelope is not None:
            if envelope.get("plugin_class") != type(plugin).__name__:
                raise RuntimeError("Checkpoint algorithm plugin does not match the configured plugin.")
            state = _mapping(envelope.get("state"), "checkpoint algorithm_state.state")
        # Stateful plugins reject legacy/empty state when resuming a positive
        # step. Stateless plugins retain compatibility with older checkpoints.
        plugin.load_training_state_dict(copy.deepcopy(dict(state)), step=step)
        self._pending_algorithm_state = None

    def _algorithm_checkpoint_state(self) -> dict[str, object] | None:
        plugin = getattr(self, "plugin", None)
        if plugin is None:
            return None
        state = plugin.training_state_dict()
        if not isinstance(state, Mapping):
            raise TypeError("Algorithm training_state_dict() must return a mapping.")
        return {"plugin_class": type(plugin).__name__, "state": copy.deepcopy(dict(state))}

    def _complete_algorithm_training_step(self, metrics: Metrics) -> None:
        """Advance algorithm state from globally aggregated metrics on every rank.

        This runs once per optimizer update, before publishing its checkpoint.
        In particular a K=4 round can cross a 50-step algorithm window without
        waiting for Controller acknowledgement or the next Actor turn.
        """

        plugin = getattr(self, "plugin", None)
        if plugin is None:
            return
        additions = plugin.on_training_step_completed(
            step=self.global_step, metrics=copy.deepcopy(metrics),
        )
        if not isinstance(additions, Mapping):
            raise TypeError("Algorithm on_training_step_completed() must return a metric mapping.")
        for key, value in additions.items():
            if not isinstance(key, str) or not key:
                raise TypeError("Algorithm step diagnostics must use non-empty string names.")
            if key in metrics:
                raise ValueError(f"Algorithm step diagnostics cannot replace an existing metric: {key}.")
            numeric = _metric_number(value)
            if numeric is None:
                raise ValueError(f"Algorithm step diagnostic {key!r} must be a finite scalar.")
            metrics[key] = numeric

    def queue_keys(self) -> dict[str, str]:
        name, prefix = _run_name_and_redis(self.config)
        root = f"{prefix}:{name}"
        return {
            "learner_train": f"{root}:{self.node_id}:train",
            "controller_train_results": f"{root}:controller:train_results",
            "controller_events": f"{root}:controller:events",
        }

    def initialize_engine(self) -> None:
        """Load tokenizer/model/LoRA and wrap trainable parameters in DeepSpeed."""

        if self._initialized:
            return
        self._validate_runtime_memory_before_load()
        model_path = os.path.expanduser(str(self.policy_cfg.get("model_name_or_path", "")))
        if not model_path:
            raise ValueError("run.policy.model_name_or_path must be configured.")
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as error:  # pragma: no cover - runtime dependency failure.
            raise RuntimeError("transformers is required to initialize the Learner.") from error

        dtype = _torch_dtype(self.policy_cfg.get("dtype", "bfloat16"))
        seed = int(self.run_cfg.get("seed", 42))
        random.seed(seed)
        torch.manual_seed(seed)
        from utils.policy_model import policy_model_config_kwargs, policy_model_factory, policy_trust_remote_code
        trust_remote_code = policy_trust_remote_code(self.policy_cfg)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=trust_remote_code)
        model_kwargs: dict[str, object] = {
            "torch_dtype": dtype,
            "trust_remote_code": trust_remote_code,
            # Packed answer probes require a model path that accepts custom
            # 4-D masks; FlashAttention2 does not provide that contract.
            "attn_implementation": "sdpa",
        }
        model_kwargs.update(policy_model_config_kwargs(self.policy_cfg))
        self.model = policy_model_factory(self.policy_cfg).from_pretrained(model_path, **model_kwargs)
        self.model.config.use_cache = False
        self._force_mask_compatible_attention(self.model)
        if bool(self.execution_cfg.get("gradient_checkpointing", True)):
            enable = getattr(self.model, "gradient_checkpointing_enable", None)
            if callable(enable):
                enable()

        self.model = self._attach_or_restore_lora(self.model)
        self._initialize_forward_kl_teacher_adapter()
        if self.tp_size > 1:
            from engine.qwen3_moe_tp import create_tp_group, shard_qwen3_moe
            self.initialize_distributed()
            self.tp_group = create_tp_group(self.tp_size)
            topology = shard_qwen3_moe(self.model, self.tp_group)
        self._validate_model_load_headroom()
        self.model.to(self.device)
        self._model_on_gpu = self.device.type == "cuda"
        self.optimizer = self._build_optimizer(self.model)
        configured_scheduler = self._build_scheduler(self.optimizer)
        self.model_engine, self.optimizer, _unused, engine_scheduler = self._initialize_deepspeed(
            self.model,
            self.optimizer,
            lr_scheduler=configured_scheduler,
        )
        self.lr_scheduler = engine_scheduler if engine_scheduler is not None else configured_scheduler
        self._optimizer_on_gpu = self.device.type == "cuda"
        if self.cpu_offload:
            self._validate_cpu_offload_optimizer_layout()
        self._restore_training_state()
        if self.tp_size > 1:
            print("LEARNER_TP_READY", dict(topology, rank=self.rank, gpu=self.gpu_id,
                  dp_rank=self.rank // self.tp_size, model_bytes=self._model_size_bytes()), flush=True)
        if not self.pause_on_cuda_oom_only:
            self._validate_runtime_memory_after_load()
        if self.cpu_offload or self.offload_frozen_base_between_turns:
            self._offload_model()
        if self.external_teacher is not None:
            self.external_teacher.initialize(self.tokenizer, self._module())
        self._initialized = True

    @staticmethod
    def _force_mask_compatible_attention(model: torch.nn.Module) -> None:
        from utils.policy_model import policy_sdpa_implementation
        implementation = policy_sdpa_implementation(model)
        setter = getattr(model, "set_attn_implementation", None)
        if callable(setter):
            setter(implementation)
            return
        config = getattr(model, "config", None)
        if config is not None and hasattr(config, "_attn_implementation"):
            setattr(config, "_attn_implementation", implementation)

    def _attach_or_restore_lora(self, model: torch.nn.Module) -> torch.nn.Module:
        if not self.lora_enabled:
            return model
        try:
            from peft import LoraConfig, PeftModel, TaskType, get_peft_model
        except ImportError as error:  # pragma: no cover - runtime dependency failure.
            raise RuntimeError("peft is required when run.policy.lora.enabled=true.") from error
        lora_cfg = _mapping(self.policy_cfg.get("lora", {}), "run.policy.lora")
        step, adapter = _latest_lora_adapter(self.config)
        resume_step = int(self.runtime_cfg.get("resume_step", 0))
        if resume_step > 0 and (adapter is None or step < resume_step):
            raise RuntimeError(f"Learner cannot find a published checkpoint at or after resume step {resume_step}.")
        if adapter is not None:
            state_path = adapter.parent / "state" / "trainer_state.pt"
            if not state_path.is_file():
                raise RuntimeError(f"Published checkpoint has no optimizer state: {state_path}")
            try:
                restored = PeftModel.from_pretrained(model, str(adapter), is_trainable=True)
            except Exception as error:
                raise RuntimeError(f"Cannot restore published LoRA checkpoint {adapter}; refusing a fresh adapter.") from error
            else:
                self.global_step = max(self.global_step, step)
                self._restored_state_path = state_path
                return restored
        targets = lora_cfg.get("target_modules", [])
        if not isinstance(targets, (str, Sequence)) or isinstance(targets, bytes) or not targets:
            raise TypeError("run.policy.lora.target_modules must be a nonempty module list or PEFT regex.")
        config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=int(lora_cfg.get("rank", 64)),
            lora_alpha=int(lora_cfg.get("alpha", 128)),
            lora_dropout=float(lora_cfg.get("dropout", 0.0)),
            target_modules=targets if isinstance(targets, str) else [str(name) for name in targets],
            inference_mode=False,
        )
        return get_peft_model(model, config)

    def _build_optimizer(self, model: torch.nn.Module) -> torch.optim.Optimizer:
        raw = self.learner_cfg.get("optimizer", {})
        cfg = _mapping(raw, "learner.optimizer") if raw else {}
        name = str(cfg.get("type", "adamw")).strip().lower()
        learning_rate = float(cfg.get("lr", 1e-5))
        if learning_rate <= 0:
            raise ValueError("learner.optimizer.lr must be positive.")
        parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        if not parameters:
            raise ValueError("Learner model has no trainable parameters.")
        if name == "adamw":
            return torch.optim.AdamW(
                parameters,
                lr=learning_rate,
                betas=tuple(cfg.get("betas", (0.9, 0.999))),
                eps=float(cfg.get("eps", 1e-8)),
                weight_decay=float(cfg.get("weight_decay", 0.0)),
            )
        if name == "adam":
            return torch.optim.Adam(
                parameters,
                lr=learning_rate,
                betas=tuple(cfg.get("betas", (0.9, 0.999))),
                eps=float(cfg.get("eps", 1e-8)),
                weight_decay=float(cfg.get("weight_decay", 0.0)),
            )
        raise ValueError("learner.optimizer.type must be 'adamw' or 'adam'.")

    def _build_scheduler(self, optimizer: torch.optim.Optimizer) -> object | None:
        """Build the small generic scheduler surface supported by Learner.

        Algorithm code does not create or step schedulers.  The framework
        supports a stable constant default plus linear and cosine decay for
        configurations that request them.  Non-constant schedules derive
        their horizon from ``controller.max_steps`` unless ``total_steps`` is
        specified explicitly under ``learner.scheduler``.
        """

        raw = self.learner_cfg.get("scheduler", {})
        cfg = _mapping(raw, "learner.scheduler") if raw else {}
        kind = str(cfg.get("type", "constant")).strip().lower()
        if kind == "constant":
            return None
        if kind not in {"linear", "cosine"}:
            raise ValueError("learner.scheduler.type must be 'constant', 'linear', or 'cosine'.")

        warmup_steps = int(cfg.get("warmup_steps", 0))
        if warmup_steps < 0:
            raise ValueError("learner.scheduler.warmup_steps may not be negative.")
        total_steps_value = cfg.get("total_steps")
        if total_steps_value is None:
            controller = _mapping(self.config.get("controller", {}), "controller")
            total_steps_value = controller.get("max_steps")
        total_steps = int(total_steps_value or 0)
        if total_steps <= 0:
            raise ValueError(
                "A linear or cosine learner.scheduler requires a positive total_steps "
                "or controller.max_steps."
            )
        if warmup_steps >= total_steps:
            raise ValueError("learner.scheduler.warmup_steps must be smaller than total_steps.")
        min_lr_ratio = float(cfg.get("min_lr_ratio", 0.0))
        if not 0.0 <= min_lr_ratio <= 1.0:
            raise ValueError("learner.scheduler.min_lr_ratio must lie in [0, 1].")

        def multiplier(step: int) -> float:
            # LambdaLR evaluates step zero during construction, before the
            # first optimizer update.  That makes warmup's first update use
            # 1 / warmup_steps of the configured learning rate.
            if warmup_steps and step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            progress = min(1.0, (step - warmup_steps) / float(total_steps - warmup_steps))
            if kind == "linear":
                decay = 1.0 - progress
            else:
                decay = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_lr_ratio + (1.0 - min_lr_ratio) * decay

        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=multiplier)

    def deepspeed_config(self) -> dict[str, object]:
        """Build the stage-zero configuration used by this lightweight Learner."""

        dtype = _torch_dtype(self.policy_cfg.get("dtype", "bfloat16"))
        raw = self.learner_cfg.get("deepspeed", {})
        configured = _mapping(raw, "learner.deepspeed") if raw else {}
        configured.pop("gradient_clipping", None)
        if "train_micro_batch_size_per_gpu" in configured:
            raise ValueError(
                "learner.deepspeed.train_micro_batch_size_per_gpu is fixed at 1 and must not be configured."
            )
        result: dict[str, object] = {
            # FrugalOPL deliberately trains one rollout at a time.  This is
            # both the physical model-forward shape and the DeepSpeed batch
            # contract; logical batches are accumulated explicitly below.
            "train_micro_batch_size_per_gpu": 1,
            # Learner performs one optimizer step after the logical batch.
            # It accumulates individual micro-batch backwards explicitly.
            "gradient_accumulation_steps": 1,
            "zero_optimization": {"stage": 0},
            # FrugalOPL owns clipping through learner.execution.clip_grad_norm
            # immediately before the one logical-batch optimizer step.  Keep
            # DeepSpeed's own setting disabled so it cannot clip twice.
            "gradient_clipping": 0.0,
            "bf16": {"enabled": dtype == torch.bfloat16 and self.device.type == "cuda"},
            "fp16": {"enabled": dtype == torch.float16 and self.device.type == "cuda"},
        }
        for key, value in configured.items():
            if key in {"bf16", "fp16", "zero_optimization"} and isinstance(value, Mapping):
                nested = dict(result.get(key, {}))
                nested.update(copy.deepcopy(dict(value)))
                result[key] = nested
            else:
                result[key] = copy.deepcopy(value)
        return result

    def _initialize_deepspeed(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        *,
        lr_scheduler: object | None = None,
    ) -> tuple[object, object, object, object]:
        try:
            import deepspeed
        except ImportError as error:  # pragma: no cover - setup failure.
            raise RuntimeError("DeepSpeed is required to initialize the Learner.") from error
        # DeepSpeed's optimizer wrapper assumes a process group even for one
        # rank.  Establish it from the explicit framework configuration
        # rather than relying on launcher-only MASTER_* environment variables.
        self.initialize_distributed()
        trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
        return deepspeed.initialize(
            model=model,
            model_parameters=trainable,
            optimizer=optimizer,
            lr_scheduler=lr_scheduler,
            config=self.deepspeed_config(),
            dist_init_required=not dist.is_initialized(),
        )

    def _validate_runtime_memory_before_load(self) -> None:
        if self.device.type != "cuda":
            return
        minimum = float(self.runtime_cfg.get("minimum_free_gpu_memory_gb", 3))
        if minimum < 0:
            raise ValueError("run.runtime.minimum_free_gpu_memory_gb must be non-negative.")
        free, _total = self._gpu_memory_info()
        if free < int(minimum * 1024**3):
            raise MemoryError(
                f"Refusing to initialize Learner: GPU has only {free / 1024**3:.2f} GB free; "
                f"the configured minimum free memory is {minimum:.2f} GB."
            )

    def _validate_runtime_memory_after_load(self) -> None:
        if self.device.type != "cuda":
            return
        minimum = float(self.runtime_cfg.get("minimum_free_gpu_memory_gb", 3))
        free, _total = self._gpu_memory_info()
        if free < int(minimum * 1024**3):
            raise MemoryError(
                f"Learner initialization left only {free / 1024**3:.2f} GB free; "
                f"the configured minimum free memory is {minimum:.2f} GB."
            )

    def _gpu_memory_info(self) -> tuple[int, int]:
        physical = os.environ.get("FRUGALOPL_PHYSICAL_GPU_ID", "0")
        command = [
            "nvidia-smi",
            "--id",
            str(physical),
            "--query-gpu=memory.free,memory.total",
            "--format=csv,noheader,nounits",
        ]
        completed = subprocess.run(command, check=True, capture_output=True, text=True)
        fields = [field.strip() for field in completed.stdout.strip().split(",")]
        if len(fields) != 2:
            raise RuntimeError(f"Unexpected nvidia-smi response: {completed.stdout!r}")
        free_mib, total_mib = (int(field) for field in fields)
        return free_mib * 1024**2, total_mib * 1024**2

    def _module(self) -> torch.nn.Module:
        if self.model_engine is not None:
            module = getattr(self.model_engine, "module", None)
            if isinstance(module, torch.nn.Module):
                return module
        if isinstance(self.model, torch.nn.Module):
            return self.model
        raise RuntimeError("Learner model is not initialized.")

    def _model_size_bytes(self) -> int:
        module = self._module()
        return sum(item.numel() * item.element_size() for item in (*module.parameters(), *module.buffers()))

    def _optimizer_for_residency(self) -> object | None:
        """Return the concrete optimizer that owns persistent CUDA tensors.

        DeepSpeed exposes its optimizer through the engine, and that wrapper
        owns the FP32 master weights even when ``self.optimizer`` happens to
        be a separate reference to the same object.  Looking through the
        engine first avoids accidentally inspecting only a user-supplied
        pre-wrap optimizer.
        """

        engine_optimizer = getattr(self.model_engine, "optimizer", None)
        return engine_optimizer if engine_optimizer is not None else self.optimizer

    @staticmethod
    def _optimizer_master_tensors(optimizer: object) -> tuple[torch.Tensor, ...]:
        """Return DeepSpeed's unflattened FP32 master tensors, when present."""

        groups = getattr(optimizer, "fp32_groups", None)
        if groups is None:
            return ()
        if isinstance(groups, (str, bytes)) or not isinstance(groups, Sequence):
            raise TypeError("DeepSpeed optimizer fp32_groups must be a sequence.")
        masters: list[torch.Tensor] = []
        for group in groups:
            if isinstance(group, (str, bytes)) or not isinstance(group, Sequence):
                raise TypeError("DeepSpeed optimizer fp32_groups entries must be sequences.")
            for parameter in group:
                if not isinstance(parameter, torch.Tensor):
                    raise TypeError("DeepSpeed optimizer fp32_groups entries must be tensors.")
                masters.append(parameter)
        return tuple(masters)

    def _validate_cpu_offload_optimizer_layout(self) -> None:
        """Reject a DeepSpeed layout whose aliases cannot be safely migrated.

        The local FP16 stage-zero configuration resolves to DeepSpeed's
        ``FP16_UnfusedOptimizer`` (whose ``fp32_groups`` are independent
        master parameters).  Its model and optimizer tensors can safely move
        between turns while retaining object identities and Adam state.

        DeepSpeed's flattened BF16 optimizer keeps model parameter
        storage as views into CUDA-flat buffers.  Calling ``module.to('cpu')``
        first would break those aliases, so silently attempting a generic
        tensor walk would risk a numerically invalid next update.  Fail before
        a run instead; the user can keep optimizer residency or add a
        dedicated flattened-buffer transfer implementation for that version.
        """

        optimizer = self._optimizer_for_residency()
        if optimizer is None:
            return
        flattened_markers = ("bf16_groups_flat", "bf16_partitioned_groups", "fp32_groups_flat_partition")
        if any(hasattr(optimizer, marker) for marker in flattened_markers):
            raise RuntimeError(
                "Learner cpu_offload requires an unflattened DeepSpeed optimizer layout; "
                "the installed optimizer exposes flattened BF16 parameter buffers."
            )
        # Force structural validation now, before the initial offload rather
        # than after an Actor has already started reserving its own memory.
        self._optimizer_master_tensors(optimizer)

    @staticmethod
    def _move_tensor_storage(tensor: torch.Tensor, device: torch.device) -> None:
        """Move one persistent optimizer tensor without replacing its object.

        Optimizer state is keyed by ``Parameter`` identity.  Mutating ``.data``
        preserves that identity (and DeepSpeed's master-parameter references)
        while releasing the old CUDA allocation after the copy completes.
        """

        if tensor.device == device:
            return
        with torch.no_grad():
            tensor.data = tensor.data.to(device=device, non_blocking=False)
            gradient = tensor.grad
            if gradient is not None:
                gradient.data = gradient.data.to(device=device, non_blocking=False)

    @staticmethod
    def _optimizer_state_tensors(value: object, seen_containers: set[int] | None = None) -> tuple[torch.Tensor, ...]:
        """Flatten state values without traversing parameter dictionary keys."""

        seen = seen_containers if seen_containers is not None else set()
        if isinstance(value, torch.Tensor):
            return (value,)
        if isinstance(value, Mapping):
            identity = id(value)
            if identity in seen:
                return ()
            seen.add(identity)
            tensors: list[torch.Tensor] = []
            # State-map keys are Parameters; they are identities, not state
            # payloads, and must never be copied or replaced here.
            for item in value.values():
                tensors.extend(Learner._optimizer_state_tensors(item, seen))
            return tuple(tensors)
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            identity = id(value)
            if identity in seen:
                return ()
            seen.add(identity)
            tensors: list[torch.Tensor] = []
            for item in value:
                tensors.extend(Learner._optimizer_state_tensors(item, seen))
            return tuple(tensors)
        return ()

    def _optimizer_residency_tensors(self) -> tuple[torch.Tensor, ...]:
        """Return each independently allocated master/state tensor once."""

        optimizer = self._optimizer_for_residency()
        if optimizer is None:
            return ()
        if self.cpu_offload:
            self._validate_cpu_offload_optimizer_layout()
        tensors = list(self._optimizer_master_tensors(optimizer))
        state = getattr(optimizer, "state", None)
        tensors.extend(self._optimizer_state_tensors(state))
        unique: list[torch.Tensor] = []
        seen_tensors: set[int] = set()
        for tensor in tensors:
            identity = id(tensor)
            if identity not in seen_tensors:
                seen_tensors.add(identity)
                unique.append(tensor)
        return tuple(unique)

    def _optimizer_transfer_tensors(self, device: torch.device) -> tuple[torch.Tensor, ...]:
        """Return only state tensors that belong on ``device`` for a turn.

        On offload, discover all CUDA-resident master/state tensors and leave
        CPU bookkeeping scalars untouched.  On activation, replay that exact
        selection.  This matters for stock AdamW, whose non-capturable
        ``step`` tensor is intentionally CPU-resident.
        """

        tensors = self._optimizer_residency_tensors()
        if device.type == "cpu":
            selected = tuple(tensor for tensor in tensors if tensor.device.type == "cuda")
            self._optimizer_cuda_tensor_ids = {id(tensor) for tensor in selected}
            return selected
        if device.type == "cuda":
            return tuple(tensor for tensor in tensors if id(tensor) in self._optimizer_cuda_tensor_ids)
        raise ValueError(f"Unsupported optimizer residency device: {device}.")

    def _optimizer_residency_bytes(self) -> int:
        """Return the extra allocation needed to reactivate an offloaded optimizer."""

        return sum(
            tensor.numel() * tensor.element_size()
            for tensor in self._optimizer_transfer_tensors(self.device)
        )

    def _move_optimizer_residency(self, device: torch.device) -> None:
        """Move DeepSpeed masters and optimizer state as one residency unit."""

        for tensor in self._optimizer_transfer_tensors(device):
            self._move_tensor_storage(tensor, device)

    def _activate_optimizer(self) -> None:
        if not self.cpu_offload or self.device.type != "cuda" or not torch.cuda.is_available() or self._optimizer_on_gpu:
            return
        # Mark first so an exception midway through copies is recoverable by
        # the turn's ``finally: _offload_model()`` cleanup path.
        self._optimizer_on_gpu = True
        self._move_optimizer_residency(self.device)
        self._synchronize_cuda()
        self._optimizer_load_count += 1

    def _offload_optimizer(self) -> None:
        if not self.cpu_offload or self.device.type != "cuda" or not torch.cuda.is_available() or not self._optimizer_on_gpu:
            return
        self._move_optimizer_residency(torch.device("cpu"))
        self._optimizer_on_gpu = False
        self._optimizer_offload_count += 1

    def _activate_model(self) -> float:
        if getattr(self, "offload_frozen_base_between_turns", False):
            return self._transfer_frozen_base(self.device)
        if not self.cpu_offload or self.device.type != "cuda" or not torch.cuda.is_available():
            return 0.0
        if self._model_on_gpu and self._optimizer_on_gpu:
            return 0.0
        # Initialization already checked the configured model budget.  During
        # training, the OOM-only policy must not abort an offload round trip
        # based on a free-memory estimate; real CUDA allocation errors still
        # propagate to the worker's logged exception handler.
        if not self.pause_on_cuda_oom_only:
            self._validate_model_load_headroom()
        started = time.perf_counter()
        if not self._model_on_gpu:
            # Set this before the transfer so an exception during an
            # asynchronous CUDA allocation is still cleaned up by the
            # caller's offload-finally path.
            self._model_on_gpu = True
            self._module().to(self.device)
            self._synchronize_cuda()
        self._activate_optimizer()
        if not self.pause_on_cuda_oom_only:
            self._validate_runtime_memory_after_load()
        self._model_load_count += 1
        return time.perf_counter() - started

    def _offload_model(self) -> float:
        if getattr(self, "offload_frozen_base_between_turns", False):
            self._zero_grad()
            return self._transfer_frozen_base(torch.device("cpu"))
        if not self.cpu_offload or self.device.type != "cuda" or not torch.cuda.is_available():
            return 0.0
        if not self._model_on_gpu and not self._optimizer_on_gpu:
            return 0.0
        self._synchronize_cuda()
        started = time.perf_counter()
        try:
            self._zero_grad()
        finally:
            # The optimizer owns independent FP32 masters and Adam moments;
            # always transfer those even if model gradient clearing or the
            # module transfer reported an error.  The shared GPU gate must
            # never be released with a mostly-offloaded Learner still holding
            # several GiB that the Actor cannot account for.
            try:
                if self._model_on_gpu:
                    self._module().to("cpu")
                    self._model_on_gpu = False
            finally:
                self._offload_optimizer()
                self._synchronize_cuda()
                torch.cuda.empty_cache()
        self._model_offload_count += 1
        return time.perf_counter() - started

    def _frozen_base_parameters(self):
        """Optimizer-owned LoRA storages never move, including BF16 flat views."""
        optimizer = self._optimizer_for_residency()
        owned = set()
        for name in ("bf16_groups", "fp16_groups"):
            for group in getattr(optimizer, name, ()):
                owned.update(id(parameter) for parameter in group)
        for group in getattr(optimizer, "param_groups", ()):
            owned.update(id(parameter) for parameter in group["params"])
        return tuple(parameter for parameter in self._module().parameters()
                     if not parameter.requires_grad and id(parameter) not in owned)

    def _transfer_frozen_base(self, target):
        if self.device.type != "cuda" or not torch.cuda.is_available():
            return 0.0
        target = torch.device(target)
        parameters = [parameter for parameter in self._frozen_base_parameters() if parameter.device != target]
        if not parameters:
            return 0.0
        if target.type == "cuda" and not self.pause_on_cuda_oom_only:
            self._validate_model_load_headroom(frozen_only=True)
        self._synchronize_cuda()
        started = time.perf_counter()
        # Mark before copying so cleanup also handles a partially completed
        # allocation. Frozen buffers are tiny and remain on their GPU.
        self._model_on_gpu = target.type == "cuda"
        with torch.no_grad():
            for parameter in parameters:
                if parameter.grad is not None:
                    raise RuntimeError("A frozen base parameter unexpectedly owns a gradient.")
                self._move_tensor_storage(parameter, target)
        self._synchronize_cuda()
        if target.type == "cpu":
            torch.cuda.empty_cache()
            self._model_offload_count += 1
        else:
            self._model_load_count += 1
            if not self.pause_on_cuda_oom_only:
                self._validate_runtime_memory_after_load()
        elapsed = time.perf_counter() - started
        moved_bytes = sum(parameter.numel() * parameter.element_size() for parameter in parameters)
        print(f"[Learner GPU {self.gpu_id}] Frozen base -> {target}: {moved_bytes/1024**3:.2f} GiB, "
              f"{elapsed:.2f}s; trainable LoRA and optimizer remain on GPU.", flush=True)
        return elapsed

    def _validate_model_load_headroom(self, *, frozen_only: bool = False) -> None:
        """Honor the configured free-memory target before a model moves in."""

        if self.device.type != "cuda" or not torch.cuda.is_available():
            return
        minimum_gb = float(self.runtime_cfg.get("minimum_free_gpu_memory_gb", 3))
        if minimum_gb < 0:
            raise ValueError("run.runtime.minimum_free_gpu_memory_gb must be non-negative.")
        free, _total = self._gpu_memory_info()
        # With sequential CPU offload, model parameters alone are not the
        # whole next-turn allocation: DeepSpeed's FP32 masters and Adam state
        # must return alongside the model.  Count them before any GPU copy so
        # the configured device-wide free-memory target remains intact.
        optimizer_bytes = self._optimizer_residency_bytes() if self.cpu_offload and not self._optimizer_on_gpu else 0
        model_bytes = self._model_size_bytes()
        if frozen_only:
            model_bytes = sum(p.numel() * p.element_size() for p in self._frozen_base_parameters() if p.device != self.device)
        required = int(minimum_gb * 1024**3) + model_bytes + optimizer_bytes
        if free < required:
            raise MemoryError(
                f"Learner model load needs {required / 1024**3:.2f} GB free, "
                f"but GPU has {free / 1024**3:.2f} GB."
            )

    def _require_tokenizer(self) -> object:
        if self.tokenizer is None:
            raise RuntimeError("Learner tokenizer is not initialized.")
        return self.tokenizer

    def _normalize_logical_signals(self, signals: Mapping[str, object]) -> Signals:
        """Expose Actor trajectory fields directly while preserving ``traj``."""

        source: Signals = copy.deepcopy(dict(signals))
        traj = source.get("traj")
        if not isinstance(traj, Mapping):
            raise ValueError("Learner input must contain a trajectory mapping at signals['traj'].")
        trajectory = dict(traj)
        # Token IDs and the rollout-to-prompt mapping are indispensable for
        # any policy update.  Decoded response text and truncation flags are
        # intentionally optional: only the framework answer-probe helper
        # needs them, and Actor plugins remain free to avoid returning them
        # for algorithms that do not use that helper.
        for field in ("prompt_ids", "response_ids", "prompt_indices"):
            if field not in trajectory:
                raise ValueError(f"Learner trajectory is missing required field traj['{field}'].")
        response_ids = _as_ragged_token_list(trajectory["response_ids"], "traj.response_ids")
        prompt_ids = _as_ragged_token_list(trajectory["prompt_ids"], "traj.prompt_ids")
        rollout_count = len(response_ids)
        if rollout_count == 0:
            raise ValueError("Learner input contains no rollout trajectories.")
        if len(prompt_ids) != rollout_count:
            raise ValueError("traj.prompt_ids and traj.response_ids must have the same rollout length.")
        if any(row.numel() == 0 for row in prompt_ids):
            raise ValueError("Every rollout prompt must contain at least one token.")
        if any(row.numel() == 0 for row in response_ids):
            raise ValueError("Every rollout response must contain at least one token.")
        prompt_indices = _tensor_to_python_int_list(
            trajectory["prompt_indices"], length=rollout_count, path="traj.prompt_indices"
        )
        responses: list[str] | None = None
        if "responses" in trajectory:
            raw_responses = trajectory["responses"]
            if not isinstance(raw_responses, Sequence) or isinstance(raw_responses, (str, bytes)):
                raise TypeError("traj.responses must be a sequence of strings.")
            if len(raw_responses) != rollout_count or not all(isinstance(item, str) for item in raw_responses):
                raise ValueError("traj.responses must be a list[str] aligned with traj.response_ids.")
            responses = list(raw_responses)
        truncated: list[bool] | None = None
        if "response_truncated" in trajectory:
            truncated = _tensor_to_python_bool_list(
                trajectory["response_truncated"], length=rollout_count, path="traj.response_truncated"
            )
        questions = source.get("questions")
        answers = source.get("answers")
        if not isinstance(questions, Sequence) or isinstance(questions, (str, bytes)):
            raise TypeError("Learner signals['questions'] must be a sequence.")
        if not isinstance(answers, Sequence) or isinstance(answers, (str, bytes)):
            raise TypeError("Learner signals['answers'] must be a sequence.")
        if len(questions) != len(answers):
            raise ValueError("signals['questions'] and signals['answers'] must have the same length.")
        if any(index < 0 or index >= len(answers) for index in prompt_indices):
            raise ValueError("traj.prompt_indices contains an index outside signals['answers'].")

        source["traj"] = trajectory
        # A Learner plugin sees the generic rollout fields directly.  Keep the
        # nested ``traj`` too for downstream traceability, but do not force
        # algorithm code to drill through it for every token-aligned signal.
        for field in _ROLLOUT_CORE_FIELDS:
            if field in trajectory:
                source[field] = trajectory[field]
        if responses is not None:
            source["responses"] = responses
        source["prompt_ids"] = prompt_ids
        source["response_ids"] = response_ids
        source["prompt_indices"] = torch.tensor(prompt_indices, dtype=torch.long)
        if truncated is not None:
            source["response_truncated"] = torch.tensor(truncated, dtype=torch.bool)
        source["rollout_count"] = rollout_count
        return source

    def _plugin_answer_probe(
        self,
        batch: Signals,
        *,
        probability_difference_threshold: float,
    ) -> Signals:
        """Implement the complete-batch answer-probe capability for a plugin."""

        threshold = float(probability_difference_threshold)
        if not math.isfinite(threshold):
            raise ValueError("probability_difference_threshold must be finite.")
        logical = self._normalize_logical_signals(batch)
        response_ids = _as_ragged_token_list(logical["response_ids"], "response_ids")
        prompt_ids = _as_ragged_token_list(logical["prompt_ids"], "prompt_ids")
        if "responses" not in logical or "response_truncated" not in logical:
            raise ValueError(
                "answer_probe() requires Actor trajectory fields 'responses' and "
                "'response_truncated'. Request both in the Actor plugin_hook."
            )
        responses = list(logical["responses"])
        truncated = _tensor_to_python_bool_list(
            logical["response_truncated"], length=len(response_ids), path="response_truncated"
        )
        prompt_indices = _tensor_to_python_int_list(
            logical["prompt_indices"], length=len(response_ids), path="prompt_indices"
        )
        answers = list(logical["answers"])

        rewards = torch.zeros((len(response_ids),), dtype=torch.float32)
        probabilities = torch.full((len(response_ids), 2), -1.0, dtype=torch.float32)
        to_probe: list[_ProbePlan] = []
        tokenizer = self._require_tokenizer()

        for index, is_truncated in enumerate(truncated):
            answer = answers[prompt_indices[index]]
            if not is_truncated:
                rewards[index] = float(verify_response_answer(responses[index], str(answer)))
                continue
            try:
                probe = _build_answer_probe(tokenizer, answer)
                plan = _ProbePlan(
                    rollout_index=index,
                    prompt_ids=prompt_ids[index],
                    response_ids=response_ids[index],
                    probe=probe,
                )
                total_probe_length = int(
                    plan.prompt_ids.numel()
                    + plan.response_ids.numel()
                    + 2 * len(plan.probe.token_ids)
                )
                if total_probe_length > self.max_sequence_length:
                    # The original rollout exceeded the Learner's declared
                    # policy context budget; treat it like an unrescuable
                    # truncation rather than changing the rollout signal.
                    continue
                to_probe.append(plan)
            except Exception:
                # A failed optional rescue is a normal incorrect truncation.
                # Do not terminate an algorithm run or manufacture a reward.
                continue

        local_results: list[tuple[int, float, float]] = []
        local_indices = self._signal_indices(len(to_probe))
        # A dual-probe mask grows quadratically with sequence length.  It is
        # deliberately one rollout wide, matching the fixed training shape
        # and eliminating any ragged cross-rollout padding.
        for position in local_indices:
            result = self._probe_plan_with_fallback(to_probe[position])
            if result is not None:
                local_results.append(result)

        gathered: list[list[tuple[int, float, float]] | None]
        if _distributed_active() and not getattr(self, "_local_signal_collection", False):
            gathered = [None for _ in range(self.world_size)]
            dist.all_gather_object(gathered, local_results)
        else:
            gathered = [local_results]

        # Every rank receives the same indexed results.  The explicit index
        # restore is what makes output order independent of multi-GPU timing.
        indexed: dict[int, tuple[float, float]] = {}
        for rank_results in gathered:
            for index, start_probability, end_probability in rank_results or []:
                indexed[int(index)] = (float(start_probability), float(end_probability))
        for index, (start_probability, end_probability) in indexed.items():
            if not (math.isfinite(start_probability) and math.isfinite(end_probability)):
                continue
            probabilities[index] = torch.tensor([start_probability, end_probability], dtype=torch.float32)
            rewards[index] = float(end_probability - start_probability > threshold)
        return {"rewards": rewards, "answer_probe_probs": probabilities}

    def _probe_plan_with_fallback(self, plan: _ProbePlan) -> tuple[int, float, float] | None:
        """Run one answer probe, degrading a malformed plan to reward zero."""

        try:
            return self._run_probe_plan(plan)
        except Exception:
            # Answer probing is an optional rescue for truncated reasoning.
            # A single failure must preserve the normal zero-reward outcome
            # without affecting any other rollout.
            return None

    def _run_probe_plan(self, plan: _ProbePlan) -> tuple[int, float, float]:
        """Score one rollout's head/tail gold-answer branches in one forward."""

        module = self._module()
        length = int(plan.prompt_ids.numel() + plan.response_ids.numel() + 2 * len(plan.probe.token_ids))
        if length <= 1:
            raise ValueError("Answer-probe sequences require at least two tokens.")
        configured_limit = int(self.max_sequence_length)
        if length > configured_limit:
            raise ValueError("Answer-probe sequence exceeds learner.max_sequence_length.")
        model_limit = getattr(getattr(module, "config", None), "max_position_embeddings", None)
        if model_limit is not None and length > int(model_limit):
            raise ValueError("Answer-probe sequence exceeds the model position limit.")
        input_ids = torch.empty((1, length), dtype=torch.long, device=self.device)
        position_ids = torch.empty((1, length), dtype=torch.long, device=self.device)
        mask_dtype = self._module_mask_dtype(module)
        blocked = torch.finfo(mask_dtype).min
        # A single dense [1, 1, L, L] mask is necessary for arbitrary branch
        # visibility in stock SDPA.  With no cross-rollout batch dimension,
        # it has no padding rows and stays bounded by one trajectory.
        attention_mask = torch.full(
            (1, 1, length, length),
            blocked,
            dtype=mask_dtype,
            device=self.device,
        )
        prompt_length = int(plan.prompt_ids.numel())
        response_length = int(plan.response_ids.numel())
        probe_length = len(plan.probe.token_ids)
        original_length = prompt_length + response_length
        head_start = original_length
        head_end = head_start + probe_length
        tail_start = head_end
        tail_end = tail_start + probe_length
        if tail_end != length:  # pragma: no cover - defensive invariant.
            raise RuntimeError("Answer-probe sequence length mismatch.")

        input_ids[0, :prompt_length] = plan.prompt_ids.to(self.device, dtype=torch.long)
        input_ids[0, prompt_length:original_length] = plan.response_ids.to(self.device, dtype=torch.long)
        probe_ids = torch.tensor(plan.probe.token_ids, dtype=torch.long, device=self.device)
        input_ids[0, head_start:head_end] = probe_ids
        input_ids[0, tail_start:tail_end] = probe_ids

        # The head branch logically follows only P; the tail branch logically
        # follows P + R.  These rebased positions prevent both response
        # length and the first gold-answer branch leaking through RoPE.
        position_ids[0, :original_length] = torch.arange(original_length, device=self.device)
        position_ids[0, head_start:head_end] = torch.arange(
            prompt_length, prompt_length + probe_length, device=self.device
        )
        position_ids[0, tail_start:tail_end] = torch.arange(
            original_length, original_length + probe_length, device=self.device
        )

        # Start from ordinary causal visibility, then remove the two
        # forbidden physical prefixes.  This gives:
        #   head -> P + causal(head)
        #   tail -> P + R + causal(tail)
        local_mask = attention_mask[0, 0]
        local_mask.triu_(diagonal=1)
        local_mask[head_start:head_end, prompt_length:original_length] = blocked
        local_mask[tail_start:tail_end, head_start:head_end] = blocked

        offsets = torch.tensor(plan.probe.answer_token_positions, device=self.device, dtype=torch.long)
        head_targets = offsets + head_start
        tail_targets = offsets + tail_start
        target_ids = probe_ids.index_select(0, offsets)

        previous_mode = bool(module.training)
        try:
            module.eval()
            with torch.no_grad():
                with self._bounded_sdpa_context():
                    hidden = self._forward_hidden(
                        module,
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        position_ids=position_ids,
                    )
                lm_head = self._lm_head(module)
                head_logits = lm_head(hidden[0].index_select(0, head_targets - 1))
                tail_logits = lm_head(hidden[0].index_select(0, tail_targets - 1))
                head = self._mean_selected_probability(head_logits, target_ids)
                tail = self._mean_selected_probability(tail_logits, target_ids)
                return plan.rollout_index, head, tail
        finally:
            if previous_mode:
                module.train()

    @staticmethod
    def _mean_selected_probability(logits: torch.Tensor, target_ids: torch.Tensor) -> float:
        selected = logits.float().gather(1, target_ids.unsqueeze(1)).squeeze(1)
        probabilities = torch.exp(selected - torch.logsumexp(logits.float(), dim=-1))
        value = float(probabilities.mean().detach().cpu().item())
        if not math.isfinite(value):
            raise ValueError("Answer probe produced a non-finite probability.")
        return value

    @staticmethod
    def _module_mask_dtype(module: torch.nn.Module) -> torch.dtype:
        for parameter in module.parameters():
            if parameter.dtype.is_floating_point:
                return parameter.dtype
        return torch.float32

    def _bounded_sdpa_context(self) -> object:
        """Forbid unsafe math attention in CUDA probes and training.

        A 4-D branch mask is small enough by itself at B=1, but a math SDPA
        fallback can materialize one attention-score matrix per head.  On CUDA
        we therefore accept only Flash or memory-efficient SDPA kernels.  If
        neither accepts the particular mask, the optional probe cleanly falls
        back to reward zero. Training keeps this context active through
        backward so checkpoint recomputation follows the same memory bound.
        """

        if self.device.type != "cuda":
            return nullcontext()
        try:
            from torch.nn.attention import SDPBackend, sdpa_kernel

            return sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION])
        except (ImportError, AttributeError) as error:  # pragma: no cover - older torch.
            raise RuntimeError("CUDA Learner requires Flash or memory-efficient SDPA.") from error

    def _forward_hidden(
        self,
        module: torch.nn.Module,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the decoder backbone without materializing full vocabulary logits."""

        backbone = self._backbone(module)
        outputs = backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=False,
            return_dict=True,
        )
        hidden = getattr(outputs, "last_hidden_state", None)
        if not isinstance(hidden, torch.Tensor):
            raise RuntimeError("Learner backbone did not return last_hidden_state.")
        return hidden

    @staticmethod
    def _backbone(module: torch.nn.Module) -> Callable[..., object]:
        base_getter = getattr(module, "get_base_model", None)
        base = base_getter() if callable(base_getter) else None
        candidate = getattr(base, "model", None)
        if callable(candidate):
            return candidate
        candidate = getattr(module, "model", None)
        if callable(candidate):
            return candidate
        raise RuntimeError("Learner model must expose a decoder backbone at .model.")

    @staticmethod
    def _lm_head(module: torch.nn.Module) -> Callable[[torch.Tensor], torch.Tensor]:
        from utils.policy_model import model_output_head
        return model_output_head(module, worker="Learner")

    def _plugin_collect_logits(
        self,
        batch: Signals,
        *,
        mode: str,
        prompts: Sequence[str] | None,
        prompt_ids: object | None,
        return_signals: Mapping[str, object] | None,
    ) -> Signals:
        """Score a logical batch before training and restore ragged CPU order."""

        if mode not in {"reference", "policy_no_grad"}:
            raise ValueError("Learner signal collection permits only no-gradient compute_logits modes.")
        if prompts is not None and prompt_ids is not None:
            raise ValueError("Use either prompts or prompt_ids, not both.")
        logical = self._normalize_logical_signals(batch)
        total = int(logical["rollout_count"])
        required = _normalize_logit_signals(return_signals)
        overrides: list[torch.Tensor] | None = None
        if prompts is not None:
            if isinstance(prompts, (str, bytes)) or not isinstance(prompts, Sequence):
                raise TypeError("prompts must be a sequence of rendered prompt strings.")
            if len(prompts) != total:
                raise ValueError("Signal-hook prompts must contain one rendered prompt per rollout.")
        if prompt_ids is not None:
            overrides = _as_ragged_token_list(prompt_ids, "prompt_ids")
            if len(overrides) != total:
                raise ValueError("Signal-hook prompt_ids must contain one prompt per rollout.")

        local: list[tuple[int, dict[str, torch.Tensor]]] = []
        with self._bounded_sdpa_context():
            for index in self._signal_indices(total):
                micro_batch = self._build_rollout_micro_batch(logical, index)
                computed = self._plugin_compute_logits(
                    micro_batch,
                    mode=mode,
                    prompts=[prompts[index]] if prompts is not None else None,
                    prompt_ids=[overrides[index]] if overrides is not None else None,
                    return_signals=required,
                )
                local.append((index, {
                    key: value.detach().cpu().squeeze(0).contiguous()
                    for key, value in computed.items()
                }))

        gathered: list[object | None]
        if _distributed_active() and not getattr(self, "_local_signal_collection", False):
            gathered = [None for _ in range(self.world_size)]
            dist.all_gather_object(gathered, local)
        else:
            gathered = [local]
        ordered: list[dict[str, torch.Tensor] | None] = [None] * total
        for rank_results in gathered:
            for index, signals in rank_results or []:
                if not 0 <= index < total or ordered[index] is not None:
                    raise RuntimeError("Learner collected duplicate or invalid rollout indices.")
                ordered[index] = signals
        if any(signals is None for signals in ordered):
            raise RuntimeError("Learner signal collection did not return every rollout.")
        keys = tuple(ordered[0])
        if any(set(signals) != set(keys) for signals in ordered):
            raise RuntimeError("Learner signal collection returned inconsistent fields across rollouts.")
        return {key: [signals[key] for signals in ordered] for key in keys}

    def _signal_indices(self, total):
        if getattr(self, "_local_signal_collection", False):
            return range(total)
        return _balanced_indices(total, self.world_size, self.rank)

    def _plugin_compute_logits(
        self,
        batch: Signals,
        *,
        mode: str | None,
        prompts: Sequence[str] | None,
        prompt_ids: object | None,
        return_signals: Mapping[str, object] | None,
    ) -> Signals:
        """Implement the micro-batch token-signal capability for a plugin."""

        if mode not in {"reference", "policy_no_grad", "policy_grad"}:
            raise ValueError(f"Unsupported compute_logits mode: {mode!r}.")
        if prompts is not None and prompt_ids is not None:
            raise ValueError("Use either prompts or prompt_ids, not both.")
        module = self._module()
        required = _normalize_logit_signals(return_signals)
        prepared = self._prepare_forward_batch(batch, prompts=prompts, prompt_ids=prompt_ids)
        requires_grad = mode == "policy_grad"
        disable_lora = mode == "reference"
        return self._compute_token_signals(
            module,
            prepared,
            required,
            requires_grad=requires_grad,
            disable_lora=disable_lora,
        )

    def _plugin_compute_forward_kl(
        self,
        batch: Signals,
        *,
        teacher_prompts: Sequence[str],
        temperature: float = 1.0,
        token_clip: float | None = None,
        chunk_size: int | None = None,
        _token_scorer: Callable | None = None,
        _score_keys: tuple[str, ...] | None = None,
        _scoring_only: bool = False,
        _include_response_ids: bool = False,
        _teacher_hidden_cache: dict | None = None,
        _frozen_head_fast_path: bool = True,
    ) -> Signals:
        """Score one whole rollout on Student top-k on this rank.

        Unlike collection signals, neither hidden states nor vocabulary
        tensors cross the Worker boundary or enter all_gather_object. The
        Teacher can be recomputed with the same adapter until this logical
        optimizer step finishes. One checkpoint covers the entire head/loss.
        Legacy chunk_size arguments are accepted but do not split sequences.
        """

        from torch.utils.checkpoint import checkpoint
        from utils.forward_kl import forward_kl_token_values

        prompts, temperature, token_clip, chunk_size = _validate_forward_kl_request(
            batch, teacher_prompts, temperature, token_clip, chunk_size,
        )
        if not self.lora_enabled:
            raise ValueError("Forward KL requires LoRA to keep its reference Teacher frozen.")
        if not torch.is_grad_enabled() and not _scoring_only:
            raise RuntimeError("Forward KL must run with gradients enabled for the Student objective.")
        module = self._module()
        if not any(callable(getattr(candidate, "disable_adapter", None)) for candidate in (
            module, getattr(module, "base_model", None),
        )):
            raise RuntimeError("Forward KL reference requires an adapter-disable capability.")
        student_batch = self._prepare_forward_batch(batch, prompts=None, prompt_ids=None)
        teacher_batch = self._prepare_forward_batch(batch, prompts=prompts, prompt_ids=None)
        response_length = int(student_batch["response_ids"].size(1))
        student_prompt_length = int(student_batch["prompt_ids"].size(1))
        teacher_prompt_length = int(teacher_batch["prompt_ids"].size(1))
        head = self._lm_head(module)
        teacher_step = self._forward_kl_teacher_step()
        prior_training = bool(module.training)
        keys = (
            "response_forward_kl", "response_forward_kl_unclipped",
            "response_forward_kl_clipped_fraction",
            "response_student_entropy_nats", "response_teacher_entropy_nats",
        )
        if _score_keys is not None:
            keys = _score_keys
        frozen_linear_head = (
            _frozen_head_fast_path and type(head) is torch.nn.Linear
            and not any(parameter.requires_grad for parameter in head.parameters())
            and not head._forward_hooks and not head._forward_pre_hooks
        )
        if _include_response_ids:
            self._rado_frozen_head_fast_path = frozen_linear_head

        def score_sequence(student_chunk: torch.Tensor, teacher_chunk: torch.Tensor,
                        sampled_ids: torch.Tensor) -> tuple[torch.Tensor, ...]:
            if frozen_linear_head:
                # A plain frozen Linear has no adapters, dropout, hooks or
                # train/eval-dependent behavior. Walking the entire PEFT
                # module tree for every vocabulary chunk is unnecessary.
                with torch.no_grad():
                    teacher_logits = head(teacher_chunk)
                extra = {"response_ids": sampled_ids} if _include_response_ids else {}
                values = (_token_scorer or forward_kl_token_values)(
                    head(student_chunk), teacher_logits, temperature=temperature,
                    token_clip=token_clip, top_k=self.kl_top_k, **extra)
                return tuple(values[key] for key in keys)
            # This closure is executed both now and during checkpoint backward.
            # Reapply Teacher context to the head as well: LoRA may target the
            # output head, so reference hidden states alone are insufficient.
            chunk_prior_training = bool(module.training)
            try:
                module.eval()
                with self._forward_kl_teacher_adapter(module, teacher_step), torch.no_grad():
                    teacher_logits = head(teacher_chunk)
                module.train(not _scoring_only)
                student_logits = head(student_chunk)
                extra = {"response_ids": sampled_ids} if _include_response_ids else {}
                values = (_token_scorer or forward_kl_token_values)(
                    student_logits, teacher_logits, temperature=temperature, token_clip=token_clip,
                    top_k=self.kl_top_k, **extra,
                )
                return tuple(values[key] for key in keys)
            finally:
                module.train(chunk_prior_training)

        try:
            self._load_forward_kl_teacher_adapter(module, teacher_step)
            module.eval()
            cache_key = None
            cached = None
            if _teacher_hidden_cache is not None:
                if self.teacher_sync_interval != -1:
                    raise ValueError('Teacher hidden caching requires the frozen base reference.')
                cache_key = (batch['batch_id'], int(batch['rollout_indices'].item()))
                cached = _teacher_hidden_cache.get(cache_key)
            if cached is not None:
                hidden_cpu, cached_prompt, cached_ids = cached
                if cached_prompt != prompts[0] or not torch.equal(cached_ids, student_batch['response_ids'].cpu()):
                    raise RuntimeError('A RADO cache entry was reused for a different Teacher prefix/response.')
                teacher_hidden = hidden_cpu.to(self.device)
                self._rado_teacher_cache_hits += 1
            else:
                with self._forward_kl_teacher_adapter(module, teacher_step), torch.no_grad():
                    teacher_all_hidden = self._forward_hidden(
                        module, input_ids=teacher_batch["input_ids"],
                        attention_mask=teacher_batch["attention_mask"], position_ids=teacher_batch["position_ids"],
                    )
                    teacher_hidden = teacher_all_hidden[
                        :, teacher_prompt_length - 1:teacher_prompt_length - 1 + response_length, :
                    ].detach()
                if _teacher_hidden_cache is not None:
                    _teacher_hidden_cache[cache_key] = (teacher_hidden.to('cpu', copy=True), prompts[0],
                                                       student_batch['response_ids'].cpu().clone())
                    self._rado_teacher_cache_misses += 1
            module.train(not _scoring_only)
            student_all_hidden = self._forward_hidden(
                module, input_ids=student_batch["input_ids"],
                attention_mask=student_batch["attention_mask"], position_ids=student_batch["position_ids"],
            )
            student_hidden = student_all_hidden[
                :, student_prompt_length - 1:student_prompt_length - 1 + response_length, :
            ]
            args = (student_hidden, teacher_hidden, student_batch["response_ids"])
            values = score_sequence(*args) if _scoring_only else checkpoint(
                score_sequence, *args, use_reentrant=False)
            return {key: value if key == keys[0] else value.detach()
                    for key, value in zip(keys, values, strict=True)}
        finally:
            module.train(prior_training)

    def _plugin_compute_external_forward_kl(self, batch, *, teacher_messages, temperature=1.0):
        from engine.external_distillation import external_forward_kl
        return external_forward_kl(self, batch, teacher_messages=teacher_messages, temperature=temperature)

    def _plugin_compute_external_opts(self, batch, *, teacher_messages, amplitude, clip, position_top_k=None):
        from engine.external_distillation import external_opts
        return external_opts(self, batch, teacher_messages=teacher_messages, amplitude=amplitude, clip=clip,
                             position_top_k=position_top_k)

    def _plugin_compute_rado(self, batch, *, teacher_prompts, eta, scoring_only=False):
        from utils.rado import RADO_KEYS, rado_token_values
        def scorer(student, teacher, **kwargs):
            return rado_token_values(student, teacher, eta=eta, **kwargs)
        with torch.set_grad_enabled(not scoring_only):
            return self._plugin_compute_forward_kl(
                batch, teacher_prompts=teacher_prompts, temperature=1., token_clip=None,
                _token_scorer=scorer,
                _score_keys=RADO_KEYS, _scoring_only=scoring_only, _include_response_ids=True,
                _teacher_hidden_cache=getattr(self, '_rado_teacher_hidden_cache', None),
                _frozen_head_fast_path=bool(self.execution_cfg.get('rado_frozen_head_fast_path', True)))

    def _plugin_collect_rado(self, batch, *, teacher_prompts):
        """Gather only sequence sufficient statistics, never vocabulary tensors."""
        logical = self._normalize_logical_signals(batch)
        total = int(logical['rollout_count'])
        local = []
        with self._bounded_sdpa_context():
            for index in _balanced_indices(total, self.world_size, self.rank):
                micro = self._build_rollout_micro_batch(logical, index)
                values = self._plugin_compute_rado(micro,
                    teacher_prompts=[teacher_prompts[index]], eta=0., scoring_only=True)
                # Float64 accumulation matters for long trajectory log ratios.
                local.append((index, {key: float(value.double().sum().cpu())
                                      for key, value in values.items() if key != 'rado_kl_loss'}))
        gathered = [None]*self.world_size
        if _distributed_active():
            dist.all_gather_object(gathered, local)
        else:
            gathered = [local]
        ordered = [None]*total
        for rows in gathered:
            for index, values in rows:
                if ordered[index] is not None:
                    raise RuntimeError('Duplicate RADO scoring index.')
                ordered[index] = values
        if any(row is None for row in ordered):
            raise RuntimeError('Missing RADO sequence statistics.')
        return {key: torch.tensor([row[key] for row in ordered], dtype=torch.float64)
                for key in ordered[0]}

    def _plugin_compute_tra_v2(self, batch, *, teacher_prompts, amplitude, clip, direction=1, position_top_k=None):
        """Three aligned forwards: frozen ordinary base, privileged base, Student.

        Checkpoint the output-head work so full-vocabulary frozen logits do
        not coexist with the Student logits or persist until backward.
        """
        from torch.utils.checkpoint import checkpoint
        from utils.tra_v2 import TRA_V2_KEYS, prepare_reference, token_values
        from utils.directional_position import POSITION_KEYS, prepare_position_reference, position_token_terms
        keys = TRA_V2_KEYS + (POSITION_KEYS if position_top_k is not None else ())
        if not self.lora_enabled or self.teacher_sync_interval != -1 or not torch.is_grad_enabled():
            raise ValueError('TRA_v2 requires LoRA gradients and frozen base/Teacher.')
        module = self._module()
        if not any(callable(getattr(candidate, 'disable_adapter', None)) for candidate in (
            module, getattr(module, 'base_model', None))):
            raise RuntimeError('TRA_v2 needs an actual adapter-disable capability.')
        head = self._lm_head(module)
        ordinary = self._prepare_forward_batch(batch, prompts=None, prompt_ids=None)
        privileged_batch = self._prepare_forward_batch(batch, prompts=teacher_prompts, prompt_ids=None)
        length = ordinary['response_ids'].shape[1]
        head_chunk = getattr(self, 'execution_cfg', {}).get('tra_v2_head_token_chunk_size', length)
        if type(head_chunk) is not int or head_chunk < 1:
            raise ValueError('tra_v2_head_token_chunk_size must be a positive integer.')
        prior = bool(module.training)
        frozen_linear_head = (
            type(head) is torch.nn.Linear
            and not any(parameter.requires_grad for parameter in head.parameters())
            and not head._forward_hooks and not head._forward_pre_hooks
        )

        def hidden(prepared):
            first = prepared['prompt_ids'].shape[1] - 1
            return self._forward_hidden(module, input_ids=prepared['input_ids'],
                attention_mask=prepared['attention_mask'], position_ids=prepared['position_ids'])[:, first:first + length]

        def references(base_logits, teacher_logits):
            fixed = prepare_reference(base_logits, teacher_logits, top_k=self.kl_top_k)
            position = (prepare_position_reference(base_logits, teacher_logits, top_k=position_top_k)
                        if position_top_k is not None else None)
            return fixed, position

        def scores(logits, fixed, position):
            values = token_values(logits, amplitude=amplitude, clip=clip, direction=direction, **fixed)
            if position is not None:
                values.update(position_token_terms(logits, **position))
            return tuple(values[key] for key in keys)

        def score(current, reference, privileged):
            if frozen_linear_head:
                # A frozen Linear has identical train/eval behavior and no
                # adapter. Avoid walking the PEFT tree once per head chunk.
                with torch.no_grad():
                    base_logits = head(reference)
                    teacher_logits = head(privileged)
                    fixed, position = references(base_logits, teacher_logits)
                    del base_logits, teacher_logits
                return scores(head(current), fixed, position)
            before = bool(module.training)
            try:
                module.eval()
                with self._disable_lora(module), torch.no_grad():
                    base_logits = head(reference)
                    teacher_logits = head(privileged)
                    fixed, position = references(base_logits, teacher_logits)
                    del base_logits, teacher_logits
                module.train()
                return scores(head(current), fixed, position)
            finally:
                module.train(before)

        try:
            module.eval()
            with self._disable_lora(module), torch.no_grad():
                reference = hidden(ordinary).detach()
                privileged = hidden(privileged_batch).detach()
            module.train()
            current = hidden(ordinary)
            # Every response position is still scored. Only temporary output-
            # head tensors are bounded; gradients and token weighting are exact.
            chunks = [checkpoint(score, current[:, start:start + head_chunk],
                                 reference[:, start:start + head_chunk],
                                 privileged[:, start:start + head_chunk], use_reentrant=False)
                      for start in range(0, length, head_chunk)]
            values = tuple(torch.cat([chunk[index] for chunk in chunks], dim=1)
                           for index in range(len(keys)))
            return {key: value if key == TRA_V2_KEYS[0] else value.detach()
                    for key, value in zip(keys, values, strict=True)}
        finally:
            module.train(prior)

    def _plugin_compute_ratio_kl(
        self, batch: Signals, *, teacher_prompts: Sequence[str], temperature: float,
        plausible_fraction: float, chunk_size: int | None, ratio_power: float = 1.0,
    ) -> Signals:
        from utils.ratio_kl import RATIO_KEYS, ratio_kl_scores

        def scorer(student, teacher, *, temperature, token_clip, top_k):
            return ratio_kl_scores(student, teacher, temperature=temperature,
                                   plausible_fraction=plausible_fraction, top_k=top_k, ratio_power=ratio_power)

        return self._plugin_compute_forward_kl(
            batch, teacher_prompts=teacher_prompts, temperature=temperature,
            token_clip=None, chunk_size=chunk_size, _token_scorer=scorer, _score_keys=RATIO_KEYS,
        )

    def _plugin_compute_tcdo(self, batch: Signals, *, teacher_prompts: Sequence[str], state: int,
                             temperature: float, plausible_fraction: float, chunk_size: int | None) -> Signals:
        from utils.tcdo import TCDO_KEYS, tcdo_token_values
        def scorer(student, teacher, *, temperature, token_clip, top_k):
            return tcdo_token_values(student, teacher, state=state, temperature=temperature,
                                     plausible_fraction=plausible_fraction, top_k=top_k)
        return self._plugin_compute_forward_kl(batch, teacher_prompts=teacher_prompts, temperature=temperature,
            token_clip=None, chunk_size=chunk_size, _token_scorer=scorer, _score_keys=TCDO_KEYS)

    def _plugin_compute_tail_suppression(
        self, batch: Signals, *, top_p: float = 0.99, temperature: float = 1.0,
        chunk_size: int | None = None,
    ) -> Signals:
        """Score the exact rollout policy, including a lagged shared-round policy.

        An immutable LoRA snapshot supplies the old student's backbone AND
        output head. Checkpoint the entire response head/loss during backward;
        never transport/cache full distributions or recompute targets from
        the student's changing parameters.
        """

        from torch.utils.checkpoint import checkpoint
        from utils.tail_suppression import tail_suppression_token_values, validate_tail_sup_parameters

        top_p, temperature = validate_tail_sup_parameters(top_p, temperature)
        old_step = batch.get("policy_version")
        if type(old_step) is not int or old_step < 0 or old_step > self.global_step:
            raise ValueError("Tail suppression requires an existing rollout policy_version <= global_step.")
        if batch.get("behavior_version", old_step) != old_step:
            raise ValueError("Tail suppression rollout policy and behavior versions disagree.")
        if not self.lora_enabled or self.teacher_sync_interval != 1:
            raise ValueError("Tail suppression requires LoRA and teacher_sync_interval=1.")
        if not torch.is_grad_enabled():
            raise RuntimeError("Tail suppression requires a differentiable Student objective.")
        module = self._module()
        prepared = self._prepare_forward_batch(batch, prompts=None, prompt_ids=None)
        length = int(prepared["response_ids"].size(1))
        first = int(prepared["prompt_ids"].size(1)) - 1
        head = self._lm_head(module)
        prior_training = bool(module.training)
        keys = ("response_tail_sup_kl", "response_tail_sup_active", "response_tail_sup_head_mass",
                "response_tail_sup_head_size", "response_tail_sup_old_tail_mass", "response_tail_sup_tail_mass",
                "response_tail_sup_entropy", "response_tail_sup_max_probability")

        def score_chunk(student_chunk: torch.Tensor, old_chunk: torch.Tensor) -> tuple[torch.Tensor, ...]:
            chunk_prior_training = bool(module.training)
            try:
                module.eval()
                with self._forward_kl_teacher_adapter(module, old_step), torch.no_grad():
                    old_logits = head(old_chunk)
                module.train()
                values = tail_suppression_token_values(
                    head(student_chunk), old_logits, top_p=top_p, temperature=temperature,
                    top_k=self.kl_top_k,
                )
                return tuple(values[key] for key in keys)
            finally:
                module.train(chunk_prior_training)

        try:
            if old_step > 0:
                self._load_forward_kl_teacher_adapter(module, old_step)
            module.eval()
            with self._forward_kl_teacher_adapter(module, old_step), torch.no_grad():
                old_hidden = self._forward_hidden(
                    module, input_ids=prepared["input_ids"], attention_mask=prepared["attention_mask"],
                    position_ids=prepared["position_ids"],
                )[:, first:first + length, :].detach()
            module.train()
            student_hidden = self._forward_hidden(
                module, input_ids=prepared["input_ids"], attention_mask=prepared["attention_mask"],
                position_ids=prepared["position_ids"],
            )[:, first:first + length, :]
            values = checkpoint(score_chunk, student_hidden, old_hidden, use_reentrant=False)
            return {key: value if key == "response_tail_sup_kl" else value.detach()
                    for key, value in zip(keys, values, strict=True)}
        finally:
            module.train(prior_training)

    def _plugin_compute_ocsd(self, batch: Signals, *, gamma_pos: float, gamma_neg: float, tau: float) -> Signals:
        """Compute Student-top-k OCSD in one whole-response head/loss call."""
        from torch.utils.checkpoint import checkpoint

        from utils.ocsd import ocsd_token_values
        from utils.tensor_signals import require_tensor_batch_field

        correct = require_tensor_batch_field(batch, "ocsd_correct", dtype=torch.bool)
        if correct.shape != (1,):
            raise ValueError("OCSD requires one correctness label per rollout.")
        prepared = self._prepare_forward_batch(batch, prompts=None, prompt_ids=None)
        response_ids = prepared["response_ids"]
        length = response_ids.size(1)
        first = prepared["prompt_ids"].size(1) - 1
        module = self._module()
        head = self._lm_head(module)

        def score_chunk(hidden: torch.Tensor, sampled_ids: torch.Tensor) -> dict[str, torch.Tensor]:
            # Backward can replay this chunk after the surrounding model
            # mode was restored. Match the forward mode of an adapted head.
            restore_eval = isinstance(head, torch.nn.Module) and not head.training
            if restore_eval:
                head.train()
            try:
                return ocsd_token_values(
                    head(hidden), sampled_ids, correct, gamma_pos=gamma_pos, gamma_neg=gamma_neg, tau=tau,
                    top_k=self.kl_top_k,
                )
            finally:
                if restore_eval:
                    head.eval()

        was_training = module.training
        try:
            module.train()
            hidden = self._forward_hidden(
                module, input_ids=prepared["input_ids"], attention_mask=prepared["attention_mask"],
                position_ids=prepared["position_ids"],
            )[:, first:first + length, :]
            return checkpoint(score_chunk, hidden, response_ids, use_reentrant=False)
        finally:
            module.train(was_training)

    def _initialize_forward_kl_teacher_adapter(self) -> None:
        if self.teacher_sync_interval > 0:
            teacher_config = copy.deepcopy(self.model.peft_config["default"])
            teacher_config.inference_mode = True
            self.model.add_adapter(_TEACHER_ADAPTER, teacher_config)

    def _forward_kl_teacher_step(self, step: int | None = None) -> int:
        interval = self.teacher_sync_interval
        if interval < 0:
            return 0
        step = self.global_step if step is None else step
        return step if interval == 0 else step - step % interval

    def _load_forward_kl_teacher_adapter(self, module: torch.nn.Module, step: int) -> None:
        if self.teacher_sync_interval <= 0 or step == self._teacher_adapter_step:
            return
        path = _lora_adapter_root(self.config) / f"step_{step}" / "adapter_lora"
        result = module.load_adapter(str(path), _TEACHER_ADAPTER, is_trainable=False, torch_device="cpu")
        if result.missing_keys or result.unexpected_keys:
            raise RuntimeError(f"Could not load a complete Teacher LoRA adapter from {path}: {result}.")
        self._teacher_adapter_step = step

    @contextmanager
    def _forward_kl_teacher_adapter(self, module: torch.nn.Module, step: int):
        if self.teacher_sync_interval == 0:
            yield
        elif step == 0:
            with self._disable_lora(module):
                yield
        else:
            student_adapter = module.active_adapter
            module.set_adapter(_TEACHER_ADAPTER, inference_mode=True)
            try:
                yield
            finally:
                module.set_adapter(student_adapter)

    def _prepare_forward_batch(
        self,
        batch: Mapping[str, object],
        *,
        prompts: Sequence[str] | None,
        prompt_ids: object | None,
    ) -> dict[str, torch.Tensor]:
        """Prepare one unpadded rollout plus an optional prompt override."""

        response_ids = batch.get("response_ids")
        response_mask = batch.get("response_mask")
        if not isinstance(response_ids, torch.Tensor) or response_ids.ndim != 2:
            raise TypeError("compute_logits() requires a rank-two batch['response_ids'] tensor.")
        if not isinstance(response_mask, torch.Tensor) or tuple(response_mask.shape) != tuple(response_ids.shape):
            raise TypeError("compute_logits() requires response_mask aligned with response_ids.")
        batch_size = int(response_ids.size(0))
        if batch_size != 1:
            raise ValueError(
                "compute_logits() requires exactly one rollout; "
                "FrugalOPL fixes the training micro-batch size at 1."
            )

        if prompts is not None:
            if isinstance(prompts, (str, bytes)) or not isinstance(prompts, Sequence):
                raise TypeError("prompts must be a sequence containing one rendered prompt string.")
            if len(prompts) != 1:
                raise ValueError("prompts must contain exactly one prompt for the one-rollout micro-batch.")
            prompt_tensor = self._encode_prompt(prompts[0]).unsqueeze(0)
            prompt_mask = torch.ones_like(prompt_tensor, dtype=torch.bool)
        elif prompt_ids is not None:
            prompt_list = _as_ragged_token_list(prompt_ids, "prompt_ids")
            if len(prompt_list) != 1:
                raise ValueError("prompt_ids must contain exactly one prompt for the one-rollout micro-batch.")
            prompt_tensor = prompt_list[0].unsqueeze(0)
            prompt_mask = torch.ones_like(prompt_tensor, dtype=torch.bool)
        else:
            prompt_tensor = batch.get("prompt_ids")
            prompt_mask = batch.get("prompt_attention_mask")
            if not isinstance(prompt_tensor, torch.Tensor) or prompt_tensor.ndim != 2:
                raise TypeError("compute_logits() requires a rank-two batch['prompt_ids'] tensor.")
            if not isinstance(prompt_mask, torch.Tensor) or tuple(prompt_mask.shape) != tuple(prompt_tensor.shape):
                raise TypeError("compute_logits() requires prompt_attention_mask aligned with prompt_ids.")
            if int(prompt_tensor.size(0)) != 1:
                raise ValueError("prompt_ids must contain exactly one rollout.")
            prompt_tensor = prompt_tensor.detach().to(device=self.device, dtype=torch.long)
            prompt_mask = prompt_mask.detach().to(device=self.device, dtype=torch.bool)

        if int(prompt_tensor.size(1)) < 1 or int(response_ids.size(1)) < 1:
            raise ValueError("prompt_ids and response_ids must both contain at least one sequence position.")
        if not bool(prompt_mask.all()):
            raise ValueError("compute_logits() receives one unpadded prompt; prompt_attention_mask must be all true.")
        if not bool(response_mask.to(dtype=torch.bool).all()):
            raise ValueError("compute_logits() receives one unpadded response; response_mask must be all true.")

        prompt_tensor = prompt_tensor.to(self.device, dtype=torch.long)
        prompt_mask = prompt_mask.to(self.device, dtype=torch.bool)
        response_tensor = response_ids.detach().to(self.device, dtype=torch.long)
        response_mask = response_mask.detach().to(self.device, dtype=torch.bool)
        input_ids = torch.cat([prompt_tensor, response_tensor], dim=1)
        attention_mask = torch.cat([prompt_mask, response_mask], dim=1)
        sequence_length = int(input_ids.size(1))
        if sequence_length > self.max_sequence_length:
            raise ValueError(
                "compute_logits() sequence length exceeds learner.max_sequence_length "
                f"({sequence_length} > {self.max_sequence_length})."
            )
        model_limit = getattr(getattr(self._module(), "config", None), "max_position_embeddings", None)
        if model_limit is not None and sequence_length > int(model_limit):
            raise ValueError(
                "compute_logits() sequence length exceeds the model position limit "
                f"({sequence_length} > {int(model_limit)})."
            )
        # Both masks are proven all-true above, so positions are simply the
        # contiguous sequence indices.  There is no padded-row adjustment in
        # the fixed single-rollout execution path.
        position_ids = torch.arange(sequence_length, device=self.device, dtype=torch.long).unsqueeze(0)
        return {
            "prompt_ids": prompt_tensor,
            "prompt_attention_mask": prompt_mask,
            "response_ids": response_tensor,
            "response_mask": response_mask,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
        }

    def _encode_prompt(self, prompt: object) -> torch.Tensor:
        tokenizer = self._require_tokenizer()
        if not isinstance(prompt, str):
            raise TypeError("prompts must contain only strings.")
        tokenizer_call = getattr(tokenizer, "__call__", None)
        if not callable(tokenizer_call):
            raise TypeError("Learner tokenizer must be callable to encode prompt overrides.")
        encoded = tokenizer_call(prompt, add_special_tokens=False)
        if not isinstance(encoded, Mapping):
            raise TypeError("Tokenizer prompt output must be a mapping.")
        ids = _tokenizer_result_ids(encoded.get("input_ids"), "prompts[0]")
        if not ids:
            raise ValueError("Prompt overrides may not tokenize to an empty sequence.")
        return torch.tensor(ids, dtype=torch.long)

    def _compute_token_signals(
        self,
        module: torch.nn.Module,
        prepared: Mapping[str, torch.Tensor],
        required: Mapping[str, object],
        *,
        requires_grad: bool,
        disable_lora: bool,
    ) -> Signals:
        """Run one compact policy/reference forward and select requested tokens."""

        response_ids = prepared["response_ids"]
        prompt_length = int(prepared["prompt_ids"].size(1))
        response_length = int(response_ids.size(1))
        prior_training = bool(module.training)
        grad_context = nullcontext() if requires_grad else torch.no_grad()
        adapter_context = self._disable_lora(module) if disable_lora else nullcontext()
        try:
            if requires_grad:
                module.train()
            else:
                module.eval()
            with adapter_context:
                with grad_context:
                    hidden = self._forward_hidden(
                        module,
                        input_ids=prepared["input_ids"],
                        attention_mask=prepared["attention_mask"],
                        position_ids=prepared["position_ids"],
                    )
                    response_hidden = hidden[:, prompt_length - 1 : prompt_length - 1 + response_length, :]
                    return self._signals_from_response_hidden(
                        module,
                        response_hidden=response_hidden,
                        response_ids=response_ids,
                        required=required,
                    )
        finally:
            if prior_training:
                module.train()
            else:
                module.eval()

    @staticmethod
    def _disable_lora(module: torch.nn.Module) -> object:
        """Return PEFT's adapter-disable context, or a harmless no-op context."""

        for candidate in (module, getattr(module, "base_model", None)):
            disable = getattr(candidate, "disable_adapter", None)
            if callable(disable):
                return disable()
        return nullcontext()

    def _signals_from_response_hidden(
        self,
        module: torch.nn.Module,
        *,
        response_hidden: torch.Tensor,
        response_ids: torch.Tensor,
        required: Mapping[str, object],
    ) -> Signals:
        """Compute whole-response statistics without token chunking."""
        from utils.topk_kl import response_token_statistics
        return response_token_statistics(self._lm_head(module), response_hidden, response_ids,
                                         required, kl_top_k=self.kl_top_k)

    def build_micro_batches(self, signals: Mapping[str, object]) -> list[Signals]:
        """Build one unpadded ``[1, sequence_length]`` batch per rollout."""

        logical = self._normalize_logical_signals(signals)
        total = int(logical["rollout_count"])
        return [self._build_rollout_micro_batch(logical, rollout_index) for rollout_index in range(total)]

    def _build_rollout_micro_batch(self, logical: Mapping[str, object], rollout_index: int) -> Signals:
        """Materialize one rollout without collation or token padding."""

        total = int(logical.get("rollout_count", 0))
        if total < 1 or rollout_index < 0 or rollout_index >= total:
            raise ValueError("The rollout index is outside the logical rollout batch.")
        prompts = _as_ragged_token_list(logical.get("prompt_ids"), "prompt_ids")
        responses = _as_ragged_token_list(logical.get("response_ids"), "response_ids")
        prompt = prompts[rollout_index]
        response = responses[rollout_index]
        if prompt.numel() == 0:
            raise ValueError("Every rollout prompt must contain at least one token.")
        if response.numel() == 0:
            raise ValueError("Every rollout response must contain at least one token.")

        # The leading dimension remains explicit for every plugin, but it is
        # permanently one.  Each token belongs to this rollout, so no
        # attention or response padding masks need to be constructed.
        prompt_ids = prompt.to(dtype=torch.long).unsqueeze(0)
        response_ids = response.to(dtype=torch.long).unsqueeze(0)
        prompt_attention_mask = torch.ones_like(prompt_ids, dtype=torch.bool)
        response_mask = torch.ones_like(response_ids, dtype=torch.bool)

        result: Signals = {
            "prompt_ids": prompt_ids,
            "response_ids": response_ids,
            "prompt_attention_mask": prompt_attention_mask,
            "response_mask": response_mask,
            "rollout_indices": torch.tensor([rollout_index], dtype=torch.long),
        }
        for key, value in logical.items():
            if key in {
                "traj",
                "prompt_ids",
                "response_ids",
                "prompt_attention_mask",
                "response_mask",
                "input_ids",
                "attention_mask",
                "rollout_indices",
                "rollout_count",
                "question_accuracies",
            }:
                continue
            result[key] = self._select_rollout_signal_value(
                key,
                value,
                rollout_index=rollout_index,
                total=total,
            )
        result["traj"] = {
            key: result[key]
            for key in _ROLLOUT_CORE_FIELDS
            if key in result
        }
        return result

    def _select_rollout_signal_value(
        self,
        key: str,
        value: object,
        *,
        rollout_index: int,
        total: int,
    ) -> object:
        """Select one rollout and retain its leading batch dimension."""

        # Controller fields are prompt-level metadata even when P happens to
        # equal R, so never infer rollout alignment from their coincidental
        # length.
        if key in {"questions", "answers", "records", "actor_metrics"}:
            return copy.deepcopy(value)
        if isinstance(value, torch.Tensor) and value.ndim > 0 and int(value.size(0)) == total:
            return value.detach().cpu()[rollout_index : rollout_index + 1].contiguous()
        if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or len(value) != total:
            return copy.deepcopy(value)

        selected = value[rollout_index]
        if isinstance(selected, torch.Tensor):
            return selected.detach().cpu().unsqueeze(0).contiguous()
        if isinstance(selected, bool):
            return torch.tensor([selected], dtype=torch.bool)
        if isinstance(selected, int):
            return torch.tensor([selected], dtype=torch.long)
        if isinstance(selected, float):
            return torch.tensor([selected], dtype=torch.float32)
        # Text and arbitrary plugin metadata preserve one item per rollout
        # without pretending that they are tensor-shaped model inputs.
        return copy.deepcopy([selected])

    @staticmethod
    def _centralized_training_metrics(
        plugin_metrics: Mapping[str, object],
        learner_metrics: Mapping[str, object],
    ) -> tuple[Metrics, Metrics]:
        """Build Controller-owned Algorithm and Learner telemetry envelopes.

        Worker processes never write experiment telemetry directly.  The
        result sent over Redis instead carries two unambiguous components for
        the Controller's one SwanLab run:

        * ``algorithm_metrics`` retains every numeric plugin metric and
          exposes the optimizer-facing ``loss`` convention.
        * ``learner_metrics`` contains framework metrics and mirrors the
          logical-batch loss plus Learner-owned gradient telemetry needed to
          interpret an update independently of a particular AlgorithmPlugin.

        ``plugin_metrics`` and ``learner_metrics`` are already scalar-only
        mappings produced by :meth:`_train_micro_batches`; copies make the
        result independent of any later caller mutation.
        """

        algorithm: Metrics = {key: value for key, value in plugin_metrics.items() if key != "objective"}
        learner: Metrics = {key: value for key, value in learner_metrics.items() if key != "objective"}
        loss = _metric_number(algorithm.get("loss"))
        if loss is not None:
            learner["loss"] = loss

        raw_gradient = _metric_number(learner.get("raw_gradient"))
        if raw_gradient is None:
            # ``grad_norm`` predates the explicit raw/post-clip names.  Keep
            # accepting it from legacy Learner results while treating it as
            # the raw, pre-clip value.
            raw_gradient = _metric_number(learner.get("grad_norm"))
        if raw_gradient is not None:
            # ``_train_micro_batches`` samples this after all micro-batch
            # gradients have accumulated and before clipping.  It is useful
            # under both namespaces: Algorithm for optimization diagnostics,
            # Learner for framework execution diagnostics.  ``grad_norm``
            # remains a compatibility alias for ``raw_gradient``.
            algorithm["raw_gradient"] = raw_gradient
            learner["raw_gradient"] = raw_gradient
            algorithm["grad_norm"] = raw_gradient
            learner["grad_norm"] = raw_gradient

        clip_gradient = _metric_number(learner.get("clip_gradient"))
        if clip_gradient is not None:
            # This is sampled after Learner-owned clipping and immediately
            # before the optimizer step.  Algorithm plugins never need to
            # calculate or transport either gradient norm themselves.
            algorithm["clip_gradient"] = clip_gradient
            learner["clip_gradient"] = clip_gradient
        return algorithm, learner

    @staticmethod
    def _validate_question_accuracies(value: object, *, prompt_count: int) -> list[float]:
        """Validate CPU diagnostic metadata without creating model signals."""

        if not isinstance(value, list) or len(value) != prompt_count:
            raise ValueError("question_accuracies must be a list aligned with the batch questions.")
        result: list[float] = []
        for accuracy in value:
            if (
                isinstance(accuracy, bool)
                or not isinstance(accuracy, (int, float))
                or not 0.0 <= accuracy <= 1.0
                or not math.isfinite(accuracy)
            ):
                raise ValueError("question_accuracies must contain finite non-boolean numbers in [0, 1].")
            result.append(float(accuracy))
        return result

    def process_training_batch(self, signals: Mapping[str, object]) -> Signals:
        """Run full-batch signal collection followed by one logical optimizer update."""

        if self.plugin is None:
            raise RuntimeError("Learner training requires an AlgorithmPlugin.")
        prepared = self.plugin.prepare_learner_batch(dict(signals))
        question_accuracies: list[float] | None = None
        if self.save_question_accuracy:
            if "question_accuracies" not in prepared:
                raise ValueError("save_question_accuracy=true requires Actor question_accuracies metadata.")
            question_accuracies = self._validate_question_accuracies(
                prepared.pop("question_accuracies"), prompt_count=len(prepared["questions"])
            )
        elif "question_accuracies" in prepared:
            raise ValueError("question_accuracies metadata is unsupported when save_question_accuracy=false.")
        trajectory = prepared.get("traj")
        response_ids = trajectory.get("response_ids") if isinstance(trajectory, Mapping) else None
        if isinstance(response_ids, list) and not response_ids:
            return self._training_result(
                prepared, {}, {"train_rollouts": 0, "optimizer_steps": 0},
                rollout_count=0, question_accuracies=question_accuracies,
            )
        logical = self._normalize_logical_signals(prepared)
        if getattr(self.plugin, 'max_updates', None) is not None and type(self.plugin).__name__ == 'RADOPlugin':
            return self._process_rado_training_batch(logical, question_accuracies=question_accuracies)
        with _learner_plugin_scope(self, phase="collect"):
            additions = getattr(self.plugin, self.plugin_hook)(copy.deepcopy(logical))
        if not isinstance(additions, Mapping):
            raise TypeError(f"Learner plugin_hook {self.plugin_hook!r} must return a mapping of new signals.")
        if not all(isinstance(key, str) for key in additions):
            raise TypeError(f"Learner plugin_hook {self.plugin_hook!r} must return string signal names.")
        if "question_accuracies" in additions:
            raise ValueError("Learner plugins may not produce reserved question_accuracies diagnostic metadata.")
        collisions = sorted(key for key in additions if key in logical)
        if collisions:
            raise ValueError(
                f"Learner plugin_hook {self.plugin_hook!r} may only return new fields; it cannot replace "
                f"an upstream signal: {collisions}."
            )
        enriched: Signals = dict(logical)
        enriched.update(dict(additions))
        micro_batches = self.build_micro_batches(enriched)
        comparison_cfg = self.learner_cfg.get("gradient_comparison", {})
        if comparison_cfg.get("enabled", False):
            from utils.gradient_comparison import train_with_gradient_comparison
            metrics, raw_learner_metrics = train_with_gradient_comparison(self, logical, micro_batches)
        else:
            metrics, raw_learner_metrics = self._train_micro_batches(micro_batches)
        return self._training_result(
            logical, metrics, raw_learner_metrics,
            rollout_count=int(logical["rollout_count"]), question_accuracies=question_accuracies,
        )

    def _process_rado_training_batch(self, logical, *, question_accuracies):
        use_cache = bool(self.execution_cfg.get('rado_cache_teacher_hidden', True))
        self._rado_teacher_hidden_cache = {} if use_cache else None
        self._rado_teacher_cache_hits = self._rado_teacher_cache_misses = 0
        try:
            return self._process_rado_training_batch_impl(logical, question_accuracies=question_accuracies)
        finally:
            # No old window's activations survive the handoff to Actors.
            self._rado_teacher_hidden_cache = None

    def _process_rado_training_batch_impl(self, logical, *, question_accuracies):
        """Reuse one immutable rollout batch, stopping at evaluation boundaries.

        Only real optimizer updates advance global_step. A rejected direction
        produces a diagnostic result and asks Controller for fresh rollouts.
        """
        controller_cfg = self.config.get('controller', {})
        remaining = int(controller_cfg['max_steps']) - self.global_step
        interval = self.config.get('eval_interval', 0)
        if interval:
            remaining = min(remaining, interval-self.global_step % interval)
        limit = min(self.plugin.max_updates, remaining)
        updates, decisions = [], []
        storage = self.run_cfg.get('storage', {})
        root = Path(storage.get('output_root', 'outputs')) / self.run_cfg['name'] / 'rado_batches'
        batch_dir = root / logical['batch_id']
        if self.rank == 0:
            batch_dir.mkdir(parents=True, exist_ok=True)
            torch.save(_deep_cpu_detach(logical), batch_dir/'rollout.pt')
            # Retain compact audits for all batches; raw trajectories for the
            # latest two windows suffice for immediate debugging/resumption.
            older = sorted(root.glob('train-*/rollout.pt'))[:-2]
            for path in older:
                path.unlink()
        for reuse in range(limit):
            with _learner_plugin_scope(self, phase='collect'):
                additions = self.plugin.collect_learner_signals(copy.deepcopy(logical))
            decision = dict(additions['rado_decision'])
            decision['optimizer_step_before'] = self.global_step
            decisions.append(decision)
            if self.rank == 0:
                audit = {'decision': decision, 'statistics': additions['rado_audit'],
                         'rewards': additions['rado_rewards'].tolist(),
                         'log_weights': additions['rado_log_weights'].tolist()}
                (batch_dir/f'decision_{reuse}.json').write_text(json.dumps(audit, allow_nan=False), encoding='utf-8')
                print('[RADO] '+json.dumps(decision, allow_nan=False), flush=True)
            if decision['eta'] == 0:
                break
            enriched = {**logical, **additions}
            # Large batch-only audit lists need not be replicated into each
            # micro-batch. Keep the scalar direction diagnostics for losses.
            enriched.pop('rado_audit')
            metrics, raw = self._train_micro_batches(self.build_micro_batches(enriched))
            raw['rado_teacher_cache_hits_per_rank'] = self._rado_teacher_cache_hits
            raw['rado_teacher_cache_misses_per_rank'] = self._rado_teacher_cache_misses
            raw['rado_frozen_head_fast_path'] = int(getattr(self, '_rado_frozen_head_fast_path', False))
            if int(raw['optimizer_steps']) != 1:
                raise RuntimeError('An accepted RADO direction did not produce exactly one optimizer update.')
            result = self._training_result(logical, metrics, raw,
                rollout_count=int(logical['rollout_count']), question_accuracies=question_accuracies)
            updates.append(result)
        if updates:
            result = copy.deepcopy(updates[-1])
        else:
            result = self._training_result(logical, {}, {'optimizer_steps': 0, 'logical_steps': 0},
                rollout_count=int(logical['rollout_count']), question_accuracies=question_accuracies)
        result.update(optimizer_steps=len(updates), logical_steps=len(updates),
                      update_results=updates, rado_decisions=decisions)
        return _deep_cpu_detach(result)

    def _training_result(
        self,
        logical: Mapping[str, object],
        metrics: Metrics,
        raw_learner_metrics: Metrics,
        *,
        rollout_count: int,
        question_accuracies: list[float] | None,
    ) -> Signals:
        algorithm_metrics, learner_metrics = self._centralized_training_metrics(
            metrics,
            raw_learner_metrics,
        )
        result: Signals = {
            "global_step": self.global_step,
            "rollout_count": rollout_count,
            "optimizer_steps": int(raw_learner_metrics["optimizer_steps"]),
            "logical_steps": int(raw_learner_metrics.get("logical_steps", raw_learner_metrics["optimizer_steps"])),
            # ``metrics`` remains the legacy algorithm-metric name for
            # existing result consumers.  New Controller code should prefer
            # the explicit centralized ``algorithm_metrics`` envelope.
            "metrics": metrics,
            "algorithm_metrics": algorithm_metrics,
            "learner_metrics": learner_metrics,
        }
        if question_accuracies is not None:
            result["question_accuracies"] = list(question_accuracies)
        # Preserve upstream Worker telemetry for the Controller's single
        # experiment run and for local JSON history.  All values are detached
        # below before the result crosses Redis.
        metric_keys = ["batch_id", "policy_version", "actor_metrics"]
        metric_keys.extend(f"{node.node_id}_metrics" for node in self.pipeline.teacher_nodes)
        for key in metric_keys:
            if key in logical:
                result[key] = copy.deepcopy(logical[key])
        if isinstance(logical.get("timing"), Mapping):
            # Framework timing is transport metadata, not an algorithm signal;
            # return it verbatim so Controller can persist the whole path.
            result["timing"] = copy.deepcopy(dict(logical["timing"]))
        return _deep_cpu_detach(result)  # type: ignore[return-value]

    def _train_micro_batches(self, micro_batches: Sequence[Signals], *, gradient_observer=None,
                             probe_only: bool = False) -> tuple[Metrics, Metrics]:
        with self._bounded_sdpa_context():
            return self._train_micro_batches_impl(micro_batches, gradient_observer=gradient_observer,
                                                 probe_only=probe_only)

    def _train_micro_batches_impl(self, micro_batches: Sequence[Signals], *, gradient_observer=None,
                                  probe_only: bool = False) -> tuple[Metrics, Metrics]:
        if probe_only and gradient_observer is None:
            raise ValueError("A gradient-only pass requires an observer.")
        if not micro_batches:
            raise ValueError("A logical training batch must contain at least one micro-batch.")
        for batch in micro_batches:
            response_ids = batch.get("response_ids")
            if not isinstance(response_ids, torch.Tensor) or response_ids.ndim != 2:
                raise TypeError("Each physical training batch must contain a rank-two response_ids tensor.")
            if int(response_ids.size(0)) != 1:
                raise RuntimeError(
                    "Learner invariant violated: each physical training batch must contain exactly one rollout."
                )
        total_rollouts = len(micro_batches)
        token_aggregation = self.loss_aggregation == "token"
        response_token_total = sum(int(batch["response_ids"].numel()) for batch in micro_batches)
        if token_aggregation:
            if response_token_total == 0:
                raise ValueError("Token loss aggregation requires at least one response token.")
            if self.world_size > 1 and (
                not _distributed_active() or dist.get_world_size() != self.world_size
            ):
                raise RuntimeError("Token loss aggregation requires the complete Learner process group.")
            # Validate the real optimizer gradient layout before any backward.
            # Unsupported wrappers must not silently normalize model.grad when
            # the optimizer actually consumes a separate accumulation buffer.
            self._optimizer_gradient_state(strict=True)
        tp_size = getattr(self, "tp_size", 1)
        replicas = self.world_size // tp_size
        replica_rank = self.rank // tp_size
        slots = math.ceil(len(micro_batches) / replicas)
        metric_sums: dict[str, float] = {}
        metric_weights: dict[str, float] = {}
        objective_sum = 0.0
        objective_weight = 0.0
        local_valid_tokens = 0
        local_update_tokens = 0
        counted_rollouts = 0
        self._zero_grad()

        for slot in range(slots):
            micro_index = slot * replicas + replica_rank
            if micro_index < len(micro_batches):
                batch = _move_tensors_to_device(micro_batches[micro_index], self.device)
                if not isinstance(batch, dict):  # pragma: no cover - recursive helper invariant.
                    raise RuntimeError("Learner failed to materialize a micro-batch mapping.")
                with _learner_plugin_scope(self, phase="objective"):
                    computed = getattr(self.plugin, self.objective_fn)(batch)  # type: ignore[union-attr]
                if isinstance(computed, ObjectiveResult):
                    objective, raw_metrics = computed
                    needs_update_backward = computed.requires_optimizer_step
                    valid_token_count = self._objective_valid_token_count(computed, batch)
                    local_valid_tokens += valid_token_count
                    if not isinstance(computed.requires_optimizer_step, bool):
                        raise TypeError("requires_optimizer_step must be a boolean")
                    if computed.requires_optimizer_step:
                        local_update_tokens += valid_token_count
                    token_weighted_metrics = computed.token_weighted_metrics
                    counted_rollouts += 1
                elif isinstance(computed, tuple) and len(computed) == 2:
                    needs_update_backward = True
                    if token_aggregation:
                        raise TypeError(
                            "Token loss aggregation requires ObjectiveResult with valid_token_count; "
                            "legacy (objective, metrics) results support sequence aggregation only."
                        )
                    objective, raw_metrics = computed
                    valid_token_count = None
                    token_weighted_metrics = frozenset()
                else:
                    raise TypeError("Learner objectives must return ObjectiveResult or (objective, metrics).")
                if not isinstance(objective, torch.Tensor) or objective.numel() != 1:
                    raise TypeError(f"Learner objective_fn {self.objective_fn!r} must return one scalar torch.Tensor objective.")
                if not objective.requires_grad:
                    raise ValueError(f"Learner objective_fn {self.objective_fn!r} must return a differentiable objective tensor.")
                if not isinstance(raw_metrics, Mapping):
                    raise TypeError(f"Learner objective_fn {self.objective_fn!r} metrics must be a mapping.")
                # DDP/DeepSpeed averages rank gradients.  Token mode first
                # scales by the known response length upper bound, then fixes
                # the denominator after the actual finite masks are known.
                # This avoids backpropagating an unnormalized token sum.
                weight = float(valid_token_count) if token_aggregation else 1.0
                denominator = response_token_total if token_aggregation else total_rollouts
                # TP peers contribute disjoint parts of each LoRA gradient.
                # The world average must sum those parts before averaging DP.
                scale = self.world_size * weight / float(denominator)
                if needs_update_backward:
                    self._backward(-objective * scale)
                else:
                    if float(objective.detach().item()) != 0.0:
                        raise ValueError('An objective without an optimizer update must be exactly zero.')
                    # Preserve every rank's backward/collective slot without
                    # differentiating a zero loss through the full backbone.
                    self._backward(self._dummy_loss())
                objective_sum += float(objective.detach().float().cpu().item()) * weight
                objective_weight += weight
                for key, value in raw_metrics.items():
                    name = str(key)
                    if name == "objective":
                        continue
                    numeric = _metric_number(value)
                    if numeric is None:
                        continue
                    metric_weight = weight if token_aggregation and (name == "loss" or name.endswith("_loss")) else 1.0
                    if name in token_weighted_metrics:
                        metric_weight = float(valid_token_count)
                    metric_sums[name] = metric_sums.get(name, 0.0) + numeric * metric_weight
                    metric_weights[name] = metric_weights.get(name, 0.0) + metric_weight
            else:
                # Every rank must participate in the same number of DDP
                # backwards.  A zero graph over trainable params provides the
                # required collective without affecting the logical gradient.
                self._backward(self._dummy_loss())

        global_valid_tokens: int | None = None
        if token_aggregation:
            token_count = torch.tensor([local_valid_tokens, local_update_tokens], dtype=torch.int64, device=self.device)
            if self.rank % tp_size:
                token_count.zero_()  # Count each TP replica's samples once.
            if _distributed_active():
                dist.all_reduce(token_count, op=dist.ReduceOp.SUM)
            global_valid_tokens = int(token_count[0].item())
            global_update_tokens = int(token_count[1].item())
            if global_valid_tokens == 0:
                self._zero_grad()
            else:
                gradients, _loss_scale = self._optimizer_gradient_state(strict=True)
                correction = response_token_total / float(global_valid_tokens)
                with torch.no_grad():
                    for gradient in gradients:
                        gradient.mul_(correction)

        # Capture the norm after every micro-batch contribution has been
        # accumulated and before optional clipping.  This is the only point
        # where a meaningful logical-batch raw gradient exists.  Keep the
        # ordering explicit: raw -> clip -> clipped -> optimizer step.
        advance_step = global_valid_tokens != 0
        did_update = advance_step and (not token_aggregation or global_update_tokens > 0)
        raw_gradient = self._gradient_norm() if did_update else 0.0
        if gradient_observer is not None:
            gradient_observer(self, objective_sum, objective_weight)
        if probe_only:
            # No clipping, optimizer/scheduler update, plugin-state advance or
            # adapter publication is allowed for a diagnostic objective.
            self._zero_grad()
            return {}, {"optimizer_steps": 0}
        if did_update:
            self._clip_gradients()
        clip_gradient = self._gradient_norm() if did_update else 0.0
        if did_update:
            self._step()
        if advance_step:
            self.global_step += 1
        if _distributed_active():
            gathered: list[object | None] = [None for _ in range(self.world_size)]
            dist.all_gather_object(
                gathered,
                {
                    "objective_sum": objective_sum,
                    "objective_weight": objective_weight,
                    "metric_sums": metric_sums,
                    "metric_weights": metric_weights,
                    "valid_tokens": local_valid_tokens,
                    "counted_rollouts": counted_rollouts,
                },
            )
            objective_sum = 0.0
            objective_weight = 0.0
            metric_sums = {}
            metric_weights = {}
            local_valid_tokens = 0
            counted_rollouts = 0
            for item in gathered[::tp_size]:
                if not isinstance(item, Mapping):
                    raise RuntimeError("Learner metric gather returned an invalid payload.")
                objective_sum += float(item.get("objective_sum", 0.0))
                objective_weight += float(item.get("objective_weight", 0.0))
                local_valid_tokens += int(item.get("valid_tokens", 0))
                counted_rollouts += int(item.get("counted_rollouts", 0))
                remote_sums = item.get("metric_sums", {})
                remote_weights = item.get("metric_weights", {})
                if not isinstance(remote_sums, Mapping) or not isinstance(remote_weights, Mapping):
                    raise RuntimeError("Learner metric gather returned invalid metric mappings.")
                for key, value in remote_sums.items():
                    name = str(key)
                    metric_sums[name] = metric_sums.get(name, 0.0) + float(value)
                for key, value in remote_weights.items():
                    name = str(key)
                    metric_weights[name] = metric_weights.get(name, 0.0) + float(value)
        metrics: Metrics = {
            key: metric_sums[key] / metric_weights[key]
            for key in sorted(metric_sums)
            if metric_weights[key] > 0
        }
        metrics["loss"] = -(objective_sum / objective_weight) if objective_weight > 0 else 0.0
        if advance_step:
            self._complete_algorithm_training_step(metrics)
        adapter_path = self._maybe_publish_adapter() if advance_step else None
        if (
            did_update and self.teacher_sync_interval > 0
            and self.global_step % self.teacher_sync_interval == 0
            and _distributed_active()
        ):
            # All ranks must see the published snapshot before the next step.
            dist.barrier()
        learner_metrics: Metrics = {
            "train_rollouts": float(total_rollouts),
            "micro_batches": float(len(micro_batches)),
            "kl_top_k": float(self.kl_top_k),
            "optimizer_steps": float(did_update),
            "logical_steps": float(advance_step),
            "lr": self._current_lr(),
            # ``grad_norm`` remains the public compatibility spelling for
            # the pre-clip global L2 norm.  New consumers should use the
            # explicit raw/post-clip fields.
            "raw_gradient": raw_gradient,
            "clip_gradient": clip_gradient,
            "grad_norm": raw_gradient,
            "loss_aggregation": self.loss_aggregation,
        }
        if global_valid_tokens is not None:
            learner_metrics["objective_valid_tokens"] = float(global_valid_tokens)
        elif counted_rollouts == total_rollouts:
            learner_metrics["objective_valid_tokens"] = float(local_valid_tokens)
        if adapter_path:
            learner_metrics["lora_path"] = adapter_path
        return metrics, learner_metrics

    def _zero_grad(self) -> None:
        engine_optimizer = getattr(self.model_engine, "optimizer", None)
        optimizer = engine_optimizer if engine_optimizer is not None else self.optimizer
        zero_grad = getattr(optimizer, "zero_grad", None)
        if callable(zero_grad):
            try:
                zero_grad(set_to_none=True)
            except TypeError:
                zero_grad()
            return
        self._module().zero_grad(set_to_none=True)

    def _backward(self, loss: torch.Tensor) -> None:
        if self.model_engine is not None:
            backward = getattr(self.model_engine, "backward", None)
            if callable(backward):
                loss = self._engine_backward_loss(loss)
                backward(loss)
                return
        loss.backward()

    def _engine_backward_loss(self, loss: torch.Tensor) -> torch.Tensor:
        """Apply the unfused loss scale exactly once across DeepSpeed APIs.

        Legacy engines delegate to optimizer.backward, which scales the loss.
        DeepSpeed 0.19.7 instead uses Tensor.backward for stage zero, but the
        unfused optimizer still unscales at step. Keep the engine's reduction
        hooks while supplying the missing scale for this verified API.
        """

        optimizer = self._optimizer_for_residency()
        backend_types = {(cls.__module__, cls.__name__) for cls in type(optimizer).__mro__}
        if ("deepspeed.runtime.fp16.unfused_optimizer", "FP16_UnfusedOptimizer") not in backend_types:
            return loss
        loss_scale = float(getattr(optimizer, "loss_scale", 1.0))
        if not math.isfinite(loss_scale) or loss_scale <= 0:
            raise ValueError("DeepSpeed FP16 loss_scale must be finite and positive.")
        if loss_scale == 1.0:
            return loss
        if callable(getattr(self.model_engine, "_do_optimizer_backward", None)):
            # The older engine explicitly invokes the optimizer's scaler.
            return loss
        import deepspeed

        if deepspeed.__version__ != "0.19.7":
            raise RuntimeError(
                f"Unverified DeepSpeed {deepspeed.__version__} unfused loss-scaling API; "
                "refusing an update that could apply loss_scale twice or omit it."
            )
        if getattr(self.model_engine, "torch_autocast_z0_gradscaler", None) is not None:
            raise RuntimeError("Unfused loss scaling cannot be combined with a Torch autocast scaler.")
        return loss.float() * loss_scale

    def _step(self) -> None:
        if self.model_engine is not None:
            step = getattr(self.model_engine, "step", None)
            if callable(step):
                step()
                return
        if self.optimizer is None:
            raise RuntimeError("Learner optimizer is not initialized.")
        step = getattr(self.optimizer, "step", None)
        if not callable(step):
            raise RuntimeError("Learner optimizer does not provide step().")
        step()
        if self.lr_scheduler is not None:
            scheduler_step = getattr(self.lr_scheduler, "step", None)
            if callable(scheduler_step):
                scheduler_step()

    def _trainable_parameters(self) -> list[torch.nn.Parameter]:
        parameters = [parameter for parameter in self._module().parameters() if parameter.requires_grad]
        if not parameters:
            raise RuntimeError("Learner has no trainable parameters.")
        return parameters

    @staticmethod
    def _objective_valid_token_count(result: ObjectiveResult, batch: Mapping[str, object]) -> int:
        """Validate a plugin's exact final-mask count without inferring a weight."""

        value = result.valid_token_count
        if isinstance(value, torch.Tensor):
            integer_dtypes = {torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64}
            if value.ndim != 0 or value.requires_grad or value.dtype not in integer_dtypes:
                raise TypeError("ObjectiveResult.valid_token_count must be a detached scalar integer tensor or int.")
            count = int(value.item())
        elif isinstance(value, int) and not isinstance(value, bool):
            count = value
        else:
            raise TypeError("ObjectiveResult.valid_token_count must be a detached scalar integer tensor or int.")
        mask = batch.get("response_mask")
        response_ids = batch.get("response_ids")
        if (
            not isinstance(mask, torch.Tensor)
            or not isinstance(response_ids, torch.Tensor)
            or tuple(mask.shape) != tuple(response_ids.shape)
        ):
            raise TypeError("ObjectiveResult requires a response_mask aligned with response_ids.")
        available = int(mask.to(dtype=torch.bool).sum().item())
        if not 0 <= count <= available:
            raise ValueError("ObjectiveResult.valid_token_count must be between zero and response_mask.sum().")
        return count

    @staticmethod
    def _unique_gradient_tensors(gradients: Sequence[torch.Tensor]) -> tuple[torch.Tensor, ...]:
        """Keep each dense buffer view once and reject overlapping aliases."""

        unique: list[torch.Tensor] = []
        spans: dict[tuple[str, int | None], list[tuple[int, int, tuple[object, ...]]]] = {}
        for gradient in gradients:
            if not isinstance(gradient, torch.Tensor) or not gradient.is_floating_point():
                raise TypeError("Optimizer gradient buffers must be floating-point tensors.")
            if gradient.layout != torch.strided:
                raise RuntimeError("Logical-batch gradient normalization requires dense gradient buffers.")
            if gradient.numel() == 0:
                continue
            start = gradient.data_ptr()
            span_elements = 1 + sum((size - 1) * stride for size, stride in zip(gradient.shape, gradient.stride()))
            end = start + span_elements * gradient.element_size()
            view = (start, tuple(gradient.shape), gradient.stride(), gradient.dtype)
            device = (gradient.device.type, gradient.device.index)
            previous = spans.setdefault(device, [])
            if any(view == prior_view for _prior_start, _prior_end, prior_view in previous):
                continue
            if any(start < prior_end and prior_start < end for prior_start, prior_end, _prior_view in previous):
                raise RuntimeError("Optimizer gradient buffers contain overlapping aliases; refusing repeated normalization.")
            previous.append((start, end, view))
            unique.append(gradient)
        return tuple(unique)

    def _optimizer_gradient_state(self, *, strict: bool) -> tuple[tuple[torch.Tensor, ...], float]:
        """Return the buffers consumed by supported stage-zero optimizers.

        BF16 stores cumulative gradients in separate high-precision buffers;
        its model.grad contains only the latest backward.  FP16 unfused reads
        model.grad at step and unscales there.  The returned scale is used only
        for norm/clip calculations: never unscale these buffers a second time.
        Unknown wrappers retain the legacy sequence path, but token mode must
        fail rather than normalize buffers that its optimizer never consumes.
        """

        optimizer = self._optimizer_for_residency()
        parameters = self._trainable_parameters()
        parameter_ids = {id(parameter) for parameter in parameters}
        backend_types = {(cls.__module__, cls.__name__) for cls in type(optimizer).__mro__}
        bf16_backend = ("deepspeed.runtime.bf16_optimizer", "BF16_Optimizer") in backend_types
        fp16_backend = ("deepspeed.runtime.fp16.unfused_optimizer", "FP16_UnfusedOptimizer") in backend_types
        torch_backend = isinstance(optimizer, torch.optim.Optimizer)
        if strict:
            ds_cfg = self.deepspeed_config()
            zero = ds_cfg.get("zero_optimization", {})
            if not isinstance(zero, Mapping) or int(zero.get("stage", 0)) != 0:
                raise ValueError("Token loss aggregation currently supports DeepSpeed ZeRO stage 0 only.")
            if int(ds_cfg.get("gradient_accumulation_steps", 1)) != 1:
                raise ValueError("Token loss aggregation requires Learner-owned accumulation with DeepSpeed GAS=1.")
            if not (bf16_backend or fp16_backend or torch_backend):
                raise RuntimeError(
                    f"Token loss aggregation does not support optimizer {type(optimizer).__name__}; "
                    "supported layouts are Torch, DeepSpeed stage-zero BF16 and FP16 unfused."
                )

        if bf16_backend or fp16_backend:
            group_name = "bf16_groups" if bf16_backend else "fp16_groups"
            groups = getattr(optimizer, group_name, None)
            if not isinstance(groups, Sequence) or isinstance(groups, (str, bytes)):
                raise RuntimeError(f"Supported DeepSpeed optimizer has no valid {group_name} parameter layout.")
            low_precision_parameters: list[torch.Tensor] = []
            for group in groups:
                if not isinstance(group, Sequence) or isinstance(group, (str, bytes)):
                    raise RuntimeError(f"DeepSpeed {group_name} entries must be parameter sequences.")
                low_precision_parameters.extend(group)
            if (
                not all(isinstance(parameter, torch.Tensor) for parameter in low_precision_parameters)
                or len(low_precision_parameters) != len(parameter_ids)
                or {id(parameter) for parameter in low_precision_parameters} != parameter_ids
            ):
                raise RuntimeError("DeepSpeed gradient parameters do not match the Learner's trainable model parameters.")
            if bf16_backend:
                getter = getattr(optimizer, "get_grads_for_norm", None)
                if not callable(getter):
                    raise RuntimeError("DeepSpeed BF16 optimizer cannot expose its cumulative gradient buffers.")
                gradients = getter(for_clipping=True)
                if not isinstance(gradients, Sequence) or isinstance(gradients, (str, bytes)):
                    raise TypeError("DeepSpeed BF16 gradient getter must return a tensor sequence.")
                return self._unique_gradient_tensors(gradients), 1.0
            masters = self._optimizer_master_tensors(optimizer)
            if len(masters) != len(low_precision_parameters) or any(
                tuple(master.shape) != tuple(parameter.shape)
                for master, parameter in zip(masters, low_precision_parameters)
            ):
                raise RuntimeError("DeepSpeed FP16 unfused master parameters do not match its model gradient layout.")
            loss_scale = float(getattr(optimizer, "loss_scale", 1.0))
            if not math.isfinite(loss_scale) or loss_scale <= 0:
                raise ValueError("DeepSpeed FP16 loss_scale must be finite and positive.")
        else:
            if strict and torch_backend:
                optimizer_parameters = [parameter for group in optimizer.param_groups for parameter in group["params"]]
                if len(optimizer_parameters) != len(parameter_ids) or {id(parameter) for parameter in optimizer_parameters} != parameter_ids:
                    raise RuntimeError("Torch optimizer parameters do not match the Learner's trainable model parameters.")
                if getattr(self.model_engine, "torch_autocast_z0_gradscaler", None) is not None:
                    raise RuntimeError("Token loss aggregation does not support a Torch autocast gradient scaler.")
            loss_scale = 1.0
        gradients = [parameter.grad for parameter in parameters if parameter.grad is not None]
        if not strict and not (bf16_backend or fp16_backend or torch_backend):
            return tuple(gradients), loss_scale
        return self._unique_gradient_tensors(gradients), loss_scale

    def _gradient_norm(self) -> float:
        """Return the global L2 norm of the optimizer's actual accumulated gradients."""

        gradients, loss_scale = self._optimizer_gradient_state(strict=self.loss_aggregation == "token")
        squared_norm = torch.zeros((), dtype=torch.float64, device=self.device)
        for gradient in gradients:
            value = torch.linalg.vector_norm(gradient.detach().float(), ord=2)
            squared_norm.add_(value.to(dtype=torch.float64).square())
        return float(torch.sqrt(squared_norm).detach().cpu().item()) / loss_scale

    def _clip_gradients(self) -> None:
        """Clip once after the full logical-batch accumulation, when requested."""

        if self.clip_grad_norm <= 0:
            return
        gradients, _loss_scale = self._optimizer_gradient_state(strict=self.loss_aggregation == "token")
        coefficient = self.clip_grad_norm / (self._gradient_norm() + 1e-6)
        if coefficient > 1.0:
            coefficient = 1.0
        with torch.no_grad():
            for gradient in gradients:
                gradient.mul_(coefficient)

    def _dummy_loss(self) -> torch.Tensor:
        trainable = [parameter for parameter in self._module().parameters() if parameter.requires_grad]
        if not trainable:
            raise RuntimeError("Learner has no trainable parameters for a distributed dummy backward.")
        return torch.stack([parameter.reshape(-1)[0] * 0.0 for parameter in trainable]).sum()

    def _current_lr(self) -> float:
        optimizer = getattr(self.model_engine, "optimizer", None) if self.model_engine is not None else None
        optimizer = optimizer or self.optimizer
        groups = getattr(optimizer, "param_groups", None)
        if isinstance(groups, Sequence) and groups:
            value = groups[0].get("lr") if isinstance(groups[0], Mapping) else None
            if value is not None:
                return float(value)
        return 0.0

    def _restore_training_state(self) -> None:
        """Restore Adam/master parameters and scheduler after DeepSpeed wraps them."""
        path = self._restored_state_path
        if path is None:
            return
        state = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(state, Mapping) or int(state.get("global_step", -1)) != self.global_step:
            raise RuntimeError(f"Checkpoint trainer step does not match the restored adapter: {path}")
        algorithm_state = state.get("algorithm_state")
        if algorithm_state is not None:
            algorithm_state = _mapping(algorithm_state, "checkpoint algorithm_state")
            if not isinstance(algorithm_state.get("plugin_class"), str):
                raise RuntimeError("Checkpoint algorithm_state requires a plugin class name.")
            _mapping(algorithm_state.get("state"), "checkpoint algorithm_state.state")
        optimizer = getattr(self.model_engine, "optimizer", None) if self.model_engine is not None else None
        optimizer = optimizer if optimizer is not None else self.optimizer
        load = getattr(optimizer, "load_state_dict", None)
        if not callable(load) or "optimizer" not in state:
            raise RuntimeError(f"Cannot resume without the saved optimizer state: {path}")
        if "state_dict_list" in inspect.signature(load).parameters:
            # DeepSpeed BF16 takes one saved state per data-parallel rank;
            # its default rebuilds FP32 masters from rounded BF16 weights.
            # This checkpoint format currently saves the rank-zero state.
            if self.world_size != 1:
                raise RuntimeError("This optimizer checkpoint requires one Learner rank for BF16 resume.")
            load([state["optimizer"]], load_from_fp32_weights=True)
        else:
            load(state["optimizer"])
        if self.lr_scheduler is not None:
            scheduler_load = getattr(self.lr_scheduler, "load_state_dict", None)
            if not callable(scheduler_load) or "scheduler" not in state:
                raise RuntimeError(f"Cannot resume without the saved scheduler state: {path}")
            scheduler_load(state["scheduler"])
        if self.model_engine is not None:
            self.model_engine.global_steps = self.global_step
        rng = state.get("rng")
        if isinstance(rng, Mapping):
            random.setstate(rng["python"])
            torch.set_rng_state(rng["torch"].cpu())
            if self.device.type == "cuda" and "cuda" in rng:
                torch.cuda.set_rng_state(rng["cuda"].cpu(), device=self.device)
        self._pending_algorithm_state = (self.global_step, copy.deepcopy(algorithm_state))
        self._restore_plugin_training_state()
        print(f"[Learner] Restored adapter and optimizer at global_step={self.global_step}.", flush=True)

    def _maybe_publish_adapter(self, *, initial_only: bool = False) -> str:
        if not self.lora_enabled or self.rank != 0:
            return ""
        save = getattr(self._module(), "save_pretrained", None)
        if not callable(save):
            if self.save_ckpt_interval:
                raise RuntimeError("Scheduled training checkpoint requires a model exposing save_pretrained().")
            return ""
        root = _lora_adapter_root(self.config)
        if initial_only:
            if self.global_step != 0:
                raise ValueError("Initial checkpoint requires global_step=0.")
            storage = _mapping(self.run_cfg.get("storage", {}), "run.storage")
            root = Path(str(storage.get("output_root", "outputs"))).expanduser() / str(self.run_cfg["name"]) / "checkpoints"
        root.mkdir(parents=True, exist_ok=True)
        final_dir = root / f"step_{self.global_step}"
        adapter_dir = final_dir / "adapter_lora"
        if adapter_dir.is_dir():
            if initial_only:
                self._validate_complete_checkpoint(final_dir)
            else:
                self._snapshot_periodic_checkpoint(final_dir)
            return str(adapter_dir)
        temporary_dir = root / f"step_{self.global_step}_tmp"
        if temporary_dir.exists():
            shutil.rmtree(temporary_dir)
        temporary_adapter = temporary_dir / "adapter_lora"
        temporary_adapter.parent.mkdir(parents=True, exist_ok=False)
        if self.teacher_sync_interval > 0:
            save(str(temporary_adapter), selected_adapters=["default"])
        else:
            save(str(temporary_adapter))
        state_dir = temporary_dir / "state"
        state_dir.mkdir(parents=True, exist_ok=True)
        state: dict[str, object] = {"global_step": self.global_step}
        state["rng"] = {"python": random.getstate(), "torch": torch.get_rng_state()}
        if self.device.type == "cuda":
            state["rng"]["cuda"] = torch.cuda.get_rng_state(self.device)
        optimizer = getattr(self.model_engine, "optimizer", None) if self.model_engine is not None else None
        optimizer = optimizer or self.optimizer
        state_dict = getattr(optimizer, "state_dict", None)
        if callable(state_dict):
            state["optimizer"] = state_dict()
        scheduler_state = getattr(self.lr_scheduler, "state_dict", None)
        if callable(scheduler_state):
            state["scheduler"] = scheduler_state()
        algorithm_state = self._algorithm_checkpoint_state()
        if algorithm_state is not None:
            state["algorithm_state"] = algorithm_state
        torch.save(state, state_dir / "trainer_state.pt")
        os.replace(temporary_dir, final_dir)
        # Preserve scheduled training state before temporary publications can
        # be pruned. This schedule is independent of Actor evaluation.
        if not initial_only:
            self._snapshot_periodic_checkpoint(final_dir)
            self._prune_old_adapters(root)
        return str(adapter_dir)

    @staticmethod
    def _validate_complete_checkpoint(path: Path) -> None:
        required = (
            path / "adapter_lora" / "adapter_config.json",
            path / "adapter_lora" / "adapter_model.safetensors",
            path / "state" / "trainer_state.pt",
        )
        missing = [str(item.relative_to(path)) for item in required if not item.is_file() or item.stat().st_size == 0]
        if missing:
            raise RuntimeError(f"Training checkpoint is incomplete at {path}; missing or empty: {', '.join(missing)}.")

    def _snapshot_periodic_checkpoint(self, source: Path) -> None:
        """Keep an immutable full training checkpoint at the configured interval.

        ``max_keep`` controls only the rolling Actor publication directory.
        Scheduled checkpoints retain adapter, optimizer, scheduler and RNG
        state together under the run's ``checkpoints`` directory. Optional
        ``periodic_max_keep`` is applied after Controller acknowledgement.
        """

        interval = self.save_ckpt_interval
        if interval == 0 or self.global_step <= 0 or self.global_step % interval:
            return
        storage = _mapping(self.run_cfg.get("storage", {}), "run.storage")
        output_root = Path(str(storage.get("output_root", "outputs"))).expanduser()
        run_name, _prefix = _run_name_and_redis(self.config)
        destination = output_root / run_name / "checkpoints" / f"step_{self.global_step}"
        if destination.exists():
            self._validate_complete_checkpoint(destination)
            return
        self._validate_complete_checkpoint(source)
        destination.parent.mkdir(parents=True, exist_ok=True)
        staging = destination.parent / f".step_{self.global_step}.copy-{uuid.uuid4().hex}"
        try:
            # Reflinks preserve immutable, independent checkpoint files while
            # avoiding duplicate disk blocks on filesystems that support them.
            from utils.checkpoint_retention import clone_or_copy

            shutil.copytree(source, staging, copy_function=clone_or_copy)
            self._validate_complete_checkpoint(staging)
            os.replace(staging, destination)
        except Exception as error:
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)
            raise RuntimeError(
                f"Could not save training checkpoint at step {self.global_step} to {destination}: {error}"
            ) from error

    def _prune_old_adapters(self, root: Path) -> None:
        max_keep = int(self.checkpoint_cfg.get("max_keep", 4))
        if max_keep < 1:
            raise ValueError("learner.checkpoint.max_keep must be positive.")
        # Dispatch pins an Actor wave to one exact policy version. A queued
        # wave may not have loaded its adapter while the Learner advances and
        # its earlier results await Controller acknowledgement. Cover both
        # bounded windows rather than deleting a still-needed sampling policy.
        max_keep = max(max_keep, 2 * self.scheduling_plan.max_inflight_batches + 2)
        candidates: list[tuple[int, Path]] = []
        for child in root.iterdir():
            match = re.fullmatch(r"step_(\d+)", child.name)
            if child.is_dir() and match and (child / "adapter_lora").is_dir():
                candidates.append((int(match.group(1)), child))
        candidates.sort()
        # The asynchronous Learner can run ahead of the last result durably
        # acknowledged by Controller. Keep that recovery anchor even when
        # newer in-flight updates would otherwise age it out of max_keep.
        storage = _mapping(self.run_cfg.get("storage", {}), "run.storage")
        summary_path = Path(str(storage.get("output_root", "outputs"))).expanduser() / str(self.run_cfg["name"]) / "training_summary.json"
        confirmed_step: int | None = None
        if summary_path.is_file():
            try:
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                confirmed_step = int(summary["completed_steps"])
            except (OSError, ValueError, KeyError, TypeError):
                # A concurrent legacy, non-atomic summary write is not a
                # reason to delete recovery anchors. Try pruning next update.
                return
        teacher_floor = self._forward_kl_teacher_step(confirmed_step)
        for step, stale in candidates[:-max_keep]:
            teacher_checkpoint = (
                self.teacher_sync_interval > 0
                and step >= teacher_floor
                and step % self.teacher_sync_interval == 0
            )
            if step != confirmed_step and not teacher_checkpoint:
                shutil.rmtree(stale)

        periodic_keep = self.checkpoint_cfg.get("periodic_max_keep")
        if periodic_keep is not None and confirmed_step is not None:
            from utils.checkpoint_retention import prune_periodic

            # Publication can precede Controller acknowledgement. Only prune
            # through its durable step, preserving any newer pending snapshot.
            prune_periodic(summary_path.parent, keep=periodic_keep, confirmed_step=confirmed_step)

    def initialize_distributed(self) -> None:
        """Initialize this Learner's explicit process group, including rank zero alone."""

        backend = str(self.distributed_cfg.get("backend", "nccl"))
        address = str(self.distributed_cfg.get("master_addr", "127.0.0.1"))
        port = int(self.distributed_cfg.get("master_port", 29573))
        timeout_seconds = int(self.distributed_cfg.get("timeout_sec", 7200))
        if not dist.is_initialized():
            if self.device.type != "cuda" and backend.lower() == "nccl":
                raise ValueError("learner.distributed.backend='nccl' requires a CUDA Learner device.")
            # Children isolate one physical GPU, hence LOCAL_RANK is zero.
            os.environ.setdefault("RANK", str(self.rank))
            os.environ.setdefault("WORLD_SIZE", str(self.world_size))
            local_rank = self.device.index if self.device.type == "cuda" and self.device.index is not None else 0
            os.environ.setdefault("LOCAL_RANK", str(local_rank))
            if self.device.type == "cuda":
                torch.cuda.set_device(self.device)
            dist.init_process_group(
                backend=backend,
                init_method=f"tcp://{address}:{port}",
                rank=self.rank,
                world_size=self.world_size,
                timeout=datetime.timedelta(seconds=timeout_seconds),
            )
        if self.round_gate is not None and self.world_size > 1 and self._control_group is None:
            # All ranks create this group during startup, while Actor workers
            # have not started. Commands must remain CPU-only later, when an
            # Actor may own the shared GPUs and NCCL is not permitted yet.
            self._control_group = dist.new_group(
                ranks=list(range(self.world_size)),
                backend="gloo",
                timeout=datetime.timedelta(seconds=timeout_seconds),
            )

    def _redis_client(self) -> object:
        try:
            import redis
        except ImportError as error:  # pragma: no cover - deployment dependency failure.
            raise RuntimeError("redis-py is required to run the Learner worker.") from error
        redis_cfg = _mapping(self.run_cfg.get("redis"), "run.redis")
        url = redis_cfg.get("url")
        if not isinstance(url, str) or not url:
            raise ValueError("run.redis.url must be a non-empty string.")
        return redis.Redis.from_url(url, decode_responses=False)

    def _broadcast_command(self, command: object) -> object:
        if not _distributed_active():
            return command
        objects = [command if self.rank == 0 else None]
        if self.round_gate is not None:
            if self._control_group is None:
                raise RuntimeError("Shared-GPU Learner commands require the startup Gloo control group.")
            dist.broadcast_object_list(objects, src=0, group=self._control_group, device=torch.device("cpu"))
        else:
            dist.broadcast_object_list(objects, src=0, device=self.device)
        return objects[0]

    def _collect_round_batches(
        self,
        client: object,
        manifest: RoundManifest,
        stop_event: object,
    ) -> list[Signals] | None:
        """Wait for this round's complete batch set and restore manifest order."""

        expected = tuple(manifest.batch_ids)
        if not expected or len(set(expected)) != len(expected):
            raise RuntimeError("A shared Learner round requires distinct batch IDs.")
        received: dict[str, Signals] = {}
        while len(received) < len(expected):
            if stop_event.is_set():  # type: ignore[union-attr]
                return None
            payload = client.brpop(self.queue_keys()["learner_train"], timeout=1.0)  # type: ignore[union-attr]
            if not payload:
                continue
            _key, raw = payload
            decoded = pickle.loads(raw)
            if not isinstance(decoded, Mapping):
                raise TypeError("Shared Learner payload did not contain a signal mapping.")
            batch_id = decoded.get("batch_id")
            if not isinstance(batch_id, str) or batch_id not in expected:
                raise RuntimeError(f"Learner received batch {batch_id!r} outside round {manifest.round_id}.")
            if batch_id in received:
                raise RuntimeError(f"Learner received duplicate batch {batch_id!r} in round {manifest.round_id}.")
            policy_version = decoded.get("policy_version")
            if isinstance(policy_version, bool) or not isinstance(policy_version, int) or policy_version != manifest.policy_version:
                raise RuntimeError(f"Learner batch {batch_id!r} does not match its round's sampling policy.")
            received[batch_id] = dict(decoded)
        return [received[batch_id] for batch_id in expected]

    def _receive_training_command(self, client: object, stop_event: object, last_round: int) -> dict[str, object]:
        """Receive one exact shared round or a bounded asynchronous queue turn."""

        if stop_event.is_set():  # type: ignore[union-attr]
            return {"kind": "stop"}
        if self.round_gate is not None:
            # Rank 1 is already waiting for a CPU control broadcast. Return
            # periodically during long Actor-only evaluation so idle Learners
            # exchange heartbeats instead of expiring their Gloo collective.
            manifest = self.round_gate.wait_learner(last_round, stop_event, timeout=1.0)
            if manifest is None:
                return {"kind": "stop" if stop_event.is_set() else "idle"}
            batches = self._collect_round_batches(client, manifest, stop_event)
            if batches is None:
                self.round_gate.abort("Learner stopped while collecting a shared round.")
                return {"kind": "stop"}
            return {
                "kind": "batches",
                "round_id": manifest.round_id,
                "batch_ids": tuple(manifest.batch_ids),
                "signals": batches,
            }

        payload = client.brpop(self.queue_keys()["learner_train"], timeout=1.0)  # type: ignore[union-attr]
        if not payload:
            return {"kind": "idle"}
        _key, raw = payload
        decoded = pickle.loads(raw)
        if not isinstance(decoded, Mapping):
            raise TypeError("Redis payload did not contain a signal mapping.")
        batches = [dict(decoded)]
        for _ in range(self.max_batches_per_turn - 1):
            try:
                extra = client.rpop(self.queue_keys()["learner_train"])  # type: ignore[union-attr]
            except Exception:
                break
            if extra is None:
                break
            try:
                extra_decoded = pickle.loads(extra)
                if not isinstance(extra_decoded, Mapping):
                    raise TypeError("Redis payload did not contain a signal mapping.")
                batches.append(dict(extra_decoded))
            except Exception as error:
                self._publish_event(client, f"Could not decode Learner input: {error}")
        return {"kind": "batches", "signals": batches}

    def run_forever(self, stop_event: object) -> None:
        """Consume exact shared rounds or bounded asynchronous Learner turns."""

        if not callable(getattr(stop_event, "is_set", None)):
            raise TypeError("stop_event must provide is_set().")
        if not self._initialized:
            self.initialize_engine()
        if self.scheduling_plan.shared and self.round_gate is None:
            raise RuntimeError("Shared-GPU Learner execution requires the Controller's round gate.")
        if self.scheduling_plan.overlap:
            from engine.overlap import run_overlapped_learner
            return run_overlapped_learner(self, stop_event)
        client = self._redis_client() if self.rank == 0 else None
        last_round = 0
        if self.rank == 0:
            print(
                f"[Learner GPU {self.gpu_id}] Listening on {self.queue_keys()['learner_train']}; "
                f"max_batches_per_turn={self.max_batches_per_turn}.",
                flush=True,
            )

        while True:
            command: object = {"kind": "idle"}
            if self.rank == 0:
                try:
                    command = self._receive_training_command(client, stop_event, last_round)
                except Exception as error:
                    self._publish_event(client, f"Could not receive Learner input: {error}")
                    if self.round_gate is not None:
                        self.round_gate.abort(str(error))
                        command = {"kind": "error", "message": str(error)}
            command = self._broadcast_command(command)
            if not isinstance(command, Mapping):
                raise RuntimeError("Learner distributed command must be a mapping.")
            kind = command.get("kind")
            if kind == "stop":
                return
            if kind == "error":
                raise RuntimeError(str(command.get("message", "Learner round failed.")))
            if kind != "batches":
                continue
            raw_batches = command.get("signals")
            if not isinstance(raw_batches, list) or not raw_batches:
                raise RuntimeError("Learner batches command lacks signal mappings.")
            if not all(isinstance(batch, Mapping) for batch in raw_batches):
                raise RuntimeError("Learner batches command contains a non-mapping payload.")
            round_id = command.get("round_id")
            if self.round_gate is not None:
                if isinstance(round_id, bool) or not isinstance(round_id, int) or round_id <= last_round:
                    raise RuntimeError("Shared Learner command must identify a new round.")
                if tuple(batch.get("batch_id") for batch in raw_batches) != tuple(command.get("batch_ids", ())):
                    raise RuntimeError("Shared Learner command must contain the exact ordered round batches.")

            waiting_started = time.perf_counter()
            if not self.gpu_gate.acquire(stop_event):
                if self.round_gate is not None:
                    self.round_gate.abort("Learner stopped before acquiring its physical GPU.")
                return
            gate_wait_seconds = time.perf_counter() - waiting_started
            turn_started = time.perf_counter()
            completed_count = 0
            model_load_seconds = 0.0
            model_offload_seconds = 0.0
            handoff_memory: tuple[dict[str, float] | None, dict[str, float] | None] | None = None
            completed: list[tuple[Signals, float]] = []
            turn_succeeded = False
            try:
                if self.round_gate is not None and not self.round_gate.learner_ready(self.rank, round_id, stop_event):
                    self.round_gate.abort("Learner stopped before all ranks acquired their GPUs.")
                    return
                model_load_seconds = self._activate_model()
                for batch in raw_batches:
                    batch_started = time.perf_counter()
                    result = self.process_training_batch(dict(batch))
                    completed.append((result, time.perf_counter() - batch_started))
                self._synchronize_cuda()
                model_offload_seconds = self._offload_model()
                if self.rank == 0:
                    pipeline = client.pipeline()  # type: ignore[union-attr]
                    for result, processing_seconds in completed:
                        timed = self._with_worker_timing(
                            result,
                            worker=self.node_id,
                            processing_seconds=processing_seconds,
                            gate_wait_seconds=gate_wait_seconds,
                            model_load_seconds=model_load_seconds,
                            model_offload_seconds=model_offload_seconds,
                        )
                        safe_result = _deep_cpu_detach(timed)
                        pipeline.lpush(
                            self.queue_keys()["controller_train_results"],
                            pickle.dumps(safe_result, protocol=pickle.HIGHEST_PROTOCOL),
                        )
                    pipeline.execute()
                completed_count = len(completed)
                turn_succeeded = True
            except BaseException as error:
                if self.round_gate is not None:
                    self.round_gate.abort(str(error))
                raise
            finally:
                try:
                    if self.cpu_offload or self.offload_frozen_base_between_turns:
                        model_offload_seconds += self._offload_model()
                    else:
                        # A non-offloaded Learner intentionally keeps its
                        # parameters and optimizer state resident between
                        # turns.  When a peer Worker shares this physical
                        # card, release only the transient final gradients
                        # and PyTorch allocator cache before handing over the
                        # permit; do not migrate persistent training state.
                        handoff_memory = self._release_shared_gpu_turn_memory(
                            suppress_errors=sys.exc_info()[0] is not None,
                        )
                    self._synchronize_cuda()
                except BaseException as error:
                    turn_succeeded = False
                    if self.round_gate is not None:
                        self.round_gate.abort(str(error))
                    raise
                finally:
                    # Offload can fail; do not strand a shared-GPU peer.
                    gate_hold_seconds = time.perf_counter() - turn_started
                    self.gpu_gate.release()
                if self.round_gate is not None and turn_succeeded:
                    try:
                        self.round_gate.learner_done(self.rank, round_id)
                    except BaseException as error:
                        self.round_gate.abort(str(error))
                        raise
                    last_round = round_id
                handoff_suffix = ""
                if handoff_memory is not None:
                    before, after = handoff_memory
                    if before is not None and after is not None:
                        handoff_suffix = (
                            ", handoff_allocator_mib="
                            f"allocated {before['allocated_mib']:.1f}->{after['allocated_mib']:.1f}, "
                            f"reserved {before['reserved_mib']:.1f}->{after['reserved_mib']:.1f}, "
                            f"free {before['free_mib']:.1f}->{after['free_mib']:.1f}"
                        )
                print(
                    f"[Learner {self.node_id} rank {self.rank} GPU {self.gpu_id}] turn batches="
                    f"{completed_count}/{len(raw_batches)}, gate_wait={gate_wait_seconds:.3f}s, "
                    f"gate_hold={gate_hold_seconds:.3f}s, model_load={model_load_seconds:.3f}s, "
                    f"model_offload={model_offload_seconds:.3f}s{handoff_suffix}.",
                    flush=True,
                )
                if self.round_gate is None:
                    self.gpu_gate.yield_after_release(stop_event, delay_sec=2.0)

    def _synchronize_cuda(self) -> None:
        """Finish this Learner's queued CUDA work before releasing its Gate."""

        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)

    def _cuda_memory_snapshot_mib(self) -> dict[str, float] | None:
        """Return a cheap per-device allocator snapshot for handoff telemetry."""

        try:
            free_bytes, _total_bytes = torch.cuda.mem_get_info(self.device)
            return {
                "allocated_mib": torch.cuda.memory_allocated(self.device) / 1024**2,
                "reserved_mib": torch.cuda.memory_reserved(self.device) / 1024**2,
                "free_mib": free_bytes / 1024**2,
            }
        except Exception:
            # Memory telemetry must never interfere with releasing a shared
            # GPU permit.  The cleanup itself remains mandatory below.
            return None

    def _release_shared_gpu_turn_memory(
        self,
        *,
        suppress_errors: bool,
    ) -> tuple[dict[str, float] | None, dict[str, float] | None] | None:
        """Return transient CUDA memory before a shared-GPU Learner handoff.

        This deliberately does *not* offload the model or optimizer.  It only
        drops the final turn's gradients and returns allocator-cache blocks so
        the next Worker can use them.  CPU-offload already performs equivalent
        cleanup while moving state, so doing it again here would add a second
        synchronization to every turn.
        """

        if (
            self.cpu_offload
            or not bool(getattr(self.gpu_gate, "is_shared", False))
            or self.device.type != "cuda"
            or not torch.cuda.is_available()
        ):
            return None

        before = self._cuda_memory_snapshot_mib()
        cleanup_error: BaseException | None = None
        for action in (self._zero_grad, self._synchronize_cuda, torch.cuda.empty_cache):
            try:
                action()
            except BaseException as error:
                # Keep running the remaining cleanup actions.  In particular,
                # a faulty optimizer.zero_grad must not prevent cache release
                # before a Teacher or Actor can acquire this shared GPU.
                if cleanup_error is None:
                    cleanup_error = error
        after = self._cuda_memory_snapshot_mib()

        if cleanup_error is not None:
            if suppress_errors:
                print(
                    "[Learner] Shared-GPU handoff cleanup failed while another "
                    f"turn error is propagating: {cleanup_error}",
                    flush=True,
                )
            else:
                raise cleanup_error
        return before, after

    def _with_worker_timing(
        self,
        signals: Signals,
        *,
        worker: str,
        processing_seconds: float,
        gate_wait_seconds: float,
        model_load_seconds: float,
        model_offload_seconds: float,
    ) -> Signals:
        """Preserve upstream timing and append one Worker-local measurement."""

        result: Signals = dict(signals)
        raw_timing = result.get("timing", {})
        timing = dict(raw_timing) if isinstance(raw_timing, Mapping) else {}
        raw_workers = timing.get("workers", {})
        workers = dict(raw_workers) if isinstance(raw_workers, Mapping) else {}
        workers[worker] = {
            "processing_seconds": max(0.0, float(processing_seconds)),
            "gate_wait_seconds": max(0.0, float(gate_wait_seconds)),
            "cpu_offload": self.cpu_offload,
            "model_load_seconds": max(0.0, float(model_load_seconds)),
            "model_offload_seconds": max(0.0, float(model_offload_seconds)),
            "model_load_count": self._model_load_count,
            "model_offload_count": self._model_offload_count,
            "optimizer_load_count": self._optimizer_load_count,
            "optimizer_offload_count": self._optimizer_offload_count,
        }
        timing["workers"] = workers
        result["timing"] = timing
        # Keep Learner-owned execution timing alongside the other framework
        # metrics so Controller can log a complete Learner component from the
        # one Redis result without reconstructing a Worker-local view.
        raw_learner_metrics = result.get("learner_metrics")
        if isinstance(raw_learner_metrics, Mapping):
            learner_metrics = dict(raw_learner_metrics)
            learner_metrics.update(workers[worker])
            result["learner_metrics"] = learner_metrics
        return result

    def _publish_event(self, client: object | None, message: str) -> None:
        if client is None:
            return
        event = {
            "source": "learner",
            "rank": self.rank,
            "message": str(message),
            "timestamp": time.time(),
        }
        try:
            client.lpush(
                self.queue_keys()["controller_events"],
                pickle.dumps(event, protocol=pickle.HIGHEST_PROTOCOL),
            )
        except Exception as error:
            print(f"[Learner] Could not publish event: {error}", flush=True)

    def close(self) -> None:
        """Release model references on a worker retry or controlled shutdown."""

        if self.external_teacher is not None:
            self.external_teacher.close()
        self.model_engine = None
        self.optimizer = None
        self.lr_scheduler = None
        self.model = None
        self.tokenizer = None
        self._initialized = False
        self._model_on_gpu = False
        self._optimizer_on_gpu = False
        self._optimizer_cuda_tensor_ids.clear()
        gc.collect()
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()


PluginFactory = Callable[[object], AlgorithmPlugin]


def _build_plugin(
    factory: PluginFactory | None,
    tokenizer: object,
) -> AlgorithmPlugin | None:
    if factory is None:
        return None
    plugin = factory(tokenizer)
    if not isinstance(plugin, AlgorithmPlugin):
        raise TypeError("plugin_factory must return an AlgorithmPlugin.")
    return plugin


class LearnerManager:
    """Launch one collective DeepSpeed Learner group over ``learner.gpu_ids``.

    Unlike Actor's independent vLLM processes, all Learner ranks belong to one
    distributed optimizer.  A failed rank therefore restarts the *whole*
    group; restarting an individual NCCL rank would leave surviving ranks
    stuck in stale collectives.  The exception is a group assigned to a
    shared GPU gate: a hard-killed rank may have leaked that gate's semaphore,
    so the Manager records a terminal failure for Controller instead of
    restarting into a permanent wait.
    """

    def __init__(
        self,
        config: Mapping[str, object],
        plugin_factory: PluginFactory | None = None,
        *,
        gpu_gates: GpuGateRegistry | None = None,
    ) -> None:
        if not isinstance(config, Mapping):
            raise TypeError("config must be a mapping.")
        self.config = copy.deepcopy(dict(config))
        self.plugin_factory = plugin_factory
        self.gpu_gates = gpu_gates
        learner_cfg = _mapping(self.config.get("learner"), "learner")
        run_cfg = _mapping(self.config.get("run"), "run")
        runtime_cfg = _mapping(run_cfg.get("runtime", {}), "run.runtime")
        raw_gpu_ids = learner_cfg.get("gpu_ids", [])
        if not isinstance(raw_gpu_ids, list):
            raise ValueError("learner.gpu_ids must be a list of GPU ids.")
        self.gpu_ids = [self._validated_gpu_id(item) for item in raw_gpu_ids]
        if len(set(self.gpu_ids)) != len(self.gpu_ids):
            raise ValueError("learner.gpu_ids may not contain duplicates.")
        if not self.gpu_ids:
            raise ValueError("learner.gpu_ids must contain at least one GPU id.")
        minimum = float(runtime_cfg.get("minimum_free_gpu_memory_gb", 3))
        if minimum < 0:
            raise ValueError("run.runtime.minimum_free_gpu_memory_gb must be non-negative.")
        self._context = mp.get_context(str(runtime_cfg.get("process_start_method", "spawn")))
        self.stop_event = self._context.Event()
        self.processes: dict[int, object] = {}
        # Controller owns final cleanup.  The supervisor only records this
        # state and requests cooperative shutdown, avoiding a restart after a
        # hard exit may have leaked a shared-GPU semaphore permit.
        self.fatal_error: str | None = None
        # Each rank signals after its distributed engine, model, and plugin
        # are initialized.  Controller waits before loading Teacher/Actor on
        # a shared local GPU.
        self.ready_events: dict[int, object] = {}

    @staticmethod
    def _validated_gpu_id(value: object) -> int:
        if isinstance(value, bool):
            raise ValueError("GPU ids must be non-negative integers.")
        try:
            gpu_id = int(value)
        except (TypeError, ValueError) as error:
            raise ValueError("GPU ids must be non-negative integers.") from error
        if gpu_id < 0:
            raise ValueError("GPU ids must be non-negative integers.")
        return gpu_id

    def start(self) -> None:
        self._start_group()
        print(f"[Learner Manager] Started {len(self.processes)} Learner rank(s).", flush=True)

    def _start_group(self) -> None:
        if self.processes:
            raise RuntimeError("Learner process group is already running.")
        for rank, gpu_id in enumerate(self.gpu_ids):
            ready_event = self._context.Event()
            self.ready_events[rank] = ready_event
            process = self._context.Process(
                target=_learner_worker_main,
                args=(
                    rank,
                    len(self.gpu_ids),
                    gpu_id,
                    self.config,
                    self.plugin_factory,
                    self.stop_event,
                    ready_event,
                    self.gpu_gates.for_gpu(gpu_id) if self.gpu_gates is not None else None,
                    self.gpu_gates.round_gate if self.gpu_gates is not None else None,
                ),
                name=f"FrugalOPL-Learner-rank{rank}-GPU{gpu_id}",
            )
            process.start()
            self.processes[rank] = process

    def _shared_gpu_ids(self) -> tuple[int, ...]:
        """Return physical GPUs whose Learner ranks share another Worker."""

        if self.gpu_gates is None:
            return ()
        return tuple(gpu_id for gpu_id in self.gpu_ids if self.gpu_gates.for_gpu(gpu_id).is_shared)

    def _record_terminal_failure(self, message: str) -> None:
        """Make a failed group visible to Controller and stop sibling ranks."""

        if self.fatal_error is None:
            self.fatal_error = message
            print(f"[Learner Manager FATAL] {message}", flush=True)
        self.stop_event.set()

    def wait_until_ready(self, *, timeout_sec: float = 300.0) -> None:
        """Block until every initially launched Learner rank is usable."""

        if timeout_sec <= 0:
            raise ValueError("timeout_sec must be positive.")
        deadline = time.monotonic() + float(timeout_sec)
        pending = set(self.processes)
        while pending:
            for rank in tuple(pending):
                event = self.ready_events.get(rank)
                is_set = getattr(event, "is_set", None)
                if callable(is_set) and is_set():
                    pending.remove(rank)
                    continue
                process = self.processes.get(rank)
                alive = getattr(process, "is_alive", None)
                if not callable(alive) or not alive():
                    exitcode = getattr(process, "exitcode", None)
                    raise RuntimeError(
                        f"Learner rank {rank} exited before becoming ready (exitcode={exitcode})."
                    )
            if not pending:
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                waiting = ", ".join(str(rank) for rank in sorted(pending))
                raise TimeoutError(f"Timed out waiting for Learner rank(s) {waiting} to become ready.")
            self.stop_event.wait(min(0.1, remaining))

    def join(self) -> None:
        run_cfg = _mapping(self.config.get("run"), "run")
        restart_cfg = _mapping(
            _mapping(run_cfg.get("runtime", {}), "run.runtime").get("restart", {}),
            "run.runtime.restart",
        )
        restart_enabled = bool(restart_cfg.get("enabled", True))
        delay = max(0.0, float(restart_cfg.get("worker_restart_delay_sec", 5.0)))
        poll = max(0.05, float(restart_cfg.get("manager_poll_interval_sec", 2.0)))
        try:
            while not self.stop_event.is_set() and self.processes:
                failed = [process for process in self.processes.values() if not process.is_alive()]
                if not failed:
                    self.stop_event.wait(poll)
                    continue
                exit_codes = [process.exitcode for process in failed]
                for process in failed:
                    process.join(timeout=0.1)
                shared_gpu_ids = self._shared_gpu_ids()
                if shared_gpu_ids:
                    rendered_gpu_ids = ", ".join(str(gpu_id) for gpu_id in shared_gpu_ids)
                    self._record_terminal_failure(
                        f"Learner group exited ({exit_codes}) while using shared GPU gate(s) {rendered_gpu_ids}; "
                        "automatic restart is unsafe because a hard exit can leave a semaphore locked."
                    )
                    return
                if not restart_enabled:
                    self._record_terminal_failure(
                        f"Learner group exited ({exit_codes}) and worker restart is disabled."
                    )
                    return
                if self.stop_event.is_set():
                    return
                self._stop_group(force=True)
                print(
                    f"[Learner Manager] Learner rank failed ({exit_codes}); restarting the whole group.",
                    flush=True,
                )
                if self.stop_event.wait(delay):
                    return
                self._start_group()
        except KeyboardInterrupt:
            self.stop()

    def request_stop(self) -> None:
        """Broadcast cooperative cancellation without joining the rank group."""

        self.stop_event.set()

    def _shutdown_grace_sec(self) -> float:
        """Return the normal cleanup window for this collective group."""

        if self._shared_gpu_ids():
            return _SHARED_GPU_SHUTDOWN_GRACE_SEC
        return _EXCLUSIVE_GPU_SHUTDOWN_GRACE_SEC

    @staticmethod
    def _join_processes(processes: tuple[object, ...], *, timeout_sec: float) -> None:
        """Join ranks within a single total deadline, not once per rank."""

        deadline = time.monotonic() + max(0.0, float(timeout_sec))
        for process in processes:
            process.join(timeout=max(0.0, deadline - time.monotonic()))

    @staticmethod
    def _alive_processes(processes: tuple[object, ...]) -> tuple[object, ...]:
        return tuple(process for process in processes if process.is_alive())

    @staticmethod
    def _signal_processes(processes: tuple[object, ...], method_name: str) -> None:
        for process in processes:
            method = getattr(process, method_name, None)
            if method_name == "kill" and not callable(method):
                # WSL's multiprocessing Process exposes ``kill``.  Preserve a
                # terminate fallback for alternate adapters instead of
                # silently dropping an unreaped child.
                method = getattr(process, "terminate", None)
            if callable(method):
                method()

    def _stop_group(self, *, force: bool) -> None:
        """Stop only ranks owned by this Manager and reap every survivor.

        ``force=True`` is the pre-existing failed-group recovery path.  It
        keeps its immediate escalation but now follows SIGTERM with SIGKILL if
        the Worker signal handler cannot regain control.  ``force=False`` is
        the normal Controller path and first gives shared-GPU teardown a
        longer, explicit cooperative window.
        """

        processes = tuple(self.processes.values())
        if not processes:
            return

        if force:
            remaining = self._alive_processes(processes)
            if remaining:
                self._signal_processes(remaining, "terminate")
            self._join_processes(processes, timeout_sec=_TERMINATE_SHUTDOWN_GRACE_SEC)
        else:
            grace_sec = self._shutdown_grace_sec()
            self._join_processes(processes, timeout_sec=grace_sec)
            remaining = self._alive_processes(processes)
            if remaining:
                print(
                    f"[Learner Manager] Cooperative shutdown exceeded {grace_sec:.0f}s; "
                    f"sending terminate to {len(remaining)} Learner rank(s).",
                    flush=True,
                )
                self._signal_processes(remaining, "terminate")
                self._join_processes(remaining, timeout_sec=_TERMINATE_SHUTDOWN_GRACE_SEC)

        remaining = self._alive_processes(processes)
        if remaining:
            # SIGTERM is intentionally handled as a cooperative event by the
            # rank entrypoint.  A child stuck in native code may not run that
            # handler, so explicitly reap it rather than leaving a detached
            # NCCL/CUDA process behind this Manager.
            print(
                f"[Learner Manager] Terminate grace exceeded; killing {len(remaining)} Learner rank(s).",
                flush=True,
            )
            self._signal_processes(remaining, "kill")
            self._join_processes(remaining, timeout_sec=_KILL_SHUTDOWN_JOIN_SEC)

        remaining = self._alive_processes(processes)
        if remaining:
            raise RuntimeError(
                "Learner Manager could not reap all owned ranks after forced shutdown; "
                f"{len(remaining)} process(es) remain alive."
            )
        self.processes.clear()

    def finalize_stop(self) -> None:
        """Finish a previously requested cooperative shutdown."""

        self._stop_group(force=False)

    def stop(self) -> None:
        """Standalone Manager shutdown, retained for direct Worker CLIs."""

        self.request_stop()
        self.finalize_stop()


def _learner_worker_main(
    rank: int,
    world_size: int,
    gpu_id: int,
    config: Mapping[str, object],
    plugin_factory: PluginFactory | None,
    stop_event: object,
    ready_event: object,
    gpu_gate: GpuGate | None,
    round_gate: SharedRoundGate | None = None,
) -> None:
    # GPU isolation must occur before any CUDA operation in this child.  Torch
    # import itself is harmless; no CUDA context is created until Learner
    # initialization below.
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["FRUGALOPL_PHYSICAL_GPU_ID"] = str(gpu_id)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = "0"
    os.environ["WORLD_SIZE"] = str(world_size)

    def request_stop(_signum: int, _frame: object) -> None:
        setter = getattr(stop_event, "set", None)
        if callable(setter):
            setter()

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    run_cfg = _mapping(config.get("run"), "run")
    runtime_cfg = _mapping(run_cfg.get("runtime", {}), "run.runtime")
    restart_cfg = _mapping(runtime_cfg.get("restart", {}), "run.runtime.restart")
    retry_delay = max(0.0, float(restart_cfg.get("worker_restart_delay_sec", 5.0)))
    # Controller's startup ordering only covers the first launch.  A later
    # Learner retry can otherwise create a CUDA context, initialize NCCL, or
    # migrate its model while an Actor/Teacher already computes on this card.
    # Keep the registry gate through all of that setup.  Direct construction
    # keeps a no-op gate for standalone use and CPU contract tests.
    initialization_gate = gpu_gate if gpu_gate is not None else GpuGate(physical_gpu_id=gpu_id)

    def cleanup_resources(*, gate_is_held: bool) -> None:
        """Tear down this rank without racing a shared-card peer.

        Both model cleanup and NCCL process-group destruction can issue CUDA
        work.  The latter is especially easy to miss because it normally
        runs only on retries or shutdown.  Keep both operations under the
        same physical-GPU permit used by initialization and training turns.
        ``gate_is_held`` avoids a recursive acquire on an initialization
        failure, where the caller already owns the permit.
        """

        nonlocal learner
        if learner is None and not dist.is_initialized():
            return
        acquired_here = False
        if not gate_is_held:
            # Deliberately do not pass stop_event: controlled shutdown still
            # needs to relinquish CUDA/NCCL resources before this process
            # exits, even after that event has been set.
            initialization_gate.acquire()
            acquired_here = True
        try:
            if learner is not None:
                learner.close()
                learner = None
            if dist.is_initialized():
                print(f"[Learner rank {rank}] Destroying distributed process group.", flush=True)
                try:
                    dist.destroy_process_group()
                except Exception as error:
                    # Cleanup must continue so the GPU gate is released even
                    # if NCCL teardown itself reports a late error.  Do not
                    # swallow it silently: a smoke log needs to distinguish
                    # an uncalled destroy from a failed destroy.
                    print(
                        f"[Learner rank {rank}] WARNING: destroy_process_group failed: {error}",
                        flush=True,
                    )
                else:
                    print(f"[Learner rank {rank}] Destroyed distributed process group.", flush=True)
        finally:
            if acquired_here:
                initialization_gate.release()

    while not stop_event.is_set():
        learner: Learner | None = None
        try:
            if not initialization_gate.acquire(stop_event):
                # Stop was requested while another Worker owned this shared
                # card.  No per-attempt model was constructed yet.
                return
            try:
                # Construction can query CUDA; distributed initialization,
                # DeepSpeed setup, and model migration certainly use it.
                learner = Learner(
                    config,
                    rank=rank,
                    world_size=world_size,
                    gpu_id=gpu_id,
                    gpu_gate=initialization_gate,
                    round_gate=round_gate,
                )
                learner.initialize_distributed()
                learner.initialize_engine()
                tokenizer = learner._require_tokenizer()
                plugin = _build_plugin(plugin_factory, tokenizer)
                if plugin is not None:
                    learner.set_plugin(plugin)
                if learner.save_initial_checkpoint and learner.global_step == 0:
                    learner._maybe_publish_adapter(initial_only=True)
            except BaseException:
                # Model/optimizer teardown can call CUDA APIs.  Do it before
                # releasing the permit so a failed retry cannot overlap a
                # peer's normal GPU turn.
                cleanup_resources(gate_is_held=True)
                raise
            finally:
                initialization_gate.release()
            mark_ready = getattr(ready_event, "set", None)
            if callable(mark_ready):
                mark_ready()
            learner.run_forever(stop_event)
            return
        except Exception as error:
            print(
                f"[Learner rank {rank} FATAL] {error}\n{traceback.format_exc()}",
                flush=True,
            )
            if round_gate is not None:
                round_gate.abort(f"Learner rank {rank} failed: {error}")
            cleanup_resources(gate_is_held=False)
            if world_size > 1 or round_gate is not None:
                # A lone-rank retry cannot repair distributed collectives or
                # an aborted shared round. Let the Manager stop the group;
                # shared-card failures remain terminal for this run.
                raise
            waiter = getattr(stop_event, "wait", None)
            if callable(waiter):
                waiter(retry_delay)
            else:
                time.sleep(retry_delay)
        finally:
            cleanup_resources(gate_is_held=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch FrugalOPL's generic DeepSpeed Learner.")
    parser.add_argument("--framework-config", required=True, help="Path to a framework profile YAML.")
    parser.add_argument("--algorithm-config", default=None, help="Optional algorithm overlay YAML file.")
    args = parser.parse_args()
    # Import lazily to keep this module self-contained for CPU unit tests.
    from engine.actor import load_merged_config

    config = load_merged_config(args.framework_config, args.algorithm_config)
    factory = plugin_factory_from_config(config)
    manager = LearnerManager(config, plugin_factory=factory)
    manager.start()
    manager.join()


if __name__ == "__main__":
    main()


__all__ = [
    "ComputeMode",
    "DEFAULT_LOGIT_SIGNALS",
    "Learner",
    "LearnerManager",
    "PluginFactory",
]
