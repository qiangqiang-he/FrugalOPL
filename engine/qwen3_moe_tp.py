"""Dedicated tensor-parallel Qwen3MoE Learners with portable PEFT adapters.

Each TP replica processes one rollout. The frozen projections are local shards.
The trainable LoRA matrices keep their full shapes for vLLM and checkpoints.
Their gradients are partial contributions, summed across TP and averaged
across DP by the Learner's world-size loss multiplier and DeepSpeed reduction.
"""

from __future__ import annotations

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F


def create_tp_group(width: int):
    world = dist.get_world_size()
    if width < 2 or world % width:
        raise ValueError("Learner world size must contain complete TP groups.")
    local = None
    for start in range(0, world, width):
        ranks = list(range(start, start + width))
        group = dist.new_group(ranks=ranks)
        if dist.get_rank() in ranks:
            local = group
    return local


def _sum(value, group):
    reduced = value.clone(memory_format=torch.contiguous_format)
    dist.all_reduce(reduced, group=group)
    return reduced


class _Copy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, group):
        ctx.group = group
        return value

    @staticmethod
    def backward(ctx, grad):
        return _sum(grad, ctx.group), None


class _Reduce(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, group):
        return _sum(value, group)

    @staticmethod
    def backward(ctx, grad):
        return grad, None


def _frozen_shard(module, name, tensor):
    if getattr(module, name).requires_grad:
        raise ValueError(f"Cannot shard trainable base weight {name}.")
    # DeepSpeed broadcasts parameters from rank zero during initialization.
    # Frozen rank-specific shards must survive that broadcast unchanged.
    delattr(module, name)
    module.register_buffer(name, tensor.detach().clone(memory_format=torch.contiguous_format))


@torch.no_grad()
def shard_qwen3_moe(model: nn.Module, group) -> dict:
    base = model.get_base_model()
    cfg = base.config
    if cfg.model_type in {"qwen3_5", "qwen3_5_text"}:
        from engine.qwen35_tp import shard_qwen35
        return shard_qwen35(model, group)
    width, rank = dist.get_world_size(group), dist.get_rank(group)
    if cfg.model_type != "qwen3_moe" or cfg.attention_bias or cfg.attention_dropout:
        raise ValueError("Learner TP requires bias-free Qwen3MoE with attention dropout disabled.")
    if any(n % width for n in (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.moe_intermediate_size)):
        raise ValueError("Attention heads, KV heads and expert width must be divisible by TP size.")
    trainable = [name for name, p in model.named_parameters() if p.requires_grad]
    if not trainable or any(".self_attn." not in name or ".lora_" not in name for name in trainable):
        raise ValueError("Learner TP requires attention-only LoRA.")

    def copy_input(module, args, kwargs):
        if args:
            return (_Copy.apply(args[0], group), *args[1:]), kwargs
        return args, dict(kwargs, hidden_states=_Copy.apply(kwargs["hidden_states"], group))

    def sum_output(module, args, output):
        return _Reduce.apply(output, group)

    def local_columns(module, args, output):
        return output.chunk(width, dim=-1)[rank]

    def local_rows(module, args):
        x, = args
        size = x.size(-1)
        return (F.pad(x, (rank * size, (width - rank - 1) * size)),)

    count = 0
    for layer in base.model.layers:
        attn, mlp = layer.self_attn, layer.mlp
        experts = mlp.experts
        # Gate and up are packed as [all gates, all ups] for each expert.
        gate, up = experts.gate_up_proj.chunk(2, dim=1)
        packed = torch.cat([p.chunk(width, dim=1)[rank] for p in (gate, up)], dim=1)
        _frozen_shard(experts, "gate_up_proj", packed)
        _frozen_shard(experts, "down_proj", experts.down_proj.chunk(width, dim=2)[rank])
        experts.intermediate_dim //= width
        count += experts.gate_up_proj.numel() + experts.down_proj.numel()
        # Put the copy before routing so router and expert paths both contribute
        # to the single input-gradient collective.
        mlp.register_forward_pre_hook(copy_input, with_kwargs=True)
        mlp.register_forward_hook(sum_output)
        attn.register_forward_pre_hook(copy_input, with_kwargs=True)
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            projection = getattr(attn, name)
            linear = projection.get_base_layer()
            if not isinstance(linear, nn.Linear) or linear.bias is not None:
                raise TypeError(f"Unsupported base projection {name}.")
            rowwise = name == "o_proj"
            shard = linear.weight.chunk(width, dim=int(rowwise))[rank]
            _frozen_shard(linear, "weight", shard)
            count += linear.weight.numel()
            linear.out_features, linear.in_features = linear.weight.shape
            if rowwise:
                for adapter in projection.lora_A.values():
                    adapter.register_forward_pre_hook(local_rows)
                projection.register_forward_hook(sum_output)
            else:
                for adapter in projection.lora_B.values():
                    adapter.register_forward_hook(local_columns)
    return dict(tp_size=width, tp_rank=rank, layers=len(base.model.layers),
                local_sharded_elements=count, local_q_heads=cfg.num_attention_heads // width,
                local_kv_heads=cfg.num_key_value_heads // width,
                local_expert_width=cfg.moe_intermediate_size // width)
