"""Tensor-parallel dense Qwen3.5 text layers, also used by Qwen3.8-27B.

Each rank keeps full PEFT parameters for portable checkpoints. Local slices
are applied to the frozen base and the matching LoRA outputs or inputs.
The Learner sums partial gradients within TP and averages across replicas.
"""
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

from engine.qwen3_moe_tp import _Copy, _Reduce, _frozen_shard


@torch.no_grad()
def shard_qwen35(model: nn.Module, group) -> dict:
    base = model.get_base_model()
    cfg = getattr(base.config, "text_config", base.config)
    decoder = getattr(base.model, "language_model", base.model)
    width, rank = dist.get_world_size(group), dist.get_rank(group)
    if cfg.model_type != "qwen3_5_text" or cfg.attention_bias or cfg.attention_dropout:
        raise ValueError("Expected bias-free dense Qwen3.5 text layers without dropout.")
    dims = (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.intermediate_size,
            cfg.linear_num_key_heads, cfg.linear_num_value_heads)
    if any(n % width for n in dims):
        raise ValueError("TP must divide attention head counts and intermediate width.")
    trainable = {id(p) for p in model.parameters() if p.requires_grad}
    covered = set()
    elements = 0

    def copy_input(module, args, kwargs):
        if args:
            return (_Copy.apply(args[0], group), *args[1:]), kwargs
        return args, dict(kwargs, hidden_states=_Copy.apply(kwargs["hidden_states"], group))

    def sum_output(module, args, output):
        return _Reduce.apply(output, group)

    def local_rows(module, args):
        x, = args
        n = x.shape[-1]
        return (F.pad(x, (rank * n, (width - rank - 1) * n)),)

    def part(x, dim, sizes=None):
        if sizes is None:
            return x.chunk(width, dim=dim)[rank]
        # GatedDeltaNet packs Q, K and V consecutively, with a wider V.
        return torch.cat([t.chunk(width, dim=dim)[rank] for t in x.split(sizes, dim=dim)], dim=dim)

    def projection(proj, *, row=False, sizes=None):
        nonlocal elements
        linear = proj.get_base_layer() if hasattr(proj, "get_base_layer") else proj
        if not isinstance(linear, nn.Linear) or linear.bias is not None:
            raise TypeError("TP requires a bias-free linear projection.")
        _frozen_shard(linear, "weight", part(linear.weight, int(row), sizes))
        linear.out_features, linear.in_features = linear.weight.shape
        elements += linear.weight.numel()
        if row:
            proj.register_forward_hook(sum_output)
        if linear is proj:
            return
        for name, a in proj.lora_A.items():
            b = proj.lora_B[name]
            covered.update((id(a.weight), id(b.weight)))
            if row:
                a.register_forward_pre_hook(local_rows)
            else:
                b.register_forward_hook(lambda m, args, out: part(out, -1, sizes))

    counts = {"full_attention": 0, "linear_attention": 0}
    for layer in decoder.layers:
        counts[layer.layer_type] += 1
        mlp = layer.mlp
        mlp.register_forward_pre_hook(copy_input, with_kwargs=True)
        projection(mlp.gate_proj)
        projection(mlp.up_proj)
        projection(mlp.down_proj, row=True)
        mlp.intermediate_size //= width
        if layer.layer_type == "full_attention":
            attn = layer.self_attn
            attn.register_forward_pre_hook(copy_input, with_kwargs=True)
            # Query and gate are interleaved per head. A contiguous slice
            # preserves both halves and the constant Q/KV grouping ratio.
            for name in ("q_proj", "k_proj", "v_proj"):
                projection(getattr(attn, name))
            projection(attn.o_proj, row=True)
            continue
        net = layer.linear_attn
        net.register_forward_pre_hook(copy_input, with_kwargs=True)
        sizes = (net.key_dim, net.key_dim, net.value_dim)
        projection(net.in_proj_qkv, sizes=sizes)
        for name in ("in_proj_z", "in_proj_a", "in_proj_b"):
            projection(getattr(net, name))
        projection(net.out_proj, row=True)
        conv = net.conv1d
        if conv.groups != conv.in_channels or conv.out_channels != sum(sizes):
            raise ValueError("Expected a depthwise QKV convolution.")
        _frozen_shard(conv, "weight", part(conv.weight, 0, sizes))
        if conv.bias is not None:
            _frozen_shard(conv, "bias", part(conv.bias, 0, sizes))
        conv.in_channels = conv.out_channels = conv.groups = sum(sizes) // width
        for name in ("dt_bias", "A_log"):
            _frozen_shard(net, name, part(getattr(net, name), 0))
        for name in ("num_v_heads", "num_k_heads", "key_dim", "value_dim", "conv_dim"):
            setattr(net, name, getattr(net, name) // width)
    if not trainable or not trainable.issubset(covered):
        raise ValueError("Only decoder projection LoRAs can be trained with Qwen3.5 TP.")
    return dict(tp_size=width, tp_rank=rank, layers=len(decoder.layers),
                local_sharded_elements=elements, local_q_heads=cfg.num_attention_heads // width,
                local_kv_heads=cfg.num_key_value_heads // width,
                local_linear_k_heads=cfg.linear_num_key_heads // width,
                local_linear_v_heads=cfg.linear_num_value_heads // width,
                local_mlp_width=cfg.intermediate_size // width, **counts)
