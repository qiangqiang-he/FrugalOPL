"""Match vLLM's OLMo3 full-attention-only YaRN without changing HF globally."""
from __future__ import annotations

import copy
from collections.abc import Mapping

import torch
from transformers.models.olmo3.modeling_olmo3 import Olmo3ForCausalLM, Olmo3RotaryEmbedding


class _LayerwiseRotaryEmbedding(torch.nn.Module):
    """Compute both immutable rotary pairs once per model forward."""

    def __init__(self, full_attention: Olmo3RotaryEmbedding, config):
        super().__init__()
        self.full_attention = full_attention
        sliding_config = copy.deepcopy(config)
        sliding_config.rope_parameters = {
            "rope_type": "default",
            "rope_theta": config.rope_parameters["rope_theta"],
        }
        self.sliding_attention = Olmo3RotaryEmbedding(
            sliding_config, device=full_attention.inv_freq.device
        )

    def forward(self, hidden_states, position_ids):
        return {
            "full_attention": self.full_attention(hidden_states, position_ids),
            "sliding_attention": self.sliding_attention(hidden_states, position_ids),
        }


def _select_layer_rotary(attention, args, kwargs):
    pairs = kwargs.get("position_embeddings")
    if not isinstance(pairs, Mapping):
        raise RuntimeError("OLMo3 layerwise RoPE requires both attention-type rotary pairs.")
    kind = attention.attention_type
    if kind not in ("full_attention", "sliding_attention") or kind not in pairs:
        raise RuntimeError(f"Unsupported OLMo3 attention type: {kind!r}.")
    # No mutable cache: checkpoint recomputation selects from its own forward's pairs.
    return args, {**kwargs, "position_embeddings": pairs[kind]}


class Olmo3FullAttentionYaRNForCausalLM(Olmo3ForCausalLM):
    """Native HF model/weights with per-layer RoPE selection matching vLLM."""

    def __init__(self, config):
        if getattr(config, "model_type", None) != "olmo3":
            raise ValueError("Full-attention-only OLMo3 YaRN requires an olmo3 model.")
        if config.rope_parameters.get("rope_type") != "yarn":
            raise ValueError("Full-attention-only OLMo3 YaRN requires rope_type=yarn.")
        if not config.layer_types or set(config.layer_types) - {"full_attention", "sliding_attention"}:
            raise ValueError("OLMo3 layer_types must identify full/sliding attention layers.")
        super().__init__(config)
        self.model.rotary_emb = _LayerwiseRotaryEmbedding(self.model.rotary_emb, config)
        for layer in self.model.layers:
            layer.self_attn.register_forward_pre_hook(_select_layer_rotary, with_kwargs=True)
