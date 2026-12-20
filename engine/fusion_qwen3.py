"""Co-located Qwen3 or OLMo3 pair for vLLM 0.19.1 V1 (TP=1, FlashAttention).

One scheduler request represents one trajectory. The longer prompt occupies
the scheduler timeline. Each model has its own attention layers and KV pages.
Only hidden states at vLLM's selected sample positions reach the two LM heads.
"""

from __future__ import annotations

import math
from dataclasses import replace

import torch
from vllm.compilation.backends import set_model_tag
from vllm.forward_context import get_forward_context
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM
from vllm.model_executor.models.olmo2 import Olmo2ForCausalLM
from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadata
from vllm.v1.sample.logits_processor.interface import LogitsProcessor, MoveDirectionality
from vllm.v1.worker.gpu_worker import Worker


def fuse_logits(a, b, coefficients):
    """Both model heads emit unprocessed logits. Interpolate in FP32."""
    a, b = a.float(), b.float()
    weight = coefficients.reshape(-1, 1)
    # Preserve the endpoints exactly, even in the presence of cancellation.
    return torch.where(weight == 1, b, torch.where(weight == 0, a, a + weight * (b - a)))


class FusionBatch(LogitsProcessor):
    """Use vLLM's batch-update protocol to follow swaps, preemption and EOS.

    The model reads these persistent buffers before sampling. The processor
    itself leaves the already combined logits untouched.
    """

    def __init__(self, vllm_config, device, is_pin_memory):
        n = vllm_config.scheduler_config.max_num_seqs
        self.single = False
        self.width = vllm_config.additional_config["prompt_capacity"]
        self.rows = [None] * n
        self.prompts = torch.zeros(n, self.width, dtype=torch.int32, device=device)
        self.lengths = torch.zeros(n, dtype=torch.int32, device=device)
        self.offsets = torch.zeros_like(self.lengths)
        self.coefficients = torch.zeros(n, dtype=torch.float32, device=device)

    def is_argmax_invariant(self):
        return False

    def apply(self, logits):
        return logits

    def update_state(self, batch_update):
        if self.single or batch_update is None:
            return
        for i in batch_update.removed:
            self.rows[i] = None
        for i, params, prompt, _ in batch_update.added:
            extra = params.extra_args
            other, weight = extra["partner_prompt"], float(extra["coefficient"])
            if not math.isfinite(weight) or not 0 < len(other) <= len(prompt) <= self.width:
                raise ValueError("Invalid fusion coefficient or prompt lengths")
            self.rows[i] = (other, len(prompt) - len(other), weight)
        for src, dst, direction in batch_update.moved:
            old = self.rows[dst] if direction == MoveDirectionality.SWAP else None
            self.rows[dst], self.rows[src] = self.rows[src], old

        count = batch_update.batch_size
        if not count:
            return
        tokens, offsets, weights = zip(*self.rows[:count], strict=True)
        # Copy only on batch changes. Never replace the tensors captured by CUDA.
        padded = [p + [0] * (self.width - len(p)) for p in tokens]
        for dst, values in ((self.prompts, padded), (self.offsets, offsets),
                            (self.lengths, list(map(len, tokens))), (self.coefficients, weights)):
            dst[:count].copy_(torch.tensor(values, dtype=dst.dtype, device="cpu"), non_blocking=True)

    def partner_inputs(self, ids, positions, meta, block_size):
        """Right-align queries, but store only real tokens in the partner KV.

        FlashAttention's bottom-right causal mask handles a longer Q than K
        during prefill. The first 'offset' queries have no keys. Their KV slot
        is -1 and they cannot affect any real token. Recompute physical slots
        through the page table (subtracting from a slot fails at page edges).
        """
        n = meta.seq_lens.shape[0]
        token_indices = torch.arange(ids.numel(), device=ids.device, dtype=torch.int32)
        rows = torch.searchsorted(meta.query_start_loc[1:], token_indices, right=True).clamp_max(n - 1)
        relative = positions - self.offsets[rows]
        pos = relative.clamp_min(0)
        prompt_ids = self.prompts[rows, pos.clamp_max(self.width - 1)]
        partner_ids = torch.where(relative < self.lengths[rows], prompt_ids, ids)
        # Padded graph rows have no live page. Do not index stale positions.
        valid = (meta.slot_mapping >= 0) & (relative >= 0)
        pos = torch.where(valid, pos, 0)
        pages = meta.block_table[rows, pos // block_size].long()
        slots = torch.where(valid, pages * block_size + pos % block_size, -1)
        lengths = (meta.seq_lens - self.offsets[:n]).clamp_min(0)
        # FA3's optional precomputed schedule was built for the other
        # sequence lengths. Let FA3 schedule from the partner lengths.
        return partner_ids, pos, replace(meta, seq_lens=lengths, slot_mapping=slots,
                                         scheduler_metadata=None)


class FusionPair:
    """Both towers use the native vLLM implementation of the selected family."""

    def __init__(self, *, vllm_config, prefix=""):
        with set_model_tag("fusion_primary"):
            super().__init__(vllm_config=vllm_config, prefix=prefix)
        options = vllm_config.additional_config
        self.endpoint = None
        self.excluded_ids = options.get("excluded_ids")
        self.primary_is_b = options["primary_is_b"]
        self.block_size = vllm_config.cache_config.block_size
        with set_model_tag("fusion_partner"):
            self.partner = self.tower(vllm_config=vllm_config, prefix="partner")
        self.shared = options.get("share_weights", False)
        if self.shared:
            # Share immutable parameters only. Each attention module must
            # retain its own layer name, KV pages and RoPE positions.
            for name, _ in list(self.partner.named_parameters(remove_duplicate=False)):
                parent, _, leaf = name.rpartition(".")
                setattr(self.partner.get_submodule(parent), leaf, self.get_parameter(name))
            self.secondary_weights = []
        else:
            self.secondary_weights = [
                DefaultModelLoader.Source(options["partner_path"], revision=None, prefix="partner.")
            ]
        self.partner_layers = [layer.self_attn.attn.layer_name for layer in self.partner.model.layers]

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None, **kwargs):
        if inputs_embeds is not None or intermediate_tensors is not None:
            raise ValueError("Fusion requires token IDs and pipeline_parallel_size=1")
        # At endpoints the scheduler already holds the chosen model's prompt.
        # Use its native attention metadata and omit the other tower entirely.
        if self.endpoint is not None:
            if self.endpoint == self.primary_is_b:
                return super().forward(input_ids, positions)
            return self.partner(input_ids, positions)
        first = super().forward(input_ids, positions)
        context = get_forward_context()
        other_ids, other_pos = input_ids, positions
        if context.attn_metadata:
            meta = context.attn_metadata[self.partner_layers[0]]
            if not isinstance(meta, FlashAttentionMetadata) or meta.use_cascade:
                raise RuntimeError("Fusion requires non-cascade FlashAttention")
            other_ids, other_pos, other_meta = self.batch.partner_inputs(
                input_ids, positions, meta, self.block_size
            )
            for name in self.partner_layers:
                context.attn_metadata[name] = other_meta
                context.slot_mapping[name] = other_meta.slot_mapping
        second = self.partner(other_ids, other_pos)
        return torch.cat((first, second), dim=-1)

    def compute_logits(self, hidden_states):
        if self.endpoint is not None:
            if self.endpoint == self.primary_is_b:
                return super().compute_logits(hidden_states)
            return self.partner.compute_logits(hidden_states)
        first, second = hidden_states.chunk(2, dim=-1)
        z1 = super().compute_logits(first.contiguous())
        z2 = self.partner.compute_logits(second.contiguous())
        a, b = (z2, z1) if self.primary_is_b else (z1, z2)
        logits = fuse_logits(a, b, self.batch.coefficients[:a.shape[0]])
        if self.excluded_ids:
            # OLMo's tool tags and reserved tokens have conflicting meanings.
            # This path is never used by native single-model endpoints.
            start, end = self.excluded_ids
            logits[:, start:end] = -torch.inf
        return logits


class FusionQwen3ForCausalLM(FusionPair, Qwen3ForCausalLM):
    tower = Qwen3ForCausalLM


# vLLM 0.19.1 maps Olmo3ForCausalLM to the native Olmo2 implementation.
class FusionOlmo3ForCausalLM(FusionPair, Olmo2ForCausalLM):
    tower = Olmo2ForCausalLM


class FusionWorker(Worker):
    def load_model(self, **kwargs):
        super().load_model(**kwargs)
        runner = self.model_runner
        model = runner.get_model()
        if not isinstance(model, FusionPair):
            raise RuntimeError("vLLM did not load the paired model")
        model.batch, = (p for p in runner.input_batch.logitsprocs.all if isinstance(p, FusionBatch))

    @torch.inference_mode()
    def select_endpoint(self, endpoint):
        """Only called between drained phases. A graph bakes in its forward path."""
        runner = self.model_runner
        model = runner.get_model()
        if endpoint not in (None, 0, 1):
            raise ValueError("Invalid model endpoint")
        if endpoint != model.endpoint:
            torch.cuda.synchronize()
            runner.model.clear_graphs()
            model.endpoint = endpoint
            model.batch.single = endpoint is not None
            model.batch.rows[:] = [None] * len(model.batch.rows)
            runner.capture_model()
        return self.fusion_status()

    def fusion_status(self):
        runner = self.model_runner
        model = runner.get_model()
        cfg = runner.compilation_config
        a = model.model.layers
        b = model.partner.model.layers
        distinct = all(x.self_attn.attn.kv_cache.data_ptr() != y.self_attn.attn.kv_cache.data_ptr()
                       for x, y in zip(a, b, strict=True))
        shared = all(model.get_parameter(name).data_ptr() == weight.data_ptr()
                     for name, weight in model.partner.named_parameters())
        if shared != model.shared:
            raise RuntimeError("Unexpected parameter sharing between the two models")
        return dict(graph_mode=cfg.cudagraph_mode.name, enforce_eager=runner.model_config.enforce_eager,
                    shared_weights=shared,
                    layers_per_model=len(a), separate_kv=distinct, endpoint=model.endpoint,
                    graph_count=sum(x.cudagraph is not None for x in runner.model.concrete_cudagraph_entries.values()))
