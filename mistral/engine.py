"""FLS and C3P inside vLLM 0.11.0 (Appendix G.3).

vLLM keeps its scheduler, prefill chunks, paged cache, prefix lookup and eviction. install() replaces
three functions, so that

- the attention metadata also record the chunk of every request,
- the forward pass computes only the scheduled rows of every chunk,
- C3P publishes only those blocks to the prefix cache that every layer has filled. FLS fills and
  publishes every block, like the original engine.

vLLM chooses the chunks step by step, so the cone is planned for every chunk and not for the whole
prompt. When a prompt or chunk is longer than the window, C3P publishes only its last blocks. A later
prompt then finds them only if it shares the earlier one up to this end.
"""

import dataclasses

import numpy as np
import torch

SELECTED = dict(method="fls")


def first_block(end, window, block):
    """First cache block that C3P fills when `end` positions of a request have been processed.

    The next tokens read the last window - 1 positions. One more block is filled, because a repeated
    prompt cannot reuse its own last block.
    """
    return np.maximum(0, np.maximum(0, end - window + 1) // block - 1)


def chunk_rows(ends, computed, depth, window, block, method):
    """First full-output row and first key-value row of every layer, for one chunk of every request.

    The chunk of request i covers the absolute positions computed[i], ..., ends[i] - 1. The cache
    already holds the earlier positions that its windows can read. Only the last row needs logits.
    """
    state = np.maximum(computed, first_block(ends, window, block) * block)
    rows, below = [], ends - 1
    for layer in reversed(range(depth)):
        if method == "fls":
            q, p = (computed if layer < depth - 1 else ends - 1), computed
        else:
            q = below
            p = np.maximum(computed, np.minimum(state, q - window + 1))
        rows.append((q, p))
        below = p
    return rows[::-1]


def scheduled_forward(model, input_ids, positions, metadata, starts, ends, block, method):
    """The forward pass of the vLLM Llama model, which Mistral uses, on the scheduled rows.

    The rows of all requests are concatenated. Request i has the batch rows starts[i], ...,
    starts[i + 1] - 1, and its last row has the absolute position ends[i] - 1.
    """
    computed, device = ends - np.diff(starts), input_ids.device

    def batch_rows(first):
        return np.concatenate([np.arange(b - (end - f), b) for f, b, end in zip(first, starts[1:], ends)])

    def index(rows, among=None):
        return torch.from_numpy(rows if among is None else np.searchsorted(among, rows)).to(device)

    present, residual = np.arange(starts[-1]), None
    h = model.get_input_embeddings(input_ids[: len(present)])
    window = model.config.sliding_window
    for layer, (q_first, p_first) in zip(
        model.layers, chunk_rows(ends, computed, len(model.layers), window, block, method)
    ):
        q_rows, p_rows = batch_rows(q_first), batch_rows(p_first)
        take_p, take_q = index(p_rows, present), index(q_rows, p_rows)
        h = h[take_p]
        if residual is None:
            z, residual = layer.input_layernorm(h), h
        else:
            z, residual = layer.input_layernorm(h, residual[take_p])
        attention = layer.self_attn
        projected, _ = attention.qkv_proj(z)
        q, k, v = projected.split([attention.q_size, attention.kv_size, attention.kv_size], dim=-1)
        q, k = attention.rotary_emb(positions[index(p_rows)], q, k)
        name, counts = attention.attn.layer_name, ends - q_first
        original = metadata[name]
        metadata[name] = dataclasses.replace(
            original,
            num_actual_tokens=len(q_rows),
            max_query_len=int(counts.max()),
            query_start_loc=torch.tensor([0, *counts.cumsum()], dtype=torch.int32, device=device),
            slot_mapping=original.slot_mapping[index(p_rows)],
        )
        try:
            y = attention.attn(q[take_q], k, v)
        finally:
            metadata[name] = original
        y, _ = attention.o_proj(y)
        z, residual = layer.post_attention_layernorm(y, residual[take_q])
        h, present = layer.mlp(z), q_rows
    h, _ = model.norm(h, residual)
    out = h.new_zeros(len(input_ids), h.shape[-1])
    out[index(present)] = h
    return out


def install():
    """Patch vLLM. SELECTED["method"] then chooses the schedule of every following step."""
    from importlib.metadata import version

    from vllm.forward_context import get_forward_context
    from vllm.model_executor.models.llama import LlamaModel
    from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadataBuilder
    from vllm.v1.core.single_type_kv_cache_manager import SingleTypeKVCacheManager

    if version("vllm") != "0.11.0":
        raise RuntimeError("the patch is written for vllm==0.11.0")
    build = FlashAttentionMetadataBuilder.build
    forward = LlamaModel.forward
    cache_blocks = SingleTypeKVCacheManager.cache_blocks

    def build_with_chunks(self, common_prefix_len, common_attn_metadata, fast_build=False):
        result = build(self, common_prefix_len, common_attn_metadata, fast_build)
        bounds = common_attn_metadata.query_start_loc_cpu, common_attn_metadata.seq_lens_cpu
        result.chunks = tuple(np.array(values.tolist()) for values in bounds)
        return result

    def forward_rows(self, input_ids, positions, intermediate_tensors, inputs_embeds=None):
        context = get_forward_context()
        metadata = context.attn_metadata
        if metadata:
            starts, ends = next(iter(metadata.values())).chunks
            if (np.diff(starts) > 1).any():
                block = self.layers[0].self_attn.attn.kv_cache[context.virtual_engine].shape[2]
                return scheduled_forward(
                    self, input_ids, positions, metadata, starts, ends, block, SELECTED["method"]
                )
        # Start-up runs without a cache, and steps that only decode and need every row.
        return forward(self, input_ids, positions, intermediate_tensors, inputs_embeds)

    def publish(self, request, num_tokens):
        if SELECTED["method"] == "c3p":
            first = int(first_block(num_tokens, self.kv_cache_spec.sliding_window, self.block_size))
            key = request.request_id
            self.num_cached_block[key] = max(self.num_cached_block[key], first)
        cache_blocks(self, request, num_tokens)

    FlashAttentionMetadataBuilder.build = build_with_chunks
    LlamaModel.forward = forward_rows
    SingleTypeKVCacheManager.cache_blocks = publish


def check_rows(trials=2000, seed=0):
    """Simulate chunked prefills on position sets, for both schedules.

    Every layer must find its input rows, every key inside its windows, the state for decoding and
    all published blocks.
    """
    rng = np.random.default_rng(seed)
    for _ in range(trials):
        depth, window, block = rng.integers(1, 7), rng.integers(2, 24), rng.integers(1, 9)
        n, method = rng.integers(1, 120), ("fls", "c3p")[rng.integers(2)]
        filled = np.zeros((depth, n), dtype=bool)  # keys and values in the cache
        # The prefill may start after a prefix-cache hit, which holds only the last window.
        done = rng.integers(0, (n - 1) // block + 1) * block
        filled[:, max(0, done - window + 1) : done] = True
        first_new = done
        while done < n:
            end = int(rng.integers(done + 1, n + 1))
            available = done
            for layer, (q, p) in enumerate(
                chunk_rows(np.array([end]), np.array([done]), depth, window, block, method)
            ):
                q, p = int(q[0]), int(p[0])
                assert available <= p <= q < end
                filled[layer, p:end] = True
                assert filled[layer, max(0, q - window + 1) : end].all()
                available = q
            assert filled[:, max(0, end - window + 1) : end].all()
            published = 0 if method == "fls" else int(first_block(end, window, block)) * block
            assert filled[:, max(published, first_new) : end // block * block].all()
            done = end
    return trials
