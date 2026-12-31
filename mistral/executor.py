"""Prefill and decoding of Mistral-7B on selected rows (Section 4.3 and Appendix C.3)."""

import torch
import torch.nn.functional as F

from c3p import Layer, plan
from c3p.local import rolling_cache, tiled_attention
from c3p.models import MODELS

BLOCK = 128  # rows per tile of FlashAttention-2


def fa2_attention(flash, align):
    """Local attention of FlashAttention-2 on [rows, heads, head dim].

    FlashAttention-2 aligns the last query with the last key, so all spans must end at the same
    absolute position. With `align`, zero rows in front move both starts to multiples of 128 absolute
    positions. The added queries are discarded, and the added keys lie before every window, because a
    schedule starts the keys at the window of its first query or earlier.
    """

    def pad(x, rows):
        return F.pad(x, (0, 0, 0, 0, rows, 0)) if rows else x

    def attention(q, k, v, q_start, k_start, window):
        extra_q, extra_k = (q_start % BLOCK, k_start % BLOCK) if align else (0, 0)
        q, k, v = pad(q, extra_q), pad(k, extra_k), pad(v, extra_k)
        # The left radius excludes the current position.
        out = flash(q[None], k[None], v[None], causal=True, window_size=(window - 1, 0))
        return out[0, extra_q:].flatten(1)

    return attention


def rotate(x, cos, sin):
    a, b = x.chunk(2, -1)
    return x * cos[:, None] + torch.cat((-b, a), -1) * sin[:, None]


class Executor:
    """The Hugging Face modules of every layer, applied to the rows of a schedule.

    `flash` is the FlashAttention-2 function. Without it, attention is the tiled SDPA of the
    synthetic experiments. Tokens are one unpadded prompt [rows].
    """

    def __init__(self, model, flash=None):
        self.model, self.inner = model, model.model
        self.window = model.config.sliding_window
        self.layers = [Layer("sliding", self.window)] * model.config.num_hidden_layers
        self.attention = fa2_attention(flash, align=True) if flash else tiled_attention
        self.decode_attention = fa2_attention(flash, align=False) if flash else tiled_attention

    def rotary(self, x, positions):
        cos, sin = self.inner.rotary_emb(x[None], positions[None])
        return cos[0], sin[0]

    def project(self, attention, z, q_from, cos, sin):
        """Rotated queries of the rows from q_from on, and rotated keys and values of all rows."""
        shape = (-1, attention.head_dim)
        q = attention.q_proj(z[q_from:]).unflatten(-1, shape)
        k, v = (projection(z).unflatten(-1, shape) for projection in (attention.k_proj, attention.v_proj))
        return rotate(q, cos[q_from:], sin[q_from:]), rotate(k, cos, sin), v

    @torch.inference_mode()
    def prefill(self, tokens, method="c3p"):
        """Logits [1, vocabulary] at the last position, and the rolling cache of every layer."""
        if method == "hf":
            return self.hugging_face(tokens)
        n = len(tokens)
        rows = plan(self.layers, n, method)
        start = n - rows[0].p  # absolute position of the first row of x
        x = self.inner.embed_tokens(tokens[start:])
        cos, sin = self.rotary(x, torch.arange(n, device=tokens.device))
        caches = []
        for layer, (q_rows, p_rows) in zip(self.inner.layers, rows):
            q_start, k_start = n - q_rows, n - p_rows
            z = layer.input_layernorm(x[k_start - start :])
            q, k, v = self.project(layer.self_attn, z, q_start - k_start, cos[k_start:], sin[k_start:])
            caches.append(rolling_cache(k, v, n, self.window))
            y = self.attention(q, k, v, q_start, k_start, self.window)
            x = x[q_start - start :] + layer.self_attn.o_proj(y)
            x = x + layer.mlp(layer.post_attention_layernorm(x))
            start = q_start
        return self.model.lm_head(self.inner.norm(x[-1:])), caches

    def hugging_face(self, tokens):
        """The comparator: the Hugging Face forward pass, followed by the same rolling cache."""
        out = self.model(input_ids=tokens[None], use_cache=True, logits_to_keep=1)
        return out.logits[0], [
            rolling_cache(layer.keys[0].transpose(0, 1), layer.values[0].transpose(0, 1), len(tokens), self.window)
            for layer in out.past_key_values.layers
        ]

    @torch.inference_mode()
    def decode(self, token, caches):
        """One decoding step. It is the same for every prefill schedule."""
        seen, new = caches[0].seen, []
        x = self.inner.embed_tokens(token.reshape(1))
        cos, sin = self.rotary(x, torch.tensor([seen], device=token.device))
        for layer, cache in zip(self.inner.layers, caches, strict=True):
            q, k, v = self.project(layer.self_attn, layer.input_layernorm(x), 0, cos, sin)
            k, v = torch.cat((cache.key, k)), torch.cat((cache.value, v))
            new.append(rolling_cache(k, v, seen + 1, self.window))
            y = self.decode_attention(q, k, v, seen, cache.start, self.window)
            x = x + layer.self_attn.o_proj(y)
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        return self.model.lm_head(self.inner.norm(x)), new


def match(model, attention):
    """Give the Hugging Face forward pass the attention function of the executor, and no full mask."""
    from transformers import AttentionInterface, AttentionMaskInterface

    def forward(module, q, k, v, mask, sliding_window=None, **unused):
        q, k, v = (x[0].transpose(0, 1) for x in (q, k, v))
        return attention(q, k, v, len(k) - len(q), 0, sliding_window)[None], None

    AttentionInterface.register("matched", forward)
    AttentionMaskInterface.register("matched", lambda *args, **kwargs: None)
    model.set_attn_implementation("matched")


def reference_flash(q, k, v, causal, window_size):
    """What FlashAttention-2 computes, in plain PyTorch, for the smoke tests on CPU."""
    rows = torch.arange(q.shape[1])[:, None] + k.shape[1] - q.shape[1]
    cols = torch.arange(k.shape[1])[None]
    mask = (cols <= rows) & (cols >= rows - window_size[0])
    groups = q.shape[2] // k.shape[2]
    k, v = k.repeat_interleave(groups, 2), v.repeat_interleave(groups, 2)
    return F.scaled_dot_product_attention(*(x.transpose(1, 2) for x in (q, k, v)), attn_mask=mask).transpose(1, 2)


def tiny():
    """A random FP32 model with a window of six tokens."""
    from transformers import MistralConfig, MistralForCausalLM

    torch.manual_seed(0)
    config = MistralConfig(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=6, num_attention_heads=4,
        num_key_value_heads=2, sliding_window=6, pad_token_id=0, bos_token_id=1, eos_token_id=2,
    )  # fmt: skip
    return MistralForCausalLM(config).eval()


def load(kernel, device, smoke):
    """Executor of Mistral-7B in BF16 with the kernel "fa2" or "sdpa".

    With FlashAttention-2, the Hugging Face comparator keeps its own integration, whose window has the
    same endpoints. With tiled SDPA, it calls the attention function of the executor.
    """
    if smoke:
        flash = reference_flash if kernel == "fa2" else None
        model = tiny()
        match(model, fa2_attention(flash, align=False) if flash else tiled_attention)
        return Executor(model, flash)
    from transformers import MistralForCausalLM

    repository, revision = MODELS["mistral-7b"]
    model = MistralForCausalLM.from_pretrained(
        repository, revision=revision, dtype=torch.bfloat16,
        attn_implementation="flash_attention_2" if kernel == "fa2" else "sdpa",
    ).to(device).eval()  # fmt: skip
    if kernel == "fa2":
        from flash_attn import flash_attn_func

        return Executor(model, flash_attn_func)
    match(model, tiled_attention)
    return Executor(model)
