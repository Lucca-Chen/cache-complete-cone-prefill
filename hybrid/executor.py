"""One prefill executor for the hybrid models of Section 4.4 and Appendix G.

The pretrained modules supply every normalization, projection, convolution kernel and feed-forward
block, so dense prefill, FLS and C3P differ only in the rows that each layer computes.
"""

from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.nn.attention.bias import causal_lower_right

from c3p import Rows, plan
from c3p.models import mixers


@dataclass(frozen=True)
class Family:
    """Module names of one architecture, in the order in which a layer applies them."""

    mixer_norm: str
    ffn_norm: str
    ffn: str
    final_norm: str
    q_norm: str = "q_norm"
    k_norm: str = "k_norm"
    output: str = "o_proj"
    mixer_post_norm: str = ""
    ffn_post_norm: str = ""
    gate: Callable | None = None  # output gate per head
    rope_by_kind: bool = True  # separate rotary parameters for global and local layers
    rope_dtype: torch.dtype | None = None
    query_rows: int | None = None  # limit per attention call


LFM2 = Family(
    "operator_norm", "ffn_norm", "feed_forward", "embedding_norm",
    q_norm="q_layernorm", k_norm="k_layernorm", output="out_proj", rope_by_kind=False,
)  # fmt: skip
FAMILIES = {
    "lfm2": LFM2,
    "lfm2_moe": LFM2,
    "lfm3": Family(
        "operator_norm", "ffn_norm", "feed_forward", "embedding_norm",
        mixer_post_norm="post_operator_norm", ffn_post_norm="post_ffn_norm",
        gate=lambda attention, z: attention.gate_proj(z).sigmoid(), rope_dtype=torch.float32,
    ),
    "gemma3_text": Family(
        "input_layernorm", "pre_feedforward_layernorm", "mlp", "norm",
        mixer_post_norm="post_attention_layernorm", ffn_post_norm="post_feedforward_layernorm",
    ),
    "laguna": Family(
        "input_layernorm", "post_attention_layernorm", "mlp", "norm",
        gate=lambda attention, z: F.softplus(attention.g_proj(z).float()).to(z.dtype), query_rows=65536,
    ),
}  # fmt: skip


def in_blocks(function, rows, limit, dim=1):
    """Apply function(a, b) to row ranges of at most `limit` rows. This only bounds activation memory."""
    if rows <= limit:
        return function(0, rows)
    return torch.cat([function(a, min(rows, a + limit)) for a in range(0, rows, limit)], dim)


def optional(module, name, x):
    """Apply a submodule that only some architectures have."""
    submodule = getattr(module, name, None)
    return x if submodule is None else submodule(x)


def rotate(x, cos, sin, dtype=None):
    """Rotary embedding of the first cos.shape[-1] features of [batch, heads, rows, head dim]."""
    y, rest = x[..., : cos.shape[-1]].to(dtype or x.dtype), x[..., cos.shape[-1] :]
    a, b = y.chunk(2, -1)
    y = (y * cos[:, None] + torch.cat((-b, a), -1) * sin[:, None]).to(x.dtype)
    return torch.cat((y, rest), -1) if rest.shape[-1] else y


def repeat_heads(x, heads):
    return x if x.shape[1] == heads else x.repeat_interleave(heads // x.shape[1], 1)


class Executor:
    """Layer-by-layer prefill of a Hugging Face causal language model.

    A cache has one entry per layer: rotated keys and values for attention, or the last W projected
    inputs for a convolution of width W. Sliding-window layers keep the last w - 1 positions.
    """

    def __init__(self, model, tile=4096):
        self.model, self.tile = model, tile
        self.inner = getattr(model.model, "language_model", model.model)
        self.config = self.inner.config
        for feature in ("attn_logit_softcapping", "use_bidirectional_attention"):
            if getattr(self.config, feature, None):
                raise NotImplementedError(feature)
        self.family = FAMILIES[self.config.model_type]
        self.layers = list(self.inner.layers)
        self.mixers = mixers(self.config.to_dict())
        self.devices = [next(layer.parameters()).device for layer in self.layers]
        self.rope = getattr(self.inner, "rotary_emb", None) or self.inner.pos_emb

    def global_attention(self, q, k, v, scale):
        """Causal attention whose last query and last key share one position."""
        m, n = q.shape[2], k.shape[2]
        mask = dict(is_causal=True) if m == n else dict(attn_mask=causal_lower_right(m, n))
        try:
            return F.scaled_dot_product_attention(q, k, v, scale=scale, enable_gqa=True, **mask)
        except torch.OutOfMemoryError:
            raise
        except (RuntimeError, TypeError, NotImplementedError):
            pass  # this kernel needs as many key/value heads as query heads
        k, v = repeat_heads(k, q.shape[1]), repeat_heads(v, q.shape[1])
        return F.scaled_dot_product_attention(q, k, v, scale=scale, **mask)

    def local_attention(self, q, k, v, q_start, k_start, window, scale):
        """Sliding-window attention in tiles of queries, each with the keys inside its windows."""

        def tile(a, b):
            first, last = max(k_start, q_start + a - window + 1), q_start + b
            row = torch.arange(q_start + a, last, device=q.device)[:, None]
            col = torch.arange(first, last, device=q.device)[None]
            keys, values = (
                repeat_heads(x[:, :, first - k_start : last - k_start], q.shape[1]) for x in (k, v)
            )
            mask = (col <= row) & (col > row - window)
            return F.scaled_dot_product_attention(q[:, :, a:b], keys, values, attn_mask=mask, scale=scale)

        return in_blocks(tile, q.shape[2], self.tile, dim=2)

    def attention(self, i, h, q_rows, start, past):
        """Attention layer on the input rows h, the first of which has the absolute position start."""
        family, layer, window = self.family, self.layers[i], self.mixers[i].window
        module, rows = layer.self_attn, h.shape[1]

        def heads(x):
            return x.view(*x.shape[:2], -1, module.head_dim)

        z = getattr(layer, family.mixer_norm)(h)
        kind = dict(layer_type=self.config.layer_types[i]) if family.rope_by_kind else {}
        positions = torch.arange(start, start + rows, device=h.device)[None]
        cos, sin = (x.to(h.device, family.rope_dtype) for x in self.rope(z, position_ids=positions, **kind))
        k = getattr(module, family.k_norm)(heads(module.k_proj(z))).transpose(1, 2)
        k = rotate(k, cos, sin, family.rope_dtype)
        v = heads(module.v_proj(z)).transpose(1, 2)
        if past is not None:
            k, v = torch.cat((past[0], k), 2), torch.cat((past[1], v), 2)
        k_start = start + rows - k.shape[2]
        cache = k, v
        if window and k.shape[2] >= window:  # decoding reads only the last w - 1 positions
            cache = tuple(x[:, :, 1 - window :].clone() for x in cache)
        if q_rows == 0:
            return None, cache

        def outputs(a, b):
            a, b = a + rows - q_rows, b + rows - q_rows
            q = getattr(module, family.q_norm)(heads(module.q_proj(z[:, a:b]))).transpose(1, 2)
            q = rotate(q, cos[:, a:b], sin[:, a:b], family.rope_dtype)
            if window:
                y = self.local_attention(q, k, v, start + a, k_start, window, module.scaling)
            else:
                last = start + b - k_start
                y = self.global_attention(q, k[:, :, :last], v[:, :, :last], module.scaling)
            y = y.transpose(1, 2)
            if family.gate is not None:
                y = y * family.gate(module, z[:, a:b])[..., None]
            return getattr(module, family.output)(y.flatten(2))

        return in_blocks(outputs, q_rows, family.query_rows or q_rows), cache

    def convolution(self, i, h, q_rows, start, past):
        """Gated causal convolution. The last W projected inputs are the continuation state."""
        layer, width, rows = self.layers[i], self.mixers[i].window, h.shape[1]
        module, kernel = layer.conv, layer.conv.conv
        b, c, x = module.in_proj(getattr(layer, self.family.mixer_norm)(h)).transpose(1, 2).chunk(3, 1)
        x = b * x
        if past is None:
            y = F.conv1d(x, kernel.weight, kernel.bias, padding=width - 1, groups=x.shape[1])[..., :rows]
            cache = x[..., -width:].clone() if rows >= width else F.pad(x, (width - rows, 0))
        else:
            x = torch.cat((past, x), -1)
            y = F.conv1d(x[..., 1:], kernel.weight, kernel.bias, groups=x.shape[1])
            cache = x[..., -width:].clone()
        if q_rows == 0:
            return None, cache
        y = c[..., rows - q_rows :] * y[..., rows - q_rows :]
        return module.out_proj(y.transpose(1, 2).contiguous()), cache

    def finish(self, i, h, y):
        """Residual updates and the feed-forward block of the rows that need full outputs."""
        layer, family = self.layers[i], self.family
        h = h + optional(layer, family.mixer_post_norm, y)
        z, block = getattr(layer, family.ffn_norm)(h), getattr(layer, family.ffn)
        limit = max(4096, 65536 // len(h))
        y = in_blocks(lambda a, b: block(z[:, a:b].contiguous()), h.shape[1], limit)
        return h + optional(layer, family.ffn_post_norm, y)

    def run(self, h, rows, cache, new, seen=0, layers=None):
        """Run layers for `new` tokens that follow `seen` cached ones, and update the cache in place.

        rows[i] counts the full-output rows and the K/V rows of layer i among the new tokens, and h
        holds at least the input rows of the first layer.
        """
        for i in range(len(self.layers)) if layers is None else layers:
            q, p = rows[i]
            if p == 0:  # this layer and the layers above it need none of the new tokens
                break
            h = h[:, h.shape[1] - p :].to(self.devices[i])
            # A slice that starts after the first new token contains all of its windows.
            past = cache[i] if p == new else None
            mixer = self.convolution if self.mixers[i].kind == "conv" else self.attention
            y, cache[i] = mixer(i, h, q, seen + new - p, past)
            h = h[:, p - q :]
            if q:
                h = self.finish(i, h, y)
        return h

    def embed(self, ids):
        return self.inner.embed_tokens(ids.to(self.devices[0]))

    def readout(self, h):
        """Logits of the last position."""
        logits = self.model.lm_head(getattr(self.inner, self.family.final_norm)(h[:, -1:]))[:, -1]
        cap = getattr(self.config, "final_logit_softcapping", None)
        return logits if cap is None else cap * torch.tanh(logits / cap)

    @torch.inference_mode()
    def prefill(self, ids, method="c3p", cache=None, seen=0):
        """Last-position logits and the complete cache for the tokens [batch, new] after `seen` cached ones."""
        cache, new = list(cache) if cache else [None] * len(self.layers), ids.shape[1]
        h = self.run(self.embed(ids), plan(self.mixers, new, method), cache, new, seen)
        return self.readout(h), cache

    @torch.inference_mode()
    def prefill_chunked(self, ids, chunk, method="c3p"):
        """Prefill in consecutive chunks (Appendix G.4).

        C3P plans the cone once for the whole prompt, and every chunk computes the part of the cone
        that lies inside it. FLS can slice only the last chunk.
        """
        n, cache = ids.shape[1], [None] * len(self.layers)
        cone = plan(self.mixers, n, "c3p")
        for a in range(0, n, chunk):
            b = min(n, a + chunk)
            if method == "c3p":
                rows = [Rows(*(max(0, b - max(a, n - count)) for count in layer)) for layer in cone]
            else:
                rows = plan(self.mixers, b - a, method if b == n else "dense")
            h = self.run(self.embed(ids[:, a:b]), rows, cache, b - a, a)
        return self.readout(h), cache
