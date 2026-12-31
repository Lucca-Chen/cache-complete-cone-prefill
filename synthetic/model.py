"""The synthetic decoder of Appendix C.1, with one executor for all schedules."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from c3p import Layer, plan
from c3p.local import Cache, rolling_cache, tiled_attention


@dataclass(frozen=True)
class Config:
    depth: int
    window: int
    d: int = 512
    d_kv: int = 128
    d_ff: int = 2048
    vocab: int = 512
    heads: int = 8
    kv_heads: int = 2
    tile: int = 128
    context: int = 65536


def rms_norm(x, weight):
    y = x.double() if x.dtype == torch.float64 else x.float()
    return (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-6)).to(x.dtype) * weight


def rotary(x, start):
    """Rotary embedding of [rows, heads, dim] at absolute positions start, start + 1, ..."""
    dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    dim = x.shape[-1]
    frequency = 10000.0 ** (-torch.arange(0, dim, 2, device=x.device, dtype=dtype) / dim)
    position = torch.arange(start, start + len(x), device=x.device, dtype=dtype)
    angle = position[:, None, None] * frequency
    cos, sin = angle.cos().to(x.dtype), angle.sin().to(x.dtype)
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), -1).flatten(-2)


class Block(nn.Module):
    """Pre-norm grouped-query attention and a gated SiLU feed-forward block."""

    def __init__(self, c):
        super().__init__()
        self.heads, self.kv_heads = c.heads, c.kv_heads
        self.q = nn.Linear(c.d, c.d, bias=False)
        self.k = nn.Linear(c.d, c.d_kv, bias=False)
        self.v = nn.Linear(c.d, c.d_kv, bias=False)
        self.o = nn.Linear(c.d, c.d, bias=False)
        self.gate = nn.Linear(c.d, c.d_ff, bias=False)
        self.up = nn.Linear(c.d, c.d_ff, bias=False)
        self.down = nn.Linear(c.d_ff, c.d, bias=False)
        self.norm1 = nn.Parameter(torch.ones(c.d))
        self.norm2 = nn.Parameter(torch.ones(c.d))

    def keys_values(self, z, start):
        k = rotary(self.k(z).view(len(z), self.kv_heads, -1), start)
        return k, self.v(z).view(len(z), self.kv_heads, -1)

    def queries(self, z, start):
        return rotary(self.q(z).view(len(z), self.heads, -1), start)

    def finish(self, x, attention):
        """Residual updates of the rows that need full outputs."""
        x = x + self.o(attention)
        z = rms_norm(x, self.norm2)
        return x + self.down(F.silu(self.gate(z)) * self.up(z))


class LocalDecoder(nn.Module):
    def __init__(self, c):
        super().__init__()
        if c.d % c.heads or c.d_kv != c.kv_heads * (c.d // c.heads):
            raise ValueError(c)
        self.c = c
        self.embed = nn.Embedding(c.vocab, c.d)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.depth))
        self.norm = nn.Parameter(torch.ones(c.d))
        self.head = nn.Linear(c.d, c.vocab, bias=False)

    def readout(self, x):
        return self.head(rms_norm(x[-1:], self.norm))

    def prefill(self, tokens, method="c3p"):
        """Last-position logits and one rolling cache per layer. Methods differ only in rows."""
        c, n = self.c, len(tokens)
        if n > c.context:
            raise ValueError("the prompt exceeds the declared context")
        rows = plan([Layer("sliding", c.window)] * c.depth, n, method)
        x, caches = self.embed(tokens[n - rows[0].p :]), []
        for block, (q, p) in zip(self.blocks, rows, strict=True):
            z = rms_norm(x[len(x) - p :], block.norm1)
            keys, values = block.keys_values(z, n - p)
            caches.append(rolling_cache(keys, values, n, c.window))
            y = tiled_attention(
                block.queries(z[p - q :], n - q), keys, values, n - q, n - p, c.window, c.tile
            )
            x = block.finish(x[len(x) - q :], y)
        return self.readout(x), caches

    def decode(self, token, caches):
        """One continuation step from the caches of any schedule."""
        c, position = self.c, caches[0].seen
        if position >= c.context:
            raise ValueError("the continuation exceeds the declared context")
        x, updated = self.embed(token.view(1)), []
        for block, cache in zip(self.blocks, caches, strict=True):
            z = rms_norm(x, block.norm1)
            k, v = block.keys_values(z, position)
            keys, values = torch.cat((cache.key, k)), torch.cat((cache.value, v))
            y = tiled_attention(
                block.queries(z, position), keys, values, position, cache.start, c.window, c.tile
            )
            updated.append(rolling_cache(keys, values, position + 1, c.window))
            x = block.finish(x, y)
        return self.readout(x), updated


def deviation(reference, candidate, atol, rtol):
    """Compare logits and caches: (all within tolerance, largest logit error, largest K/V error)."""
    (a, caches), (b, others) = reference, candidate
    pairs = [(a, b)]
    ok = len(caches) == len(others)
    for x, y in zip(caches, others):
        ok &= (x.start, x.seen) == (y.start, y.seen)
        pairs += [(x.key, y.key), (x.value, y.value)]
    errors = []
    for x, y in pairs:
        x, y = x.cpu().double(), y.cpu().double()
        if x.shape != y.shape or not (x.isfinite().all() and y.isfinite().all()):
            return False, float("inf"), float("inf")
        ok &= torch.allclose(y, x, atol=atol, rtol=rtol)
        errors.append((x - y).abs().max().item() if x.numel() else 0.0)
    return bool(ok), errors[0], max(errors[1:])


def to_cpu(result):
    logits, caches = result
    return logits.cpu(), [Cache(c.key.cpu(), c.value.cpu(), c.start, c.seen) for c in caches]
