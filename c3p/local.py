"""Tiled local attention and the rolling cache shared by the synthetic model and Mistral-7B."""

from typing import NamedTuple

import torch
import torch.nn.functional as F


class Cache(NamedTuple):
    """Keys and values of the last rows of one layer, already rotated: [rows, KV heads, head dim]."""

    key: torch.Tensor
    value: torch.Tensor
    start: int  # absolute position of the first stored row
    seen: int  # absolute position of the next token


def rolling_cache(k, v, seen, window):
    """Keep the last min(seen, window - 1) rows. The copy frees the full projections."""
    rows = min(seen, window - 1)
    first = len(k) - rows
    return Cache(k[first:].clone(), v[first:].clone(), seen - rows, seen)


def tiled_attention(q, k, v, q_start, k_start, window, tile=128):
    """Causal local attention for the queries from q_start on, in tiles of query rows.

    Tensors are [rows, heads, head dim], and q, k and v end at the same absolute position. Every
    tile reads only the keys inside its windows, with an explicit Boolean mask.
    """
    groups = q.shape[1] // k.shape[1]
    out = torch.empty_like(q)
    for a in range(0, len(q), tile):
        b = min(len(q), a + tile)
        first, last = max(k_start, q_start + a - window + 1), q_start + b
        rows = torch.arange(q_start + a, last, device=q.device)[:, None]
        cols = torch.arange(first, last, device=q.device)[None]
        keys, values = (
            x[first - k_start : last - k_start].repeat_interleave(groups, 1).transpose(0, 1)[None]
            for x in (k, v)
        )
        mask = (cols <= rows) & (cols > rows - window)
        y = F.scaled_dot_product_attention(q[a:b].transpose(0, 1)[None], keys, values, attn_mask=mask)
        out[a:b] = y[0].transpose(0, 1)
    return out.flatten(1)
