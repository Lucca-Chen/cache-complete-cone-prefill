"""Multiply-accumulate (MAC) counts of a schedule, Eqs. (8) and (9)."""

from typing import NamedTuple

from .schedule import Layer, plan


class Cost(NamedTuple):
    """MACs of one layer per full-output row, per K/V row and per query-key pair."""

    row: int
    kv: int
    pair: int = 0


def pairs(n, q, window):
    """Eq. (8): query-key pairs read by the last q of n queries."""

    def prefix(m):
        ramp = min(m, window)
        return ramp * (ramp + 1) // 2 + (m - ramp) * window

    return prefix(n) - prefix(n - q)


def macs(layers, costs, head, n, method):
    """Total MACs of one prefill, including one row of the output head."""
    total = head
    for layer, cost, rows in zip(layers, costs, plan(layers, n, method), strict=True):
        total += rows.q * cost.row + rows.p * cost.kv
        if cost.pair:
            window = n if layer.kind == "full" else layer.window
            total += cost.pair * pairs(n, rows.q, window)
    return total


def uniform(depth, window, d, d_kv, d_ff):
    """Layers and costs of Eq. (9): identical local layers with total query width d."""
    cost = Cost(row=2 * d * d + 3 * d * d_ff, kv=2 * d * d_kv, pair=2 * d)
    return [Layer("sliding", window)] * depth, [cost] * depth


def saving(layers, costs, head, n):
    """Fraction of the FLS MACs that C3P saves."""
    return 1 - macs(layers, costs, head, n, "c3p") / macs(layers, costs, head, n, "fls")
