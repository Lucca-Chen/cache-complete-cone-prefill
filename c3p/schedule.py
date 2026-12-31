"""Row schedules of dense prefill, final-layer slicing (FLS) and C3P (Sections 2.4 and 3)."""

from typing import NamedTuple

METHODS = ("dense", "fls", "c3p")


class Layer(NamedTuple):
    """The mixer of one layer. A window includes the current position."""

    kind: str  # "sliding", "conv" or "full"
    window: int = 0


class Rows(NamedTuple):
    """Suffix lengths of one layer."""

    q: int  # rows that need full outputs
    p: int  # rows that need keys and values, or convolution inputs


def state_rows(layer, n):
    """Prompt rows kept for decoding, b in Eq. (4)."""
    if layer.kind == "full":
        return n
    # The native convolution buffer is as long as the kernel.
    return min(n, layer.window if layer.kind == "conv" else layer.window - 1)


def plan(layers, n, method="c3p"):
    """Rows of every layer, listed from input to output, for an n-token prompt.

    C3P evaluates Eq. (4) backward from the last position: p = min{n, max(q + w - 1, b)}, and the
    layer below needs full outputs on these p rows. Dense prefill computes every row, and FLS
    computes every row below the last layer.
    """
    if method not in METHODS or n < 1:
        raise ValueError((method, n))
    rows, q = [], 1
    for above, layer in enumerate(reversed(layers)):
        if method == "dense" or (method == "fls" and above):
            q = n
        p = n if layer.kind == "full" else min(n, max(q + layer.window - 1, state_rows(layer, n)))
        rows.append(Rows(q, p))
        q = p
    rows.reverse()
    return rows


def sliced_layers(depth, n, window):
    """Eq. (7): layers with fewer than n full-output rows in a uniform local stack."""
    if n == 1 or window == 1:
        return 0 if n == 1 else depth
    return min(depth, -(-(n - 1) // (window - 1)))
