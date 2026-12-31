"""CPU checks of Section 4.1 and Appendix C.1: row graph, fixed-order FP64 runs and Table 6."""

import itertools
import math

import torch

from c3p import METHODS, Layer, plan
from c3p.local import Cache

from .model import Config, LocalDecoder, deviation, rms_norm, rotary

TOLERANCE = {torch.float64: (1e-10, 1e-9), torch.float32: (2e-5, 2e-4), torch.bfloat16: (0.05, 0.05)}


def support(layer, i):
    """Prompt positions read by the output at position i, counted from zero."""
    return range(0 if layer.kind == "full" else max(0, i - layer.window + 1), i + 1)


def reachable_rows(layers, n):
    """Full-output and K/V rows found by explicit backward reachability in the computation graph.

    ("h", l, i) is the hidden row i after l layers, and ("kv", l, i) holds its keys and values in
    layer l + 1. The targets are the last hidden row and all keys and values that decoding reads:
    the whole prompt in a global layer, and the last w - 1 positions in a local one, because the
    first new token takes the remaining place in its window.
    """
    graph, targets = {}, [("h", len(layers), n - 1)]
    for l, layer in enumerate(layers):
        for i in range(n):
            graph["kv", l, i] = [("h", l, i)]
            graph["h", l + 1, i] = [("h", l, i)] + [("kv", l, j) for j in support(layer, i)]
        first = 0 if layer.kind == "full" else max(0, n - layer.window + 1)
        targets += [("kv", l, i) for i in range(first, n)]
    reached, stack = set(), targets
    while stack:
        node = stack.pop()
        if node not in reached:
            reached.add(node)
            stack.extend(graph.get(node, ()))
    return [
        tuple({i for i in range(n) if (kind, l + (kind == "h"), i) in reached} for kind in ("h", "kv"))
        for l in range(len(layers))
    ]


def check_graph():
    """The planner against reachability on 1,764 local, global and mixed stacks."""
    cases = 0
    for depth in range(1, 7):
        for kinds in itertools.product(("full", "sliding"), repeat=depth):
            for window in (2, 3, 4):
                layers = [Layer(kind, window) for kind in kinds]
                for n in sorted({1, window - 1, window, window + 1, 2 * window}):
                    for rows, (hidden, kv) in zip(plan(layers, n), reachable_rows(layers, n), strict=True):
                        if set(range(n - rows.q, n)) != hidden or set(range(n - rows.p, n)) != kv:
                            raise AssertionError((kinds, window, n))
                    cases += 1
    return cases


def fixed_order_run(weights, head, layers, inputs, method):
    """A small FP64 decoder that evaluates one row and one source at a time.

    A retained row goes through the same operations in the same order under every schedule, so
    dense prefill and C3P agree bitwise.
    """
    n, h = len(inputs), dict(enumerate(inputs))
    caches = []
    for layer, (wq, wk, wv, wo, up, down), rows in zip(layers, weights, plan(layers, n, method)):
        keys = {i: wk @ h[i] for i in range(n - rows.p, n)}
        values = {i: wv @ h[i] for i in range(n - rows.p, n)}
        first = 0 if layer.kind == "full" else max(0, n - layer.window + 1)
        caches += [x[i] for i in range(first, n) for x in (keys, values)]
        outputs = {}
        for i in range(n - rows.q, n):
            query, sources = wq @ h[i], support(layer, i)
            scores = torch.stack([query @ keys[j] for j in sources]) / math.sqrt(len(query))
            context = torch.zeros_like(query)
            for weight, j in zip(scores.softmax(0), sources):
                context = context + weight * values[j]
            x = h[i] + wo @ context
            outputs[i] = x + down @ torch.tanh(up @ x)
        h = outputs
    return [head @ h[n - 1], *caches]


def check_fixed_order():
    """Bitwise equality of C3P and dense prefill on 108 FP64 instances."""
    stacks = ("s", "sss", "fss", "sfs", "ssf", "fsfss")
    cases = 0
    for kinds, window, seed in itertools.product(stacks, (2, 4), (0, 1)):
        layers = [Layer("full" if kind == "f" else "sliding", window) for kind in kinds]
        for n in sorted({1, window - 1, window, window + 1, 2 * window}):
            random = torch.Generator().manual_seed(seed)
            weights = 0.2 * torch.randn(len(layers), 6, 4, 4, generator=random, dtype=torch.float64)
            head, inputs = (
                torch.randn(rows, 4, generator=random, dtype=torch.float64) for rows in (7, n)
            )
            dense, c3p = (fixed_order_run(weights, head, layers, inputs, m) for m in ("dense", "c3p"))
            if not all(torch.equal(a, b) for a, b in zip(dense, c3p, strict=True)):
                raise AssertionError((kinds, window, n, seed))
            cases += 1
    return cases


def oracle(model, tokens):
    """Dense attention by explicit contractions and softmax, without the planner or the tiles."""
    c, n = model.c, len(tokens)
    position = torch.arange(n)
    allowed = (position <= position[:, None]) & (position > position[:, None] - c.window)
    kept = min(n, c.window - 1)
    x, caches = model.embed(tokens), []
    for block in model.blocks:
        z = rms_norm(x, block.norm1)
        q = rotary(block.q(z).view(n, c.heads, -1), 0)
        k = rotary(block.k(z).view(n, c.kv_heads, -1), 0)
        v = block.v(z).view(n, c.kv_heads, -1)
        caches.append(Cache(k[n - kept :], v[n - kept :], n - kept, n))
        k, v = (t.repeat_interleave(c.heads // c.kv_heads, 1) for t in (k, v))
        scores = torch.einsum("ihd,jhd->hij", q, k) / q.shape[-1] ** 0.5
        weights = scores.masked_fill(~allowed, float("-inf")).softmax(-1)
        x = block.finish(x, torch.einsum("hij,jhd->ihd", weights, v).flatten(1))
    return model.readout(x), caches


def check_oracle(steps=4):
    """Table 6: every schedule against the oracle, at the prompt and at four continuation inputs."""
    sizes = ((1, 1, 1), (1, 3, 4), (4, 1, 2), (4, 3, 1), (7, 3, 3), (12, 9, 3), (8, 4, 8), (8, 3, 12))
    table = {}
    for dtype in (torch.float64, torch.float32):
        tolerance, errors = TOLERANCE[dtype], []
        for seed, (n, depth, window) in itertools.product((7, 19), sizes):
            torch.manual_seed(seed)
            c = Config(depth, window, 32, 16, 48, 41, heads=4, kv_heads=2, tile=3, context=n + steps)
            model = LocalDecoder(c).to(dtype)
            tokens = torch.randint(c.vocab, (n + steps,))
            for method in METHODS:
                result = model.prefill(tokens[:n], method)
                for step in range(steps + 1):
                    if step:
                        result = model.decode(tokens[n + step - 1], result[1])
                    ok, *error = deviation(oracle(model, tokens[: n + step]), result, *tolerance)
                    if not ok:
                        raise AssertionError((dtype, seed, n, depth, window, method, step))
                    errors.append(error)
                try:
                    model.decode(tokens[0], result[1])
                except ValueError:
                    pass
                else:
                    raise AssertionError("a continuation beyond the declared context was accepted")
        table[str(dtype).removeprefix("torch.")] = dict(
            combinations=len(errors) // (steps + 1),
            max_logit_error=max(e[0] for e in errors),
            max_kv_error=max(e[1] for e in errors),
            tolerance=tolerance,
        )
    reject_corruption(result, tolerance)
    return table


def reject_corruption(result, tolerance):
    """Negative controls: the comparison must reject broken logits, keys and cache positions."""
    logits, caches = result
    first = caches[0]
    broken = [
        (torch.full_like(logits, float("nan")), caches),
        (logits, [first._replace(key=first.key + 1), *caches[1:]]),
        (logits, [first._replace(start=first.start + 1), *caches[1:]]),
    ]
    if any(deviation(result, candidate, *tolerance)[0] for candidate in broken):
        raise AssertionError("a corrupted result was accepted")
