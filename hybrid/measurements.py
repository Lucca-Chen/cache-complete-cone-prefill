"""Paired latency and peak memory of single prefills: Tables 10, 12, 14, 15 and 17."""

from statistics import median

import torch

from c3p import METHODS, plan
from c3p.measure import Stopwatch, paired_timing, summary
from c3p.predict import LENGTHS

K = 1024


def tensors(result):
    """Logits and all cache tensors of one prefill."""
    logits, cache = result
    yield logits
    for entry in cache:
        yield from entry if isinstance(entry, tuple) else (entry,)


def deviation(reference, result):
    """Largest absolute difference in the logits and in the cache."""
    logits, *cache = (
        (a.float() - b.float()).abs().max().item()
        for a, b in zip(tensors(reference), tensors(result), strict=True)
    )
    return logits, max(cache)


def paired(bench, calls, warmups, repetitions):
    """Paired timings of one prompt. The smoke tests also compare every result with the first one."""
    if bench.smoke:
        warmups, repetitions = 1, 2
        reference, *others = (call() for call in calls.values())
        if max(max(deviation(reference, other)) for other in others) > 2e-5:
            raise AssertionError(f"{bench.name}: the schedules disagree")
    return paired_timing(calls, warmups, repetitions, bench.devices)


def protocol(n):
    """Warm-up calls and repetitions for an n-token prompt."""
    return (3, 20) if n <= 32 * K else (2, 10) if n <= 64 * K else (1, 6)


def one_shot(bench, ids):
    return {m: lambda m=m: bench.executor.prefill(ids, m) for m in METHODS}


@torch.inference_mode()
def hugging_face(bench, ids, step):
    """The Hugging Face forward pass on consecutive steps, with the output head on the last row."""
    from transformers import DynamicCache

    decoder, cache = bench.executor.inner, DynamicCache(config=bench.executor.config)
    for part in ids.split(step, 1):
        h = decoder(input_ids=part, past_key_values=cache, use_cache=True).last_hidden_state
    logits = bench.model.lm_head(h[:, -1:])[:, -1]
    return logits, [
        layer.conv_states[0] if mixer.kind == "conv" else (layer.keys, layer.values)
        for mixer, layer in zip(bench.executor.mixers, cache.layers)
    ]


def native(bench):
    """Table 10: Gemma-3-4B and LFM2-2.6B on WikiText fragments, against the Hugging Face forward pass.

    Gemma's prompts are prefilled in steps of 1,024 tokens by both, which keeps the activations of
    the longest prompts small. LFM2's prompts are prefilled in one call.
    """
    gemma = bench.name.startswith("gemma")
    lengths = [32 * K, 64 * K, 128 * K] if gemma else [8 * K, 16 * K, 32 * K]
    step = K if gemma else 32 * K
    if bench.smoke:
        lengths, step = [24, 48], 8 if gemma else 48
    for n in lengths:
        cases = []
        for index in range(3):
            ids = bench.fragment(index, n)
            calls = dict(native=lambda: hugging_face(bench, ids, step))
            if gemma:
                calls["c3p"] = lambda: bench.executor.prefill_chunked(ids, step, "c3p")
            else:
                calls |= {m: lambda m=m: bench.executor.prefill(ids, m) for m in ("fls", "c3p")}
            cases.append(dict(fragment=index, **paired(bench, calls, *(protocol(n) if gemma else (3, 10)))))
        yield dict(prompt=n, **summary(cases, median), cases=cases)


def expert_times(bench, ids, passes=3):
    """Routing and expert time in the sliced layers, in milliseconds: the median of three passes."""
    ex, times = bench.executor, {}
    sliced = [i for i, rows in enumerate(plan(ex.mixers, ids.shape[1])) if rows.q < ids.shape[1]]
    blocks = [getattr(ex.layers[i], ex.family.ffn) for i in sliced]
    for method in METHODS:
        totals = dict(router=[], experts=[])
        for _ in range(passes):
            for part, modules in dict(router=[b.gate for b in blocks], experts=[b.experts for b in blocks]).items():
                watch = Stopwatch(ex.devices[-1])
                hooks = [m.register_forward_pre_hook(lambda *_: watch.mark()) for m in modules]
                hooks += [m.register_forward_hook(lambda *_: watch.mark()) for m in modules]
                ex.prefill(ids, method)
                for hook in hooks:
                    hook.remove()
                totals[part].append(sum(watch.intervals()[::2]))
        times[method] = {part: median(values) for part, values in totals.items()}
    return times


def timing(bench):
    """Table 12 and, for LFM2.5-8B-A1B, the expert times of Appendix G.1, which quotes the first book."""
    for n in [24, 48] if bench.smoke else LENGTHS[bench.name]:
        cases = []
        for index in range(2 if bench.name.startswith("laguna") and n > 128 * K else 3):
            ids = bench.prompt(index, n)
            cases.append(dict(book=index, **paired(bench, one_shot(bench, ids), *protocol(n))))
            if bench.name.startswith("lfm2.5"):
                cases[-1]["sliced_moe_layers_ms"] = expert_times(bench, ids)
        yield dict(prompt=n, **summary(cases), cases=cases)


def chunked(bench):
    """Table 14: all schedules with the same chunks."""
    longest = 128 * K if bench.name.startswith("gemma") else 126976
    for n in [24, 48] if bench.smoke else [32 * K, 64 * K, longest]:
        for chunk in [5, 16] if bench.smoke else [2 * K, 8 * K]:
            cases = []
            for index in range(3):
                ids = bench.prompt(index, n)
                calls = {m: lambda m=m: bench.executor.prefill_chunked(ids, chunk, m) for m in METHODS}
                cases.append(dict(book=index, **paired(bench, calls, *protocol(n))))
            yield dict(prompt=n, chunk=chunk, **summary(cases), cases=cases)


def batched(bench):
    """Table 15: B prompts of one length in one call. Row i is a segment of book i mod 5."""
    for n in [24, 48] if bench.smoke else [8 * K, 16 * K, 32 * K]:
        for size in [1, 2] if bench.smoke else [1, 2, 4, 8][: 3 if n == 32 * K else 4]:
            ids = torch.cat([bench.prompt(i % 5, n, segment=i // 5) for i in range(size)])
            cases = [paired(bench, one_shot(bench, ids), 2, 10)]
            yield dict(prompt=n, batch=size, **summary(cases), cases=cases)


def prefix(bench):
    """Table 17: prefill of a fresh suffix after a prefix that is already cached."""
    for seen in [16, 40] if bench.smoke else [8 * K, 32 * K]:
        for new in [1, 4, 12] if bench.smoke else [64, 256, K, 4 * K]:
            cases = []
            for index in range(3):
                ids = bench.prompt(index, seen + new)
                cache = bench.executor.prefill(ids[:, :seen], "dense")[1]
                calls = {
                    m: lambda m=m: bench.executor.prefill(ids[:, seen:], m, cache, seen) for m in METHODS
                }
                cases.append(dict(book=index, **paired(bench, calls, 3, 20)))
            yield dict(prefix=seen, suffix=new, **summary(cases), cases=cases)
