"""Prefill latency: Fig. 3 and Tables 8 and 9 (FlashAttention-2), and Fig. 5 (tiled SDPA)."""

from statistics import median

import numpy as np
import torch

from c3p import METHODS
from c3p.measure import geomean, paired_timing, speedup
from c3p.text import FRAGMENTS, wikitext

SCHEDULES = ("hf", *METHODS)


def fragments(tokenizer, n, device, smoke):
    """The first n tokens of the three fixed WikiText fragments."""
    if smoke:
        return [torch.randint(3, 128, (n,), generator=torch.Generator().manual_seed(i)) for i in range(3)]
    tokens = wikitext(tokenizer)
    return [tokens[start : start + n].to(device) for start in FRAGMENTS]


def check(executor, tokens, steps=8):
    """Largest logit and cache differences to the Hugging Face comparator, also after decoding steps."""
    states, largest = {m: executor.prefill(tokens, m) for m in SCHEDULES}, dict.fromkeys(METHODS, 0.0)
    for step in range(steps + 1):
        logits, caches = states["hf"]
        for m in METHODS:
            pairs = [(logits, states[m][0])]
            for a, b in zip(caches, states[m][1], strict=True):
                if (a.start, a.seen) != (b.start, b.seen):
                    raise AssertionError(f"{m}: wrong cache positions")
                pairs += [(a.key, b.key), (a.value, b.value)]
            largest[m] = max(largest[m], *((a.float() - b.float()).abs().max().item() for a, b in pairs))
        if step < steps:
            states = {m: executor.decode(tokens[step], cache) for m, (_, cache) in states.items()}
    return largest


def timed_cases(executor, tokenizer, n, device, smoke):
    """Twenty paired repetitions on every fragment, after five warm-up calls per schedule."""
    cases = []
    for index, tokens in enumerate(fragments(tokenizer, n, device, smoke)):
        difference = check(executor, tokens)
        if smoke and max(difference.values()) > 2e-5:
            raise AssertionError(f"the schedules disagree: {difference}")
        calls = {m: lambda m=m: executor.prefill(tokens, m) for m in SCHEDULES}
        timing = paired_timing(calls, 1 if smoke else 5, 2 if smoke else 20, [device])
        cases.append(dict(prompt_index=index + 1, largest_difference_to_hf=difference, **timing))
    return cases


def sdpa(executor, tokenizer, device, smoke):
    """Fig. 5: speed relative to FLS on every fragment, its geometric mean, and median latencies."""
    for n in [24, 300] if smoke else [8192, 16384, 32736]:
        cases = timed_cases(executor, tokenizer, n, device, smoke)
        seconds = [case["seconds"] for case in cases]
        relative = {m: [speedup(s["fls"], s[m]) for s in seconds] for m in SCHEDULES}
        yield dict(
            prompt=n,
            speed_relative_to_fls={m: dict(mean=geomean(r), fragments=r) for m, r in relative.items()},
            median_seconds={m: median(median(s[m]) for s in seconds) for m in SCHEDULES},
            cases=cases,
        )


def statistics(seconds, resamples=10000, seed=0):
    """Mean latencies and paired speedups of C3P, with 95% bootstrap intervals.

    seconds[text][schedule] lists the repetitions. Repetitions are resampled within every text and
    jointly for all schedules. The fastest baseline is selected again in every resample.
    """
    times = 1000 * np.array([[s[m] for m in SCHEDULES] for s in seconds]).transpose(0, 2, 1)
    texts, repetitions, _ = times.shape
    draws = np.random.default_rng(seed).integers(repetitions, size=(resamples, texts, repetitions))
    sampled = times[np.arange(texts)[:, None], draws]
    means, logs = times.mean((0, 1)), np.log(times).mean((0, 1))
    sampled_means, sampled_logs = sampled.mean((1, 2)), np.log(sampled).mean((1, 2))

    def interval(values):
        return np.quantile(values, (0.025, 0.975)).tolist()

    def against(base, sampled_base):
        return dict(
            speedup=float(np.exp(logs[base] - logs[-1])),
            interval=interval(np.exp(sampled_base - sampled_logs[:, -1])),
            saved_ms=float(means[base] - means[-1]),
        )

    baselines = SCHEDULES[:-1]
    fastest = int(logs[:-1].argmin())
    return dict(
        mean_ms={
            m: dict(mean=float(means[i]), interval=interval(sampled_means[:, i])) for i, m in enumerate(SCHEDULES)
        },
        c3p_over={m: against(i, sampled_logs[:, i]) for i, m in enumerate(baselines)},
        c3p_over_fastest=dict(baseline=baselines[fastest], **against(fastest, sampled_logs[:, :-1].min(1))),
    )


def fa2(executor, tokenizer, device, smoke):
    """Fig. 3 and Tables 8 and 9, per prompt and over all three prompts."""
    for n in [24, 300] if smoke else [16384, 32512]:
        cases = timed_cases(executor, tokenizer, n, device, smoke)
        seconds = [case["seconds"] for case in cases]
        yield dict(prompt=n, all=statistics(seconds), prompts=[statistics([s]) for s in seconds], cases=cases)
