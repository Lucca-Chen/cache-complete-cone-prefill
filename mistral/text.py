"""Natural-text test of Appendix G.8: C3P against dense prefill on 100 held-out books."""

from statistics import fmean

import numpy as np
import torch

from c3p.text import pg19_prompts

PAIR = ("dense", "c3p")


def follow(executor, tokens, n, steps):
    """Continue two prefills on the true next tokens.

    Returns the mean difference in negative log-likelihood, C3P minus dense, and the number of steps
    with a different most likely token.
    """
    states, differences, disagreements = {m: executor.prefill(tokens[:n], m) for m in PAIR}, [], 0
    for step in range(steps):
        target = tokens[n + step]
        dense, c3p = (states[m][0][0].float() for m in PAIR)
        differences.append((dense.log_softmax(-1)[target] - c3p.log_softmax(-1)[target]).item())
        disagreements += int(dense.argmax() != c3p.argmax())
        if step + 1 < steps:
            states = {m: executor.decode(target, caches) for m, (_, caches) in states.items()}
    return fmean(differences), disagreements


def greedy(executor, tokens, method, steps):
    """The first greedy tokens after a prefill."""
    logits, caches = executor.prefill(tokens, method)
    generated = [logits[0].argmax()]
    while len(generated) < steps:
        logits, caches = executor.decode(generated[-1], caches)
        generated.append(logits[0].argmax())
    return torch.stack(generated).tolist()


def interval(values, resamples=2000, seed=0):
    """95% bootstrap interval of the mean over books."""
    values = np.array(values)
    draws = np.random.default_rng(seed).integers(len(values), size=(resamples, len(values)))
    return np.quantile(values[draws].mean(1), (0.025, 0.975)).tolist()


def text(executor, tokenizer, device, smoke):
    """Teacher forcing, a longer continuation on the true text, and greedy generation."""
    if smoke:
        books = [torch.randint(3, 128, (320,), generator=torch.Generator().manual_seed(i)) for i in range(3)]
        tasks = [("teacher_forcing", 5, 8), ("continuation", 24, 16), ("greedy", 300, 8)]
    else:
        books = [tokens.to(device) for tokens in pg19_prompts(tokenizer, 100)]
        tasks = [("teacher_forcing", n, 256) for n in (512, 4096, 16384, 32512)]
        tasks += [("continuation", n, 1024) for n in (4096, 16384)]
        tasks += [("greedy", n, 256) for n in (16384, 32512)]
    for task, n, steps in tasks:
        row = dict(task=task, prompt=n, steps=steps, books=len(books))
        if task == "greedy":
            equal = [len({tuple(greedy(executor, tokens[:n], m, steps)) for m in PAIR}) == 1 for tokens in books]
            row |= dict(equal_generations=sum(equal))
        else:
            differences, disagreements = zip(*(follow(executor, tokens, n, steps) for tokens in books))
            row |= dict(
                mean_nll_difference=fmean(differences), interval=interval(differences),
                argmax_disagreements=sum(disagreements), nll_differences=differences,
            )  # fmt: skip
        if smoke and (row.get("argmax_disagreements") or row.get("equal_generations", len(books)) < len(books)):
            raise AssertionError(row)
        yield row
