"""Agreement of C3P with dense prefill in BF16: Appendix G.8 and the pilot check of Appendix G."""

import random

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from c3p.text import BOOK_OFFSET, book, encode

from .measurements import K, deviation, hugging_face, tensors

CITIES = (
    "Lisbon", "Nairobi", "Hanoi", "Quito", "Oslo", "Lima", "Perth", "Tallinn", "Dakar", "Manila",
    "Bergen", "Cusco", "Zagreb", "Hobart", "Accra", "Kyoto", "Tromso", "Riga", "Malmo", "Sapporo",
)  # fmt: skip


def pilot(bench):
    """The dense executor reproduces the Hugging Face forward pass bitwise, logits and complete cache."""
    for n in [5, 40] if bench.smoke else [2 * K]:
        ids = bench.prompt(0, n)
        bench.executor.tile = n  # one attention call per layer, as in the Hugging Face forward pass
        pairs = zip(tensors(hugging_face(bench, ids, n)), tensors(bench.executor.prefill(ids, "dense")), strict=True)
        equal = all(torch.equal(a, b) for a, b in pairs)
        if bench.smoke and not equal:
            raise AssertionError(f"{bench.name}: the executor differs from the Hugging Face forward pass")
        yield dict(prompt=n, bitwise_equal=equal)


def other_kernel(ex, ids):
    """Dense prefill with the memory-efficient attention kernel."""
    cpu = ex.devices[0].type == "cpu"  # the CPU has only the plain kernel as an alternative
    with sdpa_kernel(SDPBackend.MATH if cpu else SDPBackend.EFFICIENT_ATTENTION):
        return ex.prefill(ids, "dense")


def numerics(bench):
    """Largest deviations from one-shot dense prefill: C3P and two ordinary dense executions."""
    ex, chunk = bench.executor, 8 if bench.smoke else 2 * K
    for n in [24, 48] if bench.smoke else [8 * K, 32 * K]:
        for index in range(5):
            ids = bench.prompt(index, n)
            dense = ex.prefill(ids, "dense")
            errors = dict(
                c3p=deviation(dense, ex.prefill(ids, "c3p")),
                dense_in_chunks=deviation(dense, ex.prefill_chunked(ids, chunk, "dense")),
                dense_with_other_kernel=deviation(dense, other_kernel(ex, ids)),
            )
            row = dict(prompt=n, book=index)
            row["largest_deviation"] = {run: dict(logits=e[0], cache=e[1]) for run, e in errors.items()}
            if bench.smoke:
                if max(map(max, errors.values())) > 2e-5:
                    raise AssertionError(f"{bench.name}: the executions disagree")
            else:
                smallest = min(errors["dense_in_chunks"][0], errors["dense_with_other_kernel"][0])
                row["c3p_logits_within_both"] = errors["c3p"][0] <= smallest
            yield row


def greedy(ex, ids, method, steps):
    """The first greedy tokens after a prefill. Decoding is the same for every schedule."""
    logits, cache = ex.prefill(ids, method)
    tokens = [logits.argmax(-1, keepdim=True)]
    for seen in range(ids.shape[1], ids.shape[1] + steps - 1):
        logits, cache = ex.prefill(tokens[-1], "dense", cache, seen)
        tokens.append(logits.argmax(-1, keepdim=True))
    return torch.cat(tokens, 1)[0].tolist()


def needle_prompt(bench, index, n, depth, rng):
    """A book with an inserted sentence that states a number, and a question about this number."""
    city, number = rng.choice(CITIES), str(rng.randrange(1_000_000, 10_000_000))
    if bench.smoke:
        return bench.prompt(index, n), number
    tokenizer = bench.tokenizer
    template = tokenizer.apply_chat_template(
        [dict(role="user", content="<<content>>")], tokenize=False, add_generation_prompt=True
    )
    before, after = template.split("<<content>>")
    question = f"\n\nWhat is the special magic number for {city} mentioned in the text above?"
    head = encode(tokenizer, before)
    needle = encode(tokenizer, f" The special magic number for {city} is {number}. ")
    tail = encode(tokenizer, question + after + f"The special magic number for {city} is")
    body = n - len(head) - len(needle) - len(tail)
    text = bench.text(index, lambda: book(tokenizer, index))[BOOK_OFFSET : BOOK_OFFSET + body].tolist()
    if len(text) < body:
        raise ValueError(f"the book is too short for {n} tokens")
    cut = int(depth * body)
    ids = torch.tensor([head + text[:cut] + needle + text[cut:] + tail])
    return ids.to(bench.executor.devices[0]), number


def retrieval(bench):
    """Needle-in-a-haystack test: ten depths in each of two books, and twelve greedy tokens."""
    rng = random.Random(0)
    longest = 128 * K if bench.name.startswith("gemma") else 126976
    for n in [48] if bench.smoke else [8 * K, 32 * K, longest]:
        for index in range(2):
            for depth in [(i + 0.5) / 10 for i in range(10)]:
                ids, number = needle_prompt(bench, index, n, depth, rng)
                answers = {m: greedy(bench.executor, ids, m, 12) for m in ("dense", "c3p")}
                row = dict(prompt=n, book=index, depth=depth, same_tokens=answers["dense"] == answers["c3p"])
                if bench.smoke:
                    if not row["same_tokens"]:
                        raise AssertionError(f"{bench.name}: C3P changes the generated tokens")
                else:
                    text = {m: bench.tokenizer.decode(tokens) for m, tokens in answers.items()}
                    row |= dict(answers=text, correct={m: number in t.replace(",", "") for m, t in text.items()})
                yield row
