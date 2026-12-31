"""Prompts of the paper. All texts are public and are downloaded on first use."""

import os
import re
import urllib.request
from pathlib import Path

import torch

CACHE = Path(".cache/text")

# Fixed WikiText-2 validation fragments, given by the offset of their first token.
FRAGMENTS = (3011, 6841, 12347)
GEMMA_FRAGMENTS = (6001, 33119, 79003)

# Project Gutenberg numbers of the books in Appendix G.
BOOKS = (2600, 135, 996, 2701, 145)
BOOK_OFFSET = 2000  # tokens skipped at the start of a book, such as title pages and contents

PG19 = "https://storage.googleapis.com/deepmind-gutenberg/"


def fetch(url, name):
    """Text of a URL, stored in the cache folder."""
    path = CACHE / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(f"{path.name}.{os.getpid()}")
        with urllib.request.urlopen(url, timeout=120) as response:
            partial.write_bytes(response.read())
        partial.replace(path)  # the two processes of a parallel run may fetch the same book
    return path.read_text(encoding="utf-8", errors="replace")


def encode(tokenizer, text):
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def wikitext(tokenizer):
    """All tokens of the raw WikiText-2 validation split."""
    import pyarrow.parquet
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        "Salesforce/wikitext",
        "wikitext-2-raw-v1/validation-00000-of-00001.parquet",
        revision="b08601e04326c79dfdd32d625aee71d232d685c3",
        repo_type="dataset",
    )
    rows = pyarrow.parquet.read_table(path, columns=["text"]).column("text").to_pylist()
    return torch.tensor(encode(tokenizer, "\n\n".join(rows)))


def book(tokenizer, index):
    """Tokens of one Project Gutenberg book, without the licence text around it."""
    number = BOOKS[index]
    raw = fetch(f"https://www.gutenberg.org/cache/epub/{number}/pg{number}.txt", f"pg{number}.txt")
    start = re.search(r"\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*\n", raw)
    end = re.search(r"\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG EBOOK", raw)
    return torch.tensor(encode(tokenizer, raw[start.end() : end.start()].strip()))


def book_prompt(tokenizer, tokens, length, segment=0):
    """The BOS token, if the model has one, and consecutive tokens of a book."""
    bos = [] if tokenizer.bos_token_id is None else [tokenizer.bos_token_id]
    body = length - len(bos)
    start = BOOK_OFFSET + segment * body
    if start + body > len(tokens):
        raise ValueError(f"the book has {len(tokens)} tokens, but {start + body} are needed")
    return torch.cat((torch.tensor(bos, dtype=torch.long), tokens[start : start + body]))


def pg19_prompts(tokenizer, count, length=32768):
    """Prompts from `count` long PG-19 test and validation books, after a pilot set of ten.

    Up to 1,024 tokens are skipped at the start of a book.
    """
    prompts = []
    for split in ("test", "validation"):
        listing = fetch(f"{PG19}?prefix={split}/", f"pg19/{split}.xml")
        for key in sorted(re.findall(r"<Key>([^<]+\.txt)</Key>", listing)):
            tokens = encode(tokenizer, fetch(PG19 + key, f"pg19/{key}"))
            if len(tokens) >= length:
                offset = min(1024, len(tokens) - length)
                prompts.append(torch.tensor(tokens[offset : offset + length]))
            if len(prompts) == count + 10:
                return prompts[10:]
    raise ValueError(f"only {len(prompts)} books have {length} tokens")
