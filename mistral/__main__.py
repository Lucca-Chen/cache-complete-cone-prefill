"""Mistral-7B: Section 4.3, Appendices D.2 and D.3, and the vLLM and natural-text tests of Appendix G."""

import argparse
from pathlib import Path

import torch

from c3p.measure import write_json
from c3p.models import MODELS

from . import engine, serving, text, timing
from .executor import load

COMMANDS = {"fa2": timing.fa2, "sdpa": timing.sdpa, "text": text.text}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=(*COMMANDS, "serving"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--smoke", action="store_true", help="a tiny random model on CPU")
    parser.add_argument("--out", type=Path, help="output directory")
    args = parser.parse_args()
    out = args.out or Path("results") / ("mistral_smoke" if args.smoke else "mistral")
    path, tokenizer = out / f"{args.command}.json", None
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    if not args.smoke:
        from transformers import AutoTokenizer

        repository, revision = MODELS["mistral-7b"]
        tokenizer = AutoTokenizer.from_pretrained(repository, revision=revision)
    if args.command == "serving":
        if args.smoke:  # vLLM needs a GPU, so only the row selection is checked
            rows = [dict(checked_prefills=engine.check_rows())]
        else:
            rows = serving.serving(tokenizer)
    else:
        device = torch.device("cpu" if args.smoke else args.device)
        executor = load("sdpa" if args.command == "sdpa" else "fa2", device, args.smoke)
        rows = COMMANDS[args.command](executor, tokenizer, device, args.smoke)
    results = []
    for row in rows:
        results.append(row)
        print({k: v for k, v in row.items() if k not in ("cases", "runs", "nll_differences")}, flush=True)
        write_json(path, dict(model="mistral-7b", results=results))
    print(path)


if __name__ == "__main__":
    main()
