"""Hybrid models: Table 10 and Appendix G."""

import argparse
from pathlib import Path

import torch

from c3p.measure import write_json

from . import measurements, numerics, parallel
from .setup import Bench

GEMMA, LFM2, LFM25, LFM3, LAGUNA = MODELS = "gemma-3-4b", "lfm2-2.6b", "lfm2.5-8b-a1b", "lfm3-1.7b", "laguna-xs.2"

# The models that the paper reports for each command.
COMMANDS = {
    "native": (measurements.native, (GEMMA, LFM2)),
    "timing": (measurements.timing, MODELS),
    "chunked": (measurements.chunked, (GEMMA, LFM25)),
    "batched": (measurements.batched, (LFM25, LFM2)),
    "prefix": (measurements.prefix, (LFM25,)),
    "pipeline": (None, (LFM25, LFM2)),
    "tensor": (None, (LFM25, LFM2)),
    "pilot": (numerics.pilot, MODELS),
    "numerics": (numerics.numerics, (LFM2, LFM25, LAGUNA, GEMMA)),
    "retrieval": (numerics.retrieval, (GEMMA, LFM25)),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("--model", nargs="+", choices=MODELS, help="default: the models in the paper")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--smoke", action="store_true", help="tiny random models on CPU")
    parser.add_argument("--out", type=Path, help="output directory")
    args = parser.parse_args()
    if args.smoke:
        args.device = "cpu"
        torch.set_num_threads(1)
    out = args.out or Path("results") / ("hybrid_smoke" if args.smoke else "hybrid")
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    command, models = COMMANDS[args.command]
    for name in args.model or models:
        if args.smoke and name == LFM3:
            print("lfm3-1.7b has no smoke test: its model code is not part of transformers")
            continue
        path = out / f"{args.command}_{name}.json"
        if command is None:
            parallel.launch(args.command, name, path, args.smoke)
        else:
            bench, rows = Bench(name, torch.device(args.device), args.smoke), []
            with torch.inference_mode():
                for row in command(bench):
                    rows.append(row)
                    print({k: v for k, v in row.items() if k != "cases"}, flush=True)
                    write_json(path, dict(model=name, results=rows))
            del bench
            torch.cuda.empty_cache()
        print(path)


if __name__ == "__main__":
    main()
