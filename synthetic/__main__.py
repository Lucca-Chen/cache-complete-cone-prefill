"""Synthetic experiments: Section 4.2, Appendix C.1 and Appendix D.1."""

import argparse
from pathlib import Path

import torch

from c3p.measure import write_json

from . import checks, grid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test", choices=("graph", "oracle", "grid", "energy"))
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--smoke", action="store_true", help="tiny networks and two repetitions on CPU")
    parser.add_argument("--out", type=Path, help="output directory")
    args = parser.parse_args()
    if args.smoke:
        if args.test == "energy":
            parser.error("energy reads the counter of an NVIDIA GPU and has no smoke test")
        args.device = "cpu"
    args.device, args.dtype = torch.device(args.device), getattr(torch, args.dtype)
    args.out = args.out or Path("results") / ("synthetic_smoke" if args.smoke else "synthetic")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    if args.test in ("graph", "oracle"):
        args.path = args.out / f"{args.test}.json"
        with torch.inference_mode():
            if args.test == "graph":
                result = dict(graph=checks.check_graph(), fixed_order=checks.check_fixed_order())
            else:
                result = checks.check_oracle()
        print(result)
        write_json(args.path, result)
    else:
        name = f"{args.test}_{str(args.dtype).removeprefix('torch.')}.json"
        args.path = args.out / name
        grid.run(args)
    print(args.path)


if __name__ == "__main__":
    main()
