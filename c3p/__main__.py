"""Schedules, analytical savings and planning cost. No GPU is needed."""

import argparse
import time
from pathlib import Path
from statistics import median

from . import METHODS, Layer, plan, sliced_layers
from .costs import saving, uniform
from .measure import write_json
from .models import MODELS
from .predict import measured_speedups, predictions, savings_map


def examples():
    """The rows of Fig. 1 (n = 12, L = 9, w = 3) and the Mistral-7B counts of Section 3.2 and Appendix D.3."""
    figure = {method: plan([Layer("sliding", 3)] * 9, 12, method) for method in METHODS}
    cone = figure["c3p"][::-1]
    layers, costs = uniform(depth=32, window=4096, d=4096, d_kv=1024, d_ff=14336)
    top = plan(layers, 16384)[:-7:-1]
    return dict(
        figure_1=dict(
            c3p_from_top=dict(full_output=[r.q for r in cone], kv=[r.p for r in cone]),
            total_rows={
                m: dict(full_output=sum(r.q for r in rows), kv=sum(r.p for r in rows)) for m, rows in figure.items()
            },
        ),
        mistral_7b=dict(
            top_layers_at_16384=dict(full_output=[r.q for r in top], kv=[r.p for r in top]),
            sliced_layers={n: sliced_layers(32, n, 4096) for n in (8192, 16384, 32512, 32736)},
            macs_saved_percent={n: 100 * saving(layers, costs, 4096 * 32000, n) for n in (8192, 16384, 32736)},
        ),
    )


def planning_cost(warmups=100, blocks=30, calls=100):
    """Appendix G.7: median time of one plan over blocks of calls, in microseconds."""
    rows = []
    for depth in (4, 8, 16, 32, 64, 128, 256):
        layers = [Layer("sliding", 512)] * depth
        for n in (128, 512, 2048, 8192, 16384, 32512, 131072, 1048576):
            for _ in range(warmups):
                plan(layers, n)
            times = []
            for _ in range(blocks):
                start = time.perf_counter()
                for _ in range(calls):
                    plan(layers, n)
                times.append(1e6 * (time.perf_counter() - start) / calls)
            rows.append(dict(depth=depth, prompt=n, microseconds=median(times)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "map", "planner", "predict"))
    parser.add_argument("--model", nargs="+", choices=MODELS, default=list(MODELS), help="models for predict")
    parser.add_argument("--results", type=Path, default=Path("results"), help="folder with measured timings")
    parser.add_argument("--out", type=Path, default=Path("results/c3p"), help="output directory")
    args = parser.parse_args()
    if args.command == "plan":
        result = examples()
    elif args.command == "map":
        result = dict(
            figure_4=savings_map(range(1, 97), [2**k for k in range(14)]),
            table_7=savings_map((4, 8, 16, 32, 64), (32, 128, 512, 2048, 8192)),
        )
    elif args.command == "planner":
        result = planning_cost()
    else:
        result = predictions(args.model, measured_speedups(args.results))
    path = args.out / f"{args.command}.json"
    write_json(path, result)
    print(path)


if __name__ == "__main__":
    main()
