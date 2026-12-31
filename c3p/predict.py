"""Analytical results: the savings map of Fig. 4 and the predictions of Appendix G.2."""

import json

from .costs import saving, uniform
from .measure import geomean, speedup
from .models import geometry, load_config
from .schedule import plan

# Prompt lengths of the measured cases in Table 9 and Table 12.
LENGTHS = {
    "mistral-7b": (16384, 32512),
    "lfm2-2.6b": (8192, 16384, 32768),
    "lfm2.5-8b-a1b": (8192, 16384, 32768, 65536, 126976),
    "lfm3-1.7b": (32768, 65536, 131072, 262000),
    "laguna-xs.2": (8192, 16384, 32768, 65536, 131072, 262000),
    "gemma-3-4b": (8192, 16384, 32768, 65536, 131072),
}


def savings_map(depths, windows, n=8192, d=512, d_kv=128, d_ff=2048, vocab=512):
    """MAC saving over FLS, in percent, for uniform stacks of local layers."""
    rows = []
    for depth in depths:
        for window in windows:
            percent = 100 * saving(*uniform(depth, window, d, d_kv, d_ff), d * vocab, n)
            rows.append(dict(depth=depth, window=window, macs_saved_percent=percent))
    return rows


def measured_speedups(folder):
    """C3P-over-FLS speedups from the files that the timing commands have written."""
    speedups = {}
    for name in LENGTHS:
        path = folder / ("mistral/fa2.json" if name == "mistral-7b" else f"hybrid/timing_{name}.json")
        if path.exists():
            for row in json.loads(path.read_text())["results"]:
                ratios = [speedup(c["seconds"]["fls"], c["seconds"]["c3p"]) for c in row["cases"]]
                speedups[name, row["prompt"]] = geomean(ratios)
    return speedups


def spearman(x, y):
    """Rank correlation of two lists without ties."""
    ranks = [[sorted(values).index(value) for value in values] for values in (x, y)]
    n = len(x)
    return 1 - 6 * sum((a - b) ** 2 for a, b in zip(*ranks)) / (n * (n * n - 1))


def predictions(names, measured, configs=load_config):
    """Predicted speedups, and the share of the predicted saving that was measured."""
    rows = []
    for name in names:
        layers, costs, head = geometry(configs(name))
        for n in LENGTHS[name]:
            fraction = saving(layers, costs, head, n)
            sliced = [row.q for row in plan(layers, n) if row.q < n]
            row = dict(model=name, prompt=n, layers=len(layers), full_output_rows_of_sliced_layers=sliced)
            row["predicted_speedup"] = 1 / (1 - fraction)
            if (name, n) in measured:
                row["measured_speedup"] = measured[name, n]
                row["share_of_predicted_saving"] = (1 - 1 / measured[name, n]) / fraction
            rows.append(row)
    pairs = [(r["predicted_speedup"], r["measured_speedup"]) for r in rows if "measured_speedup" in r]
    return dict(predictions=rows, spearman=spearman(*zip(*pairs)) if len(pairs) > 2 else None)
