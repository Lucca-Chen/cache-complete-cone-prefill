"""The depth-window grid of Section 4.2 and Appendix D.1: speedup, peak memory and GPU energy."""

import itertools
import random
import time
from statistics import fmean

import torch

from c3p import METHODS
from c3p.costs import saving, uniform
from c3p.measure import EnergyCounter, geomean, paired_timing, peak_saving, speedup, synchronize, write_json

from .checks import TOLERANCE
from .model import Config, LocalDecoder, deviation, to_cpu

DEPTHS = (4, 8, 16, 32, 64)
WINDOWS = (32, 128, 512, 2048, 8192)
SEEDS = (7, 19, 43)
LENGTH, STEPS = 8192, 8  # prompt tokens and fixed continuation inputs


def build(config, seed, length, device, dtype):
    torch.manual_seed(seed)
    model = LocalDecoder(config).to(device, dtype).eval()
    tokens = torch.randint(config.vocab, (length + STEPS,), generator=torch.Generator().manual_seed(seed))
    return model, tokens.to(device)


def validate(model, tokens, tolerance):
    """FLS and C3P against dense prefill, at the prompt and at the continuation inputs."""
    n = len(tokens) - STEPS

    def trajectory(method):
        result = model.prefill(tokens[:n], method)
        yield to_cpu(result)
        for token in tokens[n:]:
            result = model.decode(token, result[1])
            yield to_cpu(result)

    dense, report = list(trajectory("dense")), {}
    for method in ("fls", "c3p"):
        rows = [deviation(a, b, *tolerance) for a, b in zip(dense, trajectory(method), strict=True)]
        report[method] = dict(
            within_tolerance=all(row[0] for row in rows),
            max_logit_error=max(row[1] for row in rows),
            max_kv_error=max(row[2] for row in rows),
        )
    return report


def timing(config, length, args):
    """One configuration of Fig. 2 and Table 7, with Eqs. (11) and (12) over three initializations."""
    warmups, repetitions = (1, 2) if args.smoke else (5, 20)
    cases = []
    for seed in SEEDS:
        model, tokens = build(config, seed, length, args.device, args.dtype)
        checks = validate(model, tokens, TOLERANCE[args.dtype])
        calls = {m: lambda m=m: model.prefill(tokens[:length], m) for m in METHODS}
        cases.append(dict(seed=seed, checks=checks, **paired_timing(calls, warmups, repetitions, [args.device], seed)))
    peaks = {m: [case["peak_bytes"][m] for case in cases] for m in METHODS}
    return dict(
        speedup=geomean(speedup(case["seconds"]["fls"], case["seconds"]["c3p"]) for case in cases),
        peak_memory_saved_percent=peak_saving(peaks["fls"], peaks["c3p"]),
        checks_passed=all(check["within_tolerance"] for case in cases for check in case["checks"].values()),
        cases=cases,
    )


def energy(config, length, args):
    """Energy column of Table 7, Eq. (13): three batches per schedule, each at least 1 s and 5 calls."""
    counter, logs = EnergyCounter(args.device), []
    for seed in SEEDS:
        model, tokens = build(config, seed, length, args.device, args.dtype)
        batches = {m: [] for m in METHODS}
        for method in METHODS:
            for _ in range(5):
                model.prefill(tokens[:length], method)
        rng, order = random.Random(seed), list(METHODS)
        for _ in range(3):
            rng.shuffle(order)
            for method in order:
                synchronize([args.device])
                calls, start, before = 0, time.perf_counter(), counter.read()
                while calls < 5 or time.perf_counter() - start < 1:
                    model.prefill(tokens[:length], method)
                    synchronize([args.device])
                    calls += 1
                batches[method].append((counter.read() - before) / calls)
        logs.append(dict(seed=seed, joules_per_prefill=batches))
    ratio = geomean(
        fmean(log["joules_per_prefill"]["c3p"]) / fmean(log["joules_per_prefill"]["fls"]) for log in logs
    )
    return dict(energy_saved_percent=100 * (1 - ratio), cases=logs)


def run(args):
    """Measure every configuration. The file is complete up to the last finished one."""
    measure = energy if args.test == "energy" else timing
    depths, windows, length = (DEPTHS, WINDOWS, LENGTH)
    size = {}
    if args.smoke:
        depths, windows, length = (2, 4), (8, 64), 64
        size = dict(d=32, d_kv=16, d_ff=64, vocab=64, heads=4, kv_heads=2, tile=16)
    rows = []
    for depth, window in itertools.product(depths, windows):
        config = Config(depth, window, **size)
        layers, costs = uniform(depth, window, config.d, config.d_kv, config.d_ff)
        row = dict(depth=depth, window=window)
        row["macs_saved_percent"] = 100 * saving(layers, costs, config.d * config.vocab, length)
        with torch.inference_mode():
            row |= measure(config, length, args)
        rows.append(row)
        print({key: value for key, value in row.items() if key != "cases"}, flush=True)
        write_json(args.path, dict(dtype=str(args.dtype).removeprefix("torch."), prompt=length, grid=rows))
