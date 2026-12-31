"""Paired timing, peak memory and GPU energy, with the statistics of Appendix C.2."""

import json
import math
import random
import time
from statistics import fmean, median

import torch


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def model_devices(model):
    """Every device that holds parameters of the model."""
    return sorted({p.device for p in model.parameters()}, key=str)


def synchronize(devices):
    for device in devices:
        if device.type == "cuda":
            torch.cuda.synchronize(device)


def measure(call, devices):
    """Latency in seconds and peak allocated bytes of one synchronized call.

    With several GPUs, the peak is the maximum over them. Without a GPU it is zero.
    """
    cuda = [device for device in devices if device.type == "cuda"]
    synchronize(cuda)
    for device in cuda:
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    result = call()
    synchronize(cuda)
    seconds = time.perf_counter() - start
    del result
    return seconds, max((torch.cuda.max_memory_allocated(device) for device in cuda), default=0)


def paired_timing(calls, warmups, repetitions, devices, seed=0, before=lambda: None):
    """Time all schedules in every repetition, in random order, after the warm-up calls.

    before() runs ahead of every timed call and is not part of its latency.
    """
    for call in calls.values():
        for _ in range(warmups):
            call()
    rng, order = random.Random(seed), list(calls)
    seconds = {name: [] for name in calls}
    peak = dict.fromkeys(calls, 0)
    for _ in range(repetitions):
        rng.shuffle(order)
        for name in order:
            before()
            elapsed, allocated = measure(calls[name], devices)
            seconds[name].append(elapsed)
            peak[name] = max(peak[name], allocated)
    return dict(seconds=seconds, peak_bytes=peak)


class Stopwatch:
    """Time stamps in the GPU stream (CUDA events), or on the clock when there is no GPU."""

    def __init__(self, device):
        self.device, self.stamps = device, []

    def mark(self):
        if self.device.type == "cuda":
            event = torch.cuda.Event(enable_timing=True)
            event.record(torch.cuda.current_stream(self.device))
            self.stamps.append(event)
        else:
            self.stamps.append(1000 * time.perf_counter())

    def intervals(self):
        """Milliseconds between consecutive stamps."""
        synchronize([self.device])
        pairs = zip(self.stamps[:-1], self.stamps[1:])
        if self.device.type == "cuda":
            return [a.elapsed_time(b) for a, b in pairs]
        return [b - a for a, b in pairs]


def geomean(values):
    return math.exp(fmean(math.log(value) for value in values))


def speedup(base, new, average=geomean):
    """Average of the paired latency ratios of one case, by default the inner mean of Eq. (11)."""
    return average([b / t for b, t in zip(base, new, strict=True)])


def summary(cases, average=geomean):
    """C3P against every other schedule, over the prompts of one table row.

    Each prompt gives one paired speedup and one difference of median latencies. The row reports the
    average speedup, the median time saved and the largest peak-memory ratio. Table 10 passes the
    median as the average over repetitions and prompts, and all other tables use the geometric mean.
    """
    result = {}
    for base in cases[0]["seconds"]:
        if base != "c3p":
            pairs = [(case["seconds"][base], case["seconds"]["c3p"]) for case in cases]
            peaks = [(case["peak_bytes"][base], case["peak_bytes"]["c3p"]) for case in cases]
            result[f"speedup_over_{base}"] = average([speedup(b, t, average) for b, t in pairs])
            result[f"saved_ms_over_{base}"] = 1000 * median(median(b) - median(t) for b, t in pairs)
            result[f"peak_ratio_over_{base}"] = max(t / b for b, t in peaks) if peaks[0][0] else None
    return result


def peak_saving(base, new):
    """Eq. (12), in percent, from the peaks of all seeds. None without a GPU."""
    return 100 * (1 - max(new) / max(base)) if max(base) else None


class EnergyCounter:
    """Cumulative NVML energy counter of one GPU, in joules."""

    def __init__(self, device):
        import pynvml

        pynvml.nvmlInit()
        uuid = str(torch.cuda.get_device_properties(device).uuid)
        self.nvml = pynvml
        self.handle = pynvml.nvmlDeviceGetHandleByUUID("GPU-" + uuid.removeprefix("GPU-"))

    def read(self):
        return self.nvml.nvmlDeviceGetTotalEnergyConsumption(self.handle) / 1000
