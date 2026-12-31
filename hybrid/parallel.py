"""Two-GPU pipeline and tensor parallelism of Appendix G.5, Table 16.

Both processes load the full weights. The smoke tests use two CPU processes instead of two GPUs.
"""

import tempfile
import time
from statistics import median

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from c3p import METHODS, plan
from c3p.measure import Stopwatch, paired_timing, summary, synchronize, write_json

from .measurements import K
from .setup import Bench


def launch(command, name, path, smoke):
    with tempfile.TemporaryDirectory() as folder:
        mp.spawn(process, args=(command, name, path, smoke, folder), nprocs=2)


def process(rank, command, name, path, smoke, folder):
    device = torch.device("cpu" if smoke else f"cuda:{rank}")
    if smoke:
        torch.set_num_threads(1)
    else:
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    dist.init_process_group(
        "gloo" if smoke else "nccl", init_method=f"file://{folder}/store", rank=rank, world_size=2
    )
    bench, rows = Bench(name, device, smoke), []
    with torch.inference_mode():
        for row in dict(pipeline=pipeline, tensor=tensor)[command](bench, rank):
            rows.append(row)
            if rank == 0:
                write_json(path, dict(model=name, results=rows))
    dist.destroy_process_group()


def exchange(value):
    """The values of rank 0 and rank 1."""
    values = [None, None]
    dist.all_gather_object(values, value)
    return values


# Pipeline parallelism ------------------------------------------------------------------------------


def layer_times(ex, ids, method, passes=3):
    """Milliseconds of the embedding and of every layer: medians of three passes."""
    n, runs = ids.shape[1], []
    rows = plan(ex.mixers, n, method)
    for _ in range(passes):
        watch, cache = Stopwatch(ex.devices[0]), [None] * len(rows)
        watch.mark()
        h = ex.embed(ids)
        watch.mark()
        for i in range(len(rows)):
            h = ex.run(h, rows, cache, n, layers=[i])
            watch.mark()
        runs.append(watch.intervals())
    return [median(times) for times in zip(*runs)]


def balanced_cut(times):
    """Number of layers in the first stage for which the slower stage is fastest."""
    return min(range(1, len(times) - 1), key=lambda cut: max(sum(times[: cut + 1]), sum(times[cut + 1 :])))


def serve(bench, rank, ids, method, cut, requests=1):
    """Seconds from the start of rank 0 to the last logits of rank 1, and these logits.

    Rank 0 runs the embedding and the first `cut` layers, and sends only the input rows of the next
    layer. It starts a request as soon as it has finished its stage of the previous one.
    """
    ex, n = bench.executor, ids.shape[1]
    rows, depth, logits = plan(ex.mixers, n, method), len(ex.mixers), None
    dist.barrier()
    synchronize(bench.devices)
    stamp = time.perf_counter()
    if rank == 0:
        sent = []
        for _ in range(requests):
            h = ex.run(ex.embed(ids), rows, [None] * depth, n, layers=range(cut))
            h = h[:, h.shape[1] - rows[cut].p :].contiguous()
            sent.append((h, dist.isend(h, 1)))
        for _, request in sent:
            request.wait()
        synchronize(bench.devices)
    else:
        weight = ex.inner.embed_tokens.weight
        buffers = [weight.new_empty(1, rows[cut].p, weight.shape[1]) for _ in range(requests)]
        pending = dist.irecv(buffers[0], 0)
        for i, h in enumerate(buffers):
            pending.wait()
            if i + 1 < requests:
                pending = dist.irecv(buffers[i + 1], 0)
            logits = ex.readout(ex.run(h, rows, [None] * depth, n, layers=range(cut, depth)))
        synchronize(bench.devices)
        stamp = time.perf_counter()
    start, end = exchange(stamp)
    return end - start, logits


def pipeline(bench, rank):
    """Time to first token of one request, and throughput of eight requests in a row, on the first book.

    Every schedule runs at the equal-layer split and at the splits that balance the measured stage
    times of FLS and of C3P. The speedups compare the best split of each schedule.
    """
    ex = bench.executor
    warmups, repetitions, streams = (1, 2, 1) if bench.smoke else (2, 10, 3)
    for n in [24, 48] if bench.smoke else [8 * K, 16 * K, 32 * K]:
        ids, runs = bench.prompt(0, n), []
        balanced = [balanced_cut(layer_times(ex, ids, method)) for method in ("fls", "c3p")]
        cuts = exchange(sorted({len(ex.mixers) // 2, *balanced}))[0]
        for method in METHODS:
            for cut in cuts:
                logits = serve(bench, rank, ids, method, cut)[1]
                equal = rank == 0 or torch.equal(logits, ex.prefill(ids, method)[0])
                for _ in range(warmups):
                    serve(bench, rank, ids, method, cut)
                first = [serve(bench, rank, ids, method, cut)[0] for _ in range(repetitions)]
                rate = [8 / serve(bench, rank, ids, method, cut, requests=8)[0] for _ in range(streams)]
                runs.append(
                    dict(
                        method=method, first_stage_layers=cut, seconds_to_first_token=first,
                        requests_per_second=rate, equal_to_one_gpu=exchange(equal)[1],
                    )
                )  # fmt: skip
        if bench.smoke and not all(run["equal_to_one_gpu"] for run in runs):
            raise AssertionError("the pipeline changes the logits")

        def best(method, key, pick):
            return pick(median(run[key]) for run in runs if run["method"] == method)

        first, rate = ("seconds_to_first_token", min), ("requests_per_second", max)
        yield dict(
            prompt=n,
            first_token_speedup_over_fls=best("fls", *first) / best("c3p", *first),
            throughput_over_fls=best("c3p", *rate) / best("fls", *rate),
            runs=runs,
        )


# Tensor parallelism --------------------------------------------------------------------------------


class AllReduce:
    """Forward hook that sums a layer output over both ranks and counts calls and bytes."""

    def __init__(self):
        self.calls = self.bytes = 0

    def __call__(self, module, inputs, output):
        self.calls += 1
        self.bytes += output.numel() * output.element_size()
        dist.all_reduce(output)
        return output


def halve(module, name, dim, rank, blocks=1):
    """Keep one rank's half of a parameter along dim, separately in each of its consecutive blocks."""
    parts = [block.chunk(2, dim)[rank] for block in getattr(module, name).chunk(blocks, dim)]
    setattr(module, name, nn.Parameter(torch.cat(parts, dim).clone(), requires_grad=False))


def shard(layer, rank, reduce):
    """Split attention heads, convolution channels, and feed-forward or per-expert widths."""
    if hasattr(layer, "self_attn"):
        for projection in ("q_proj", "k_proj", "v_proj"):
            halve(getattr(layer.self_attn, projection), "weight", 0, rank)
        output = layer.self_attn.out_proj
    else:
        halve(layer.conv.in_proj, "weight", 0, rank, blocks=3)  # the gate, output gate and input channels
        halve(layer.conv.conv, "weight", 0, rank)
        output = layer.conv.out_proj
    halve(output, "weight", 1, rank)
    output.register_forward_hook(reduce)
    block = layer.feed_forward
    if hasattr(block, "experts"):
        output = block.experts
        halve(output, "gate_up_proj", 1, rank, blocks=2)
        halve(output, "down_proj", 2, rank)
        output.intermediate_dim //= 2
    else:
        halve(block.w1, "weight", 0, rank)
        halve(block.w3, "weight", 0, rank)
        output = block.w2
        halve(output, "weight", 1, rank)
    output.register_forward_hook(reduce)


def tensor(bench, rank):
    """Prefill latency, the slower rank counting, and the all-reduce traffic of one prefill."""
    ex, reduce = bench.executor, AllReduce()
    if bench.model.config.conv_bias:
        raise NotImplementedError("convolution biases")
    warmups, repetitions = (1, 2) if bench.smoke else (2, 10)
    prompts = {
        n: [bench.prompt(index, n) for index in range(3)]
        for n in ([24, 48] if bench.smoke else [8 * K, 16 * K, 32 * K])
    }
    one_gpu = {
        (n, index, m): ex.prefill(ids, m)[0]
        for n, group in prompts.items()
        for index, ids in enumerate(group)
        for m in METHODS
    }
    for layer in ex.layers:
        shard(layer, rank, reduce)
    for n, group in prompts.items():
        cases, traffic = [], {}
        for index, ids in enumerate(group):
            error = {}
            for m in METHODS:
                reduce.calls = reduce.bytes = 0
                logits = ex.prefill(ids, m)[0]
                error[m] = (logits - one_gpu[n, index, m]).abs().max().item()
                traffic[m] = dict(all_reduces=reduce.calls, mebibytes=reduce.bytes / 2**20)
            if bench.smoke and max(error.values()) > 2e-5:
                raise AssertionError(f"tensor parallelism changes the logits: {error}")
            calls = {m: lambda m=m: ex.prefill(ids, m) for m in METHODS}
            case = paired_timing(calls, warmups, repetitions, bench.devices, before=dist.barrier)
            both = exchange(case["seconds"])
            case["seconds"] = {m: [max(pair) for pair in zip(both[0][m], both[1][m])] for m in METHODS}
            cases.append(dict(book=index, max_logit_difference_to_one_gpu=error, **case))
        yield dict(prompt=n, **summary(cases), traffic=traffic, cases=cases)
