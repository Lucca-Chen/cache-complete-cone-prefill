"""Throughput and time to first token inside vLLM with continuous batching (Appendix G.3, Table 13)."""

import os
import random
import time
from statistics import median

from c3p.measure import geomean
from c3p.models import MODELS
from c3p.text import pg19_prompts

from . import engine as patch


def start_engine():
    """One in-process engine with FlashAttention-2, prefix caching and chunked prefill."""
    os.environ.update(
        VLLM_ENABLE_V1_MULTIPROCESSING="0", VLLM_ATTENTION_BACKEND="FLASH_ATTN", VLLM_FLASH_ATTN_VERSION="2"
    )
    from vllm.engine.arg_utils import EngineArgs
    from vllm.v1.engine.llm_engine import LLMEngine

    repository, revision = MODELS["mistral-7b"]
    patch.install()
    return LLMEngine.from_engine_args(
        EngineArgs(
            model=repository, revision=revision, tokenizer_revision=revision, dtype="bfloat16", seed=0,
            max_model_len=32768, enforce_eager=True, enable_prefix_caching=True, enable_chunked_prefill=True,
            max_num_seqs=32, max_num_batched_tokens=32768, kv_cache_memory_bytes=10 * 2**30,
            disable_cascade_attn=True, disable_log_stats=True, async_scheduling=False,
        ),
        enable_multiprocessing=False,
    )  # fmt: skip


def run(engine, prompts, concurrency, new_tokens=128):
    """Serve a backlog of prompts that all arrive at time zero, at most `concurrency` at once.

    The time to first token includes the wait for a place in the engine.
    """
    from vllm import SamplingParams

    parameters = SamplingParams(temperature=0, max_tokens=new_tokens, ignore_eos=True)
    waiting, active, first = list(enumerate(prompts)), 0, {}
    start = time.perf_counter()
    while waiting or active:
        while waiting and active < concurrency:
            index, tokens = waiting.pop(0)
            engine.add_request(str(index), dict(prompt_token_ids=tokens), parameters)
            active += 1
        outputs = engine.step()
        now = time.perf_counter() - start
        for output in outputs:
            if output.outputs[0].token_ids:
                first.setdefault(output.request_id, now)
            active -= output.finished
    seconds = time.perf_counter() - start
    return dict(requests_per_second=len(prompts) / seconds, median_seconds_to_first_token=median(first.values()))


def compare(runs):
    """C3P relative to FLS: geometric means over the seeds of one table cell."""
    ratios = {
        key: geomean(pair["c3p"][key] / pair["fls"][key] for pair in runs)
        for key in ("requests_per_second", "median_seconds_to_first_token")
    }
    return dict(
        throughput_over_fls=ratios["requests_per_second"],
        time_to_first_token_reduction_percent=100 * (1 - ratios["median_seconds_to_first_token"]),
    )


def serving(tokenizer):
    """Table 13: 32 requests of 128 new tokens per run, five seeds, and prompts without a shared prefix.

    The engine runs fewer requests at once than it admits when its 10 GiB cache is full.
    """
    engine = start_engine()
    books = [tokens.tolist() for tokens in pg19_prompts(tokenizer, 100)]
    rng = random.Random(0)
    for method in ("fls", "c3p"):  # warm-up
        patch.SELECTED["method"] = method
        engine.reset_prefix_cache()
        run(engine, [book[:16384] for book in books[:4]], 2, 8)
    for n in (16384, 32512):
        for concurrency in (1, 2, 4, 8, 16, 32):
            runs = []
            for seed in range(5):
                prompts = [book[:n] for book in random.Random(seed).sample(books, 32)]
                pair = {}
                for method in rng.sample(("fls", "c3p"), 2):
                    patch.SELECTED["method"] = method
                    engine.reset_prefix_cache()
                    pair[method] = run(engine, prompts, concurrency)
                runs.append(pair)
            yield dict(prompt=n, concurrency=concurrency, **compare(runs), runs=runs)
