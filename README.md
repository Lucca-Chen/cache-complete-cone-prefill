# Cache Complete Cone Prefill for Local-Attention Decoders

[![arXiv](https://img.shields.io/badge/arXiv-2612.50232---?logo=arXiv&labelColor=b31b1b&color=grey)](https://arxiv.org/abs/2612.50232)
[![ICLR 2027](https://img.shields.io/badge/ICLR-2027---?labelColor=3b5998&color=grey)](https://openreview.net/forum?id=LOpTNnUxFm)

Zhaoyun Chen\*, Kehan Liu\*, Li Ao, Yiyang Liu, Xianquan Yan<br>
National University of Singapore<br>
\* Equal contribution

Code for the [ICLR 2027 paper](https://arxiv.org/abs/2612.50232).
Before a decoder generates its first token, it passes every prompt token
through every layer. With local attention, part of this work affects neither
the next token nor any later one. **Cache Complete Cone Prefill (C3P)** traces
dependencies backward from the requested logits and the cached state, and
computes only the rows that they need. It keeps the pretrained weights and the
decoding interface, needs no training or calibration, and is exact in real
arithmetic.

On Mistral-7B with FlashAttention-2, C3P reduces prefill latency by up to 10.6%
over a baseline that already slices the final layer. Over the same baseline, it
is up to 1.14 times faster on current hybrid models and raises the throughput of
vLLM by up to 10.8%.

<p align="center">
  <img src="assets/overview.png" width="800" alt="Rows computed by C3P in nine local layers: a cone that widens from the last position of the top layer toward the input">
</p>

**Trace backward from both logits and the state needed for decoding.** A
12-token prompt, nine layers, and a three-token window. Dark Q bands need full
outputs, and light KV bands need only key and value projections. Orange work is
skipped. Teal marks are the keys and values that later decoding reads.

This repository contains the planner, the prefill executors for the synthetic
and pretrained models, the vLLM integration, and the measurement scripts.
Datasets and model weights are downloaded separately.

## Quick start

Use Python 3.12. Run commands from the repository root.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m c3p plan
python -m synthetic grid --smoke
python -m mistral fa2 --smoke
python -m hybrid timing --smoke
```

The planner needs only the layer types, the windows, and the prompt length:

```python
from c3p import Layer, plan

layers = [Layer("full")] + [Layer("sliding", 4096)] * 3
for rows in plan(layers, n=32768):
    print(rows.q, rows.p)  # rows with full outputs, rows with keys and values
```

Except for `synthetic energy`, the commands of `synthetic`, `mistral`, and
`hybrid` accept `--smoke` for a small CPU check. It uses tiny randomly
initialized models and needs no downloads. Most of these checks also confirm
that dense prefill, final-layer slicing (FLS), and C3P return the same logits
and caches.

Full runs need a CUDA GPU, and `--out` sets the output directory. `mistral` and
`hybrid` load public weights in bfloat16, at the revisions in
[c3p/models.py](c3p/models.py). Books are downloaded to `.cache/text`, and
WikiText to the Hugging Face cache.
Laguna-XS.2 is spread over all visible GPUs, and `hybrid pipeline` and
`hybrid tensor` use two. LFM3-1.7B runs the model code of its Hugging Face
repository and has no smoke test. Two parts need more packages:

- `mistral fa2` and `mistral text` use FlashAttention-2, which is compiled for
  the installed PyTorch and needs the CUDA toolkit:
  `python -m pip install wheel ninja`, then
  `python -m pip install --no-build-isolation flash-attn`.
- `mistral serving` uses vLLM 0.11.0. Install `requirements-vllm.txt` instead of
  `requirements.txt` in a separate environment.

## Schedules and counts

These commands run on a CPU. `predict` downloads the configuration files of the
models and compares the prediction with the timings that `mistral fa2` and
`hybrid timing` have written to `results/`.

| Command | Measurements | Paper |
| --- | --- | --- |
| `python -m c3p plan` | Rows of the figure above and of Mistral-7B, sliced layers, MACs | Fig. 1, Sec. 3.2, App. D.3 |
| `python -m c3p map` | Analytical MAC savings over FLS | Figs. 2a, 4, Table 7 |
| `python -m c3p planner` | Planning time for 4 to 256 layers and up to 1,048,576 tokens | App. G.7 |
| `python -m c3p predict` | Speedups predicted from MAC counts | App. G.2 |

## Synthetic decoders

| Command | Measurements | Paper |
| --- | --- | --- |
| `python -m synthetic graph` | Planner against explicit reachability in the computation graph | Sec. 4.1, App. C.1 |
| `python -m synthetic oracle` | All schedules against an independent dense implementation | Table 6 |
| `python -m synthetic grid` | Speedup and peak memory for 25 depths and windows | Fig. 2, Table 7 |
| `python -m synthetic energy` | GPU energy for the same grid | Table 7 |

`graph` and `oracle` always run on the CPU, and `energy` has no smoke test because
it reads the energy counter of an NVIDIA GPU. Add `--dtype bfloat16` to `grid`
for the BF16 columns of Table 7.

## Mistral-7B

| Command | Measurements | Paper |
| --- | --- | --- |
| `python -m mistral fa2` | Prefill latency with FlashAttention-2 | Fig. 3, Tables 8–9 |
| `python -m mistral sdpa` | Prefill latency with tiled SDPA | Fig. 5 |
| `python -m mistral serving` | Throughput and time to first token inside vLLM | Table 13 |
| `python -m mistral text` | Likelihoods and greedy generations on 100 books | App. G.8 |

The `hf` schedule is the Hugging Face forward pass with the same attention
kernel, window, and cache. With `--smoke`, a plain PyTorch function replaces
FlashAttention-2, and `serving` checks only the row selection.

[mistral/engine.py](mistral/engine.py) contains the changes to vLLM. When a
prompt or prefill chunk is longer than the attention window of 4,096 tokens, C3P
leaves only its end in the prefix cache of vLLM. A later prompt that shares just
the beginning is therefore computed in full.

## Hybrid models

| Command | Measurements | Paper |
| --- | --- | --- |
| `python -m hybrid native` | Gemma-3-4B and LFM2-2.6B against the Hugging Face forward pass | Table 10 |
| `python -m hybrid timing` | Five models at every prompt length, and expert time of LFM2.5 | Table 12, App. G.1 |
| `python -m hybrid chunked` | Prefill in chunks of 2,048 and 8,192 tokens | Table 14 |
| `python -m hybrid batched` | One to eight prompts per call | Table 15 |
| `python -m hybrid pipeline` | Two pipeline stages on two GPUs | Table 16 |
| `python -m hybrid tensor` | Two-way tensor parallelism and all-reduce volume | Table 16 |
| `python -m hybrid prefix` | Prefill of a suffix after a cached prefix | Table 17 |
| `python -m hybrid pilot` | Bitwise agreement of the dense executor with Hugging Face | App. G |
| `python -m hybrid numerics` | BF16 deviations of C3P and of two other dense executions | App. G.8 |
| `python -m hybrid retrieval` | Needle-in-a-haystack test at up to 128K tokens | App. G.8 |

Each command runs the models that the paper reports. Use `--model` to select
some of them, for example `--model lfm2-2.6b`.

## Output

Every command writes JSON to `results/`, with one entry per table row or
configuration. Tables 2 and 3 collect values from the other tables.

- `speedup_over_X` is the paired speedup of C3P over schedule `X`, and
  `saved_ms_over_X` is the difference of median latencies.
- `peak_ratio_over_X` divides the peak allocated memory of C3P by that of `X`.
- `cases` holds the raw measurements. Latencies are in seconds, and entry `i` of
  every schedule belongs to the same pair. `synthetic energy` stores joules per
  prefill.
- `runs` holds the separate runs of `mistral serving` and `hybrid pipeline`.

All timings include planning and cache installation.

## Saved files

The commands save measurements and summary statistics, but no model outputs
other than the short answers of the retrieval test.

## License

The code is released under the [MIT License](LICENSE). Pretrained models,
tokenizers, and texts remain subject to their respective licenses.

## Citation

```bibtex
@inproceedings{chen2027c3p,
  title={Cache Complete Cone Prefill for Local-Attention Decoders},
  author={Chen, Zhaoyun and Liu, Kehan and Ao, Li and Liu, Yiyang and Yan, Xianquan},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2027},
  eprint={2612.50232},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
  url={https://arxiv.org/abs/2612.50232}
}
```
