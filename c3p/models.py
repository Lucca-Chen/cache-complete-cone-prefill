"""The pretrained models of the paper, described by their configuration files."""

import json

from .costs import Cost
from .schedule import Layer

# Hugging Face repository and revision.
MODELS = {
    "mistral-7b": ("mistralai/Mistral-7B-v0.1", "27d67f1b5f57dc0953326b2601d68371d40ea8da"),
    "gemma-3-4b": ("unsloth/gemma-3-4b-it", "bf46152c47f5dd20b896357cb51abc4c03b8ee8c"),
    "lfm2-2.6b": ("LiquidAI/LFM2-2.6B", "36ed799f7024ef169ba92ffe184821835e15cc66"),
    "lfm2.5-8b-a1b": ("LiquidAI/LFM2.5-8B-A1B", "dd83f5cb02aa2938b66bba9a9998d38d0517c1f3"),
    "lfm3-1.7b": ("LiquidAI/LFM3-1.7B", "1da06bec6a819da10b54c67e5c90972b46d81871"),
    "laguna-xs.2": ("poolside/Laguna-XS.2", "a397bde04501591d0ac3d74a5d9d0a4ec298ffb8"),
}


def load_config(name):
    """The text configuration of one model, as a dictionary. Downloads only config.json."""
    from huggingface_hub import hf_hub_download

    repository, revision = MODELS[name]
    with open(hf_hub_download(repository, "config.json", revision=revision)) as file:
        config = json.load(file)
    return config.get("text_config", config)


def mixers(config):
    """Mixer types and windows, from input to output."""
    kinds = config.get("layer_types")
    if kinds is None:  # Gemma 3 ends every period with a global layer; Mistral-7B has none
        period = config.get("sliding_window_pattern") or config["num_hidden_layers"] + 1
        kinds = [
            "sliding_attention" if (i + 1) % period else "full_attention"
            for i in range(config["num_hidden_layers"])
        ]
    layer = {"full_attention": Layer("full")}
    if "conv" in kinds:
        layer["conv"] = Layer("conv", config["conv_L_cache"])
    if "sliding_attention" in kinds:
        layer["sliding_attention"] = Layer("sliding", config["sliding_window"])
    return [layer[kind] for kind in kinds]


def feed_forward(config, i):
    """MACs of the feed-forward block of layer i for one row."""
    d = config["hidden_size"]
    sparse = config.get("mlp_layer_types", [""] * (i + 1))[i] == "sparse"
    if "num_dense_layers" in config:
        sparse = i >= config["num_dense_layers"]
    if not sparse:
        return 3 * d * config["intermediate_size"]
    shared = config.get("shared_expert_intermediate_size", 0)
    experts = config["num_experts_per_tok"] * config["moe_intermediate_size"]
    return d * config["num_experts"] + 3 * d * (experts + shared)


def costs(config):
    """The terms of Eq. (9) for every layer, extended to convolutions, output gates and experts."""
    d, result = config["hidden_size"], []
    for i, layer in enumerate(mixers(config)):
        row = 2 * d * d + feed_forward(config, i)
        if layer.kind == "conv":
            # A row needs the gate and output projections and one kernel; its inputs need two projections.
            result.append(Cost(row + layer.window * d, 2 * d * d))
            continue
        heads = config["num_attention_heads"]
        head_dim = config.get("head_dim") or d // heads
        heads = config.get("num_attention_heads_per_layer", [heads] * (i + 1))[i]
        gate = d * heads if config["model_type"] in ("lfm3", "laguna") else 0
        query, key = heads * head_dim, config["num_key_value_heads"] * head_dim
        result.append(Cost(row - 2 * d * d + 2 * d * query + gate, 2 * d * key, 2 * query))
    return result


def geometry(config):
    """Layers, costs and output-head MACs, the inputs of c3p.costs."""
    return mixers(config), costs(config), config["hidden_size"] * config["vocab_size"]
