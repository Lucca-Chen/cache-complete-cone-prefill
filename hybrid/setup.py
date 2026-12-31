"""Pretrained models and book prompts, or tiny random models and tokens for the smoke tests."""

import torch

from c3p.measure import model_devices
from c3p.models import MODELS
from c3p.text import FRAGMENTS, GEMMA_FRAGMENTS, book, book_prompt, wikitext

from .executor import Executor

GLOBAL, LOCAL, CONV = "full_attention", "sliding_attention", "conv"


def pretrained(name, device):
    """Model and tokenizer in BF16. Laguna-XS.2 is spread over all visible GPUs."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    repository, revision = MODELS[name]
    remote = name.startswith("lfm3")  # its model code is part of the Hugging Face repository
    spread, regex = {}, {}
    if name.startswith("laguna"):
        spread, regex = dict(device_map="balanced"), dict(fix_mistral_regex=True)
    tokenizer = AutoTokenizer.from_pretrained(
        repository, revision=revision, trust_remote_code=remote, **regex
    )
    model, report = AutoModelForCausalLM.from_pretrained(
        repository, revision=revision, trust_remote_code=remote, dtype=torch.bfloat16,
        attn_implementation="sdpa", output_loading_info=True, **spread,
    )  # fmt: skip
    if report["missing_keys"] or report["mismatched_keys"]:
        raise RuntimeError(f"incomplete weights: {report}")
    return (model if spread else model.to(device)).eval(), tokenizer


def tiny(name):
    """A random FP32 model with the operators of one family and a global layer below local ones."""
    import transformers

    common = dict(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_attention_heads=4,
        num_key_value_heads=2, pad_token_id=0, bos_token_id=1, eos_token_id=2,
    )  # fmt: skip
    experts = dict(num_experts=8, num_experts_per_tok=2, moe_intermediate_size=32)
    if name.startswith("gemma"):
        kinds = [LOCAL, GLOBAL, LOCAL, GLOBAL, LOCAL, LOCAL]
        sizes = dict(head_dim=16, query_pre_attn_scalar=16, sliding_window=6)
        family = "Gemma3Text", "Gemma3"
    elif name.startswith("laguna"):
        kinds = [GLOBAL, LOCAL, GLOBAL, LOCAL, LOCAL]
        sizes = dict(
            head_dim=16, sliding_window=6, num_attention_heads_per_layer=[4, 8, 4, 8, 8],
            mlp_layer_types=["dense"] + 4 * ["sparse"], shared_expert_intermediate_size=32, **experts,
        )  # fmt: skip
        family = "Laguna", "Laguna"
    elif name.startswith("lfm2.5"):
        kinds, sizes = [CONV, GLOBAL, CONV, GLOBAL, CONV, CONV], dict(num_dense_layers=1, **experts)
        family = "Lfm2Moe", "Lfm2Moe"
    elif name.startswith("lfm2"):
        kinds, sizes = [CONV, GLOBAL, CONV, GLOBAL, CONV, CONV], dict(block_auto_adjust_ff_dim=False)
        family = "Lfm2", "Lfm2"
    else:
        raise ValueError(f"the code of {name} is not part of transformers")
    config = getattr(transformers, family[0] + "Config")(
        num_hidden_layers=len(kinds), layer_types=kinds, **common, **sizes
    )
    torch.manual_seed(0)
    model = getattr(transformers, family[1] + "ForCausalLM")(config)
    model.set_attn_implementation("sdpa")
    return model.eval()


class Bench:
    """A model, its executor and its prompts."""

    def __init__(self, name, device, smoke=False, tile=4096):
        self.name, self.smoke, self.texts = name, smoke, {}
        self.model, self.tokenizer = (tiny(name), None) if smoke else pretrained(name, device)
        self.executor = Executor(self.model, 4 if smoke else tile)
        self.devices = model_devices(self.model)

    def text(self, key, load):
        """Tokens of one text, encoded on first use."""
        if key not in self.texts:
            self.texts[key] = load()
        return self.texts[key]

    def random(self, seed, length):
        return torch.randint(3, 128, (1, length), generator=torch.Generator().manual_seed(seed))

    def prompt(self, index, length, segment=0):
        """Tokens [1, length] of one of the five books."""
        if self.smoke:
            return self.random(10 * segment + index, length)
        tokens = self.text(index, lambda: book(self.tokenizer, index))
        return book_prompt(self.tokenizer, tokens, length, segment)[None].to(self.executor.devices[0])

    def fragment(self, index, length):
        """Tokens [1, length] of one of the three WikiText fragments."""
        if self.smoke:
            return self.random(index, length)
        tokens = self.text("wikitext", lambda: wikitext(self.tokenizer))
        start = (GEMMA_FRAGMENTS if self.name.startswith("gemma") else FRAGMENTS)[index]
        if start + length > len(tokens):
            raise ValueError(f"WikiText has only {len(tokens)} tokens")
        return tokens[None, start : start + length].to(self.executor.devices[0])
