"""
GPT-2 architecture skeleton. Filled in live, coding-along, during the
session. Mirrors the architecture section of Karpathy's build-nanogpt
(train_gpt2.py).
"""
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F


@dataclass
class GPTConfig:
    block_size: int = 1024
    vocab_size: int = 50304 #we want a nice 2^n divisior, 128 * 393
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768


class CausalSelfAttention(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        #TODO live: qkv projection, output projection, n_head/n_embd bookkeeping
        raise NotImplementedError

    def forward(self, x):
        # TODO live: split into heads, F.scaled_dot_product_attention, merge heads, project out
        raise NotImplementedError


class MLP(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        # TODO live: c_fc, gelu, c_proj
        raise NotImplementedError

    def forward(self, x):
        # TODO live
        raise NotImplementedError


class Block(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        # TODO live: ln_1, attn, ln_2, mlp, residual connections
        raise NotImplementedError

    def forward(self, x):
        # TODO live
        raise NotImplementedError


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        # TODO (live): wte, wpe, h (ModuleList of Block), ln_f, lm_head,
        # weight tying (lm_head.weight = wte.weight), self.apply(self._init_weights)
        raise NotImplementedError

    def _init_weights(self, module):
        # Pre-implemented — not a live-coding point, just GPT-2's init scheme.
        if isinstance(module, nn.Linear):
            std = 0.02
            if hasattr(module, "SCALE_INIT"):
                std *= (2 * self.config.n_layer) ** -0.5
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        # TODO (live): embeddings -> blocks -> ln_f -> lm_head -> (logits, loss)
        raise NotImplementedError

    @classmethod
    def from_pretrained(cls, model_type):
        # Pre-implemented — not a live-coding point, just HF state-dict
        # remapping boilerplate (Conv1D vs. nn.Linear transposition).
        assert model_type in {"gpt2", "gpt2-medium", "gpt2-large", "gpt2-xl"}
        from transformers import GPT2LMHeadModel

        config_args = {
            "gpt2":        dict(n_layer=12, n_head=12, n_embd=768),
            "gpt2-medium": dict(n_layer=24, n_head=16, n_embd=1024),
            "gpt2-large":  dict(n_layer=36, n_head=20, n_embd=1280),
            "gpt2-xl":     dict(n_layer=48, n_head=25, n_embd=1600),
        }[model_type]
        config_args["vocab_size"] = 50257  # GPT-2 checkpoints use the original, unpadded vocab size
        config_args["block_size"] = 1024
        config = GPTConfig(**config_args)
        model = cls(config)
        sd = model.state_dict()
        sd_keys = [k for k in sd.keys() if not k.endswith(".attn.bias")]

        model_hf = GPT2LMHeadModel.from_pretrained(model_type)
        sd_hf = model_hf.state_dict()
        sd_keys_hf = [k for k in sd_hf.keys() if not k.endswith(".attn.masked_bias") and not k.endswith(".attn.bias")]

        # HF's GPT-2 uses Conv1D (stores these weights transposed vs. nn.Linear)
        transposed = ["attn.c_attn.weight", "attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight"]
        assert len(sd_keys_hf) == len(sd_keys), f"mismatched keys: {len(sd_keys_hf)} != {len(sd_keys)}"
        for k in sd_keys_hf:
            if any(k.endswith(w) for w in transposed):
                assert sd_hf[k].shape[::-1] == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k].t())
            else:
                assert sd_hf[k].shape == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k])
        return model

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        # Pre-implemented — not a live-coding point. Sanity-check helper:
        # autoregressive sampling, used after each stage to eyeball quality.
        for _ in range(max_new_tokens):
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("Inf")
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx
