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
        # weight tying (lm_head.weight = wte.weight), init_weights
        raise NotImplementedError

    def forward(self, idx, targets=None):
        # TODO (live): embeddings -> blocks -> ln_f -> lm_head -> (logits, loss)
        raise NotImplementedError

    @classmethod
    def from_pretrained(cls, model_type):
        # TODO (stage: load HF weights, live): pull GPT-2 weights from
        # Hugging Face and copy them into this architecture's state dict
        raise NotImplementedError
