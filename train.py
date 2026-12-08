"""
Training loop skeleton. DataLoader + AdamW + loop filled in live,
coding-along, during the session.

Speed tricks (TF32, bf16 autocast, fused AdamW, grad clipping, cosine LR
schedule + warmup, grad accumulation) are intentionally NOT pre-written
here — they are live-coded as edits to this file during the session.
SDPA flash attention lives in model.py's CausalSelfAttention instead.
"""
import torch

from model import GPT, GPTConfig


class DataLoaderLite:
    def __init__(self, B, T, data_path):
        self.B = B
        self.T = T
        # TODO (live): load tokenized data (numpy array / tensor), track position
        raise NotImplementedError

    def next_batch(self):
        # TODO (live): return next (x, y) batch, wrap around at end of data
        raise NotImplementedError


def train():
    # TODO (live): model init, optimizer (plain AdamW for now), training
    # loop with loss printing — few epochs on tiny-shakespeare
    raise NotImplementedError

    # --- SPEED TRICKS LIVE-CODED HERE DURING THE SESSION ---
    # TF32 matmul precision, bf16 autocast, fused AdamW, grad clipping,
    # cosine LR schedule + warmup, gradient accumulation


if __name__ == "__main__":
    train()
