"""
Training loop skeleton. DataLoader + AdamW + loop filled in live,
coding-along, during the session.
"""
import time

import numpy as np
import tiktoken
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


def train(max_steps=300, checkpoint_path="our_llm.pt"):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"using device: {device}")

    torch.manual_seed(1337)
    if device == "cuda":
        torch.cuda.manual_seed(1337)

    # TODO (live): B, T, DataLoaderLite, model init, optimizer (plain AdamW
    # for now), training loop with loss printing — few epochs on tiny-shakespeare

    # --- SPEED TRICKS LIVE-CODED HERE DURING THE SESSION ---
    # TF32 matmul precision, bf16 autocast, fused AdamW, grad clipping,
    # cosine LR schedule + warmup, gradient accumulation

    # sanity check: sample from the model, same as Karpathy does live.
    # `model` comes from the TODO section above (not defined yet until
    # that's live-coded) — noqa'd rather than left for the linter to flag.
    enc = tiktoken.get_encoding("gpt2")
    model.eval()  # noqa: F821
    context = torch.tensor([enc.encode("\n")], dtype=torch.long, device=device)
    out = model.generate(context, max_new_tokens=100, top_k=50)  # noqa: F821
    print("--- sample ---")
    print(enc.decode(out[0].tolist()))

    torch.save(model.state_dict(), checkpoint_path)  # noqa: F821
    print(f"saved checkpoint to {checkpoint_path}")
    return model  # noqa: F821


if __name__ == "__main__":
    train()
