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
        tokens = np.load(data_path)
        self.tokens = torch.tensor(tokens, dtype=torch.long)
        self.current_position = 0

    def next_batch(self):
        # TODO (live): return next (x, y) batch, wrap around at end of data
        B, T = self.B, self.T
        buf = self.tokens[self.current_position: self.current_position + B*T +1]
        x = buf[:-1].view(B,T)
        y = buf[1:].view(B,T)
        self.current_position += B * T
        if self.current_position + (B * T + 1) > len(self.tokens):
            self.current_position = 0
        return x,y

def train(max_steps=300, checkpoint_path="our_llm.pt"):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"using device: {device}")

    torch.manual_seed(1337)
    if device == "cuda":
        torch.cuda.manual_seed(1337)

    # TODO (live): B, T, DataLoaderLite, model init, optimizer (plain AdamW
    # for now), training loop with loss printing — few epochs on tiny-shakespeare

    # --- SPEED TRICKS LIVE-CODED HERE DURING THE SESSION ---
    # AdamW, grad clipping, .comiple
    B, T = 8, 128
    train_loader = DataLoaderLite(B=B, T=T)

    model = GPT(GPTConfig(vocab_size=50304)) #128 * 393
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

    for step in range(max_steps):
        t0 = time.time()
        x,y = train_loader.next_batch()
        x,y = x.to(device), y.to(device)

        optimizer.zero_grad()
        logits, loss = model(x,y)
        loss.backward()
        optimizer.step()

        if device == "cuda":
            torch.cuda.synchronize()
        dt = (time.time() - t0) * 1000

        if step % 20 == 0 or step == max_steps - 1:
            print(f"step {step:.4d} | loss {loss.item():.4f} | dt {dt:.4f}")


    enc = tiktoken.get_encoding("gpt2")
    model.eval()  # noqa: F821
    context = torch.tensor([enc.encode("ROMEO: Wherefore art thou")], dtype=torch.long, device=device)
    out = model.generate(context, max_new_tokens=100, top_k=50)  # noqa: F821
    print("--- sample ---")
    print(enc.decode(out[0].tolist()))

    torch.save(model.state_dict(), checkpoint_path)
    print(f"saved checkpoint to {checkpoint_path}")
    return model


if __name__ == "__main__":
    train()
