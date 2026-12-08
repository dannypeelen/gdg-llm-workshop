"""
Downloads and tokenizes tiny-shakespeare with the GPT-2 BPE tokenizer
(tiktoken). Same dataset for the pre-event prep run and the live training
demo. Pure CPU, run this locally in VSCode before the event — see SETUP.md.
"""
import os

import numpy as np
import requests
import tiktoken

DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DATA_DIR = os.path.dirname(__file__)
RAW_PATH = os.path.join(DATA_DIR, "input.txt")
TOKENS_PATH = os.path.join(DATA_DIR, "tokens.npy")


def prepare():
    if not os.path.exists(RAW_PATH):
        print(f"downloading {DATA_URL} ...")
        resp = requests.get(DATA_URL)
        resp.raise_for_status()
        with open(RAW_PATH, "w") as f:
            f.write(resp.text)
    else:
        print(f"{RAW_PATH} already exists, skipping download")

    with open(RAW_PATH, "r") as f:
        text = f.read()

    enc = tiktoken.get_encoding("gpt2")
    tokens = enc.encode_ordinary(text)
    tokens_np = np.array(tokens, dtype=np.uint16)
    np.save(TOKENS_PATH, tokens_np)

    print(f"{len(text):,} characters -> {len(tokens_np):,} tokens")
    print(f"saved to {TOKENS_PATH}")
    return tokens_np


if __name__ == "__main__":
    prepare()
