# LLM Chatbot in 90 Minutes

A compressed, live, coding-along version of Andrej Karpathy's
["Let's reproduce GPT-2"](https://github.com/karpathy/build-nanogpt) for a
1.5-hour event. Same architecture, same training mechanics, same sanity
checks as the original — trimmed in scope, not rewritten.

## What's in vs. cut

| Tier | Files | What happens |
|---|---|---|
| Coding-along skeleton | `model.py`, `train.py` | Attendees fill these in live alongside the presenter |
| Live-coded by presenter | (edits to `train.py`/`model.py`) | Speed tricks (TF32, bf16, flash attention, fused AdamW, grad clip, LR schedule, grad accumulation) — not pre-written, built live |
| Pre-coded reference only | `reference/fineweb.py`, `reference/hellaswag.py` | Shown, not built live — faithful copies for self-study after the event |

## Training data

Tiny Shakespeare, tokenized with the tiktoken BPE tokenizer — used for both the
pre-event prep run and the live training demo. The live demo trains for a few epochs in real time
as the conclusive "gradient descent learns language" moment.

A checkpoint from a pre-event training run is kept as a fallback (see
`checkpoints/README.md`) in case live training misbehaves on the day.

## Setup

See `SETUP.md`. Do this ASAP— time is of the essence!
