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
| Cut entirely | — | DDP / multi-GPU training — mentioned verbally only, not in this repo |

## Training data

Tiny Shakespeare, tokenized with the tiktoken BPE tokenizer — used for both the
pre-event prep run and the live training demo. $0 GPU budget: no large
dataset, no paid rental. The live demo trains for a few epochs in real time
as the conclusive "gradient descent learns language" moment.

A checkpoint from a pre-event training run is kept as a fallback (see
`checkpoints/README.md`) in case live training misbehaves on the day.

## Session flow (1:30 total — 1:10 content, 20 min buffer)

1. Welcome, preview end state, GPU check — 5 min
2. Skeleton tour, `GPTConfig`, class map — 5 min
3. Live-code the architecture (coding along) — 18 min
4. Load HF GPT-2 weights, generate text — 8 min
5. Training loop: DataLoader, AdamW, loop (coding along) — 10 min
6. Live training on tiny-shakespeare — loss drop + generations improve — 10 min
7. Speed tricks, presenter-driven live coding — 10 min
8. What's cut and where to find it — 4 min
9. Buffer / Q&A — 20 min

## Setup

See `SETUP.md`. Must be done before the event — the session itself is 100%
content, no install/auth time budgeted.
