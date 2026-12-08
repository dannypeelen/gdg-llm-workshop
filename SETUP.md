# Pre-event setup (do this before the session)

Two separate environments, used for two separate things: your local IDE for
everything that doesn't need a GPU, Colab only for the parts that do.

## 1. Local / VSCode — do this first

Nothing here touches a GPU. This is where you read the skeleton, get your
bearings, and prep the one piece of data that's small enough to just live
in the repo.

1. Clone this repo and open it in VSCode.
2. Create a virtualenv and install deps: `pip install -r requirements.txt`
3. Read through `model.py` and `train.py` — get familiar with the class/function
   layout before the session; nothing is implemented yet, that's expected.
4. Prepare the dataset locally (pure CPU, no GPU needed):
   `python data/tiny_shakespeare.py`
   — produces `data/tokens.npy`, small enough to just keep in the repo.
5. Sanity check the files at least import without syntax errors:
   `python -c "import model, train"`

## 2. Colab — open this for the session itself

This is the only place a GPU is involved: the live coding-along execution,
the speed-trick timing demos, and the live training run all happen here.

1. Open the Colab notebook (link TBD) and select a GPU runtime
   (Free tier — expect a T4, not an A100).
2. Get the repo into Colab — either `!git clone` your fork, or upload the
   folder, so `model.py`/`train.py` are importable there too.
3. Run the GPU smoke test:
   ```python
   import torch
   print(torch.cuda.get_device_name())
   ```
4. Fetch the fallback checkpoint (trained pre-event, hosted on Drive):
   `python scripts/fetch_checkpoint.py`

If any step fails, flag it before the event — the 90-minute session has no
time budgeted for install/auth troubleshooting.
