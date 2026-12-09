# Pre-event setup (do this before the session)

Two separate environments, used for two separate things: your local IDE (VSCode, intelliJ, Zed, etc.) for
putting down code. We can then transfer this over to Colab for GPU use.

## 1. Local / VSCode — do this first

Clone this repo into a local file path of your choosing. This is where you read the skeleton, get your
bearings, and prep the one piece of data that's small enough to just live
in the repo.

1. Clone this repo and open it in VSCode / IDE of choice.
2. Create a virtualenv (`python -m venv .venv`, `source .venv/bin/activate` for UNIX) and install deps: `pip install -r requirements.txt`
3. Read through `model.py` and `train.py` — I will be explaining this as well.
4. Prepare the dataset locally (pure CPU, no GPU needed):
   `python data/tiny_shakespeare.py`
   — produces `data/tokens.npy`, small enough to just keep in the repo.

## 2. Colab — open this for the session itself

This is the only place a GPU is involved: the live coding-along execution,
the speed-trick timing demos, and the live training run all happen here.

1. Go to Colab and upload the notebook from `notebooks\workshop.ipynb`
2. Select the T4 GPU runtime (Free tier — expect a T4, not an A100).
