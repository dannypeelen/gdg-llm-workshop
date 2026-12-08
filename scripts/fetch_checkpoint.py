"""
Pre-event setup step: downloads the fallback tiny-shakespeare checkpoint
from Google Drive into checkpoints/.

TODO: fill in DRIVE_FILE_ID once the pre-event training run is done.
"""
import os

DRIVE_FILE_ID = None  # TODO: set after pre-event training run
DEST_PATH = os.path.join(os.path.dirname(__file__), "..", "checkpoints", "tiny_shakespeare_ckpt.pt")


def fetch():
    if DRIVE_FILE_ID is None:
        raise RuntimeError("DRIVE_FILE_ID not set yet — pre-event training run hasn't happened")
    # TODO: use gdown or a direct Drive download URL to pull DRIVE_FILE_ID to DEST_PATH
    raise NotImplementedError


if __name__ == "__main__":
    fetch()
