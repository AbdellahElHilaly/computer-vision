"""Location and format of the locally trained model."""

import os
from pathlib import Path

CHECKPOINT_VERSION = 1
DEFAULT_CHECKPOINT = Path(__file__).resolve().parents[1] / ".cache" / "models" / "ddpm-mnist.pt"
GAN_CHECKPOINT = DEFAULT_CHECKPOINT.with_name("gan-mnist.pt")
CLASSIFIER_CHECKPOINT = DEFAULT_CHECKPOINT.with_name("mnist-classifier.pt")
COMPARISON_FILE = DEFAULT_CHECKPOINT.parents[1] / "comparison.json"


def save_checkpoint(path: Path, state: dict) -> None:
    from torch import save

    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    save(state, pending)
    pending.replace(path)
