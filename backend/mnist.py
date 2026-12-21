"""Load one real image of each digit from the original MNIST test split."""

import gzip
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from urllib.request import urlopen

import numpy as np
from numpy.typing import NDArray

SOURCE = "https://storage.googleapis.com/cvdf-datasets/mnist/"
CACHE_DIR = Path(__file__).resolve().parents[1] / ".cache" / "mnist"
TEST_SPLIT_SIZE = 10_000
TRAIN_SPLIT_SIZE = 60_000
IMAGE_SIZE = 28


@dataclass(frozen=True)
class Sample:
    id: int
    label: int
    pixels: NDArray[np.uint8]


def load_samples() -> dict[int, Sample]:
    images = load_images("test")
    labels = load_labels("test")
    first_by_label = {}
    for index, value in enumerate(labels):
        label = int(value)
        if label not in first_by_label:
            first_by_label[label] = Sample(index, label, images[index])
        if len(first_by_label) == 10:
            break
    if sorted(first_by_label) != list(range(10)):
        raise ValueError("MNIST test split does not contain all ten digit labels.")
    return {first_by_label[label].id: first_by_label[label] for label in range(10)}


def load_images(split: Literal["train", "test"]) -> NDArray[np.uint8]:
    prefix, count = ("train", TRAIN_SPLIT_SIZE) if split == "train" else ("t10k", TEST_SPLIT_SIZE)
    return _read_idx(
        f"{prefix}-images-idx3-ubyte.gz", (2051, count, IMAGE_SIZE, IMAGE_SIZE)
    ).reshape(count, IMAGE_SIZE, IMAGE_SIZE)


def load_labels(split: Literal["train", "test"]) -> NDArray[np.uint8]:
    prefix, count = ("train", TRAIN_SPLIT_SIZE) if split == "train" else ("t10k", TEST_SPLIT_SIZE)
    return _read_idx(f"{prefix}-labels-idx1-ubyte.gz", (2049, count))


def _read_idx(filename: str, header: tuple[int, ...]) -> NDArray[np.uint8]:
    cache_path = CACHE_DIR / filename
    if cache_path.is_file():
        return _decode_idx(cache_path.read_bytes(), header)

    with urlopen(f"{SOURCE}{filename}", timeout=30) as response:
        compressed = response.read()
    pixels = _decode_idx(compressed, header)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    pending = cache_path.with_name(f"{filename}.{os.getpid()}.tmp")
    pending.write_bytes(compressed)
    pending.replace(cache_path)
    return pixels


def _decode_idx(compressed: bytes, header: tuple[int, ...]) -> NDArray[np.uint8]:
    payload = gzip.decompress(compressed)
    header_bytes = struct.pack(f">{len(header)}I", *header)
    values = payload[len(header_bytes):]
    if not payload.startswith(header_bytes) or len(values) != np.prod(header[1:]):
        raise ValueError("Invalid MNIST IDX file.")
    return np.frombuffer(values, dtype=np.uint8)
