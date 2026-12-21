"""DDPM reverse transitions driven by a locally trained noise predictor."""

from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from .checkpoint import CHECKPOINT_VERSION, DEFAULT_CHECKPOINT
from .diffusion import ALPHA_BARS, BETAS, MAX_STEP, to_display_pixels
from .mnist import IMAGE_SIZE
from .unet import NoisePredictor


@dataclass(frozen=True)
class ReverseRun:
    frames: dict[int, NDArray[np.uint8]]
    seconds: float
    updates: int
    test_samples: int
    test_mse: float
    zero_prediction_mse: float


@lru_cache(maxsize=1)
def _load_model(path: Path, revision: int) -> tuple[NoisePredictor, dict]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("version") != CHECKPOINT_VERSION:
        raise ValueError("Version des poids DDPM non reconnue.")
    model = NoisePredictor()
    model.load_state_dict(checkpoint.pop("weights"))
    return model.eval(), checkpoint


def load_model(path: Path = DEFAULT_CHECKPOINT) -> tuple[NoisePredictor, dict]:
    return _load_model(path, path.stat().st_mtime_ns)


def denoise(
    noisy: NDArray[np.float64], start_step: int, seed: int, path: Path = DEFAULT_CHECKPOINT
) -> ReverseRun:
    return _reverse(noisy, start_step, torch.Generator().manual_seed(seed), path)


def generation_noise(seed: int) -> tuple[NDArray[np.float32], torch.Generator]:
    generator = torch.Generator().manual_seed(seed)
    initial_noise = torch.randn((IMAGE_SIZE, IMAGE_SIZE), generator=generator)
    return initial_noise.numpy(), generator


def generate(seed: int, path: Path = DEFAULT_CHECKPOINT) -> ReverseRun:
    initial_noise, generator = generation_noise(seed)
    return _reverse(initial_noise, MAX_STEP, generator, path)


def reverse_steps(
    model: NoisePredictor, image: Tensor, start_step: int, generator: torch.Generator
) -> Iterator[tuple[int, Tensor]]:
    step_tensor = torch.empty(len(image), dtype=torch.long)
    for step in range(start_step, 0, -1):
        beta = float(BETAS[step])
        alpha_bar = float(ALPHA_BARS[step])
        step_tensor.fill_(step)
        predicted_noise = model(image, step_tensor)
        image = (image - beta / (1.0 - alpha_bar)**0.5 * predicted_noise) / (1.0 - beta)**0.5
        if step > 1:
            variance = beta * (1.0 - float(ALPHA_BARS[step - 1])) / (1.0 - alpha_bar)
            image = image + variance**0.5 * torch.randn(image.shape, generator=generator)
        yield step - 1, image


@torch.inference_mode()
def _reverse(
    initial: NDArray[np.floating], start_step: int, generator: torch.Generator, path: Path
) -> ReverseRun:
    model, metadata = load_model(path)
    image = torch.tensor(initial, dtype=torch.float32)[None, None]
    capture_steps = {round(start_step * fraction) for fraction in (0.75, 0.50, 0.25, 0.0)}
    frames = {start_step: to_display_pixels(initial)}
    started = perf_counter()
    for step, state in reverse_steps(model, image, start_step, generator):
        if step in capture_steps:
            frames[step] = to_display_pixels(state[0, 0].numpy())

    return ReverseRun(
        frames=frames,
        seconds=perf_counter() - started,
        updates=metadata["updates"],
        test_samples=metadata["test_samples"],
        test_mse=metadata["test_mse"],
        zero_prediction_mse=metadata["zero_prediction_mse"],
    )
