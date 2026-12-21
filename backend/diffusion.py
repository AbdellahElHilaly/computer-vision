"""Forward marginals of the DDPM process with a linear variance schedule."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

MAX_STEP = 1_000
MAX_SEED = 2**32 - 1

_betas = np.linspace(1e-4, 2e-2, MAX_STEP, dtype=np.float64)
BETAS = np.concatenate(([0.0], _betas))
ALPHA_BARS = np.cumprod(1.0 - BETAS)
BETAS.setflags(write=False)
ALPHA_BARS.setflags(write=False)


@dataclass(frozen=True)
class DiffusionFrame:
    display_pixels: NDArray[np.uint8]
    original: NDArray[np.float64]
    noise: NDArray[np.float64]
    noisy: NDArray[np.float64]
    signal_weight: float
    noise_weight: float


def add_noise(
    pixels: NDArray[np.uint8], step: int, seed: int
) -> DiffusionFrame:
    """Return the display image and the values used in q(x_t | x_0).

    The same seed gives the same Gaussian noise at every step, so the slider
    shows coupled marginals. Clipping is only for conversion back to an image.
    """
    alpha_bar = float(ALPHA_BARS[step])
    signal_weight = alpha_bar**0.5
    noise_weight = (1.0 - alpha_bar)**0.5
    signal = pixels.astype(np.float64) / 127.5 - 1.0
    noise = np.random.default_rng(seed).standard_normal(signal.shape)
    noisy = signal_weight * signal + noise_weight * noise
    return DiffusionFrame(
        to_display_pixels(noisy), signal, noise, noisy, signal_weight, noise_weight
    )


def to_display_pixels(pixels: NDArray[np.floating]) -> NDArray[np.uint8]:
    return np.rint((pixels.clip(-1.0, 1.0) + 1.0) * 127.5).astype(np.uint8)
