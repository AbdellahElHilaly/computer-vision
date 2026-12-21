"""A small timestep-conditioned U-Net for predicting Gaussian noise on MNIST."""

import math

import torch
from torch import Tensor, nn

BASE_CHANNELS = 16
TIME_FEATURES = 64


class TimeEmbedding(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        exponents = torch.linspace(0, -math.log(10_000), TIME_FEATURES // 2)
        self.register_buffer("frequencies", exponents.exp(), persistent=False)
        self.project = nn.Sequential(
            nn.Linear(TIME_FEATURES, TIME_FEATURES),
            nn.SiLU(),
            nn.Linear(TIME_FEATURES, TIME_FEATURES),
        )

    def forward(self, steps: Tensor) -> Tensor:
        phase = steps[:, None] * self.frequencies[None, :]
        return self.project(torch.cat((phase.sin(), phase.cos()), dim=1))


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.first = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.GroupNorm(4, out_channels),
            nn.SiLU(),
        )
        self.time_bias = nn.Linear(TIME_FEATURES, out_channels)
        self.second = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.GroupNorm(4, out_channels),
        )
        self.skip = (
            nn.Identity() if in_channels == out_channels else nn.Conv2d(in_channels, out_channels, 1)
        )
        self.activation = nn.SiLU()

    def forward(self, image: Tensor, time: Tensor) -> Tensor:
        features = self.first(image) + self.time_bias(time)[:, :, None, None]
        return self.activation(self.second(features) + self.skip(image))


class NoisePredictor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        c = BASE_CHANNELS
        self.time_embedding = TimeEmbedding()
        self.input = nn.Conv2d(1, c, 3, padding=1)
        self.encode_full = ResidualBlock(c, c)
        self.down_half = nn.Conv2d(c, 2 * c, 4, stride=2, padding=1)
        self.encode_half = ResidualBlock(2 * c, 2 * c)
        self.down_quarter = nn.Conv2d(2 * c, 3 * c, 4, stride=2, padding=1)
        self.bridge = ResidualBlock(3 * c, 3 * c)
        self.up_half = nn.ConvTranspose2d(3 * c, 2 * c, 4, stride=2, padding=1)
        self.decode_half = ResidualBlock(4 * c, 2 * c)
        self.up_full = nn.ConvTranspose2d(2 * c, c, 4, stride=2, padding=1)
        self.decode_full = ResidualBlock(2 * c, c)
        self.output = nn.Conv2d(c, 1, 3, padding=1)

    def forward(self, image: Tensor, step: Tensor) -> Tensor:
        time = self.time_embedding(step)
        full = self.encode_full(self.input(image), time)
        half = self.encode_half(self.down_half(full), time)
        center = self.bridge(self.down_quarter(half), time)
        decoded_half = self.decode_half(torch.cat((self.up_half(center), half), dim=1), time)
        decoded_full = self.decode_full(torch.cat((self.up_full(decoded_half), full), dim=1), time)
        return self.output(decoded_full)
