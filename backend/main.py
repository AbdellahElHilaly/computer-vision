"""HTTP entry point for the diffusion lab."""

import base64
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from io import BytesIO

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request
from numpy.typing import NDArray
from PIL import Image
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from .diffusion import MAX_SEED, MAX_STEP, add_noise
from .mnist import IMAGE_SIZE, load_samples


class SamplePreview(BaseModel):
    id: int
    label: int
    image: str


class SampleCatalog(BaseModel):
    max_step: int
    samples: list[SamplePreview]


class PixelValues(BaseModel):
    row: int
    column: int
    x_0: float
    epsilon: float
    x_t: float
    original_gray: int
    displayed_gray: int


class NoisePreview(BaseModel):
    image: str
    signal_weight: float
    noise_weight: float
    pixel: PixelValues


def png_url(pixels: NDArray[np.uint8]) -> str:
    buffer = BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    samples = await run_in_threadpool(load_samples)
    app.state.samples = samples
    app.state.catalog = SampleCatalog(
        max_step=MAX_STEP,
        samples=[
            SamplePreview(id=sample.id, label=sample.label, image=png_url(sample.pixels))
            for sample in samples.values()
        ],
    )
    yield


app = FastAPI(
    title="Atelier de diffusion MNIST",
    description="Échantillons MNIST et bruitage direct selon le processus DDPM.",
    lifespan=lifespan,
)


@app.get("/api/samples", summary="Lister les échantillons MNIST")
def sample_catalog(request: Request) -> SampleCatalog:
    return request.app.state.catalog


@app.get("/api/samples/{sample_id}/noise", summary="Calculer une image bruitée")
def noise_preview(
    sample_id: int,
    request: Request,
    step: int = Query(ge=0, le=MAX_STEP),
    seed: int = Query(default=42, ge=0, le=MAX_SEED),
    row: int = Query(default=IMAGE_SIZE // 2, ge=0, lt=IMAGE_SIZE, description="Ligne du pixel"),
    column: int = Query(default=IMAGE_SIZE // 2, ge=0, lt=IMAGE_SIZE, description="Colonne du pixel"),
) -> NoisePreview:
    sample = request.app.state.samples.get(sample_id)
    if sample is None:
        raise HTTPException(status_code=404, detail="Échantillon MNIST introuvable.")
    frame = add_noise(sample.pixels, step, seed)
    index = (row, column)
    return NoisePreview(
        image=png_url(frame.display_pixels),
        signal_weight=frame.signal_weight,
        noise_weight=frame.noise_weight,
        pixel=PixelValues(
            row=row,
            column=column,
            x_0=float(frame.original[index]),
            epsilon=float(frame.noise[index]),
            x_t=float(frame.noisy[index]),
            original_gray=int(sample.pixels[index]),
            displayed_gray=int(frame.display_pixels[index]),
        ),
    )
