"""HTTP entry point for the diffusion lab."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from importlib.util import find_spec
import subprocess
import sys
from threading import Lock
from time import perf_counter
from typing import TYPE_CHECKING

from fastapi import FastAPI, HTTPException, Query, Request
from pydantic import BaseModel, Field
import numpy as np
from starlette.concurrency import run_in_threadpool

from .checkpoint import COMPARISON_FILE, DEFAULT_CHECKPOINT
from .comparison import ModelComparison
from .diffusion import MAX_SEED, MAX_STEP, add_noise, to_display_pixels
from .images import png_url
from .mnist import IMAGE_SIZE, load_samples

if TYPE_CHECKING:
    from .reverse import ReverseRun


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


class ReverseFrame(BaseModel):
    step: int
    image: str


class GenerationNoisePreview(ReverseFrame):
    seed: int


class ReversePreview(BaseModel):
    seed: int
    frames: list[ReverseFrame]
    seconds: float
    updates: int
    test_samples: int
    test_mse: float
    zero_prediction_mse: float


class DrawnImage(BaseModel):
    pixels: list[int] = Field(min_length=784, max_length=784)
    step: int = Field(ge=1, le=MAX_STEP)
    seed: int = Field(ge=0, le=MAX_SEED)


comparison_lock = Lock()


def reverse_preview(result: "ReverseRun", seed: int) -> ReversePreview:
    return ReversePreview(
        seed=seed,
        frames=[ReverseFrame(step=t, image=png_url(pixels)) for t, pixels in result.frames.items()],
        seconds=result.seconds,
        updates=result.updates,
        test_samples=result.test_samples,
        test_mse=result.test_mse,
        zero_prediction_mse=result.zero_prediction_mse,
    )


def require_model() -> None:
    if not DEFAULT_CHECKPOINT.is_file() or find_spec("torch") is None:
        raise HTTPException(
            status_code=503,
            detail="PyTorch et les poids DDPM locaux sont nécessaires. Lancez l’entraînement indiqué dans le README.",
        )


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


@app.get("/api/samples/{sample_id}/denoise", summary="Débruiter une image avec le DDPM")
def denoise_preview(
    sample_id: int,
    request: Request,
    step: int = Query(default=200, ge=1, le=MAX_STEP),
    seed: int = Query(default=42, ge=0, le=MAX_SEED),
) -> ReversePreview:
    sample = request.app.state.samples.get(sample_id)
    if sample is None:
        raise HTTPException(status_code=404, detail="Échantillon MNIST introuvable.")
    require_model()

    from .reverse import denoise

    initial_frame = add_noise(sample.pixels, step, seed)
    return reverse_preview(denoise(initial_frame.noisy, step, seed), seed)


@app.get("/api/generate", summary="Générer un chiffre à partir de bruit gaussien")
def generate_preview(seed: int = Query(default=42, ge=0, le=MAX_SEED)) -> ReversePreview:
    require_model()

    from .reverse import generate

    return reverse_preview(generate(seed), seed)


@app.get("/api/generate/noise", summary="Afficher le bruit gaussien initial")
def generation_noise_preview(seed: int = Query(default=42, ge=0, le=MAX_SEED)) -> GenerationNoisePreview:
    if find_spec("torch") is None:
        raise HTTPException(status_code=503, detail="PyTorch est nécessaire pour afficher le bruit initial.")

    from .reverse import generation_noise

    initial_noise, _ = generation_noise(seed)
    return GenerationNoisePreview(
        seed=seed,
        step=MAX_STEP,
        image=png_url(to_display_pixels(initial_noise)),
    )


@app.get("/api/comparison", summary="Lire la comparaison DDPM et GAN sur MNIST")
def model_comparison() -> ModelComparison:
    try:
        data = COMPARISON_FILE.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="La comparaison n’est pas encore disponible. Lancez la commande indiquée dans le README.",
        ) from None
    return ModelComparison.model_validate_json(data)


def drawn_pixels(data: DrawnImage) -> np.ndarray:
    if any(value < 0 or value > 255 for value in data.pixels):
        raise HTTPException(status_code=422, detail="Les pixels doivent être compris entre 0 et 255.")
    return np.asarray(data.pixels, dtype=np.uint8).reshape(IMAGE_SIZE, IMAGE_SIZE)


@app.post("/api/drawing/noise")
def drawing_noise(data: DrawnImage) -> ReverseFrame:
    frame = add_noise(drawn_pixels(data), data.step, data.seed)
    return ReverseFrame(step=data.step, image=png_url(frame.display_pixels))


@app.post("/api/drawing/denoise")
def drawing_denoise(data: DrawnImage) -> ReversePreview:
    require_model()
    from .reverse import denoise
    frame = add_noise(drawn_pixels(data), data.step, data.seed)
    return reverse_preview(denoise(frame.noisy, data.step, data.seed), data.seed)


@app.get("/api/comparison/single")
def compare_single(
    request: Request,
    seed: int = Query(default=42, ge=0, le=MAX_SEED),
    sample_id: int | None = None,
    step: int = Query(default=200, ge=1, le=MAX_STEP),
) -> dict:
    require_model()
    from .checkpoint import GAN_CHECKPOINT
    if not GAN_CHECKPOINT.is_file():
        raise HTTPException(status_code=503, detail="Les poids GAN sont absents. Entraînez le GAN.")
    import torch
    from .gan import GAN_VERSION, LATENT_DIM, Generator
    from .reverse import denoise, generate

    data = torch.load(GAN_CHECKPOINT, map_location="cpu", weights_only=True)
    if data.get("version") != GAN_VERSION:
        raise HTTPException(status_code=503, detail="Version des poids GAN non reconnue.")
    gan = Generator()
    gan.load_state_dict(data["weights"])
    gan.eval()
    with torch.inference_mode():
        start = perf_counter()
        latent = torch.randn((1, LATENT_DIM), generator=torch.Generator().manual_seed(seed))
        generated = gan(latent)[0, 0].numpy()
        gan_seconds = perf_counter() - start
    if sample_id is None:
        diffusion = generate(seed)
        start_step = MAX_STEP
    else:
        sample = request.app.state.samples.get(sample_id)
        if sample is None:
            raise HTTPException(status_code=404, detail="Échantillon MNIST introuvable.")
        diffusion = denoise(add_noise(sample.pixels, step, seed).noisy, step, seed)
        start_step = step
    return {
        "seed": seed,
        "noise": png_url(diffusion.frames[start_step]),
        "start_step": start_step,
        "ddpm": png_url(diffusion.frames[0]),
        "gan": png_url(to_display_pixels(generated)),
        "ddpm_seconds": diffusion.seconds,
        "gan_seconds": gan_seconds,
    }


@app.post("/api/comparison/run")
def run_comparison(seed: int = Query(default=42, ge=0, le=MAX_SEED)) -> ModelComparison:
    require_model()
    if not comparison_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Une comparaison est déjà en cours.")
    try:
        result = subprocess.run(
            [sys.executable, "-m", "backend.compare", "--samples", "64", "--batch-size", "16",
             "--seed", str(seed), "--threads", "4"],
            cwd=str(COMPARISON_FILE.parents[1]),
            capture_output=True,
            timeout=600,
        )
        if result.returncode:
            raise HTTPException(status_code=503, detail="La comparaison a échoué. Vérifiez les poids GAN et du classifieur.")
        return model_comparison()
    finally:
        comparison_lock.release()
