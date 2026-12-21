"""Benchmark equal batches of CPU-generated MNIST samples."""

import argparse
import os
from collections.abc import Callable
from time import perf_counter

import torch
from torch import Tensor

from .checkpoint import COMPARISON_FILE, DEFAULT_CHECKPOINT, GAN_CHECKPOINT
from .comparison import ModelComparison, ModelMetrics
from .diffusion import MAX_SEED, MAX_STEP, to_display_pixels
from .digit_classifier import DigitClassifier, classifier
from .gan import GAN_VERSION, LATENT_DIM, Generator
from .images import png_url
from .mnist import IMAGE_SIZE, TEST_SPLIT_SIZE
from .reverse import load_model, reverse_steps

CONFIDENCE_THRESHOLD = 0.90
EXAMPLE_COUNT = 12


@torch.inference_mode()
def evaluate_model(
    name: str,
    generate: Callable[[int, torch.Generator], Tensor],
    evaluator: DigitClassifier,
    samples: int,
    batch_size: int,
    seed: int,
    updates: int,
) -> ModelMetrics:
    random = torch.Generator().manual_seed(seed)
    batches = []
    seconds = 0.0
    for offset in range(0, samples, batch_size):
        count = min(batch_size, samples - offset)
        start = perf_counter()
        batches.append(generate(count, random))
        seconds += perf_counter() - start
        print(f"{name} · {offset + count}/{samples} images", flush=True)

    pixels = to_display_pixels(torch.cat(batches).numpy())
    classifier_inputs = torch.from_numpy(pixels).float() / 255
    confidence, labels = evaluator(classifier_inputs).softmax(1).max(1)
    counts = torch.bincount(labels[confidence >= CONFIDENCE_THRESHOLD], minlength=10).tolist()
    return ModelMetrics(
        seconds=seconds,
        updates=updates,
        mean_confidence=confidence.mean().item(),
        digit_counts=counts,
        previews=[png_url(image[0]) for image in pixels[:EXAMPLE_COUNT]],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Comparer DDPM et GAN sur MNIST.")
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if min(args.samples, args.batch_size, args.threads) < 1 or not 0 <= args.seed <= MAX_SEED:
        parser.error("Paramètres de comparaison invalides.")
    if not DEFAULT_CHECKPOINT.is_file() or not GAN_CHECKPOINT.is_file():
        parser.error("Entraînez d’abord le DDPM et le GAN, comme indiqué dans le README.")

    torch.set_num_threads(args.threads)
    ddpm, ddpm_info = load_model()
    gan_info = torch.load(GAN_CHECKPOINT, map_location="cpu", weights_only=True)
    if gan_info.get("version") != GAN_VERSION:
        parser.error("Version des poids GAN non reconnue.")
    gan = Generator()
    gan.load_state_dict(gan_info["weights"])
    gan.eval()
    evaluator, accuracy = classifier()
    print(f"Exactitude du classifieur sur MNIST test : {accuracy:.2%}", flush=True)

    def generate_ddpm(count: int, random: torch.Generator, steps: int = MAX_STEP) -> Tensor:
        image = torch.randn((count, 1, IMAGE_SIZE, IMAGE_SIZE), generator=random)
        for _, image in reverse_steps(ddpm, image, steps, random):
            pass
        return image

    def generate_gan(count: int, random: torch.Generator) -> Tensor:
        return gan(torch.randn((count, LATENT_DIM), generator=random))

    warmup = torch.Generator().manual_seed(0)
    warmup_count = min(args.samples, args.batch_size)
    with torch.inference_mode():
        generate_ddpm(warmup_count, warmup, steps=4)
        generate_gan(warmup_count, warmup)

    ddpm_result = evaluate_model(
        "DDPM", generate_ddpm, evaluator, args.samples, args.batch_size, args.seed, ddpm_info["updates"]
    )
    gan_result = evaluate_model(
        "GAN", generate_gan, evaluator, args.samples, args.batch_size, args.seed, gan_info["updates"]
    )
    comparison = ModelComparison(
        samples=args.samples, batch_size=args.batch_size, seed=args.seed, threads=args.threads,
        ddpm_steps=MAX_STEP, confidence_threshold=CONFIDENCE_THRESHOLD,
        classifier_test_accuracy=accuracy, classifier_test_samples=TEST_SPLIT_SIZE,
        ddpm=ddpm_result, gan=gan_result,
    )
    pending = COMPARISON_FILE.with_name(f"{COMPARISON_FILE.name}.{os.getpid()}.tmp")
    pending.write_text(comparison.model_dump_json(), encoding="utf-8")
    pending.replace(COMPARISON_FILE)
    print(f"DDPM {ddpm_result.seconds:.3f} s · GAN {gan_result.seconds:.3f} s", flush=True)
    print(f"Résultats enregistrés dans {COMPARISON_FILE}", flush=True)


if __name__ == "__main__":
    main()
