"""Train the MNIST U-Net and evaluate noise prediction on the test split."""

import argparse
from pathlib import Path
from time import perf_counter

import torch
from torch import Tensor
from torch.nn import functional as F

from .checkpoint import CHECKPOINT_VERSION, DEFAULT_CHECKPOINT, save_checkpoint
from .diffusion import ALPHA_BARS, MAX_STEP
from .mnist import load_images
from .unet import NoisePredictor


def diffusion_batch(
    images: Tensor, alpha_bars: Tensor, generator: torch.Generator
) -> tuple[Tensor, Tensor, Tensor]:
    clean = images.to(alpha_bars.device, dtype=torch.float32).unsqueeze(1) / 127.5 - 1.0
    steps = torch.randint(1, MAX_STEP + 1, (len(clean),), device=clean.device, generator=generator)
    noise = torch.randn(clean.shape, device=clean.device, generator=generator)
    alphas = alpha_bars[steps].view(-1, 1, 1, 1)
    return alphas.sqrt() * clean + (1.0 - alphas).sqrt() * noise, steps, noise


@torch.inference_mode()
def evaluate(
    model: NoisePredictor, images: Tensor, alpha_bars: Tensor, batch_size: int, seed: int
) -> tuple[float, float]:
    model.eval()
    generator = torch.Generator(device=alpha_bars.device).manual_seed(seed)
    model_error = no_prediction_error = pixel_count = 0
    for batch in images.split(batch_size):
        noisy, steps, noise = diffusion_batch(batch, alpha_bars, generator)
        model_error += F.mse_loss(model(noisy, steps), noise, reduction="sum").item()
        no_prediction_error += noise.square().sum().item()
        pixel_count += noise.numel()
    return model_error / pixel_count, no_prediction_error / pixel_count


def main() -> None:
    parser = argparse.ArgumentParser(description="Entraîner le prédicteur de bruit DDPM sur MNIST.")
    parser.add_argument("--updates", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--validation-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path, default=DEFAULT_CHECKPOINT)
    args = parser.parse_args()
    if min(args.updates, args.batch_size, args.validation_size, args.threads) < 1:
        parser.error("Les tailles et le nombre d’itérations doivent être strictement positifs.")

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    alpha_bars = torch.tensor(ALPHA_BARS, dtype=torch.float32, device=device)
    model = NoisePredictor().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    image_generator = torch.Generator().manual_seed(args.seed)
    noise_generator = torch.Generator(device=device).manual_seed(args.seed + 1)
    test_generator = torch.Generator().manual_seed(args.seed + 2)

    print(f"Chargement des jeux MNIST · {device}", flush=True)
    train = torch.from_numpy(load_images("train").copy())
    test = torch.from_numpy(load_images("test").copy())
    test = test[torch.randperm(len(test), generator=test_generator)[:args.validation_size]]
    test_seed = args.seed + 3
    initial_mse, zero_mse = evaluate(model, test, alpha_bars, args.batch_size, test_seed)
    print(f"MSE test initiale : {initial_mse:.4f} · prédiction nulle : {zero_mse:.4f}", flush=True)

    start = perf_counter()
    model.train()
    for update in range(1, args.updates + 1):
        indices = torch.randint(len(train), (args.batch_size,), generator=image_generator)
        noisy, steps, noise = diffusion_batch(train[indices], alpha_bars, noise_generator)
        optimizer.zero_grad(set_to_none=True)
        loss = F.mse_loss(model(noisy, steps), noise)
        loss.backward()
        optimizer.step()
        if update == 1 or update % 50 == 0 or update == args.updates:
            print(f"Itération {update}/{args.updates} · MSE du lot {loss.item():.4f}", flush=True)

    test_mse, zero_mse = evaluate(model, test, alpha_bars, args.batch_size, test_seed)
    save_checkpoint(args.output, {
        "version": CHECKPOINT_VERSION,
        "weights": model.cpu().state_dict(),
        "updates": args.updates,
        "test_samples": len(test),
        "test_mse": test_mse,
        "zero_prediction_mse": zero_mse,
    })
    print(f"MSE test finale : {test_mse:.4f} · {perf_counter() - start:.1f} s", flush=True)
    print(f"Poids enregistrés dans {args.output}", flush=True)


if __name__ == "__main__":
    main()
