"""Train a convolutional GAN on the original MNIST training split."""

import argparse
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from .checkpoint import GAN_CHECKPOINT, save_checkpoint
from .gan import GAN_VERSION, LATENT_DIM, Discriminator, Generator
from .mnist import load_images


def main() -> None:
    parser = argparse.ArgumentParser(description="Entraîner un GAN sur MNIST.")
    parser.add_argument("--updates", type=int, default=1800)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path, default=GAN_CHECKPOINT)
    args = parser.parse_args()
    if min(args.updates, args.batch_size, args.threads) < 1:
        parser.error("Les tailles et le nombre d’itérations doivent être strictement positifs.")

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    images = torch.from_numpy(load_images("train").copy())
    generator = Generator().to(device)
    discriminator = Discriminator().to(device)
    optimizer_g = torch.optim.Adam(generator.parameters(), lr=2e-4, betas=(0.5, 0.999))
    optimizer_d = torch.optim.Adam(discriminator.parameters(), lr=2e-4, betas=(0.5, 0.999))
    real_targets = torch.ones((args.batch_size, 1), device=device)
    fake_targets = torch.zeros_like(real_targets)

    started = perf_counter()
    print(f"Entraînement GAN · {device} · {len(images)} images", flush=True)
    for update in range(1, args.updates + 1):
        indices = torch.randint(len(images), (args.batch_size,))
        real = images[indices].to(device, dtype=torch.float32).unsqueeze(1) / 127.5 - 1.0
        latent = torch.randn((args.batch_size, LATENT_DIM), device=device)
        fake = generator(latent)

        optimizer_d.zero_grad(set_to_none=True)
        discriminator.requires_grad_(True)
        loss_d = (
            F.binary_cross_entropy_with_logits(discriminator(real), 0.9 * real_targets)
            + F.binary_cross_entropy_with_logits(discriminator(fake.detach()), fake_targets)
        ) / 2
        loss_d.backward()
        optimizer_d.step()

        optimizer_g.zero_grad(set_to_none=True)
        discriminator.requires_grad_(False)
        loss_g = F.binary_cross_entropy_with_logits(discriminator(fake), real_targets)
        loss_g.backward()
        optimizer_g.step()

        if update == 1 or update % 200 == 0 or update == args.updates:
            print(f"Itération {update}/{args.updates} · D {loss_d.item():.3f} · G {loss_g.item():.3f}", flush=True)

    save_checkpoint(args.output, {
        "version": GAN_VERSION,
        "weights": generator.cpu().state_dict(),
        "updates": args.updates,
    })
    print(f"Poids enregistrés dans {args.output} · {perf_counter() - started:.1f} s", flush=True)


if __name__ == "__main__":
    main()
