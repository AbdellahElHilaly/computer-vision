"""Independent MNIST classifier used as a proxy for generated-digit legibility."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .checkpoint import CLASSIFIER_CHECKPOINT, save_checkpoint
from .mnist import load_images, load_labels

CLASSIFIER_VERSION = 1


class DigitClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(32 * 7 * 7, 64), nn.ReLU(), nn.Linear(64, 10),
        )

    def forward(self, images: Tensor) -> Tensor:
        return self.layers(images)


def classifier() -> tuple[DigitClassifier, float]:
    model = DigitClassifier()
    if CLASSIFIER_CHECKPOINT.is_file():
        data = torch.load(CLASSIFIER_CHECKPOINT, map_location="cpu", weights_only=True)
        if data.get("version") == CLASSIFIER_VERSION:
            model.load_state_dict(data["weights"])
            return model.eval(), data["test_accuracy"]

    torch.manual_seed(24)
    model = DigitClassifier()
    images = torch.from_numpy(load_images("train").copy())
    labels = torch.from_numpy(load_labels("train").copy()).long()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for epoch in range(3):
        for batch in torch.randperm(len(images)).split(128):
            logits = model(images[batch, None].float() / 255)
            loss = F.cross_entropy(logits, labels[batch])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        print(f"Classifieur · époque {epoch + 1}/3", flush=True)

    model.eval()
    test_images = torch.from_numpy(load_images("test").copy())
    test_labels = torch.from_numpy(load_labels("test").copy()).long()
    correct = 0
    with torch.inference_mode():
        for images_batch, labels_batch in zip(test_images.split(256), test_labels.split(256)):
            correct += (model(images_batch[:, None].float() / 255).argmax(1) == labels_batch).sum().item()
    accuracy = correct / len(test_labels)
    save_checkpoint(CLASSIFIER_CHECKPOINT, {
        "version": CLASSIFIER_VERSION,
        "weights": model.state_dict(),
        "test_accuracy": accuracy,
    })
    return model, accuracy
